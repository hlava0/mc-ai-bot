use bot_engine::input::{HeadlessInputSink, InputBackend, OsInputAdapter};
use bot_engine::knowledge::KnowledgeConditioner;
use bot_engine::legitimacy::{
    LegitimacyGuard, ViolationKind, MAX_HUMAN_CPS, MAX_REACTION_LATENCY_MS,
    MAX_SINGLE_TICK_TURN_DEG, MIN_REACTION_LATENCY_MS,
};
use bot_engine::motor::{HumanMotorController, KeyCode, MotorEvent, MotorIntent, MouseButton};
use bot_engine::onnx_runtime::{LivePolicyHandle, OnnxPolicyModel, PolicyWeights};
use bot_engine::pathfinding::{
    astar_visible_path, GridPos, LocalDStarPlanner, MlgWaterController, SpeedBridgeController,
};
use bot_engine::perception::{
    EntityKind, ItemKind, OwnPlayerState, PerceptionPipeline, SceneEntity, Vec3, VisibleVoxelMap,
};
use bot_engine::replay::{PrioritizedReplayBuffer, Transition};
use bot_engine::rl_trainer::ContinualRlTrainer;
use bot_engine::simulator::{ArenaConfig, HeadlessArenaSim, ARENA_STAND_Y};
use bot_engine::transport::{BotEngineRunner, EngineConfig};
use futures_util::{SinkExt, StreamExt};
use mc_bot_protocol::{
    BotLifecycleState, CombatRuleset, KnowledgeChunkPayload, KnowledgeInjection,
    LifecycleCommand, OpponentRule, ProtocolEnvelope, ProtocolPayload, RlAlgorithm,
    TacticalRuleSet, TrainingTrigger, EMBEDDING_DIM,
};
use std::path::PathBuf;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_tungstenite::{accept_async, tungstenite::Message};

fn temp_test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mc-bot-engine-test-{}-{}",
        name,
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn legitimacy_fov_los_and_reach_enforced() {
    let mut guard = LegitimacyGuard::new();
    let perception = PerceptionPipeline::default();
    let mut voxels = VisibleVoxelMap::new();
    voxels.fill_floor(-10, 10, 63, -10, 10);

    let player = OwnPlayerState {
        position: Vec3::new(0.0, 64.0, 0.0),
        yaw_deg: 0.0, // facing +Z
        pitch_deg: 0.0,
        ..Default::default()
    };

    // Entity behind player (at -Z) -> outside 90 deg FOV
    let behind = SceneEntity {
        id: "behind".into(),
        tag: "enemy".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.0, 64.0, -3.0),
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 10.0,
    };

    // Entity in front (+Z) at 5m, with a solid 3-block wall at z=2
    let occluded = SceneEntity {
        id: "occluded".into(),
        tag: "enemy".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.0, 64.0, 5.0),
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 10.0,
    };

    for y in 64..=66 {
        for x in -1..=1 {
            voxels.set_solid(x, y, 2);
        }
    }

    let obs = perception.observe(
        &player,
        &[behind.clone(), occluded.clone()],
        &voxels,
        CombatRuleset::Era1_9Plus,
        &[0.0; 16],
        &mut guard,
    );
    assert!(
        obs.visible_entities.is_empty(),
        "Both out-of-FOV and wall-occluded entities must be filtered out"
    );

    // Removing wall makes the front entity legally visible
    for y in 64..=66 {
        for x in -1..=1 {
            voxels.remove_solid(x, y, 2);
        }
    }
    let obs2 = perception.observe(
        &player,
        &[behind, occluded],
        &voxels,
        CombatRuleset::Era1_9Plus,
        &[0.0; 16],
        &mut guard,
    );
    assert_eq!(obs2.visible_entities.len(), 1);
    assert_eq!(obs2.visible_entities[0].id, "occluded");

    // Direct LegitimacyGuard assertions
    assert_eq!(
        guard.check_target_visibility(55.0, true),
        Err(ViolationKind::OutOfFov)
    );
    assert_eq!(
        guard.check_target_visibility(5.0, false),
        Err(ViolationKind::NoLineOfSight)
    );
    assert_eq!(
        guard.check_melee_attack(3.05, 8.0),
        Err(ViolationKind::ReachExceeded)
    );
    assert_eq!(
        guard.check_melee_attack(2.5, 16.0),
        Err(ViolationKind::CpsExceeded)
    );

    // Simulator enforces vanilla 3.0m reach strictly
    let mut sim = HeadlessArenaSim::new(ArenaConfig::default());
    sim.player.position = Vec3::new(0.0, ARENA_STAND_Y, 0.0);
    sim.player.yaw_deg = 0.0;
    sim.opponent.position = Vec3::new(0.0, ARENA_STAND_Y, 3.4); // > 3.0m away
    sim.step(
        &[MotorEvent::MouseClick {
            button: MouseButton::Left,
            hold_ms: 40,
        }],
        33,
    );
    assert_eq!(sim.hits_landed, 0);
    assert_eq!(sim.opponent.hp, 20.0);
}

#[test]
fn legitimacy_camera_snap_reaction_latency_and_cps_variance() {
    let mut guard = LegitimacyGuard::new();
    let (dy, dp) = guard.sanitize_camera_delta(180.0, -45.0, 0.02);
    let step_mag = (dy * dy + dp * dp).sqrt();
    assert!(
        step_mag <= MAX_SINGLE_TICK_TURN_DEG + 1e-3,
        "180-deg snap must be clamped smoothly, got {step_mag}"
    );
    assert!(guard.report().violations_blocked >= 1);

    let mut motor = HumanMotorController::new(123);
    let mut sink = HeadlessInputSink::new();
    let mut yaw = 0.0f32;
    let mut pitch = 0.0f32;

    motor.submit_intent(
        MotorIntent {
            move_w: true,
            target_id: Some("enemy-1".into()),
            target_yaw_deg: Some(45.0),
            target_pitch_deg: Some(5.0),
            want_lmb: true,
            target_cps: 10.5,
            ..Default::default()
        },
        &mut guard,
    );

    let reaction_ms = motor.last_reaction_ms();
    assert!(
        reaction_ms >= MIN_REACTION_LATENCY_MS as f32
            && reaction_ms <= MAX_REACTION_LATENCY_MS as f32
    );

    // Before 140ms, queued target acquisition must NOT yet move W or turn
    for _ in 0..13 {
        let evs = motor.step(10, yaw, pitch, &mut guard);
        for e in &evs {
            sink.emit(e);
        }
    }
    assert!(
        !sink.is_key_pressed(KeyCode::W),
        "Bot reacted faster than 140ms human minimum"
    );

    // Continue up to 3.5 seconds to accumulate organic clicks & smooth trajectory
    for _ in 0..350 {
        let evs = motor.step(10, yaw, pitch, &mut guard);
        for e in &evs {
            if let MotorEvent::MouseDelta {
                dyaw_deg,
                dpitch_deg,
            } = e
            {
                yaw += dyaw_deg;
                pitch += dpitch_deg;
            }
            sink.emit(e);
        }
    }

    assert!(sink.is_key_pressed(KeyCode::W));
    assert!(sink.left_clicks() >= 15);
    assert!(motor.current_cps() <= MAX_HUMAN_CPS);
    assert!(guard.cps_variance_ok());

    // Verify OsInputAdapter translates events cleanly with zero injection/spoofing
    let mut os = OsInputAdapter::default();
    assert!(!OsInputAdapter::memory_injection_supported());
    assert!(!OsInputAdapter::packet_spoofing_supported());
    for ev in sink.events() {
        os.emit(ev);
    }
    assert!(os.total_actions_emitted() > 0);
    assert_eq!(os.total_clicks(), sink.total_clicks());
}

#[test]
fn onnx_roundtrip_sha256_and_live_hot_swap() {
    let dir = temp_test_dir("onnx");
    let path1 = dir.join("v0.onnx");
    let path2 = dir.join("v1.onnx");

    let w1 = PolicyWeights::random_init(1001);
    let saved1 = OnnxPolicyModel::save_onnx("v0", &path1, &w1).expect("save v0.onnx");
    assert!(path1.exists());
    assert!(saved1.file_size_bytes > 500);

    let loaded1 = OnnxPolicyModel::load_onnx("v0", &path1).expect("load v0.onnx");
    assert_eq!(saved1.sha256, loaded1.sha256);
    assert_eq!(w1.flatten(), loaded1.weights.flatten());

    let obs = [0.25f32; 48];
    assert_eq!(saved1.infer(&obs), loaded1.infer(&obs));

    let handle = LivePolicyHandle::new(loaded1);
    let w2 = PolicyWeights::random_init(2002);
    let saved2 = OnnxPolicyModel::save_onnx("v1", &path2, &w2).expect("save v1.onnx");
    let (prev, active, latency_us) = handle.hot_swap(saved2);

    assert_eq!(prev, "v0");
    assert_eq!(active, "v1");
    assert!(latency_us < 20_000);
    assert_eq!(handle.current().version, "v1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ppo_and_grpo_training_with_kl_ewc_produces_valid_onnx() {
    let dir = temp_test_dir("rl");
    let replay_path = dir.join("replay.jsonl");
    let ckpt_dir = dir.join("checkpoints");

    let w0 = PolicyWeights::random_init(42);
    let mut replay = PrioritizedReplayBuffer::new(512, Some(replay_path.clone()), 7);
    for i in 0..48 {
        let mut s = vec![0.1f32; 48];
        s[0] = ((i % 20) as f32) / 20.0;
        s[16] = 1.0;
        let mut ns = s.clone();
        ns[17] = 0.15;
        let (logits, val) = w0.forward(&s.clone().try_into().unwrap());
        let probs = bot_engine::onnx_runtime::softmax(&logits);
        let action = i % 16;
        replay.push(Transition {
            state: s,
            action,
            old_log_prob: probs[action].max(1e-8).ln(),
            old_value: val,
            reward: if i % 8 == 7 { 2.5 } else { 0.35 },
            next_state: ns,
            done: i % 8 == 7,
            priority: 0.0,
        });
    }
    assert!(replay_path.exists());

    let mut trainer = ContinualRlTrainer::new(&ckpt_dir, &w0);
    let (indices, batch, is_w) = replay.sample_prioritized(32, 0.4);

    let mut ppo_progress = Vec::new();
    let ppo_trig = TrainingTrigger {
        job_id: "job-ppo".into(),
        algorithm: RlAlgorithm::Ppo,
        epochs: 4,
        batch_size: 32,
        kl_beta: 0.05,
        ewc_lambda: 0.4,
        learning_rate: 3e-4,
        checkpoint_tag: Some("ppo".into()),
        auto_promote: true,
    };
    let (ppo_model, ppo_info, td_errs) = trainer
        .train_job(&ppo_trig, &w0, &batch, &is_w, |p| ppo_progress.push(p))
        .expect("PPO train_job");

    assert_eq!(ppo_progress.len(), 4);
    assert!(ppo_progress.last().unwrap().completed);
    assert!(ppo_info.kl_divergence.is_finite() && ppo_info.kl_divergence >= 0.0);
    assert!(ppo_info.ewc_penalty.is_finite() && ppo_info.ewc_penalty >= 0.0);
    assert!(PathBuf::from(&ppo_info.onnx_path).exists());
    let reloaded_ppo = OnnxPolicyModel::load_onnx(&ppo_info.version, &ppo_info.onnx_path).unwrap();
    assert_eq!(reloaded_ppo.weights.flatten(), ppo_model.weights.flatten());
    assert_ne!(ppo_model.weights.flatten(), w0.flatten());

    replay.update_priorities(&indices, &td_errs);

    // Now run GRPO continual step anchored on PPO weights
    let mut grpo_progress = Vec::new();
    let grpo_trig = TrainingTrigger {
        job_id: "job-grpo".into(),
        algorithm: RlAlgorithm::Grpo,
        epochs: 3,
        batch_size: 32,
        kl_beta: 0.08,
        ewc_lambda: 0.5,
        learning_rate: 4e-4,
        checkpoint_tag: Some("grpo".into()),
        auto_promote: true,
    };
    let (grpo_model, grpo_info, _) = trainer
        .train_job(
            &grpo_trig,
            &ppo_model.weights,
            &batch,
            &is_w,
            |p| grpo_progress.push(p),
        )
        .expect("GRPO train_job");

    assert_eq!(grpo_progress.len(), 3);
    assert!(grpo_progress.last().unwrap().completed);
    assert!(PathBuf::from(&grpo_info.onnx_path).exists());
    let reloaded_grpo =
        OnnxPolicyModel::load_onnx(&grpo_info.version, &grpo_info.onnx_path).unwrap();
    assert_eq!(reloaded_grpo.weights.flatten(), grpo_model.weights.flatten());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pathfinding_mlg_clutch_and_speed_bridge() {
    // 1. A* + D* Lite dynamic wall replanning
    let mut voxels = VisibleVoxelMap::new();
    voxels.fill_floor(-8, 8, 63, -8, 8);
    let start = GridPos { x: 0, y: 64, z: 0 };
    let goal = GridPos { x: 6, y: 64, z: 0 };

    let initial_path = astar_visible_path(&voxels, start, goal, 512).expect("initial path");
    assert_eq!(initial_path.first().copied(), Some(start));
    assert_eq!(initial_path.last().copied(), Some(goal));

    let mut planner = LocalDStarPlanner::default();
    planner.set_goal(goal);
    let wp1 = planner.next_waypoint(&voxels, start).expect("wp1");
    assert_eq!(wp1, GridPos { x: 1, y: 64, z: 0 });

    // Place wall blocking direct corridor at x = 3, z in -2..=2
    for z in -2..=2 {
        voxels.set_solid(3, 64, z);
        voxels.set_solid(3, 65, z);
    }
    let wp_replanned = planner.next_waypoint(&voxels, start).expect("replanned wp");
    assert!(wp_replanned != GridPos { x: 3, y: 64, z: 0 });
    let detoured = astar_visible_path(&voxels, start, goal, 512).expect("detour path");
    assert!(detoured.iter().all(|p| !(p.x == 3 && (-2..=2).contains(&p.z))));

    // 2. Speed-bridge crouch pulse at block edge
    let mut bridge = SpeedBridgeController::default();
    let edge_player = OwnPlayerState {
        position: Vec3::new(8.7, 64.0, 8.7),
        ..Default::default()
    };
    let (b_intent, _) = bridge
        .compute_intent(&edge_player, &voxels, 90.0)
        .expect("bridge intent");
    assert!(b_intent.sneak);
    assert!(b_intent.want_rmb);
    assert!(b_intent.move_s);

    // 3. MLG water-bucket clutch in HeadlessArenaSim
    let mut sim = HeadlessArenaSim::new(ArenaConfig {
        enable_crystal_hazards: false,
        ..Default::default()
    });
    sim.opponent.position = Vec3::new(10.0, ARENA_STAND_Y, 10.0);
    sim.trigger_mlg_drop(12.0);
    let mut mlg = MlgWaterController::default();
    let mut clutch_triggered = false;
    let mut mlg_saved = false;

    for _ in 0..40 {
        let mut events = Vec::new();
        if let Some((intent, _rationale, triggered)) = mlg.check_clutch(&sim.player, &sim.voxels) {
            if let Some(slot) = intent.desired_slot {
                events.push(MotorEvent::HotbarSelect { slot });
            }
            if triggered {
                clutch_triggered = true;
                events.push(MotorEvent::MouseClick {
                    button: MouseButton::Right,
                    hold_ms: 40,
                });
            }
        }
        let (sig, _) = sim.step(&events, 33);
        if sig.mlg_clutch_saved {
            mlg_saved = true;
        }
        if sim.player.on_ground {
            break;
        }
    }

    assert!(clutch_triggered, "MLG controller should trigger RMB placement");
    assert!(mlg_saved, "MLG water clutch should save the player on landing");
    assert_eq!(sim.player.hp, 20.0, "Zero fall damage when saved by water");
}

#[test]
fn dual_era_sim_with_live_knowledge_and_tactical_rules() {
    // Test 1.9+ shield break with axe in HeadlessArenaSim
    let mut sim_19 = HeadlessArenaSim::new(ArenaConfig {
        ruleset: CombatRuleset::Era1_9Plus,
        enable_crystal_hazards: false,
        ..Default::default()
    });
    sim_19.player.position = Vec3::new(0.0, ARENA_STAND_Y, 0.0);
    sim_19.player.yaw_deg = 0.0;
    sim_19.opponent.position = Vec3::new(0.0, ARENA_STAND_Y, 2.2);
    sim_19.opponent.shield_active = true;

    let axe_slot = sim_19.player.find_item_slot(ItemKind::Axe).unwrap();
    let (sig, _) = sim_19.step(
        &[
            MotorEvent::HotbarSelect { slot: axe_slot },
            MotorEvent::MouseClick {
                button: MouseButton::Left,
                hold_ms: 40,
            },
        ],
        33,
    );
    assert!(sig.shield_disabled, "Axe hit must disable opponent shield in 1.9+");
    assert!(!sim_19.opponent.shield_active);

    // Test BotEngineRunner in both 1.8 and 1.9+ with live KnowledgeInjection + TacticalRuleSet
    for ruleset in [CombatRuleset::Era1_8, CombatRuleset::Era1_9Plus] {
        let dir = temp_test_dir("dual_era");
        let mut runner = BotEngineRunner::new(EngineConfig {
            bot_id: format!("bot-{ruleset:?}"),
            data_dir: dir.clone(),
            combat_ruleset: ruleset,
            simulation_mode: true,
            ..Default::default()
        })
        .expect("init runner");

        assert!(dir.join("checkpoints/v0-init.onnx").exists());

        runner.knowledge_mut().inject_knowledge(KnowledgeInjection {
            doc_id: "guide-pvp-meta".into(),
            title: "Advanced Dual-Era PvP".into(),
            chunks: vec![KnowledgeChunkPayload {
                chunk_id: "c1".into(),
                heading: "W-Tap & Shield Break".into(),
                text: "Use W-tap sprint reset in 1.8 and axe swap against shields in 1.9+."
                    .into(),
                embedding: vec![0.0; EMBEDDING_DIM],
                tags: vec!["w_tap".into(), "shield".into()],
                relevance_score: 0.99,
            }],
            replace_existing: true,
        });

        let mut rules = TacticalRuleSet::default();
        rules.ruleset_id = "custom-aggro-rules".into();
        rules.opponent_rules.push(OpponentRule {
            rule_id: "vs-duelist-bot".into(),
            match_tag: "duelist-bot".into(),
            preferred_tactic: "w_tap_combo".into(),
            aggression_bias: 0.45,
            notes: "Pressure with W-taps".into(),
        });
        runner.knowledge_mut().update_tactical_rules(rules);

        let summary = runner.run_standalone(50);
        assert_eq!(summary.ticks_executed, 50);
        assert_eq!(summary.replay_buffer_size, 50);
        assert!(summary.legitimacy_compliant);

        let frame = runner.build_telemetry_frame();
        assert_eq!(frame.combat_ruleset, ruleset);
        assert!(frame
            .active_knowledge_doc_ids
            .contains(&"guide-pvp-meta".to_string()));
        assert!(frame
            .active_rule_ids
            .contains(&"custom-aggro-rules".to_string()));
        assert!(frame.decision_rationale.contains("guide-pvp-meta"));
        assert!(frame.decision_rationale.contains("custom-aggro-rules"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // Verify KnowledgeConditioner cosine conditioning directly
    let mut kc = KnowledgeConditioner::new();
    kc.inject_knowledge(KnowledgeInjection {
        doc_id: "doc-a".into(),
        title: "Spacing".into(),
        chunks: vec![KnowledgeChunkPayload {
            chunk_id: "doc-a#0".into(),
            heading: "S-Tap".into(),
            text: "Use s-tap spacing at 2.4 blocks.".into(),
            embedding: vec![],
            tags: vec![],
            relevance_score: 1.0,
        }],
        replace_existing: true,
    });
    let ctx = kc.query_context(CombatRuleset::Era1_8, 18.0, None, false, Some(2.4));
    assert_eq!(ctx.active_doc_ids, vec!["doc-a".to_string()]);
    assert_eq!(ctx.preferred_tactic_hint.as_deref(), Some("s_tap_spacing"));
}

#[tokio::test]
async fn websocket_end_to_end_lifecycle_knowledge_and_zero_disconnect_training() {
    let dir = temp_test_dir("ws_e2e");
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_url = format!("ws://{addr}/ws/bot/bot-e2e");

    let mut runner = BotEngineRunner::new(EngineConfig {
        bot_id: "bot-e2e".into(),
        profile_name: "e2e-duelist".into(),
        manager_ws: Some(ws_url),
        data_dir: dir.clone(),
        combat_ruleset: CombatRuleset::Era1_9Plus,
        simulation_mode: true,
        tick_hz: 30,
        ..Default::default()
    })
    .expect("runner init");

    // Pre-seed a few simulation ticks so replay buffer has rich transitions immediately
    runner.run_standalone(24);
    let engine_task = tokio::spawn(async move { runner.run().await });

    let (stream, _) = listener.accept().await.unwrap();
    let mut ws = accept_async(stream).await.unwrap();

    // 1. Expect BotHello first
    let first_msg = ws.next().await.unwrap().unwrap();
    let env_hello = ProtocolEnvelope::from_json(first_msg.to_text().unwrap()).unwrap();
    match env_hello.payload {
        ProtocolPayload::Hello(h) => {
            assert_eq!(h.profile_name, "e2e-duelist");
            assert_eq!(h.active_checkpoint, "v0-init");
            assert!(h.legitimacy.packet_spoofing_disabled);
        }
        other => panic!("Expected Hello, got {other:?}"),
    }

    // 2. Send Ping, InjectKnowledge, InjectTacticalRules
    let ping = ProtocolEnvelope::new("bot-e2e", ProtocolPayload::Ping { nonce: 4242 });
    ws.send(Message::Text(ping.to_json().unwrap().into()))
        .await
        .unwrap();

    let inj = ProtocolEnvelope::new(
        "bot-e2e",
        ProtocolPayload::InjectKnowledge(KnowledgeInjection {
            doc_id: "live-doc-99".into(),
            title: "Live Crystal Guide".into(),
            chunks: vec![KnowledgeChunkPayload {
                chunk_id: "c99".into(),
                heading: "Axe Shield Counter".into(),
                text: "Swap to axe when opponent raises shield.".into(),
                embedding: vec![0.0; EMBEDDING_DIM],
                tags: vec!["axe".into(), "shield".into()],
                relevance_score: 0.95,
            }],
            replace_existing: true,
        }),
    );
    ws.send(Message::Text(inj.to_json().unwrap().into()))
        .await
        .unwrap();

    let mut rules = TacticalRuleSet::default();
    rules.ruleset_id = "live-rule-99".into();
    let inj_rules = ProtocolEnvelope::new("bot-e2e", ProtocolPayload::InjectTacticalRules(rules));
    ws.send(Message::Text(inj_rules.to_json().unwrap().into()))
        .await
        .unwrap();

    // 3. Trigger async continual RL training with auto_promote = true
    let trig = ProtocolEnvelope::new(
        "bot-e2e",
        ProtocolPayload::TriggerTraining(TrainingTrigger {
            job_id: "job-ws-1".into(),
            algorithm: RlAlgorithm::Ppo,
            epochs: 3,
            batch_size: 16,
            kl_beta: 0.05,
            ewc_lambda: 0.4,
            learning_rate: 3e-4,
            checkpoint_tag: Some("ws".into()),
            auto_promote: true,
        }),
    );
    ws.send(Message::Text(trig.to_json().unwrap().into()))
        .await
        .unwrap();

    let mut saw_pong = false;
    let mut saw_train_done = false;
    let mut saw_swapped = false;
    let mut saw_conditioned_telemetry = false;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    while tokio::time::Instant::now() < deadline {
        if saw_pong && saw_train_done && saw_swapped && saw_conditioned_telemetry {
            break;
        }
        let next = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .expect("WS timeout waiting for telemetry/training")
            .unwrap()
            .unwrap();
        if let Message::Text(txt) = next {
            let env = ProtocolEnvelope::from_json(txt.as_str()).unwrap();
            match env.payload {
                ProtocolPayload::Pong { nonce } if nonce == 4242 => saw_pong = true,
                ProtocolPayload::TrainingProgress(tp) if tp.completed => {
                    assert_eq!(tp.job_id, "job-ws-1");
                    assert!(tp.produced_checkpoint.is_some());
                    saw_train_done = true;
                }
                ProtocolPayload::CheckpointSwapped(sw) => {
                    assert!(sw.zero_disconnect);
                    assert_eq!(sw.previous_version, "v0-init");
                    assert_eq!(sw.active_version, "v1-ws");
                    saw_swapped = true;
                }
                ProtocolPayload::Telemetry(tf) => {
                    if tf.active_onnx_version == "v1-ws"
                        && tf.active_knowledge_doc_ids.contains(&"live-doc-99".to_string())
                        && tf.active_rule_ids.contains(&"live-rule-99".to_string())
                    {
                        saw_conditioned_telemetry = true;
                    }
                }
                _ => {}
            }
        }
    }

    assert!(saw_pong, "Expected Pong response");
    assert!(saw_train_done, "Expected completed TrainingProgress");
    assert!(saw_swapped, "Expected zero-disconnect CheckpointSwapped");
    assert!(
        saw_conditioned_telemetry,
        "Expected TelemetryFrame reflecting v1-ws + live knowledge/rules"
    );

    // 4. Pause & Stop cleanly
    let pause_cmd = ProtocolEnvelope::new(
        "bot-e2e",
        ProtocolPayload::LifecycleCommand(LifecycleCommand::Pause {
            reason: Some("e2e pause".into()),
        }),
    );
    ws.send(Message::Text(pause_cmd.to_json().unwrap().into()))
        .await
        .unwrap();

    let stop_cmd = ProtocolEnvelope::new(
        "bot-e2e",
        ProtocolPayload::LifecycleCommand(LifecycleCommand::Stop { graceful: true }),
    );
    ws.send(Message::Text(stop_cmd.to_json().unwrap().into()))
        .await
        .unwrap();

    let mut saw_paused = false;
    let mut saw_stopping = false;
    let stop_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < stop_deadline && !(saw_paused && saw_stopping) {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(Duration::from_millis(500), ws.next()).await
        {
            if let Ok(env) = ProtocolEnvelope::from_json(txt.as_str()) {
                if let ProtocolPayload::StateChanged(sc) = env.payload {
                    if sc.state == BotLifecycleState::Paused {
                        saw_paused = true;
                    }
                    if sc.state == BotLifecycleState::Stopping {
                        saw_stopping = true;
                    }
                }
            }
        }
    }
    assert!(saw_paused);
    assert!(saw_stopping);

    let res = tokio::time::timeout(Duration::from_secs(3), engine_task)
        .await
        .expect("engine should exit on Stop")
        .unwrap();
    assert!(res.is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn websocket_join_server_macro_and_promote_checkpoint() {
    let dir = temp_test_dir("ws_promo");
    let custom_ckpt_path = dir.join("checkpoints/v99-custom.onnx");
    let w_custom = PolicyWeights::random_init(999);
    OnnxPolicyModel::save_onnx("v99-custom", &custom_ckpt_path, &w_custom).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_url = format!("ws://{addr}/ws/bot/bot-promo");

    let mut runner = BotEngineRunner::new(EngineConfig {
        bot_id: "bot-promo".into(),
        manager_ws: Some(ws_url),
        data_dir: dir.clone(),
        simulation_mode: true,
        tick_hz: 30,
        ..Default::default()
    })
    .expect("runner init");

    let engine_task = tokio::spawn(async move { runner.run().await });
    let (stream, _) = listener.accept().await.unwrap();
    let mut ws = accept_async(stream).await.unwrap();

    // Consume BotHello
    let _ = ws.next().await.unwrap().unwrap();

    // Send PromoteCheckpoint, JoinServer, RunMacro
    let promo = ProtocolEnvelope::new(
        "bot-promo",
        ProtocolPayload::PromoteCheckpoint(mc_bot_protocol::CheckpointPromotion {
            version: "v99-custom".into(),
            onnx_path: custom_ckpt_path.to_string_lossy().into_owned(),
            rollback: false,
        }),
    );
    ws.send(Message::Text(promo.to_json().unwrap().into()))
        .await
        .unwrap();

    let join = ProtocolEnvelope::new(
        "bot-promo",
        ProtocolPayload::LifecycleCommand(LifecycleCommand::JoinServer {
            host: "mc.example.local".into(),
            port: 25565,
            mc_version: "1.8.9".into(),
            auth_username: "LegitTest".into(),
            ruleset: CombatRuleset::Era1_8,
        }),
    );
    ws.send(Message::Text(join.to_json().unwrap().into()))
        .await
        .unwrap();

    let macro_cmd = ProtocolEnvelope::new(
        "bot-promo",
        ProtocolPayload::LifecycleCommand(LifecycleCommand::RunMacro {
            macro_name: "queue-duels".into(),
            commands: vec!["/play duels_classic_duel".into()],
            delay_ms: 100,
        }),
    );
    ws.send(Message::Text(macro_cmd.to_json().unwrap().into()))
        .await
        .unwrap();

    let mut saw_promo_swap = false;
    let mut saw_connecting = false;
    let mut saw_macro_ack = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    while tokio::time::Instant::now() < deadline
        && !(saw_promo_swap && saw_connecting && saw_macro_ack)
    {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(Duration::from_millis(500), ws.next()).await
        {
            let env = ProtocolEnvelope::from_json(txt.as_str()).unwrap();
            match env.payload {
                ProtocolPayload::CheckpointSwapped(sw) if sw.active_version == "v99-custom" => {
                    assert!(sw.zero_disconnect);
                    saw_promo_swap = true;
                }
                ProtocolPayload::StateChanged(sc) if sc.state == BotLifecycleState::Connecting => {
                    saw_connecting = true;
                }
                ProtocolPayload::CommandAck(ack)
                    if ack.ok && ack.message.contains("queue-duels") =>
                {
                    saw_macro_ack = true;
                }
                _ => {}
            }
        }
    }

    assert!(saw_promo_swap);
    assert!(saw_connecting);
    assert!(saw_macro_ack);

    let stop = ProtocolEnvelope::new(
        "bot-promo",
        ProtocolPayload::LifecycleCommand(LifecycleCommand::Stop { graceful: true }),
    );
    ws.send(Message::Text(stop.to_json().unwrap().into()))
        .await
        .unwrap();

    let res = tokio::time::timeout(Duration::from_secs(3), engine_task)
        .await
        .expect("engine exit")
        .unwrap();
    assert!(res.is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn fast_llm_brain_directives_and_rag_qa() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain};
    use mc_bot_protocol::{KnowledgeChunkPayload, KnowledgeInjection, LlmModelConfig};

    let mut kc = KnowledgeConditioner::new();
    kc.inject_knowledge(KnowledgeInjection {
        doc_id: "shulker-restock".into(),
        title: "Shulker & Echest Restock".into(),
        chunks: vec![KnowledgeChunkPayload {
            chunk_id: "shulker-restock#0".into(),
            heading: "Echest Restock".into(),
            text: "Always mine Ender Chest with Silk Touch pickaxe after breaking Shulker Boxes."
                .into(),
            embedding: vec![],
            tags: vec!["echest".into(), "shulker".into(), "restock".into()],
            relevance_score: 1.0,
        }],
        replace_existing: true,
    });

    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [5.0, -60.0, 5.0], 7.07)],
        &kc,
    );

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    let r1 = brain.interpret("follow me", &ctx).await;
    assert_eq!(
        r1.directive,
        Some(BotDirective::FollowPlayer {
            target_name: Some("LeapSec".into()),
            distance: 2.8
        })
    );
    assert!(r1.latency_ms < 50);

    let r2 = brain.interpret("go to 10 -60 20", &ctx).await;
    assert_eq!(
        r2.directive,
        Some(BotDirective::GoTo {
            x: 10.0,
            y: -60.0,
            z: 20.0
        })
    );

    let r3 = brain.interpret("fight me with axe", &ctx).await;
    assert_eq!(
        r3.directive,
        Some(BotDirective::FightPlayer {
            target_name: Some("LeapSec".into()),
            preferred_tactic: Some("shield_break_axe".into())
        })
    );

    let r4 = brain.interpret("stop", &ctx).await;
    assert_eq!(r4.directive, Some(BotDirective::StopHold));

    let r5 = brain.interpret("how do i restock from echest?", &ctx).await;
    assert!(r5.directive.is_none());
    assert!(r5.bot_reply.contains("Silk Touch") || r5.bot_reply.contains("Echest"));
}

#[test]
fn mc_26_2_chat_packet_wire_roundtrip() {
    use bot_engine::mc_client::{encode_serverbound_chat_packet, parse_player_chat_packet};

    let sb = encode_serverbound_chat_packet("hello LeapSec", 1_700_000_000_000);
    // VarInt len("hello LeapSec") == 13
    assert_eq!(sb[0], 13);
    assert_eq!(&sb[1..14], b"hello LeapSec");
    // Followed by 8-byte timestamp, 8-byte salt, 1-byte false sig, 1-byte offset, 3-byte bitset, 1-byte checksum
    assert_eq!(sb.len(), 1 + 13 + 8 + 8 + 1 + 1 + 3 + 1);

    // Construct synthetic ClientboundPlayerChatPacket (id 65) unsigned payload
    let mut cb = Vec::new();
    cb.push(1); // globalIndex = 1
    let uuid = [0x42u8; 16];
    cb.extend_from_slice(&uuid);
    cb.push(0); // index = 0
    cb.push(0); // has_signature = false
    let msg = b"follow me";
    cb.push(msg.len() as u8);
    cb.extend_from_slice(msg);

    let (parsed_uuid, parsed_msg) = parse_player_chat_packet(&cb).expect("parse chat");
    assert_eq!(parsed_uuid, uuid);
    assert_eq!(parsed_msg, "follow me");
}

#[tokio::test]
async fn mind_store_persistence_reputation_and_conversational_brain() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain};
    use bot_engine::mind::MindStore;
    use mc_bot_protocol::LlmModelConfig;

    let dir = temp_test_dir("mind-store");
    let mut store = MindStore::load_or_init(&dir, "bot-ba8e53c8", "____M____").expect("init mind");
    assert!(store.is_commander("LeapSec"));
    assert!(store.is_commander("leapsec"));
    assert!(!store.is_commander("Griefer99"));

    store.remember_fact("Spawn echest is at 0 -60 0".into());
    store.set_waypoint("base".into(), [12.5, -60.0, -8.0]);
    store.record_aggression("Griefer99", true);
    store.record_gear_help("LeapSec");
    store.save().expect("save mind.json");
    assert!(dir.join("mind.json").is_file());

    // Reload from disk and verify persistence
    let reloaded = MindStore::load_or_init(&dir, "bot-ba8e53c8", "____M____").expect("reload mind");
    assert_eq!(reloaded.mind().persona.codename, store.mind().persona.codename);
    assert_eq!(reloaded.get_waypoint("BASE"), Some([12.5, -60.0, -8.0]));
    assert!(reloaded.mind().memory.remembered_facts.iter().any(|f| f.contains("Spawn echest")));
    let rep = reloaded.mind().reputations.get("Griefer99").expect("grudge recorded");
    assert_eq!(rep.times_attacked_leader, 1);
    assert!(rep.trust_score < 0.5);
    assert!(!reloaded.style_reply("Standing by.").is_empty());

    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build_with_mind(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [4.0, -60.0, 0.0], 4.0)],
        &kc,
        reloaded.mind(),
    );
    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    let intro = brain.interpret("hey who are you?", &ctx).await;
    assert!(intro.directive.is_none());
    assert!(intro.bot_reply.contains(&reloaded.mind().persona.codename));

    let rem = brain.interpret("remember never dig straight down", &ctx).await;
    assert_eq!(rem.remember_fact.as_deref(), Some("never dig straight down"));

    let wp = brain.interpret("set waypoint outpost", &ctx).await;
    assert_eq!(wp.save_waypoint.as_deref(), Some("outpost"));

    let goto_wp = brain.interpret("go to base", &ctx).await;
    assert_eq!(
        goto_wp.directive,
        Some(BotDirective::GoTo {
            x: 12.5,
            y: -60.0,
            z: -8.0
        })
    );

    let grudge = brain.interpret("who attacked you?", &ctx).await;
    assert!(grudge.bot_reply.contains("Griefer99"));

    let gear = brain.interpret("gear up from shulker", &ctx).await;
    assert_eq!(gear.directive, Some(BotDirective::GearUpShulker));

    let stand = brain.interpret("stand down", &ctx).await;
    assert_eq!(stand.directive, Some(BotDirective::StopHold));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mc_26_2_shulker_and_soldier_packet_codecs() {
    use bot_engine::mc_client::{
        classify_mc_item, encode_container_click_packet, encode_container_close_packet,
        encode_player_action_packet, encode_use_item_on_packet, encode_use_item_packet,
        is_shulker_block_state, pack_block_pos, parse_block_update_packet,
        parse_damage_event_packet, unpack_block_pos, LootCategory, SHULKER_STATE_MAX,
        SHULKER_STATE_MIN,
    };

    // Shulker block state range
    assert!(is_shulker_block_state(SHULKER_STATE_MIN));
    assert!(is_shulker_block_state(14900));
    assert!(is_shulker_block_state(SHULKER_STATE_MAX));
    assert!(!is_shulker_block_state(SHULKER_STATE_MIN - 1));
    assert!(!is_shulker_block_state(SHULKER_STATE_MAX + 1));

    // BlockPos packing/unpacking including negative Y (-60 superflat)
    let packed = pack_block_pos(-17, -60, 42);
    assert_eq!(unpack_block_pos(packed), (-17, -60, 42));

    // ClientboundBlockUpdatePacket (id 8): BlockPos(i64) + VarInt(state_id)
    let mut bu = Vec::new();
    bu.extend_from_slice(&packed.to_be_bytes());
    // VarInt 14864 = 0x90 0x74 (14864 = (0x74 << 7) | 0x10 = 14848 + 16)
    bu.push(0x90);
    bu.push(0x74);
    let (pos, state_id) = parse_block_update_packet(&bu).expect("parse block update");
    assert_eq!(pos, (-17, -60, 42));
    assert_eq!(state_id, 14864);
    assert!(is_shulker_block_state(state_id));

    // ClientboundDamageEventPacket (id 25): entityId=1, damageType=2, sourceCauseId=5+1=6, sourceDirectId=0 (none)
    let dmg_body = vec![1, 2, 6, 0];
    let (victim, cause, direct) = parse_damage_event_packet(&dmg_body).expect("parse damage event");
    assert_eq!(victim, 1);
    assert_eq!(cause, Some(5));
    assert_eq!(direct, None);

    // Serverbound encoders
    let uio = encode_use_item_on_packet(0, -17, -60, 42, 1, 7);
    assert_eq!(uio.len(), 1 + 8 + 1 + 12 + 1 + 1 + 1); // hand + pos + dir + 3 floats + inside + worldBorder + seq
    assert_eq!(encode_use_item_packet(0, 1, 90.0, 0.0).len(), 1 + 1 + 4 + 4);
    assert_eq!(encode_container_click_packet(2, 1, 0, 0, 1).len(), 1 + 1 + 2 + 1 + 1 + 1 + 1);
    assert_eq!(encode_container_close_packet(2), vec![2]);
    assert_eq!(encode_player_action_packet(6, 0, 0, 0, 0, 1).len(), 1 + 8 + 1 + 1);

    // MC 26.2 item ID classification
    assert_eq!(classify_mc_item(1007), LootCategory::Armor(1, 3)); // netherite_chestplate
    assert_eq!(classify_mc_item(969), LootCategory::Weapon(4)); // netherite_sword
    assert_eq!(classify_mc_item(1333), LootCategory::Totem);
    assert_eq!(classify_mc_item(1015), LootCategory::Gapple);
    assert_eq!(classify_mc_item(1144), LootCategory::Pearl);
    assert_eq!(classify_mc_item(1312), LootCategory::CrystalOrAnchor);
}

#[test]
fn stand_still_and_clean_rag_fallback() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain};
    use mc_bot_protocol::{KnowledgeChunkPayload, KnowledgeInjection, LlmModelConfig};

    let mut kc = KnowledgeConditioner::new();
    kc.inject_knowledge(KnowledgeInjection {
        doc_id: "combat-26-2".into(),
        title: "26.2 Shield Tactics".into(),
        chunks: vec![KnowledgeChunkPayload {
            chunk_id: "combat-26-2#0".into(),
            heading: "Shield-Disable".into(),
            text: "## Shield-Disable\n**Always** swap to axe to stun shields before sword combos.".into(),
            embedding: vec![],
            tags: vec!["shield".into(), "axe".into()],
            relevance_score: 1.0,
        }],
        replace_existing: true,
    });

    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [4.0, -60.0, 0.0], 4.0)],
        &kc,
    );

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    let (d1, r1) = brain.interpret_local_fast("stand still", &ctx);
    assert_eq!(d1, Some(BotDirective::StopHold));
    assert!(!r1.contains("**") && !r1.contains('#'));

    let (d2, r2) = brain.interpret_local_fast("dont move", &ctx);
    assert_eq!(d2, Some(BotDirective::StopHold));
    assert!(!r2.contains("**") && !r2.contains('#'));

    let (_d3, r3) = brain.interpret_local_fast("nice weather today buddy", &ctx);
    assert!(!r3.contains("Shield-Disable"), "unexpected guide dump: {r3}");
    assert!(!r3.contains("**"), "unexpected markdown: {r3}");
}

#[test]
fn chunk_and_block_entity_shulker_detection() {
    use bot_engine::mc_client::{
        pack_block_pos, parse_block_entity_data_packet, parse_chunk_shulker_block_entities,
    };

    let mut body = Vec::new();
    body.extend_from_slice(&(-2i32).to_be_bytes());
    body.extend_from_slice(&3i32.to_be_bytes());
    body.push(0); // hm_count = 0
    body.push(0); // data_len = 0
    body.push(1); // be_count = 1
    body.push((5u8 << 4) | 11u8);
    body.extend_from_slice(&(-60i16).to_be_bytes());
    body.push(24); // BLOCK_ENTITY_TYPE_SHULKER_BOX = 24
    body.extend_from_slice(&[0x0a, 0x00]); // nameless empty compound NBT

    let shulkers = parse_chunk_shulker_block_entities(&body).expect("parse chunk shulkers");
    assert_eq!(shulkers, vec![[-2 * 16 + 5, -60, 3 * 16 + 11]]);

    let mut be_pkt = Vec::new();
    be_pkt.extend_from_slice(&pack_block_pos(10, -60, -4).to_be_bytes());
    be_pkt.push(24);
    be_pkt.extend_from_slice(&[0x0a, 0x00]);
    let be_pos = parse_block_entity_data_packet(&be_pkt).expect("parse block entity");
    assert_eq!(be_pos, Some([10, -60, -4]));
}

#[test]
fn gemini_interactions_parser_and_multi_step_actions() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{
        normalize_gemini_model, normalize_thinking_level, parse_gemini_interactions_text,
        parse_llm_json_response, BotDirective, BrainContextSnapshot,
    };

    assert_eq!(
        normalize_gemini_model("gemini-2.5-flash-lite"),
        "gemini-4-hydrogen"
    );
    assert_eq!(
        normalize_gemini_model("gemini-4-hydrogen"),
        "gemini-4-hydrogen"
    );
    assert_eq!(normalize_thinking_level("MEDIUM"), "medium");
    assert_eq!(normalize_thinking_level("invalid"), "medium");

    let val = serde_json::json!({
        "steps": [{
            "type": "model_output",
            "content": [{
                "type": "text",
                "text": "{\"reply\":\"Gearing up then following you, Commander.\",\"actions\":[{\"type\":\"gear_up\"},{\"type\":\"follow\",\"target\":\"LeapSec\"}],\"remember_fact\":null,\"save_waypoint\":null}"
            }]
        }]
    });
    let txt = parse_gemini_interactions_text(&val).expect("extract interactions text");
    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [3.0, -60.0, 0.0], 3.0)],
        &kc,
    );
    let res = parse_llm_json_response(
        &txt,
        "gear up then follow me",
        &ctx,
        "gemini:gemini-4-hydrogen".to_string(),
    )
    .expect("parse multi-step json");

    assert_eq!(res.actions.len(), 2);
    assert!(matches!(res.actions[0], BotDirective::GearUpShulker));
    assert!(matches!(res.actions[1], BotDirective::FollowPlayer { .. }));
    assert_eq!(res.directive, Some(BotDirective::GearUpShulker));
    assert!(res.bot_reply.contains("Gearing up"));
}

fn encode_test_lp_vec3(vx: f64, vy: f64, vz: f64) -> Vec<u8> {
    let abs_max = vx.abs().max(vy.abs()).max(vz.abs());
    if abs_max < 3.051944088384301e-5 {
        return vec![0];
    }
    let scale = abs_max.ceil() as u64;
    let has_cont = (scale & 3) != scale;
    let flags = if has_cont { (scale & 3) | 4 } else { scale };
    let pack = |c: f64| -> u64 { ((c / scale as f64 * 0.5 + 0.5) * 32766.0).round() as u64 };
    let packed = flags | (pack(vx) << 3) | (pack(vy) << 18) | (pack(vz) << 33);
    let mut out = vec![
        (packed & 0xFF) as u8,
        ((packed >> 8) & 0xFF) as u8,
    ];
    out.extend_from_slice(&(((packed >> 16) as i32) as u32).to_be_bytes());
    if has_cont {
        let mut s = (scale >> 2) as u32;
        loop {
            if (s & !0x7f) == 0 {
                out.push(s as u8);
                break;
            }
            out.push(((s & 0x7f) | 0x80) as u8);
            s >>= 7;
        }
    }
    out
}

#[test]
fn mc_26_2_lpvec3_knockback_and_vanilla_physics() {
    use bot_engine::mc_client::{
        parse_set_entity_motion_packet, read_lp_vec3, step_vanilla_player_physics,
    };
    use bot_engine::perception::{OwnPlayerState, Vec3};
    use bot_engine::world_sense::ChunkWorld;

    let mut pos = 0;
    assert_eq!(read_lp_vec3(&[0], &mut pos).unwrap(), Vec3::ZERO);

    let kb_bytes = encode_test_lp_vec3(0.42, 0.36, -0.38);
    pos = 0;
    let decoded = read_lp_vec3(&kb_bytes, &mut pos).unwrap();
    assert!((decoded.x - 0.42).abs() < 0.01, "vx={}", decoded.x);
    assert!((decoded.y - 0.36).abs() < 0.01, "vy={}", decoded.y);
    assert!((decoded.z + 0.38).abs() < 0.01, "vz={}", decoded.z);

    // ClientboundSetEntityMotionPacket: eid=7 + large-scale LpVec3 (cont bit set)
    let mut pkt = vec![7];
    pkt.extend_from_slice(&encode_test_lp_vec3(-4.2, 1.5, 0.0));
    let (eid, big_vel) = parse_set_entity_motion_packet(&pkt).unwrap();
    assert_eq!(eid, 7);
    assert!((big_vel.x + 4.2).abs() < 0.02, "big vx={}", big_vel.x);
    assert!((big_vel.y - 1.5).abs() < 0.02, "big vy={}", big_vel.y);

    // Apply vanilla KB and simulate 10 ticks without inputs -> must move horizontally & lift off ground
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.0, -60.0, 0.0);
    player.on_ground = true;
    player.velocity = decoded;
    player.on_ground = false;
    let chunks = ChunkWorld::default();
    let no_keys = [false; 7];
    let mut max_y = player.position.y;
    for _ in 0..10 {
        step_vanilla_player_physics(&mut player, &no_keys, &chunks, -60.0, false);
        max_y = max_y.max(player.position.y);
    }
    assert!(
        player.position.x > 0.65 && player.position.z < -0.55,
        "anti-KB bug! pos={:?}",
        player.position
    );
    assert!(max_y > -59.3, "expected vertical knockback arc, max_y={max_y}");
}

#[test]
fn mc_26_2_chunk_terrain_decoding_and_environment_sense() {
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use bot_engine::world_sense::{decode_chunk_sections, sense_environment, BlockKind, ChunkWorld};
    use std::collections::HashMap;

    // Build 1 uniform stone section (state=1) + 1 palette-compressed water/lava/air section (bpe=4)
    let mut sec_bytes = Vec::new();
    // Section 0 (y=-64..-49): uniform stone (state=1)
    sec_bytes.extend_from_slice(&4096i16.to_be_bytes()); // nonEmpty
    sec_bytes.extend_from_slice(&0i16.to_be_bytes()); // fluid
    sec_bytes.push(0); // bpe=0
    sec_bytes.push(1); // state=1 (stone)
    sec_bytes.push(0); // biome bpe=0
    sec_bytes.push(0); // biome id=0

    // Section 1 (y=-48..-33): bpe=4 palette [0=air, 86=water, 102=lava, 1=stone]
    sec_bytes.extend_from_slice(&10i16.to_be_bytes());
    sec_bytes.extend_from_slice(&2i16.to_be_bytes());
    sec_bytes.push(4); // bpe=4 blocks
    sec_bytes.push(4); // palette len = 4
    sec_bytes.extend_from_slice(&[0, 86, 102, 1]);
    // 4096 entries at 4 bits/entry -> 16 entries per long -> 256 longs (2048 bytes)
    let mut longs = vec![0u64; 256];
    let mut set_entry = |lx: usize, ly: usize, lz: usize, val: u64| {
        let idx = (ly << 8) | (lz << 4) | lx;
        let long_idx = idx / 16;
        let shift = (idx % 16) * 4;
        longs[long_idx] |= (val & 0xF) << shift;
    };
    // y=-48 (ly=0) water at (2, -48, 3); ledge stone at (0, -48, 1); lava at (4, -48, 4)
    set_entry(2, 0, 3, 1);
    set_entry(0, 0, 1, 3);
    set_entry(4, 0, 4, 2);
    for l in longs {
        sec_bytes.extend_from_slice(&(l as i64).to_be_bytes());
    }
    sec_bytes.push(0); // biome bpe=0
    sec_bytes.push(0);

    let col = decode_chunk_sections(&sec_bytes, -64).expect("decode synthetic chunk sections");
    let mut world = ChunkWorld::default();
    world.insert_column(0, 0, col);
    assert_eq!(world.get_block(0, -49, 0), BlockKind::Solid);
    assert_eq!(world.get_block(2, -48, 3), BlockKind::Water);
    assert_eq!(world.get_block(4, -48, 4), BlockKind::Lava);
    assert_eq!(world.get_block(0, -48, 1), BlockKind::Solid);

    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -48.0, 0.2);
    player.yaw_deg = 0.0; // facing +Z toward (0, -48, 1) ledge

    let mut entities = HashMap::new();
    let mut etypes = HashMap::new();
    entities.insert(
        10,
        SceneEntity {
            id: "mc-ent-10".into(),
            tag: "creeper-10".into(),
            kind: EntityKind::Mob,
            position: Vec3::new(2.5, -48.0, 0.2),
            velocity: Vec3::ZERO,
            holding_shield: false,
            holding_axe: false,
            hurt_time_ticks: 0,
            armor_bar_estimate: 0.0,
        },
    );
    etypes.insert(10, 32); // creeper
    entities.insert(
        11,
        SceneEntity {
            id: "mc-ent-11".into(),
            tag: "arrow-11".into(),
            kind: EntityKind::Projectile,
            position: Vec3::new(0.5, -46.5, 6.0),
            velocity: Vec3::new(0.0, -0.05, -0.8),
            holding_shield: false,
            holding_axe: false,
            hurt_time_ticks: 0,
            armor_bar_estimate: 0.0,
        },
    );
    etypes.insert(11, 6); // arrow

    let inv = HashMap::new();
    let env = sense_environment(&player, &world, &entities, &etypes, &inv, "LeapSec");
    assert!(env.ledge_ahead_jumpable);
    assert!(env.nearest_creeper.is_some());
    assert!(env.incoming_projectile.is_some());
    assert_eq!(env.threat_level, "critical");
    assert!(env.summary_text.contains("creeper"));
}

#[test]
fn mc_26_2_player_input_command_and_equipment_codecs() {
    use bot_engine::mc_client::{
        encode_player_command_packet, encode_player_input_packet, parse_explode_packet,
        parse_set_equipment_packet,
    };

    // W + Space + Ctrl -> forward(0x01) | jump(0x10) | sprint(0x40) = 0x51
    let mut keys = [false; 7];
    keys[0] = true;
    keys[4] = true;
    keys[6] = true;
    assert_eq!(encode_player_input_packet(&keys), vec![0x51]);

    // PlayerCommand START_SPRINTING (eid=5, action=1, data=0)
    assert_eq!(encode_player_command_packet(5, 1, 0), vec![5, 1, 0]);

    // ClientboundExplodePacket with optional playerKnockback=Some(0.2, 0.5, -0.3)
    let mut exp = Vec::new();
    for v in [10.0f64, -60.0, 20.0] {
        exp.extend_from_slice(&v.to_be_bytes());
    }
    exp.extend_from_slice(&4.0f32.to_be_bytes());
    exp.extend_from_slice(&0i32.to_be_bytes());
    exp.push(1);
    for v in [0.2f64, 0.5, -0.3] {
        exp.extend_from_slice(&v.to_be_bytes());
    }
    let (center, radius, kb) = parse_explode_packet(&exp).unwrap();
    assert!((center.x - 10.0).abs() < 1e-4 && (radius - 4.0).abs() < 1e-4);
    let kb = kb.expect("knockback present");
    assert!((kb.y - 0.5).abs() < 1e-4);

    // ClientboundSetEquipmentPacket: eid=9, slot=1 (offhand), count=1, item=1325 (shield, 0xAD 0x0A), 0 added, 0 removed
    let eq_pkt = vec![9, 1, 1, 0xAD, 0x0A, 0, 0];
    let (eq_eid, entries) = parse_set_equipment_packet(&eq_pkt).unwrap();
    assert_eq!(eq_eid, 9);
    assert_eq!(entries, vec![(1, Some(1325))]);
}

#[test]
fn llm_brain_environment_awareness_status_query() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BrainContextSnapshot, LlmBrain};
    use mc_bot_protocol::LlmModelConfig;

    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [5.0, -60.0, -3.0],
        19.5,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [2.0, -60.0, -3.0], 3.0)],
        &kc,
    )
    .with_environment(
        "open terrain, hp=19.5/20, armor=4/4, totem=offhand, LeapSec 3.0m away, threats=[none]"
            .to_string(),
    );

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });
    let (d1, r1) = brain.interpret_local_fast("what do you see", &ctx);
    assert!(d1.is_none());
    assert!(r1.contains("totem=offhand") && r1.contains("LeapSec"), "r1={r1}");

    let (_d2, r2) = brain.interpret_local_fast("status", &ctx);
    assert!(r2.contains("open terrain"), "r2={r2}");
}

fn flat_test_chunk_world() -> bot_engine::world_sense::ChunkWorld {
    use bot_engine::world_sense::{BlockKind, ChunkColumn, ChunkSection, ChunkWorld};
    let mut world = ChunkWorld::default();
    for cx in -1..=1 {
        for cz in -1..=1 {
            let mut sections = vec![ChunkSection::Uniform(BlockKind::Air); 24];
            sections[0] = ChunkSection::Uniform(BlockKind::Solid); // y = -64..-49
            world.insert_column(cx, cz, ChunkColumn { min_y: -64, sections });
        }
    }
    // Carve air at y = -60..-49 across the flat arena floor at y = -61
    for x in -10..=10 {
        for z in -10..=10 {
            for y in -60..=-49 {
                world.set_block_state(x, y, z, 0);
            }
            world.set_block_state(x, -61, z, 1); // stone floor at y=-61 (standing y=-60)
        }
    }
    world
}

#[test]
fn blast_geometry_exposure_obsidian_shelter_and_anchor_states() {
    use bot_engine::combat_engine::{compute_explosion_exposure, estimate_blast_damage, CombatUtilityConfig, EnvironmentState};
    use bot_engine::mc_client::{parse_entity_event_packet, EntityTelemetry};
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use bot_engine::world_sense::{classify_block_state, BlockKind};
    use std::collections::HashMap;

    // Anchor charge states (21821..=21825) & crystal bases (3369 obsidian, 85 bedrock)
    assert_eq!(classify_block_state(21821).anchor_charges(), Some(0));
    assert_eq!(classify_block_state(21822).anchor_charges(), Some(1));
    assert_eq!(classify_block_state(21825).anchor_charges(), Some(4));
    assert!(classify_block_state(3369).is_crystal_base());
    assert!(classify_block_state(85).is_crystal_base());
    assert_eq!(classify_block_state(20942), BlockKind::SweetBerry);

    // EntityEvent Totem Pop packet (eid=42, status=35)
    let mut ev = Vec::new();
    ev.extend_from_slice(&42i32.to_be_bytes());
    ev.push(35);
    assert_eq!(parse_entity_event_packet(&ev).unwrap(), (42, 35));

    // Ray-sampling: obsidian feet cover & standing 1 block lower slash self exposure
    let mut world = flat_test_chunk_world();
    world.set_block_state(2, -61, 0, 85); // bedrock base at y=-61 -> crystal explosion center at (2.5, -60.0, 0.5)
    let cry_low = Vec3::new(2.5, -60.0, 0.5);
    let exposed_target = Vec3::new(2.5, -57.2, 2.2); // airborne & exposed
    let sheltered_bot = Vec3::new(0.5, -60.0, 0.5);

    let exp_unsheltered = compute_explosion_exposure(cry_low, sheltered_bot, &world, None);
    let exp_sheltered = compute_explosion_exposure(cry_low, sheltered_bot, &world, Some([1, -60, 0]));
    let exp_airborne = compute_explosion_exposure(cry_low, exposed_target, &world, None);
    assert!(
        exp_sheltered < exp_unsheltered,
        "feet cover must reduce exposure: sheltered={exp_sheltered} unsheltered={exp_unsheltered}"
    );
    assert!(exp_airborne > exp_sheltered);

    world.set_block_state(2, -60, 0, 3369); // obsidian base at (2, -60, 0), occupied by existing crystal
    world.set_block_state(2, -60, 1, 3369); // free open obsidian base at (2, -60, 1) with clear 1x1x2 air above
    world.set_block_state(1, -60, 1, 3369); // feet cover between bot and (2, -60, 1)
    let cry_exp = Vec3::new(2.5, -59.0, 0.5);
    let self_dmg = estimate_blast_damage(cry_exp, 6.0, sheltered_bot, &world, 4, Some([1, -60, 0]));
    let tgt_dmg = estimate_blast_damage(cry_exp, 6.0, exposed_target, &world, 2, None);
    assert!(tgt_dmg > self_dmg + 4.0, "tgt={tgt_dmg}, self={self_dmg}");

    // EnvironmentState crystal 1x1x2 space validation & anchor charge tracking
    world.set_block_state(3, -60, 2, 21822); // Respawn Anchor charge=1
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    let mut entities = HashMap::new();
    let mut etypes = HashMap::new();
    let mut etel = HashMap::new();
    let target = SceneEntity {
        id: "mc-ent-99".into(),
        tag: "Enemy".into(),
        kind: EntityKind::Player,
        position: Vec3::new(2.5, -58.5, 2.5),
        velocity: Vec3::new(0.0, 0.15, 0.0),
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 10.0,
    };
    entities.insert(99, target.clone());
    etypes.insert(99, 156);
    etel.insert(99, EntityTelemetry { on_ground: false, ..Default::default() });
    entities.insert(
        200,
        SceneEntity {
            id: "mc-ent-200".into(),
            tag: "end_crystal-200".into(),
            kind: EntityKind::EndCrystal,
            position: Vec3::new(2.5, -59.0, 0.5),
            velocity: Vec3::ZERO,
            holding_shield: false,
            holding_axe: false,
            hurt_time_ticks: 0,
            armor_bar_estimate: 0.0,
        },
    );
    etypes.insert(200, 45);

    let mut inv = HashMap::new();
    inv.insert(5, (1006, 1));
    inv.insert(6, (1007, 1));
    inv.insert(7, (1008, 1));
    inv.insert(8, (1009, 1));
    inv.insert(36, (969, 1));  // netherite sword
    inv.insert(37, (1312, 8)); // end crystal
    let cfg = CombatUtilityConfig::default();
    let env = EnvironmentState::build(10, &player, &world, &entities, &etypes, &etel, &inv, &[target], &cfg);
    assert!(!env.active_crystals.is_empty());
    assert_eq!(env.nearby_anchors.first().map(|a| a.charges), Some(1));
    assert!(env.primary_target.as_ref().unwrap().airborne);
    // Spot above obsidian (2, -59, 0) is already valid 1x1x2 air
    assert!(env.best_crystal_placement.is_some());
}

#[test]
fn terrain_hazard_probes_hitbox_los_and_cornered_detection() {
    use bot_engine::combat_engine::{CombatUtilityConfig, EnvironmentState};
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use std::collections::HashMap;

    let mut world = flat_test_chunk_world();
    // Carve >3 block cliff ahead (+Z), wall to left (+X), sweet berry behind (-Z)
    for dy in -64..=-60 {
        world.set_block_state(0, dy, 1, 0);
        world.set_block_state(0, dy, 2, 0);
    }
    world.set_block_state(1, -60, 0, 1);
    world.set_block_state(1, -59, 0, 1); // 2-tall wall on +X (left at yaw=0)
    world.set_block_state(0, -60, -1, 20942); // sweet berry behind (-Z)

    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.yaw_deg = 0.0; // facing +Z cliff

    let target = SceneEntity {
        id: "mc-ent-5".into(),
        tag: "Rival".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -60.0, 4.5),
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 10.0,
    };
    let mut entities = HashMap::new();
    entities.insert(5, target.clone());
    let mut etypes = HashMap::new();
    etypes.insert(5, 156);

    let cfg = CombatUtilityConfig::default();
    let env = EnvironmentState::build(1, &player, &world, &entities, &etypes, &HashMap::new(), &HashMap::new(), &[target], &cfg);

    assert!(env.probes.forward.cliff_drop, "expected >3 block cliff ahead");
    assert!(env.probes.left.wall_blocked, "expected wall to left");
    assert!(env.probes.backward.has_sweet_berry, "expected sweet berry behind");
    assert!(env.probes.cornered, "expected cornered with >=2 blocked dirs");
    let los = &env.primary_target.unwrap().hitbox_los;
    assert!(los.head_los && los.torso_los && los.feet_los && los.any_los);
}

#[test]
fn utility_evaluator_prioritizes_survival_and_blast_defense() {
    use bot_engine::combat_engine::{
        CombatCandidateAction, CombatUtilityConfig, CombatUtilityEvaluator, EnvironmentState,
    };
    use bot_engine::mc_client::EntityTelemetry;
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use std::collections::HashMap;

    let mut world = flat_test_chunk_world();
    world.set_block_state(1, -60, 1, 3369); // obsidian base right next to bot

    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.hp = 6.0; // low HP!

    let mut entities = HashMap::new();
    let mut etypes = HashMap::new();
    entities.insert(
        300,
        SceneEntity {
            id: "mc-ent-300".into(),
            tag: "end_crystal-300".into(),
            kind: EntityKind::EndCrystal,
            position: Vec3::new(1.5, -59.0, 1.5),
            velocity: Vec3::ZERO,
            holding_shield: false,
            holding_axe: false,
            hurt_time_ticks: 0,
            armor_bar_estimate: 0.0,
        },
    );
    etypes.insert(300, 45);

    let target = SceneEntity {
        id: "mc-ent-50".into(),
        tag: "Attacker".into(),
        kind: EntityKind::Player,
        position: Vec3::new(4.5, -60.0, 0.5),
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 10.0,
    };
    entities.insert(50, target.clone());
    etypes.insert(50, 156);

    let mut inv = HashMap::new();
    inv.insert(9, (1333, 1)); // reserve Totem in bag (not offhand!)
    inv.insert(36, (969, 1)); // sword
    inv.insert(37, (349, 16)); // obsidian

    let eval_engine = CombatUtilityEvaluator::new(CombatUtilityConfig::default());

    // Case 1: Low HP + missing offhand totem -> Survival RestockTotem must beat all combat/reposition
    let env1 = EnvironmentState::build(
        5,
        &player,
        &world,
        &entities,
        &etypes,
        &HashMap::new(),
        &inv,
        &[target.clone()],
        &eval_engine.config,
    );
    let res1 = eval_engine.evaluate(&env1);
    assert!(
        matches!(res1.chosen.action, CombatCandidateAction::RestockTotem { inventory_slot: 9 }),
        "expected RestockTotem, got {:?}",
        res1.chosen
    );

    // Case 2: Totem in offhand, full HP, lethal crystal at feet -> BlastFeetDefense must win
    inv.remove(&9);
    inv.insert(45, (1333, 1));
    player.hp = 16.0;
    let mut etel = HashMap::new();
    etel.insert(50, EntityTelemetry { on_ground: true, ..Default::default() });
    let env2 = EnvironmentState::build(
        6,
        &player,
        &world,
        &entities,
        &etypes,
        &etel,
        &inv,
        &[target],
        &eval_engine.config,
    );
    let res2 = eval_engine.evaluate(&env2);
    assert!(
        matches!(res2.chosen.action, CombatCandidateAction::BlastFeetDefense),
        "expected BlastFeetDefense, got {:?}",
        res2.chosen
    );
}

#[test]
fn pvp_executor_hit_crystal_double_pop_anchor_and_footwork() {
    use bot_engine::combat_engine::{
        CombatCandidateAction, CombatUtilityConfig, CombatUtilityEvaluator, EnvironmentState,
        PvpCombatExecutor,
    };
    use bot_engine::mc_client::{EntityTelemetry, McControlCommand};
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use std::collections::HashMap;

    let mut world = flat_test_chunk_world();
    world.set_block_state(0, -60, 5, 1); // wall to left (+X when yaw=-90? Actually look yaw toward +Z = 0 -> left is +X)
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.hp = 20.0;
    player.swing_cooldown_progress = 1.0;

    let mut inv = HashMap::new();
    inv.insert(5, (1006, 1)); // netherite helmet
    inv.insert(6, (1007, 1)); // netherite chestplate
    inv.insert(7, (1008, 1)); // netherite leggings
    inv.insert(8, (1009, 1)); // netherite boots
    inv.insert(45, (1333, 1)); // offhand totem
    inv.insert(36, (969, 1));  // sword (slot 1)
    inv.insert(37, (349, 16)); // obsidian (slot 2)
    inv.insert(38, (1312, 8)); // crystal (slot 3)
    inv.insert(39, (1428, 4)); // anchor (slot 4)
    inv.insert(40, (395, 8));  // glowstone (slot 5)

    // Shielding close enemy at 2.8m -> ShieldBreakAxe or Melee, and target just popped totem & airborne -> Double-pop / Hit-crystal!
    let target = SceneEntity {
        id: "mc-ent-77".into(),
        tag: "Duelist".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -58.6, 3.6), // airborne 3.1m away
        velocity: Vec3::new(0.0, 0.2, 0.0),
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 5.0,
    };
    let mut entities = HashMap::new();
    entities.insert(77, target.clone());
    let mut etypes = HashMap::new();
    etypes.insert(77, 156);
    let mut etel = HashMap::new();
    etel.insert(
        77,
        EntityTelemetry {
            on_ground: false,
            totem_pops: 1,
            last_totem_pop_tick: 15,
            ..Default::default()
        },
    );

    let mut eval_engine = CombatUtilityEvaluator::new(CombatUtilityConfig::default());
    let mut exec = PvpCombatExecutor::default();

    // Test Hit-Crystal Obsidian Placement & W-tap/Crystal offense
    let env = EnvironmentState::build(20, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &eval_engine.config);
    let eval = eval_engine.evaluate(&env);
    assert!(
        matches!(
            eval.chosen.action,
            CombatCandidateAction::HitCrystalObsidianPlace { .. } | CombatCandidateAction::PlaceCrystal { .. }
        ),
        "expected crystal offense on airborne post-pop target, got {:?}",
        eval.chosen
    );
    let out = exec.execute(&eval, &env, &mut eval_engine, 33);
    assert!(out.commands.iter().any(|c| matches!(c, McControlCommand::PlaceBlockAt { .. })));

    // Test Respawn Anchor Charge -> Swap-Off Glowstone -> Detonate loop (with feet-cover shelter so self-dmg is safe)
    world.set_block_state(0, -60, 2, 3369); // feet shield between bot and anchor
    world.set_block_state(0, -60, 3, 21822); // charged anchor (charges=1)
    inv.remove(&37); // remove obsidian & crystals to isolate anchor combo
    inv.remove(&38);
    let env_anc = EnvironmentState::build(22, &player, &world, &entities, &etypes, &etel, &inv, &[target], &eval_engine.config);
    let eval_anc = eval_engine.evaluate(&env_anc);
    assert!(
        matches!(eval_anc.chosen.action, CombatCandidateAction::AnchorCombo { charges: 1, .. }),
        "expected AnchorCombo charges=1, got {:?}",
        eval_anc.chosen
    );
    let out_anc = exec.execute(&eval_anc, &env_anc, &mut eval_engine, 33);
    // Must swap OFF glowstone (slot 5) to sword (slot 1) before right-clicking to detonate!
    assert_eq!(out_anc.intent.desired_slot, Some(1));
    assert!(out_anc.commands.iter().any(|c| matches!(c, McControlCommand::PlaceBlockAt { x: 0, y: -60, z: 3, .. })));
}

#[test]
fn vanilla_physics_hill_climb_and_stable_grounding() {
    use bot_engine::mc_client::step_vanilla_player_physics;
    use bot_engine::perception::{OwnPlayerState, Vec3};

    let mut world = flat_test_chunk_world();
    // Build a 1-block step up at z=2..=5
    for z in 2..=5 {
        for x in -1..=1 {
            world.set_block_state(x, -60, z, 1);
        }
    }

    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 1.35);
    player.yaw_deg = 0.0; // Facing +Z
    player.on_ground = true;

    let idle_keys = [false; 7];
    for _ in 0..10 {
        step_vanilla_player_physics(&mut player, &idle_keys, &world, -60.0, false);
        assert!(player.on_ground, "idle player should stay grounded without flapping");
        assert!((player.position.y - (-60.0)).abs() < 1e-4);
    }

    // Walk forward + jump to climb onto the y=-60 block (landing at y=-59.0)
    let climb_keys = [true, false, false, false, true, false, false];
    let walk_keys = [true, false, false, false, false, false, false];
    for t in 0..24 {
        let keys = if t < 10 { &climb_keys } else { &walk_keys };
        step_vanilla_player_physics(&mut player, keys, &world, -60.0, false);
    }
    assert!(
        player.position.y >= -59.0 - 1e-3 && player.position.z >= 2.0,
        "expected player to climb hill step onto z>=2, y>=-59.0, got pos={:?}, on_ground={}",
        player.position,
        player.on_ground
    );
    assert!(player.on_ground, "expected player landed cleanly on step");
}

#[test]
fn chunk_astar_navigator_climbs_hill_and_avoids_wall_and_lava() {
    use bot_engine::pathfinding::{astar_chunk_path, ChunkAStarNavigator, GridPos};
    use bot_engine::perception::{OwnPlayerState, Vec3};

    let mut world = flat_test_chunk_world();
    // Lava pit & 2-high wall blocking direct route along x=0, z=2
    world.set_block_state(0, -61, 2, 102); // Lava in floor
    world.set_block_state(-1, -60, 2, 1); // Wall block
    world.set_block_state(-1, -59, 2, 1);

    // 2-step hillside staircase on x=2..=3 leading up to (2, -58, 5)
    for z in 3..=6 {
        world.set_block_state(2, -60, z, 1);
        world.set_block_state(3, -60, z, 1);
    }
    for z in 5..=6 {
        world.set_block_state(2, -59, z, 1);
        world.set_block_state(3, -59, z, 1);
    }

    let start = GridPos::new(0, -60, 0);
    let goal = GridPos::new(2, -58, 6);
    let path = astar_chunk_path(&world, start, goal, 600);
    assert!(!path.is_empty(), "A* should find route up hillside");
    assert_eq!(path.last().copied(), Some(goal));
    // Must not step directly onto lava at (0, -60, 2)
    assert!(!path.contains(&GridPos::new(0, -60, 2)));

    let mut nav = ChunkAStarNavigator::default();
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(2.5, -60.0, 2.3);
    player.on_ground = true;
    let intent = nav.step_toward(&player, &world, None, Vec3::new(2.5, -58.0, 6.5), true);
    assert!(intent.move_w, "navigator should move forward");
    assert!(intent.jump, "navigator should jump before 1-block climb");
}

#[tokio::test]
async fn natural_human_chat_reactions_every_message() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain, SocialEmote};
    use bot_engine::mind::MindStore;
    use mc_bot_protocol::{CombatRuleset, LlmModelConfig};

    let dir = std::env::temp_dir().join(format!(
        "mc_bot_natural_chat_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mind_store = MindStore::load_or_init(&dir, "bot-test", "____M____").expect("mind load");

    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build_with_mind(
        "LeapSec",
        [10.0, 64.0, -5.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [12.0, 65.0, -4.0], 2.4)],
        &kc,
        mind_store.mind(),
    )
    .with_environment("open plains, clear ahead".into())
    .with_activity("following LeapSec".into());

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    let hi = brain.interpret("hey bro how's it going", &ctx).await;
    let hi_styled = mind_store.style_reply(&hi.bot_reply);
    assert!(!hi_styled.contains('['), "no bracket tag in reply: {hi_styled}");
    assert!(!hi_styled.contains("Say 'follow me'"));
    assert!(matches!(hi.directive, Some(BotDirective::SocialReact { emote: SocialEmote::Nod | SocialEmote::WaveCrouch, .. })));

    let weather = brain.interpret("nice weather today buddy", &ctx).await;
    let weather_styled = mind_store.style_reply(&weather.bot_reply);
    assert!(!weather_styled.contains('['), "no bracket tag: {weather_styled}");
    assert!(!weather_styled.contains("Say 'follow me'"));

    let up = brain.interpret("follow me up", &ctx).await;
    assert_eq!(
        up.directive,
        Some(BotDirective::FollowPlayer {
            target_name: Some("LeapSec".into()),
            distance: 2.8,
        })
    );

    let aside = brain.interpret("step aside", &ctx).await;
    assert!(matches!(
        aside.directive,
        Some(BotDirective::SocialReact {
            emote: SocialEmote::StepAside,
            ..
        })
    ));

    let compound = brain.interpret("gear up and then follow me", &ctx).await;
    assert_eq!(compound.actions.len(), 2);
    assert_eq!(compound.actions[0], BotDirective::GearUpShulker);
    assert!(matches!(compound.actions[1], BotDirective::FollowPlayer { .. }));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mc_26_2_full_catalog_and_component_container_parsing() {
    use bot_engine::mc_client::{
        armor_piece_info, food_nutrition_tier, is_elytra, item_matches_query, mc_item_name,
        parse_container_set_content_slots,
    };

    assert_eq!(armor_piece_info(982), Some((0, 1))); // leather_helmet
    assert_eq!(armor_piece_info(986), Some((0, 3))); // copper_helmet
    assert_eq!(armor_piece_info(995), Some((1, 4))); // iron_chestplate
    assert_eq!(armor_piece_info(1000), Some((2, 5))); // diamond_leggings
    assert_eq!(armor_piece_info(1009), Some((3, 6))); // netherite_boots
    assert_eq!(armor_piece_info(915), Some((0, 4))); // turtle_helmet
    assert!(is_elytra(890));
    assert_eq!(mc_item_name(998), "diamond_helmet");
    assert_eq!(mc_item_name(467), "ender_chest");
    assert!(food_nutrition_tier(1014).unwrap() > food_nutrition_tier(981).unwrap());
    assert!(item_matches_query(1007, "netherite armor"));
    assert!(item_matches_query(1333, "totem"));
    assert!(item_matches_query(1014, "gapple"));

    // Synthetic CB_PLAY_CONTAINER_SET_CONTENT: slot 0 enchanted+damaged diamond_helmet, slot 1 empty, slot 2 netherite_chestplate
    let body = vec![
        0x00, // container_id = 0
        0x05, // state_id = 5
        0x03, // count = 3
        0x01, 0xE6, 0x07, // slot 0: count=1, item_id=998 (diamond_helmet)
        0x02, 0x00,       // added=2, removed=0
        0x03, 0x0C,       // damage(3) = 12
        0x0D, 0x01, 0x00, 0x04, // enchantments(13) = 1 entry (id=0, lvl=4)
        0x00,             // slot 1: empty
        0x01, 0xEF, 0x07, // slot 2: count=1, item_id=1007 (netherite_chestplate)
        0x00, 0x00,       // added=0, removed=0
    ];
    let (cid, sid, slots) = parse_container_set_content_slots(&body).expect("parse content with components");
    assert_eq!(cid, 0);
    assert_eq!(sid, 5);
    assert_eq!(slots.len(), 3);
    assert_eq!(slots[0], (0, Some((998, 1))));
    assert_eq!(slots[1], (1, None));
    assert_eq!(slots[2], (2, Some((1007, 1))));
}

#[test]
fn crafting_planner_2x2_3x3_and_recursive_subcrafting() {
    use bot_engine::crafting::plan_craft_steps;
    use std::collections::HashMap;

    // 1. Recursive 2x2: oak_log -> planks -> sticks -> crafting_table -> 3x3 iron_pickaxe
    let mut inv = HashMap::new();
    inv.insert(9u16, (161, 4)); // 4 oak_log (16 planks)
    inv.insert(10u16, (932, 3)); // 3 iron_ingot
    let (steps, needs_table) =
        plan_craft_steps("iron pickaxe", 1, &inv, false).expect("plan recursive iron pickaxe");
    assert!(needs_table);
    assert!(steps.iter().any(|s| s.recipe_name == "oak_planks"));
    assert!(steps.iter().any(|s| s.recipe_name == "stick"));
    assert!(steps.iter().any(|s| s.recipe_name == "crafting_table"));
    assert_eq!(steps.last().map(|s| s.recipe_name), Some("iron_pickaxe"));

    // 2. PvP End Crystal & Missing Ingredients check
    let mut crystal_inv = HashMap::new();
    crystal_inv.insert(9, (222, 7));  // glass
    crystal_inv.insert(10, (1146, 1)); // ghast_tear
    crystal_inv.insert(11, (1144, 1)); // ender_pearl
    crystal_inv.insert(12, (1145, 1)); // blaze_rod -> 2 blaze_powder -> ender_eye
    let (c_steps, c_table) =
        plan_craft_steps("end crystal", 1, &crystal_inv, true).expect("plan crystal");
    assert!(c_table);
    assert!(c_steps.iter().any(|s| s.recipe_name == "blaze_powder"));
    assert!(c_steps.iter().any(|s| s.recipe_name == "ender_eye"));
    assert_eq!(c_steps.last().map(|s| s.recipe_name), Some("end_crystal"));

    let empty = HashMap::new();
    let err = plan_craft_steps("diamond sword", 1, &empty, true).unwrap_err();
    assert!(err.contains("need"), "expected missing ingredient message, got: {err}");
}

#[tokio::test]
async fn smart_nlu_inventory_containers_crafting_negation_and_compound() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{
        BotDirective, BrainContextSnapshot, ContainerKind, ContainerOp, LlmBrain,
    };
    use mc_bot_protocol::{CombatRuleset, LlmModelConfig};

    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [3.0, -60.0, 0.0], 3.0)],
        &kc,
    )
    .with_inventory_details(
        vec!["iron helmet".into()],
        Some("shield".into()),
        vec![("diamond chestplate".into(), 1), ("ender pearl".into(), 8), ("golden apple".into(), 4)],
        vec!["diamond chestplate".into()],
    );

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    // Must equip directly from inventory, NOT GearUpShulker!
    let eq = brain.interpret("equip the armor in your inventory", &ctx).await;
    assert!(matches!(eq.directive, Some(BotDirective::EquipInventory { .. })), "got {:?}", eq.directive);

    let unq = brain.interpret("take off your helmet", &ctx).await;
    assert_eq!(unq.directive, Some(BotDirective::UnequipArmor { filter: Some("helmet".into()) }));

    let off = brain.interpret("put totem in offhand", &ctx).await;
    assert_eq!(off.directive, Some(BotDirective::EquipItem { query: "totem".into(), offhand: true }));

    let org = brain.interpret("organize your inventory", &ctx).await;
    assert_eq!(org.directive, Some(BotDirective::OrganizeInventory));

    let drp = brain.interpret("drop me a gapple", &ctx).await;
    assert!(matches!(drp.directive, Some(BotDirective::DropItem { .. })));

    let neg = brain.interpret("don't attack me", &ctx).await;
    assert_eq!(neg.directive, Some(BotDirective::StopHold));

    let ec = brain.interpret("deposit obsidian into ender chest", &ctx).await;
    assert_eq!(
        ec.directive,
        Some(BotDirective::ContainerAction {
            kind: ContainerKind::EnderChest,
            op: ContainerOp::Deposit,
            item_query: Some("obsidian".into()),
        })
    );

    let cr = brain.interpret("craft diamond sword", &ctx).await;
    assert_eq!(cr.directive, Some(BotDirective::CraftItem { item_query: "diamond sword".into(), count: 1 }));

    let inv_q = brain.interpret("what's in your inventory?", &ctx).await;
    assert!(inv_q.directive.is_none());
    assert!(inv_q.bot_reply.contains("diamond chestplate") && inv_q.bot_reply.contains("ender pearl"));

    let has_q = brain.interpret("do you have pearls?", &ctx).await;
    assert!(has_q.directive.is_none());
    assert!(has_q.bot_reply.contains("ender pearl"));

    let comp = brain.interpret("put on your armor and follow me", &ctx).await;
    assert_eq!(comp.actions.len(), 2, "expected 2 compound actions, got {:?}", comp.actions);
    assert!(matches!(comp.actions[0], BotDirective::EquipInventory { .. }));
    assert!(matches!(comp.actions[1], BotDirective::FollowPlayer { .. }));
}

#[test]
fn smp_kit_pvp_jump_crit_wtap_shield_heal_and_slot_order() {
    use bot_engine::combat_engine::{
        CombatCandidateAction, CombatUtilityConfig, CombatUtilityEvaluator, EnvironmentState,
        PvpCombatExecutor,
    };
    use bot_engine::mc_client::{
        encode_player_command_packet, weapon_cooldown_step_per_tick, EntityTelemetry, McControlCommand,
    };
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use bot_engine::world_sense::analyze_inventory;
    use std::collections::HashMap;

    // 1. Verify Sprint packet and weapon cooldown recovery rates
    assert_eq!(encode_player_command_packet(42, 1, 0), vec![42, 1, 0]);
    assert!(weapon_cooldown_step_per_tick(964) > weapon_cooldown_step_per_tick(967)); // diamond sword > diamond axe
    assert!(weapon_cooldown_step_per_tick(967) > weapon_cooldown_step_per_tick(1253)); // diamond axe > mace

    let world = flat_test_chunk_world();
    let mut inv = HashMap::new();
    inv.insert(5, (998, 1)); // diamond_helmet
    inv.insert(6, (999, 1)); // diamond_chestplate
    inv.insert(7, (1000, 1)); // diamond_leggings
    inv.insert(8, (1001, 1)); // diamond_boots
    inv.insert(36, (1253, 1)); // mace in slot 1
    inv.insert(37, (964, 1)); // diamond_sword in slot 2
    inv.insert(38, (967, 1)); // diamond_axe in slot 3
    inv.insert(39, (1014, 8)); // golden_apple in slot 4
    inv.insert(40, (1321, 4)); // splash_potion in slot 5
    inv.insert(41, (1144, 8)); // ender_pearl in slot 6
    inv.insert(42, (228, 4)); // cobweb in slot 7
    inv.insert(43, (922, 1)); // bow in slot 8
    inv.insert(9, (923, 32)); // arrows
    inv.insert(45, (1325, 1)); // offhand shield

    // Verify sword_slot picks real diamond_sword (slot 2) over mace (slot 1)
    let loadout = analyze_inventory(&inv);
    assert_eq!(loadout.sword_slot, Some(2));
    assert_eq!(loadout.axe_slot, Some(3));
    assert_eq!(loadout.mace_slot, Some(1));
    assert!(loadout.has_offhand_shield);

    let mut cfg = CombatUtilityConfig::default();
    cfg.sword_only_smp = true;
    let mut evaluator = CombatUtilityEvaluator::new(cfg);
    let mut exec = PvpCombatExecutor::default();

    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.active_slot = 2;
    player.hp = 20.0;
    player.on_ground = true;
    player.swing_cooldown_progress = 0.85;

    let mut target = SceneEntity {
        id: "mc-ent-77".into(),
        tag: "Rival".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -60.0, 3.0), // 2.5m close melee
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 20.0,
    };
    let mut entities = HashMap::new();
    entities.insert(77, target.clone());
    let mut etypes = HashMap::new();
    etypes.insert(77, 156);
    let mut etel = HashMap::new();
    etel.insert(77, EntityTelemetry { on_ground: true, ..Default::default() });

    // Remove cobweb to isolate Jump-Crit test cleanly first
    inv.remove(&42);

    // 2. Ground jump-crit initiation -> rising holds swing -> falling lands crit with sprint=false
    let env_ground = EnvironmentState::build(10, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_ground = evaluator.evaluate(&env_ground);
    assert!(
        matches!(eval_ground.chosen.action, CombatCandidateAction::MeleeCritOrHit { want_crit: true, .. }),
        "expected ground jump-crit, got {:?}",
        eval_ground.chosen
    );
    let out_ground = exec.execute(&eval_ground, &env_ground, &mut evaluator, 50);
    assert!(out_ground.intent.jump, "executor must jump on ground to initiate crit");
    assert!(!out_ground.intent.want_lmb, "must NOT swing while still on ground when critting");

    player.on_ground = false;
    player.velocity.y = 0.25; // rising
    let env_rise = EnvironmentState::build(11, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_rise = evaluator.evaluate(&env_rise);
    let out_rise = exec.execute(&eval_rise, &env_rise, &mut evaluator, 50);
    assert!(!out_rise.intent.want_lmb, "must hold swing while rising");

    player.velocity.y = -0.18; // falling!
    player.swing_cooldown_progress = 1.0;
    let env_fall = EnvironmentState::build(15, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_fall = evaluator.evaluate(&env_fall);
    let out_fall = exec.execute(&eval_fall, &env_fall, &mut evaluator, 50);
    assert!(out_fall.intent.want_lmb, "must land crit while falling");
    assert!(!out_fall.intent.sprint, "vanilla 1.9+ crits require sprint == false");

    // 3. Recharging cooldown (< 0.70) raises offhand shield vs sword, NOT vs axe
    player.on_ground = true;
    player.velocity.y = 0.0;
    player.swing_cooldown_progress = 0.25;
    let env_block = EnvironmentState::build(16, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_block = evaluator.evaluate(&env_block);
    assert_eq!(eval_block.chosen.action, CombatCandidateAction::ShieldBlockMelee);
    let out_block = exec.execute(&eval_block, &env_block, &mut evaluator, 50);
    assert!(out_block.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { hand: 1 })));

    // 4. Opponent holds shield -> ShieldBreakAxe selects Axe slot (3) strictly BEFORE attack
    target.holding_shield = true;
    entities.insert(77, target.clone());
    player.swing_cooldown_progress = 1.0;
    let env_axe = EnvironmentState::build(20, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_axe = evaluator.evaluate(&env_axe);
    assert_eq!(eval_axe.chosen.action, CombatCandidateAction::ShieldBreakAxe { axe_slot: 3 });
    let out_axe = exec.execute(&eval_axe, &env_axe, &mut evaluator, 50);
    assert!(out_axe.commands.iter().any(|c| matches!(c, McControlCommand::SelectSlot { slot: 3 })));

    // 5. SplashHeal at <= 11.5 HP -> SelectSlot(5) comes strictly before UseHeldItem
    player.hp = 9.0;
    player.pitch_deg = 80.0;
    let env_spl = EnvironmentState::build(25, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_spl = evaluator.evaluate(&env_spl);
    assert!(matches!(eval_spl.chosen.action, CombatCandidateAction::SplashHeal { slot: 5 }));
    let out_spl = exec.execute(&eval_spl, &env_spl, &mut evaluator, 50);
    assert!(matches!(out_spl.commands.first(), Some(McControlCommand::SelectSlot { slot: 5 })));
    assert!(matches!(out_spl.commands.get(1), Some(McControlCommand::UseHeldItem { hand: 0 })));

    // 6. HealGapple commits uninterruptibly even when target closes in while eating
    inv.remove(&40); // remove splash pot to test gapple commitment
    player.hp = 12.0;
    player.active_slot = 2;
    let env_gap = EnvironmentState::build(30, &player, &world, &entities, &etypes, &etel, &inv, &[target.clone()], &evaluator.config);
    let eval_gap = evaluator.evaluate(&env_gap);
    assert!(matches!(eval_gap.chosen.action, CombatCandidateAction::HealGapple { slot: 4, is_gapple: true }));
    let out_gap = exec.execute(&eval_gap, &env_gap, &mut evaluator, 50);
    assert!(exec.is_eating());
    assert!(matches!(out_gap.commands.first(), Some(McControlCommand::SelectSlot { slot: 4 })));
    assert!(out_gap.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { hand: 0 })));
    // Next tick even with higher HP (melee evaluated), executor stays locked on slot 4 until eat finishes!
    player.hp = 17.0;
    player.active_slot = 4;
    let env_next = EnvironmentState::build(31, &player, &world, &entities, &etypes, &etel, &inv, &[target], &evaluator.config);
    let eval_next = evaluator.evaluate(&env_next);
    let out_next = exec.execute(&eval_next, &env_next, &mut evaluator, 50);
    assert!(exec.is_eating());
    assert_eq!(out_next.intent.desired_slot, Some(4));
    assert!(!out_next.intent.want_lmb);
}

#[tokio::test]
async fn smart_nlu_holding_pronouns_and_sword_heal_fight() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain};
    use mc_bot_protocol::{CombatRuleset, LlmModelConfig};

    let kc = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".into(), [3.0, -60.0, 0.0], 3.0)],
        &kc,
    )
    .with_held_item(Some("diamond sword".into()))
    .with_inventory_details(
        Vec::new(),
        Some("shield".into()),
        vec![("diamond chestplate".into(), 1), ("diamond sword".into(), 1)],
        vec!["diamond chestplate".into()],
    );

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    // Must NOT mis-parse "holding" as "hold" -> EquipInventory!
    let held_q = brain.interpret("what item are u holding rn", &ctx).await;
    assert!(held_q.directive.is_none(), "expected Q&A, got {:?}", held_q.directive);
    assert!(held_q.bot_reply.contains("diamond sword"), "got {}", held_q.bot_reply);

    // Pronoun "equip it" resolves to unequipped armor instead of literal "it"
    let eq_it = brain.interpret("equip it", &ctx).await;
    assert!(matches!(eq_it.directive, Some(BotDirective::EquipInventory { .. })), "got {:?}", eq_it.directive);

    // Sword PvP order + "DONT DIE" must NOT hit StopHold negation!
    let f1 = brain.interpret("fight me using your sword also heal up properly", &ctx).await;
    assert_eq!(
        f1.directive,
        Some(BotDirective::FightPlayer {
            target_name: Some("LeapSec".into()),
            preferred_tactic: Some("sword_smp".into()),
        })
    );

    let f2 = brain.interpret("fight me use your sword heal up DONT DIE", &ctx).await;
    assert_eq!(
        f2.directive,
        Some(BotDirective::FightPlayer {
            target_name: Some("LeapSec".into()),
            preferred_tactic: Some("sword_smp".into()),
        })
    );
}

#[tokio::test]
async fn natural_sentence_understanding_and_multistep_execution() {
    use bot_engine::knowledge::KnowledgeConditioner;
    use bot_engine::llm_brain::{
        parse_llm_json_response, BotDirective, BrainContextSnapshot, LlmBrain,
    };
    use mc_bot_protocol::{CombatRuleset, LlmModelConfig};

    let knowledge = KnowledgeConditioner::new();
    let ctx = BrainContextSnapshot::build(
        "LeapSec",
        [0.0, -60.0, 0.0],
        20.0,
        CombatRuleset::Era1_9Plus,
        vec![("LeapSec".to_string(), [3.0, -60.0, 2.0], 3.6)],
        &knowledge,
    )
    .with_inventory_details(
        vec![],
        Some("shield".into()),
        vec![
            ("diamond chestplate".into(), 1),
            ("golden apple".into(), 6),
            ("obsidian".into(), 16),
            ("cobblestone".into(), 32),
        ],
        vec!["diamond_chestplate".into()],
    )
    .with_world_vitals(18, vec![("zombie".into(), 5.5)]);

    let brain = LlmBrain::new(LlmModelConfig {
        provider: "local".into(),
        ..Default::default()
    });

    // 1. 4-step polite messy sentence with slang and trailing '?'
    let s1 = brain
        .interpret(
            "hey bro can u please put on the diamond armor in ur bag, eat a gapple, walk 5 blocks forward, and jump twice?",
            &ctx,
        )
        .await;
    assert_eq!(s1.backend, "local-semantic");
    assert_eq!(s1.actions.len(), 4, "expected 4 chained actions, got {:?}", s1.actions);
    assert!(matches!(
        &s1.actions[0],
        BotDirective::EquipInventory { filter: Some(f), .. } if f == "diamond"
    ));
    assert_eq!(s1.actions[1], BotDirective::EatFood { prefer_gapple: true });
    assert!(matches!(
        s1.actions[2],
        BotDirective::MoveRelative { forward, right, .. } if (forward - 5.0).abs() < 0.01 && right.abs() < 0.01
    ));
    assert_eq!(s1.actions[3], BotDirective::Jump { remaining_jumps: 2 });

    // 2. Finite behind-player positioning + timed shield hold
    let s2 = brain
        .interpret("stand behind me and hold your shield up for 3 seconds", &ctx)
        .await;
    assert_eq!(s2.actions.len(), 2, "got {:?}", s2.actions);
    assert!(matches!(
        &s2.actions[0],
        BotDirective::ComeToPlayer { offset_behind, .. } if *offset_behind >= 1.5
    ));
    assert!(matches!(
        s2.actions[1],
        BotDirective::HoldShield { ticks } if ticks >= 60
    ));

    // 3. Cross-clause pronoun resolution ("craft a wooden sword and hold it")
    let s3 = brain.interpret("craft a wooden sword and hold it", &ctx).await;
    assert_eq!(s3.actions.len(), 2, "got {:?}", s3.actions);
    assert_eq!(
        s3.actions[0],
        BotDirective::CraftItem {
            item_query: "wooden sword".into(),
            count: 1,
        }
    );
    assert_eq!(
        s3.actions[1],
        BotDirective::EquipItem {
            query: "wooden sword".into(),
            offhand: false,
        }
    );

    // 4. Negated stop + combat constraint modifier
    let s4 = brain
        .interpret("fight me and don't stop until I say so, no crystals only sword", &ctx)
        .await;
    assert_eq!(s4.actions.len(), 1, "got {:?}", s4.actions);
    assert_eq!(
        s4.actions[0],
        BotDirective::FightPlayer {
            target_name: Some("LeapSec".into()),
            preferred_tactic: Some("sword_smp".into()),
        }
    );

    // 5. Turn + compass movement
    let s5 = brain
        .interpret("turn left 90 degrees then walk 8 blocks north", &ctx)
        .await;
    assert_eq!(s5.actions.len(), 2, "got {:?}", s5.actions);
    assert!(matches!(
        &s5.actions[0],
        BotDirective::Turn { yaw_delta_deg: Some(d), .. } if (*d + 90.0).abs() < 0.1
    ));
    assert!(matches!(
        &s5.actions[1],
        BotDirective::MoveDirection { cardinal, blocks, .. } if cardinal == "north" && (*blocks - 8.0).abs() < 0.1
    ));

    // 6. Mob targeting
    let s6 = brain.interpret("kill that zombie over there", &ctx).await;
    assert_eq!(s6.actions.len(), 1, "got {:?}", s6.actions);
    assert!(matches!(
        &s6.actions[0],
        BotDirective::AttackMob { mob_query: Some(m), .. } if m == "zombie"
    ));

    // 7. Finite come + drop chain
    let s7 = brain.interpret("come to me and give me a golden apple", &ctx).await;
    assert_eq!(s7.actions.len(), 2, "got {:?}", s7.actions);
    assert!(matches!(&s7.actions[0], BotDirective::ComeToPlayer { .. }));
    assert!(matches!(&s7.actions[1], BotDirective::DropItem { .. }));

    // 8. Building, breaking, single hit, timed wait + chat, and high-level 1v1 prep macro
    let s8 = brain.interpret("pillar up 3 blocks", &ctx).await;
    assert!(matches!(
        &s8.actions[..],
        [BotDirective::PlaceBlock { pillar_height: 3, .. }]
    ));

    let s9 = brain.interpret("break the block in front of you", &ctx).await;
    assert!(matches!(
        &s9.actions[..],
        [BotDirective::BreakBlock { target_offset: [0, 0, 1], .. }]
    ));

    let s10 = brain.interpret("hit me once", &ctx).await;
    assert_eq!(
        s10.actions,
        vec![BotDirective::AttackOnce {
            target_name: Some("LeapSec".into()),
        }]
    );

    let s11 = brain.interpret("wait 2 seconds then say hello everyone", &ctx).await;
    assert_eq!(s11.actions.len(), 2, "got {:?}", s11.actions);
    assert_eq!(s11.actions[0], BotDirective::Wait { ticks: 60 });
    assert_eq!(
        s11.actions[1],
        BotDirective::SayChat {
            text: "hello everyone".into(),
        }
    );

    let s12 = brain.interpret("get ready for a 1v1", &ctx).await;
    assert_eq!(s12.actions.len(), 2, "got {:?}", s12.actions);
    assert!(matches!(
        s12.actions[0],
        BotDirective::EquipInventory {
            include_offhand: true,
            include_weapon: true,
            ..
        }
    ));
    assert_eq!(s12.actions[1], BotDirective::OrganizeInventory);

    // 9. Tier 1 Gemini JSON response parsing with expanded action toolkit & prose wrapping
    let raw_llm = r#"Sure, here is the plan:
```json
{
  "reply": "coming behind you and putting obby down",
  "actions": [
    { "type": "come_here", "target": "LeapSec", "offset_behind": 2.0 },
    { "type": "place_block", "query": "obsidian", "dx": 0, "dy": 0, "dz": 1 },
    { "type": "hold_shield", "seconds": 2.5 },
    { "type": "wait", "seconds": 1.0 },
    { "type": "say_chat", "text": "ready" }
  ]
}
```
Let me know!"#;
    let parsed = parse_llm_json_response(raw_llm, "come behind me...", &ctx, "gemini:gemini-4-hydrogen".into())
        .expect("should parse expanded Gemini JSON actions");
    assert_eq!(parsed.actions.len(), 5);
    assert!(matches!(parsed.actions[0], BotDirective::ComeToPlayer { offset_behind, .. } if (offset_behind - 2.0).abs() < 0.01));
    assert!(matches!(&parsed.actions[1], BotDirective::PlaceBlock { query: Some(q), .. } if q == "obsidian"));
    assert_eq!(parsed.actions[2], BotDirective::HoldShield { ticks: 75 });
    assert_eq!(parsed.actions[3], BotDirective::Wait { ticks: 30 });
    assert_eq!(parsed.actions[4], BotDirective::SayChat { text: "ready".into() });
}

#[test]
fn tier1_mcpvp_smp_all_five_skill_categories() {
    use bot_engine::combat_engine::{
        CombatCandidateAction, CombatUtilityConfig, CombatUtilityEvaluator, EnvironmentState,
        PvpCombatExecutor,
    };
    use bot_engine::mc_client::{
        parse_container_set_content_with_meta, EntityTelemetry, McControlCommand, PotionKind,
        SelfCombatTelemetry,
    };
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use bot_engine::world_sense::analyze_inventory_with_meta;
    use std::collections::HashMap;

    fn push_varint(buf: &mut Vec<u8>, val: i32) {
        let mut u = val as u32;
        loop {
            if (u & !0x7F) == 0 {
                buf.push(u as u8);
                break;
            }
            buf.push(((u & 0x7F) | 0x80) as u8);
            u >>= 7;
        }
    }

    // --- Packet decode verification: potion_contents(51), enchantments(13), damage(3) ---
    let mut pkt = Vec::new();
    push_varint(&mut pkt, 0); // container_id = 0
    push_varint(&mut pkt, 1); // state_id = 1
    push_varint(&mut pkt, 46); // slot count
    for s in 0..46u16 {
        match s {
            5 => {
                // Netherite helmet (1006) with damage=330 / max_damage=407 (< 20% durability)
                push_varint(&mut pkt, 1); // count
                push_varint(&mut pkt, 1006); // item id
                push_varint(&mut pkt, 1); // added components
                push_varint(&mut pkt, 0); // removed components
                push_varint(&mut pkt, 3); // component id 3 = damage
                push_varint(&mut pkt, 330);
            }
            36 => {
                // Netherite sword (969) with Knockback II (holder 1)
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 969);
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 0);
                push_varint(&mut pkt, 13); // enchantments
                push_varint(&mut pkt, 1); // count
                push_varint(&mut pkt, 1); // holder id
                push_varint(&mut pkt, 2); // level
            }
            41 => {
                // Splash potion (1321) Strong Strength (potion id 36)
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 1321);
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 0);
                push_varint(&mut pkt, 51); // potion_contents
                pkt.push(1); // has_potion
                push_varint(&mut pkt, 36); // strong_strength
                pkt.push(0); // has_color
                push_varint(&mut pkt, 0); // custom_effects_cnt
                pkt.push(0); // has_name
            }
            42 => {
                // Splash potion (1321) Strong Swiftness (potion id 15)
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 1321);
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 0);
                push_varint(&mut pkt, 51);
                pkt.push(1);
                push_varint(&mut pkt, 15);
                pkt.push(0);
                push_varint(&mut pkt, 0);
                pkt.push(0);
            }
            43 => {
                // Splash potion (1321) Long Fire Resistance (potion id 12)
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 1321);
                push_varint(&mut pkt, 1);
                push_varint(&mut pkt, 0);
                push_varint(&mut pkt, 51);
                pkt.push(1);
                push_varint(&mut pkt, 12);
                pkt.push(0);
                push_varint(&mut pkt, 0);
                pkt.push(0);
            }
            _ => push_varint(&mut pkt, 0),
        }
    }
    let mut ench_names = HashMap::new();
    ench_names.insert(1, "minecraft:knockback".to_string());
    let (_, _, parsed_slots) = parse_container_set_content_with_meta(&pkt, &ench_names)
        .expect("should parse MC 26.2 container content with potion/enchant/damage metadata");
    let mut decoded_inv = HashMap::new();
    let mut decoded_meta = HashMap::new();
    for (slot, item_opt, meta_opt) in parsed_slots {
        if let Some((id, cnt)) = item_opt {
            decoded_inv.insert(slot, (id, cnt));
        }
        if let Some(m) = meta_opt {
            decoded_meta.insert(slot, m);
        }
    }
    assert_eq!(decoded_meta.get(&41).unwrap().potion_kind, PotionKind::Strength);
    assert_eq!(decoded_meta.get(&42).unwrap().potion_kind, PotionKind::Swiftness);
    assert_eq!(decoded_meta.get(&43).unwrap().potion_kind, PotionKind::FireResistance);
    assert!(decoded_meta.get(&36).unwrap().has_knockback);

    let parsed_loadout = analyze_inventory_with_meta(&decoded_inv, &decoded_meta);
    assert_eq!(parsed_loadout.splash_strength_slot, Some(6));
    assert_eq!(parsed_loadout.splash_speed_slot, Some(7));
    assert_eq!(parsed_loadout.splash_fire_res_slot, Some(8));
    assert_eq!(parsed_loadout.splash_heal_slot, None, "Strength/Speed/FireRes must not be mistaken for Instant Health");
    assert!(parsed_loadout.min_armor_durability_pct < 0.22);

    // --- Shared standard 9-slot MCPVP.club SMP Kit helper ---
    let base_smp_inv = || -> (HashMap<u16, (i32, i32)>, SelfCombatTelemetry) {
        let mut inv = HashMap::new();
        inv.insert(5, (1006, 1)); // netherite helmet
        inv.insert(6, (1007, 1)); // netherite chestplate
        inv.insert(7, (1008, 1)); // netherite leggings
        inv.insert(8, (1009, 1)); // netherite boots
        inv.insert(36, (969, 1)); // Slot 1: Pure Sharp V Netherite Sword
        inv.insert(37, (1014, 64)); // Slot 2: Golden Apple x64
        inv.insert(38, (1144, 16)); // Slot 3: Ender Pearl x16
        inv.insert(39, (972, 1)); // Slot 4: Netherite Axe
        inv.insert(40, (1247, 64)); // Slot 5: Bottles o' Enchanting x64
        inv.insert(41, (1321, 1)); // Slot 6: Splash Strength II
        inv.insert(42, (1321, 1)); // Slot 7: Splash Speed II
        inv.insert(43, (1321, 1)); // Slot 8: Splash Fire Resistance
        inv.insert(44, (1333, 1)); // Slot 9: Totem of Undying
        inv.insert(45, (1325, 1)); // Offhand: Shield
        inv.insert(9, (969, 1)); // Inv row 1: Backup KB/Fire Netherite Sword
        inv.insert(10, (1333, 1)); // Reserve Totem
        inv.insert(27, (1321, 1)); // Row 3 reserve Strength
        inv.insert(28, (1321, 1)); // Row 3 reserve Speed
        inv.insert(35, (1144, 16)); // Row 3 reserve 16x Pearls

        let mut tel = SelfCombatTelemetry::default();
        tel.strength_ticks_left = 1200;
        tel.speed_ticks_left = 1200;
        tel.fire_res_ticks_left = 4000;
        let mut bk_meta = bot_engine::mc_client::SlotMeta::default();
        bk_meta.has_knockback = true;
        bk_meta.has_fire_aspect = true;
        tel.slot_meta.insert(9, bk_meta);
        tel.slot_meta.insert(41, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Strength, ..Default::default() });
        tel.slot_meta.insert(42, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Swiftness, ..Default::default() });
        tel.slot_meta.insert(43, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::FireResistance, ..Default::default() });
        tel.slot_meta.insert(27, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Strength, ..Default::default() });
        tel.slot_meta.insert(28, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Swiftness, ..Default::default() });
        (inv, tel)
    };

    let world = flat_test_chunk_world();
    let mut cfg = CombatUtilityConfig::default();
    cfg.sword_only_smp = true;
    let mut evaluator = CombatUtilityEvaluator::new(cfg);
    let mut exec = PvpCombatExecutor::default();

    // =========================================================================
    // SKILL 1: Axe-Stun -> Sword Combo, Reactive Shield Flick, Angle Bypass, Crit-Bait
    // =========================================================================
    let (inv, self_tel) = base_smp_inv();
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.active_slot = 4; // holding axe
    player.hp = 20.0;
    player.on_ground = true;
    player.swing_cooldown_progress = 1.0;

    let mut rival = SceneEntity {
        id: "mc-ent-99".into(),
        tag: "Rival".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -60.0, 3.0), // 2.5m
        velocity: Vec3::ZERO,
        holding_shield: true,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 20.0,
    };
    let mut entities = HashMap::new();
    entities.insert(99, rival.clone());
    let mut entity_types = HashMap::new();
    entity_types.insert(99, 149);
    let mut entity_tel = HashMap::new();
    entity_tel.insert(99, EntityTelemetry {
        offhand_item: Some(1325),
        on_ground: true,
        ..Default::default()
    });

    // 1.1: Front shield raised -> ShieldBreakAxe, then execute marks shield stunned -> next tick swaps back to Sword (slot 1)!
    let env = EnvironmentState::build_full(10, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &evaluator.config, &self_tel);
    let eval = evaluator.evaluate(&env);
    assert!(matches!(eval.chosen.action, CombatCandidateAction::ShieldBreakAxe { axe_slot: 4 }), "Expected ShieldBreakAxe, got {:?}", eval.chosen.action);
    let out = exec.execute(&eval, &env, &mut evaluator, 50);
    assert!(out.intent.want_lmb, "Axe should swing at shielded opponent within reach");

    // Next tick (tick 11): target still has holding_shield flag stale from packet, but stun tracker is active -> immediately swap back to Sword (slot 1)!
    player.swing_cooldown_progress = 0.65;
    let env2 = EnvironmentState::build_full(11, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &evaluator.config, &self_tel);
    let eval2 = evaluator.evaluate(&env2);
    assert!(matches!(eval2.chosen.action, CombatCandidateAction::MeleeCritOrHit { .. }), "Expected immediate Sword punish after axe stun, got {:?}", eval2.chosen.action);
    let out2 = exec.execute(&eval2, &env2, &mut evaluator, 50);
    assert!(
        out2.commands.iter().any(|c| matches!(c, McControlCommand::SelectSlot { slot: 1 })),
        "Must swap immediately back to slot 1 Sword after axe stun"
    );

    // 1.2: Reactive Shield Flicking (opponent swung within 4 ticks, shield off CD, not holding axe)
    let eval_flick = CombatUtilityEvaluator::new(evaluator.config.clone());
    rival.holding_shield = false;
    player.active_slot = 1;
    player.swing_cooldown_progress = 1.0;
    entities.insert(99, rival.clone());
    entity_tel.get_mut(&99).unwrap().last_swing_tick = 18;
    let env_flick = EnvironmentState::build_full(20, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &eval_flick.config, &self_tel);
    let res_flick = eval_flick.evaluate(&env_flick);
    assert!(matches!(res_flick.chosen.action, CombatCandidateAction::ReactiveShieldFlick), "Expected ReactiveShieldFlick on enemy swing, got {:?}", res_flick.chosen.action);

    // 1.3: Angle Bypassing (shielded enemy rotated >= 78 deg away from us -> strafe bypass with Sword, no Axe switch)
    let eval_angle = CombatUtilityEvaluator::new(evaluator.config.clone());
    rival.holding_shield = true;
    entities.insert(99, rival.clone());
    {
        let t = entity_tel.get_mut(&99).unwrap();
        t.last_swing_tick = 0;
        t.has_rot_update = true;
        t.yaw_deg = 0.0; // Facing +Z while we are at -Z relative to rival -> facing 180 deg away from us
    }
    let env_angle = EnvironmentState::build_full(30, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &eval_angle.config, &self_tel);
    let res_angle = eval_angle.evaluate(&env_angle);
    assert!(matches!(res_angle.chosen.action, CombatCandidateAction::AngleBypassShield { .. }), "Expected AngleBypassShield around rotated guard, got {:?}", res_angle.chosen.action);

    // 1.4: Crit-Baiting (unraised offhand shield + ready swing -> fake jump CritBaitAxeStun)
    let eval_bait = CombatUtilityEvaluator::new(evaluator.config.clone());
    rival.holding_shield = false;
    entities.insert(99, rival.clone());
    entity_tel.get_mut(&99).unwrap().has_rot_update = false;
    let env_bait = EnvironmentState::build_full(40, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &eval_bait.config, &self_tel);
    let res_bait = eval_bait.evaluate(&env_bait);
    assert!(matches!(res_bait.chosen.action, CombatCandidateAction::CritBaitAxeStun { axe_slot: 4 }), "Expected CritBaitAxeStun vs unraised offhand shield, got {:?}", res_bait.chosen.action);

    // =========================================================================
    // SKILL 2: Falling Crit-Chaining (!sprint) & Dual-Sword Swapping
    // =========================================================================
    let mut eval_s2 = CombatUtilityEvaluator::new(evaluator.config.clone());
    let mut exec_s2 = PvpCombatExecutor::default();
    entity_tel.get_mut(&99).unwrap().offhand_item = None; // pure sword duel
    player.on_ground = false;
    player.velocity.y = -0.22; // falling crit window
    player.swing_cooldown_progress = 0.95;
    let env_crit = EnvironmentState::build_full(50, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival.clone()], &eval_s2.config, &self_tel);
    let res_crit = eval_s2.evaluate(&env_crit);
    assert!(matches!(res_crit.chosen.action, CombatCandidateAction::MeleeCritOrHit { want_crit: true, .. }));
    let out_crit = exec_s2.execute(&res_crit, &env_crit, &mut eval_s2, 50);
    assert!(out_crit.intent.want_lmb && !out_crit.intent.sprint, "Falling crit must swing cleanly with sprint reset disabled");

    // 2.4 Dual-Sword Swap at mid range + low armor durability
    let (inv_s2, mut tel_s2) = base_smp_inv();
    tel_s2.slot_meta.insert(5, bot_engine::mc_client::SlotMeta { damage: 290, max_damage: Some(407), ..Default::default() }); // ~28.7% durability (< 35%)
    player.on_ground = true;
    player.velocity.y = 0.0;
    rival.position = Vec3::new(0.5, -60.0, 4.3); // 3.8m (> 3.2m)
    entities.insert(99, rival.clone());
    let eval_ds = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_ds = EnvironmentState::build_full(60, &player, &world, &entities, &entity_types, &entity_tel, &inv_s2, &[rival.clone()], &eval_ds.config, &tel_s2);
    let res_ds = eval_ds.evaluate(&env_ds);
    assert!(matches!(res_ds.chosen.action, CombatCandidateAction::SwapBackupSword { want_kb_or_fire: true, .. }), "Expected SwapBackupSword to KB/Fire spacing sword, got {:?}", res_ds.chosen.action);

    // =========================================================================
    // SKILL 3: Defensive Pearl-Hang, Cross-Pearl Intercept, Aggro Pearl-Punish
    // =========================================================================
    // 3.2 Defensive Pearl-Hang on incoming crit chain + low HP
    let (inv_s3, mut tel_s3) = base_smp_inv();
    tel_s3.consecutive_hits_taken = 2; // in_enemy_crit_chain = true
    player.hp = 11.5;
    rival.position = Vec3::new(0.5, -60.0, 3.0);
    entities.insert(99, rival.clone());
    let eval_ph = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_ph = EnvironmentState::build_full(70, &player, &world, &entities, &entity_types, &entity_tel, &inv_s3, &[rival.clone()], &eval_ph.config, &tel_s3);
    let res_ph = eval_ph.evaluate(&env_ph);
    assert!(matches!(res_ph.chosen.action, CombatCandidateAction::DefensivePearlHang { pearl_slot: 3 }), "Expected DefensivePearlHang under crit chain, got {:?}", res_ph.chosen.action);

    // 3.3 Cross-Pearl Intercept tracking fleeing pearl entity (type 44) inside carved arena floor
    let (inv_cp, tel_cp) = base_smp_inv();
    player.hp = 20.0;
    rival.position = Vec3::new(-5.0, -60.0, 5.0);
    entities.insert(99, rival.clone());
    entities.insert(200, SceneEntity {
        id: "pearl-200".into(),
        tag: "EnderPearl".into(),
        kind: EntityKind::Projectile,
        position: Vec3::new(-5.0, -59.0, 5.0),
        velocity: Vec3::new(0.95, 0.04, 0.25), // lands inside (-10..=10) at ~8m+ from player after >4 ticks
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 0.0,
    });
    entity_types.insert(200, 44); // ender_pearl
    let eval_cp = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_cp = EnvironmentState::build_full(80, &player, &world, &entities, &entity_types, &entity_tel, &inv_cp, &[rival.clone()], &eval_cp.config, &tel_cp);
    let res_cp = eval_cp.evaluate(&env_cp);
    assert!(matches!(res_cp.chosen.action, CombatCandidateAction::CrossPearlIntercept { pearl_slot: 3, .. }), "Expected CrossPearlIntercept on enemy flee pearl, got {:?}", res_cp.chosen.action);
    entities.remove(&200);
    entity_types.remove(&200);

    // 3.1 Aggro Pearl-Punish on XP-mending opponent
    rival.position = Vec3::new(0.5, -60.0, 8.5);
    entities.insert(99, rival.clone());
    entity_tel.get_mut(&99).unwrap().last_xp_mend_tick = 88;
    let eval_pp = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_pp = EnvironmentState::build_full(90, &player, &world, &entities, &entity_types, &entity_tel, &inv_cp, &[rival.clone()], &eval_pp.config, &tel_cp);
    let res_pp = eval_pp.evaluate(&env_pp);
    assert!(matches!(res_pp.chosen.action, CombatCandidateAction::PearlChase { pearl_slot: 3 }), "Expected Aggro PearlChase punish on XP-mending foe, got {:?}", res_pp.chosen.action);
    entity_tel.get_mut(&99).unwrap().last_xp_mend_tick = 0;

    // =========================================================================
    // SKILL 4: Zero-Downtime Splash Buffs & Totem <-> Shield Offhand Economy
    // =========================================================================
    let (inv_s4, mut tel_s4) = base_smp_inv();
    tel_s4.strength_ticks_left = 0;
    tel_s4.speed_ticks_left = 0;
    tel_s4.fire_res_ticks_left = 0;
    tel_s4.fire_aspect_observed = true;
    player.hp = 20.0;
    player.pitch_deg = 85.0; // looking straight down ready to splash
    rival.position = Vec3::new(0.5, -60.0, 7.0);
    entities.insert(99, rival.clone());
    let mut eval_buf = CombatUtilityEvaluator::new(evaluator.config.clone());
    let mut exec_buf = PvpCombatExecutor::default();
    let env_buf = EnvironmentState::build_full(100, &player, &world, &entities, &entity_types, &entity_tel, &inv_s4, &[rival.clone()], &eval_buf.config, &tel_s4);
    let res_buf = eval_buf.evaluate(&env_buf);
    assert!(matches!(res_buf.chosen.action, CombatCandidateAction::SplashBuffCombo { strength_slot: Some(6), speed_slot: Some(7), fire_res_slot: Some(8) }), "Expected SplashBuffCombo for slots 6/7/8, got {:?}", res_buf.chosen.action);
    let out_buf = exec_buf.execute(&res_buf, &env_buf, &mut eval_buf, 50);
    let use_count = out_buf.commands.iter().filter(|c| matches!(c, McControlCommand::UseHeldItem { hand: 0 })).count();
    assert_eq!(use_count, 3, "Zero-downtime splash combo should fire Strength, Speed, and FireRes together");

    // 4.4 Healthy Shield Restore after carrying offhand Totem
    let (mut inv_sh, tel_sh) = base_smp_inv();
    inv_sh.insert(45, (1333, 1)); // Totem currently in offhand
    inv_sh.insert(11, (1325, 1)); // Shield waiting in inventory
    let eval_sh = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_sh = EnvironmentState::build_full(110, &player, &world, &entities, &entity_types, &entity_tel, &inv_sh, &[rival.clone()], &eval_sh.config, &tel_sh);
    let res_sh = eval_sh.evaluate(&env_sh);
    assert!(matches!(res_sh.chosen.action, CombatCandidateAction::SwapOffhandShield { shield_inv_slot: 11 }), "Expected SwapOffhandShield when healthy & intact, got {:?}", res_sh.chosen.action);

    // =========================================================================
    // SKILL 5: Armor Break Tracking + Mid-Fight XP Mending + Fast Batch Refill
    // =========================================================================
    // Critical armor (<18%) while offhanding Shield -> first pull emergency Totem, then XP Mend at safe distance!
    let (mut inv_xp, mut tel_xp) = base_smp_inv();
    tel_xp.slot_meta.insert(5, bot_engine::mc_client::SlotMeta { damage: 340, max_damage: Some(407), ..Default::default() }); // ~16.5% durability
    let eval_xp = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_crit_armor = EnvironmentState::build_full(120, &player, &world, &entities, &entity_types, &entity_tel, &inv_xp, &[rival.clone()], &eval_xp.config, &tel_xp);
    let res_crit_armor = eval_xp.evaluate(&env_crit_armor);
    assert!(matches!(res_crit_armor.chosen.action, CombatCandidateAction::RestockTotem { inventory_slot: 44 }), "Expected emergency RestockTotem when helmet drops below 18%, got {:?}", res_crit_armor.chosen.action);

    inv_xp.insert(45, (1333, 1)); // Offhand now holds Totem -> safely spam Slot 5 XP bottles to mend armor!
    let env_xp = EnvironmentState::build_full(121, &player, &world, &entities, &entity_types, &entity_tel, &inv_xp, &[rival.clone()], &eval_xp.config, &tel_xp);
    let res_xp = eval_xp.evaluate(&env_xp);
    assert!(matches!(res_xp.chosen.action, CombatCandidateAction::XpMendArmor { xp_slot: 5 }), "Expected XpMendArmor once Totem secured & helmet < 32%, got {:?}", res_xp.chosen.action);

    // 5.3 Fast Inventory Refill: Pearls & Buffs depleted from hotbar, reserves sitting in row 3
    let (mut inv_rf, tel_rf) = base_smp_inv();
    inv_rf.remove(&38); // slot 3 pearls used up
    inv_rf.remove(&41); // slot 6 strength splash used up
    inv_rf.remove(&42); // slot 7 speed splash used up
    let eval_rf = CombatUtilityEvaluator::new(evaluator.config.clone());
    let env_rf = EnvironmentState::build_full(130, &player, &world, &entities, &entity_types, &entity_tel, &inv_rf, &[rival], &eval_rf.config, &tel_rf);
    let res_rf = eval_rf.evaluate(&env_rf);
    assert!(
        matches!(&res_rf.chosen.action, CombatCandidateAction::FastInventoryRefill { swaps } if swaps.len() >= 3),
        "Expected FastInventoryRefill batching row-3 pearls + potions into hotbar, got {:?}",
        res_rf.chosen.action
    );
}

#[test]
fn tier1_round2_ballistic_pearl_aim_gate_hurt_time_and_strafe() {
    use bot_engine::combat_engine::{
        closest_point_on_target_aabb, solve_pearl_aim, CombatCandidateAction, CombatUtilityConfig,
        CombatUtilityEvaluator, EnvironmentState, PvpCombatExecutor, ScoredAction, UtilityEvaluation,
    };
    use bot_engine::mc_client::{EntityTelemetry, McControlCommand, PotionKind, SelfCombatTelemetry};
    use bot_engine::motor::MotorIntent;
    use bot_engine::perception::{EntityKind, OwnPlayerState, SceneEntity, Vec3};
    use std::collections::HashMap;

    // 1. Ballistic pearl solver accuracy against moving target ~14m away
    let eye = Vec3::new(0.5, -58.38, 0.5);
    let tgt_start = Vec3::new(10.5, -60.0, 10.5);
    let tgt_vel = Vec3::new(0.20, 0.0, 0.14);
    let (p_yaw, p_pitch) = solve_pearl_aim(eye, tgt_start, tgt_vel);
    let yr = p_yaw.to_radians();
    let pr = p_pitch.to_radians();
    let dir = Vec3::new(-yr.sin() * pr.cos(), -pr.sin(), yr.cos() * pr.cos()).normalize();
    let mut p_pos = eye;
    let mut p_vel = dir.scale(1.5);
    let mut min_miss = f32::MAX;
    for t in 1..=45 {
        p_pos = p_pos.add(p_vel);
        p_vel.y -= 0.03;
        p_vel = p_vel.scale(0.99);
        let t_pos = Vec3::new(
            tgt_start.x + tgt_vel.x * (t as f32 * 0.65).clamp(0.0, 14.0),
            tgt_start.y + 0.3,
            tgt_start.z + tgt_vel.z * (t as f32 * 0.65).clamp(0.0, 14.0),
        );
        min_miss = min_miss.min(p_pos.distance(t_pos));
    }
    assert!(min_miss < 1.5, "solve_pearl_aim miss distance {min_miss:.2}m exceeded 1.5m");

    let world = flat_test_chunk_world();
    let mut inv = HashMap::new();
    inv.insert(5, (1006, 1));
    inv.insert(6, (1007, 1));
    inv.insert(7, (1008, 1));
    inv.insert(8, (1009, 1));
    inv.insert(36, (969, 1));
    inv.insert(37, (1014, 64));
    inv.insert(38, (1144, 16));
    inv.insert(39, (972, 1));
    inv.insert(40, (1247, 64));
    inv.insert(41, (1321, 1));
    inv.insert(42, (1321, 1));
    inv.insert(44, (1333, 1));
    inv.insert(45, (1325, 1));

    let mut tel = SelfCombatTelemetry::default();
    tel.strength_ticks_left = 1200;
    tel.speed_ticks_left = 1200;
    tel.fire_res_ticks_left = 4000;
    tel.slot_meta.insert(41, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Strength, ..Default::default() });
    tel.slot_meta.insert(42, bot_engine::mc_client::SlotMeta { potion_kind: PotionKind::Swiftness, ..Default::default() });

    let mut cfg = CombatUtilityConfig::default();
    cfg.sword_only_smp = true;

    // 2a. Aim-gated PearlChase: no UseHeldItem when facing away, throws & swaps to Sword once aimed
    let mut player = OwnPlayerState::default();
    player.position = Vec3::new(0.5, -60.0, 0.5);
    player.active_slot = 3;
    player.hp = 20.0;
    player.on_ground = true;
    player.yaw_deg = 175.0; // Facing away from +Z rival
    player.pitch_deg = 0.0;

    let rival_far = SceneEntity {
        id: "mc-ent-77".into(),
        tag: "Rival".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -60.0, 12.5),
        velocity: Vec3::new(0.0, 0.0, 0.25),
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 20.0,
    };
    let mut entities = HashMap::new();
    entities.insert(77, rival_far.clone());
    let mut entity_types = HashMap::new();
    entity_types.insert(77, 149);
    let mut entity_tel = HashMap::new();
    entity_tel.insert(77, EntityTelemetry { on_ground: true, ..Default::default() });

    let mut eval_p = CombatUtilityEvaluator::new(cfg.clone());
    let mut exec_p = PvpCombatExecutor::default();
    let env_p1 = EnvironmentState::build_full(50, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_far.clone()], &eval_p.config, &tel);
    let eval_res1 = UtilityEvaluation {
        chosen: ScoredAction {
            action: CombatCandidateAction::PearlChase { pearl_slot: 3 },
            raw_score: 0.9,
            weight: 1.3,
            weighted_score: 1.17,
            reason: "test pearl chase".into(),
        },
        all_scores: Vec::new(),
    };
    let out_p1 = exec_p.execute(&eval_res1, &env_p1, &mut eval_p, 50);
    assert!(
        !out_p1.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { .. })),
        "PearlChase must NOT throw before camera turns onto ballistic solution"
    );

    let (goal_yaw, goal_pitch) = solve_pearl_aim(player.eye_position(), rival_far.position, rival_far.velocity);
    player.yaw_deg = goal_yaw;
    player.pitch_deg = goal_pitch;
    let env_p2 = EnvironmentState::build_full(51, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_far], &eval_p.config, &tel);
    let out_p2 = exec_p.execute(&eval_res1, &env_p2, &mut eval_p, 50);
    assert!(
        out_p2.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { hand: 0 })),
        "PearlChase should throw once camera is aimed"
    );
    assert!(
        out_p2.commands.iter().any(|c| matches!(c, McControlCommand::SelectSlot { slot: 1 })),
        "PearlChase should swap directly to Sword after throwing"
    );

    // 2b. Aim-gated DefensivePearlHang
    player.yaw_deg = 0.0; // looking straight at rival (+Z), away_yaw is 180
    player.pitch_deg = 0.0;
    let rival_close = SceneEntity {
        id: "mc-ent-77".into(),
        tag: "Rival".into(),
        kind: EntityKind::Player,
        position: Vec3::new(0.5, -60.0, 3.3),
        velocity: Vec3::ZERO,
        holding_shield: false,
        holding_axe: false,
        hurt_time_ticks: 0,
        armor_bar_estimate: 20.0,
    };
    entities.insert(77, rival_close.clone());
    let hang_eval = UtilityEvaluation {
        chosen: ScoredAction {
            action: CombatCandidateAction::DefensivePearlHang { pearl_slot: 3 },
            raw_score: 0.94,
            weight: 1.8,
            weighted_score: 1.69,
            reason: "test hang".into(),
        },
        all_scores: Vec::new(),
    };
    let env_h1 = EnvironmentState::build_full(60, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_p.config, &tel);
    let out_h1 = exec_p.execute(&hang_eval, &env_h1, &mut eval_p, 50);
    assert!(
        !out_h1.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { .. })),
        "DefensivePearlHang must wait for turn to finish before throwing"
    );
    player.yaw_deg = 180.0;
    player.pitch_deg = -60.0;
    let env_h2 = EnvironmentState::build_full(90, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_p.config, &tel);
    let out_h2 = exec_p.execute(&hang_eval, &env_h2, &mut eval_p, 50);
    assert!(
        out_h2.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { hand: 0 })),
        "DefensivePearlHang should throw once facing away at high arc"
    );

    // 3. SplashBuffCombo smooth pitch ramp & return to Sword
    player.active_slot = 6;
    player.yaw_deg = 0.0;
    player.pitch_deg = 0.0;
    let buff_eval = UtilityEvaluation {
        chosen: ScoredAction {
            action: CombatCandidateAction::SplashBuffCombo {
                strength_slot: Some(6),
                speed_slot: Some(7),
                fire_res_slot: None,
            },
            raw_score: 0.92,
            weight: 1.55,
            weighted_score: 1.42,
            reason: "test splash buff".into(),
        },
        all_scores: Vec::new(),
    };
    let mut eval_b = CombatUtilityEvaluator::new(cfg.clone());
    let mut exec_b = PvpCombatExecutor::default();
    let env_b1 = EnvironmentState::build_full(100, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_b.config, &tel);
    let out_b1 = exec_b.execute(&buff_eval, &env_b1, &mut eval_b, 50);
    let ramped_pitch = out_b1.intent.target_pitch_deg.unwrap_or(0.0);
    assert!(ramped_pitch > 5.0 && ramped_pitch <= 30.0, "Splash pitch must ramp gradually within turn cap, got {ramped_pitch}");
    assert!(!out_b1.commands.iter().any(|c| matches!(c, McControlCommand::UseHeldItem { .. })));

    player.pitch_deg = 78.0;
    let env_b2 = EnvironmentState::build_full(105, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_b.config, &tel);
    let out_b2 = exec_b.execute(&buff_eval, &env_b2, &mut eval_b, 50);
    assert_eq!(out_b2.commands.iter().filter(|c| matches!(c, McControlCommand::UseHeldItem { hand: 0 })).count(), 2);
    assert!(out_b2.commands.iter().any(|c| matches!(c, McControlCommand::SelectSlot { slot: 1 })), "Must return to Sword immediately after SplashBuffCombo");

    // 4. Hurt-time synchronized uppercut jump & crit landing
    let mut eval_ht = CombatUtilityEvaluator::new(cfg.clone());
    let mut exec_ht = PvpCombatExecutor::default();
    player.active_slot = 1;
    player.on_ground = true;
    player.velocity.y = 0.0;
    player.pitch_deg = 0.0;
    player.swing_cooldown_progress = 0.60;
    let mut hurt_rival = rival_close.clone();
    hurt_rival.hurt_time_ticks = 5; // invulnerable -> pre-jump uppercut sync, NO wasted swing!
    entities.insert(77, hurt_rival.clone());
    let melee_eval = UtilityEvaluation {
        chosen: ScoredAction {
            action: CombatCandidateAction::MeleeCritOrHit { want_crit: true, setup_hit_crystal: false },
            raw_score: 0.9,
            weight: cfg.melee_weight,
            weighted_score: 1.2,
            reason: "test hurt sync".into(),
        },
        all_scores: Vec::new(),
    };
    let env_ht1 = EnvironmentState::build_full(110, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[hurt_rival], &eval_ht.config, &tel);
    let out_ht1 = exec_ht.execute(&melee_eval, &env_ht1, &mut eval_ht, 50);
    assert!(out_ht1.intent.jump && !out_ht1.intent.want_lmb && !out_ht1.intent.sprint, "Should pre-jump during enemy hurt_time_ticks=5 without wasting swing");

    player.on_ground = false;
    player.velocity.y = -0.22;
    player.swing_cooldown_progress = 0.95;
    entities.insert(77, rival_close.clone()); // hurt_time_ticks = 0
    let env_ht2 = EnvironmentState::build_full(116, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_ht.config, &tel);
    let out_ht2 = exec_ht.execute(&melee_eval, &env_ht2, &mut eval_ht, 50);
    assert!(out_ht2.intent.want_lmb && !out_ht2.intent.sprint, "Should land falling 1.5x crit cleanly when hurt_time_ticks=0");

    // 5. Closest-point-on-AABB prediction & anti-crosshair orbit strafe
    let aabb_pt = closest_point_on_target_aabb(
        Vec3::new(0.5, -58.38, 0.5),
        Vec3::new(0.5, -60.0, 3.5),
        Vec3::new(0.20, 0.0, 0.0),
    );
    assert!(aabb_pt.x > 0.51 && aabb_pt.z <= 3.25, "Closest AABB point should lead +X and clamp near front edge, got {aabb_pt:?}");

    entity_tel.insert(77, EntityTelemetry {
        has_rot_update: true,
        yaw_deg: 195.0, // -sin(195)=+0.259 (+X = our left side) -> dodge right (move_d)!
        on_ground: true,
        ..Default::default()
    });
    let env_st = EnvironmentState::build_full(120, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close.clone()], &eval_ht.config, &tel);
    let mut strafe_intent = MotorIntent::default();
    exec_ht.apply_dynamic_strafe(&env_st, &mut strafe_intent);
    assert!(strafe_intent.move_d && !strafe_intent.move_a, "Should dodge right away from enemy crosshair drifting +X (left)");

    entity_tel.get_mut(&77).unwrap().yaw_deg = 165.0; // -sin(165)=-0.259 (-X = our right side) -> dodge left (move_a)!
    let env_st2 = EnvironmentState::build_full(121, &player, &world, &entities, &entity_types, &entity_tel, &inv, &[rival_close], &eval_ht.config, &tel);
    let mut strafe_intent2 = MotorIntent::default();
    exec_ht.apply_dynamic_strafe(&env_st2, &mut strafe_intent2);
    assert!(strafe_intent2.move_a && !strafe_intent2.move_d, "Should dodge left away from enemy crosshair drifting -X (right)");
}

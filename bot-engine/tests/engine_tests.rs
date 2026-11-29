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

use bot_manager::{build_router, resolve_engine_binary, resolve_static_dir, AppState, Database, UiEvent};
use futures_util::StreamExt;
use mc_bot_protocol::{
    BotProfile, CheckpointSwapped, CombatRuleset, LifecycleCommand, RlAlgorithm, TacticalRuleSet,
    TelemetryFrame, TrainingProgress,
};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_tungstenite::{connect_async, tungstenite::Message};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn recv_ui_event<S, F>(ws_rx: &mut S, timeout_secs: u64, mut predicate: F) -> UiEvent
where
    S: futures_util::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
        + Unpin,
    F: FnMut(&UiEvent) -> bool,
{
    tokio::time::timeout(Duration::from_secs(timeout_secs), async {
        while let Some(item) = ws_rx.next().await {
            let msg = item.expect("UI WS stream error");
            if let Message::Text(txt) = msg {
                if let Ok(evt) = serde_json::from_str::<UiEvent>(txt.as_str()) {
                    if predicate(&evt) {
                        return evt;
                    }
                }
            }
        }
        panic!("UI WS stream closed before matching event arrived");
    })
    .await
    .expect("timed out waiting for UI WS event")
}

#[tokio::test]
async fn full_real_process_e2e_lifecycle_knowledge_rules_rl_and_rollback() {
    let temp = TempDirGuard::new("mc-ai-bot-e2e");
    let db_path = temp.path.join("manager.db");
    let data_dir = temp.path.join("data");
    std::fs::create_dir_all(&data_dir).expect("create data dir");

    let engine_bin = resolve_engine_binary(None);
    assert!(
        engine_bin.is_file(),
        "compiled bot-engine binary must exist at {}; run `cargo build --workspace` first",
        engine_bin.display()
    );

    let db = Database::connect(&db_path).await.expect("connect sqlite");
    let static_dir = resolve_static_dir(None);
    let state = AppState::new(
        db,
        data_dir.clone(),
        static_dir,
        Some(engine_bin),
        "127.0.0.1:0".to_string(),
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    state.supervisor.set_ws_host_from_addr(addr).await;

    let router = build_router(state.clone());
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base_url = format!("http://{addr}");
    let ws_ui_url = format!("ws://{addr}/ws/ui");
    let client = reqwest::Client::new();

    // 1. Verify health & static SPA endpoints
    let health: serde_json::Value = client
        .get(format!("{base_url}/api/health"))
        .send()
        .await
        .expect("GET /api/health")
        .error_for_status()
        .expect("health 200")
        .json()
        .await
        .expect("health json");
    assert_eq!(health["ok"], true);
    assert_eq!(health["service"], "bot-manager");

    for static_path in ["/", "/styles.css", "/app.js"] {
        let resp = client
            .get(format!("{base_url}{static_path}"))
            .send()
            .await
            .expect("GET static asset");
        assert!(
            resp.status().is_success(),
            "expected 200 OK for static path {static_path}, got {}",
            resp.status()
        );
    }

    // 2. Connect real UI WebSocket client to /ws/ui
    let (ui_ws, _) = connect_async(&ws_ui_url)
        .await
        .expect("connect /ws/ui");
    let (_ui_tx, mut ui_rx) = ui_ws.split();

    // 3. Create bot profile (simulation_mode: true, Era1_9Plus)
    let created_resp = client
        .post(format!("{base_url}/api/bots"))
        .json(&json!({
            "name": "E2E Shield Duelist",
            "auth_username": "E2EDuelist",
            "server_host": "127.0.0.1",
            "server_port": 25565,
            "mc_version": "1.21.4",
            "combat_ruleset": CombatRuleset::Era1_9Plus,
            "lobby_macros": ["/play duels_classic"],
            "simulation_mode": true,
            "auto_reconnect": true
        }))
        .send()
        .await
        .expect("POST /api/bots");
    assert_eq!(created_resp.status(), reqwest::StatusCode::CREATED);
    let profile: BotProfile = created_resp.json().await.expect("parse BotProfile");
    let bot_id = profile.bot_id.clone();

    // 4. Spawn REAL ./bot-engine child process
    let spawn_resp: serde_json::Value = client
        .post(format!("{base_url}/api/bots/{bot_id}/spawn"))
        .send()
        .await
        .expect("POST /api/bots/{id}/spawn")
        .error_for_status()
        .expect("spawn 200")
        .json()
        .await
        .expect("spawn json");
    assert_eq!(spawn_resp["ok"], true);
    assert!(spawn_resp["pid"].as_u64().unwrap_or(0) > 0);

    // 5. Wait for bot_connected & live telemetry frames on /ws/ui
    let conn_evt = recv_ui_event(&mut ui_rx, 10, |ev| {
        ev.event == "bot_connected" && ev.bot_id.as_deref() == Some(bot_id.as_str())
    })
    .await;
    assert_eq!(conn_evt.data["hello"]["active_checkpoint"], "v0-init");

    let tel_evt = recv_ui_event(&mut ui_rx, 10, |ev| {
        ev.event == "telemetry" && ev.bot_id.as_deref() == Some(bot_id.as_str())
    })
    .await;
    let first_frame: TelemetryFrame =
        serde_json::from_value(tel_evt.data).expect("parse TelemetryFrame");
    assert!(
        first_frame.legitimacy.compliant,
        "expected legitimacy.compliant == true"
    );
    assert!(first_frame.hp > 0.0, "expected hp > 0, got {}", first_frame.hp);
    assert_eq!(first_frame.active_onnx_version, "v0-init");

    // 6. Inject live tactical rule override via PUT /api/bots/{id}/rules
    let mut custom_rules = TacticalRuleSet::default();
    custom_rules.ruleset_id = "e2e-shield-counter".to_string();
    custom_rules.healing.gapple_hp_threshold = 14.5;
    let rules_resp: serde_json::Value = client
        .put(format!("{base_url}/api/bots/{bot_id}/rules"))
        .json(&custom_rules)
        .send()
        .await
        .expect("PUT /api/bots/{id}/rules")
        .error_for_status()
        .expect("rules 200")
        .json()
        .await
        .expect("rules json");
    assert_eq!(rules_resp["ok"], true);
    assert_eq!(rules_resp["pushed_live"], true);

    // 7. Ingest & push Markdown PvP guide via POST /api/knowledge
    let kb_resp = client
        .post(format!("{base_url}/api/knowledge"))
        .json(&json!({
            "title": "1.9 Shield Counter Guide",
            "content": "# Shield Counter\n\n## Axe Swap\nWhen facing a 1.9 shield opponent, swap to your axe to disable their shield for 5 seconds, then follow up with a full-charge sprint crit sword hit.",
            "tags": ["1.9+", "shield", "axe"],
            "push_to_bot_ids": [bot_id]
        }))
        .send()
        .await
        .expect("POST /api/knowledge");
    assert_eq!(kb_resp.status(), reqwest::StatusCode::CREATED);
    let kb_body: serde_json::Value = kb_resp.json().await.expect("parse knowledge resp");
    let doc_id = kb_body["doc_id"].as_str().expect("doc_id").to_string();
    assert!(kb_body["chunk_count"].as_u64().unwrap_or(0) >= 1);

    // 8. Verify subsequent live TelemetryFrame reflects BOTH active_rule_ids AND active_knowledge_doc_ids
    let conditioned_evt = recv_ui_event(&mut ui_rx, 10, |ev| {
        if ev.event != "telemetry" || ev.bot_id.as_deref() != Some(bot_id.as_str()) {
            return false;
        }
        if let Ok(frame) = serde_json::from_value::<TelemetryFrame>(ev.data.clone()) {
            frame.active_rule_ids.iter().any(|r| r == "e2e-shield-counter")
                && frame.active_knowledge_doc_ids.iter().any(|d| d == &doc_id)
        } else {
            false
        }
    })
    .await;
    let conditioned_frame: TelemetryFrame =
        serde_json::from_value(conditioned_evt.data).expect("parse conditioned frame");
    assert!(conditioned_frame.legitimacy.compliant);
    assert!(conditioned_frame
        .active_rule_ids
        .contains(&"e2e-shield-counter".to_string()));
    assert!(conditioned_frame
        .active_knowledge_doc_ids
        .contains(&doc_id));

    // Wait briefly to ensure replay buffer has plenty of transitions before training
    let _ = recv_ui_event(&mut ui_rx, 10, |ev| {
        if ev.event != "telemetry" || ev.bot_id.as_deref() != Some(bot_id.as_str()) {
            return false;
        }
        serde_json::from_value::<TelemetryFrame>(ev.data.clone())
            .map(|f| f.replay_buffer_size >= 16)
            .unwrap_or(false)
    })
    .await;

    // 9. Trigger online RL training (PPO + KL + EWC, auto_promote: true, checkpoint_tag: "e2e-ppo")
    let train_resp: serde_json::Value = client
        .post(format!("{base_url}/api/bots/{bot_id}/train"))
        .json(&json!({
            "algorithm": RlAlgorithm::Ppo,
            "epochs": 2,
            "batch_size": 16,
            "kl_beta": 0.05,
            "ewc_lambda": 0.4,
            "learning_rate": 0.0003,
            "checkpoint_tag": "e2e-ppo",
            "auto_promote": true
        }))
        .send()
        .await
        .expect("POST /api/bots/{id}/train")
        .error_for_status()
        .expect("train 200")
        .json()
        .await
        .expect("train json");
    assert_eq!(train_resp["ok"], true);

    // 10. Wait for training_progress (completed) AND checkpoint_swapped (zero_disconnect == true)
    let mut completed_progress: Option<TrainingProgress> = None;
    let mut swapped_to_v1: Option<CheckpointSwapped> = None;
    let mut saw_disconnect = false;

    tokio::time::timeout(Duration::from_secs(20), async {
        while completed_progress.is_none() || swapped_to_v1.is_none() {
            let msg = ui_rx.next().await.expect("WS open").expect("WS frame");
            if let Message::Text(txt) = msg {
                if let Ok(ev) = serde_json::from_str::<UiEvent>(txt.as_str()) {
                    if ev.bot_id.as_deref() != Some(bot_id.as_str()) {
                        continue;
                    }
                    if ev.event == "bot_disconnected" {
                        saw_disconnect = true;
                    } else if ev.event == "training_progress" {
                        if let Ok(prog) = serde_json::from_value::<TrainingProgress>(ev.data) {
                            if prog.completed {
                                completed_progress = Some(prog);
                            }
                        }
                    } else if ev.event == "checkpoint_swapped" {
                        if let Ok(sw) = serde_json::from_value::<CheckpointSwapped>(ev.data) {
                            if sw.active_version == "v1-e2e-ppo" {
                                swapped_to_v1 = Some(sw);
                            }
                        }
                    }
                }
            }
        }
    })
    .await
    .expect("timed out waiting for training_progress & checkpoint_swapped");

    assert!(!saw_disconnect, "bot must NOT disconnect during training/hot-swap");
    let prog = completed_progress.expect("completed TrainingProgress");
    assert!(prog.error.is_none(), "unexpected training error: {:?}", prog.error);
    let produced = prog.produced_checkpoint.expect("produced_checkpoint");
    assert_eq!(produced.version, "v1-e2e-ppo");
    assert!(
        Path::new(&produced.onnx_path).is_file(),
        "produced .onnx file must exist on disk at {}",
        produced.onnx_path
    );

    let swap = swapped_to_v1.expect("CheckpointSwapped to v1-e2e-ppo");
    assert!(swap.zero_disconnect, "expected zero_disconnect == true");
    assert_eq!(swap.active_version, "v1-e2e-ppo");

    // Verify subsequent telemetry reports active_onnx_version == "v1-e2e-ppo"
    let _ = recv_ui_event(&mut ui_rx, 10, |ev| {
        if ev.event != "telemetry" || ev.bot_id.as_deref() != Some(bot_id.as_str()) {
            return false;
        }
        serde_json::from_value::<TelemetryFrame>(ev.data.clone())
            .map(|f| f.active_onnx_version == "v1-e2e-ppo")
            .unwrap_or(false)
    })
    .await;

    // Verify GET /api/bots/{id}/checkpoints includes both v1-e2e-ppo and v0-init
    let ckpts_resp: serde_json::Value = client
        .get(format!("{base_url}/api/bots/{bot_id}/checkpoints"))
        .send()
        .await
        .expect("GET checkpoints")
        .error_for_status()
        .expect("checkpoints 200")
        .json()
        .await
        .expect("checkpoints json");
    assert_eq!(ckpts_resp["active_checkpoint"], "v1-e2e-ppo");
    let ckpt_arr = ckpts_resp["checkpoints"].as_array().expect("checkpoints array");
    assert!(ckpt_arr.iter().any(|c| c["version"] == "v0-init"));
    assert!(ckpt_arr.iter().any(|c| c["version"] == "v1-e2e-ppo"));

    // 11. Rollback promotion back to "v0-init" without disconnecting
    let v0_onnx_path = ckpt_arr
        .iter()
        .find(|c| c["version"] == "v0-init")
        .and_then(|c| c["onnx_path"].as_str())
        .expect("v0-init onnx_path")
        .to_string();

    let promo_resp: serde_json::Value = client
        .post(format!("{base_url}/api/bots/{bot_id}/checkpoints/promote"))
        .json(&json!({
            "version": "v0-init",
            "onnx_path": v0_onnx_path,
            "rollback": true
        }))
        .send()
        .await
        .expect("POST promote")
        .error_for_status()
        .expect("promote 200")
        .json()
        .await
        .expect("promote json");
    assert_eq!(promo_resp["ok"], true);

    let mut rolled_back = false;
    tokio::time::timeout(Duration::from_secs(10), async {
        while !rolled_back {
            let msg = ui_rx.next().await.expect("WS open").expect("WS frame");
            if let Message::Text(txt) = msg {
                if let Ok(ev) = serde_json::from_str::<UiEvent>(txt.as_str()) {
                    if ev.bot_id.as_deref() != Some(bot_id.as_str()) {
                        continue;
                    }
                    if ev.event == "bot_disconnected" {
                        saw_disconnect = true;
                    } else if ev.event == "checkpoint_swapped" {
                        if let Ok(sw) = serde_json::from_value::<CheckpointSwapped>(ev.data) {
                            if sw.active_version == "v0-init" {
                                assert!(sw.zero_disconnect);
                                rolled_back = true;
                            }
                        }
                    }
                }
            }
        }
    })
    .await
    .expect("timed out waiting for rollback checkpoint_swapped");

    assert!(!saw_disconnect, "rollback must happen with zero disconnects");

    // Verify telemetry confirms active_onnx_version == "v0-init"
    let _ = recv_ui_event(&mut ui_rx, 10, |ev| {
        if ev.event != "telemetry" || ev.bot_id.as_deref() != Some(bot_id.as_str()) {
            return false;
        }
        serde_json::from_value::<TelemetryFrame>(ev.data.clone())
            .map(|f| f.active_onnx_version == "v0-init")
            .unwrap_or(false)
    })
    .await;

    // 12. Send Stop lifecycle command and confirm clean process termination with zero zombies
    let stop_resp: serde_json::Value = client
        .post(format!("{base_url}/api/bots/{bot_id}/command"))
        .json(&LifecycleCommand::Stop { graceful: true })
        .send()
        .await
        .expect("POST command Stop")
        .error_for_status()
        .expect("stop 200")
        .json()
        .await
        .expect("stop json");
    assert_eq!(stop_resp["ok"], true);

    // Wait briefly for runtime disconnect cleanup
    tokio::time::sleep(Duration::from_millis(250)).await;
    let bot_detail: serde_json::Value = client
        .get(format!("{base_url}/api/bots/{bot_id}"))
        .send()
        .await
        .expect("GET bot detail")
        .error_for_status()
        .expect("detail 200")
        .json()
        .await
        .expect("detail json");
    assert!(
        bot_detail["pid"].is_null(),
        "expected pid to be null after clean stop, got {:?}",
        bot_detail["pid"]
    );
    assert_eq!(bot_detail["connected"], false);

    // Verify telemetry history persisted in SQLite
    let history: Vec<TelemetryFrame> = client
        .get(format!("{base_url}/api/bots/{bot_id}/telemetry"))
        .send()
        .await
        .expect("GET telemetry history")
        .error_for_status()
        .expect("telemetry history 200")
        .json()
        .await
        .expect("telemetry history json");
    assert!(!history.is_empty(), "expected persisted telemetry history");

    // Clean shutdown
    state.supervisor.shutdown_all().await;
    server_handle.abort();
}

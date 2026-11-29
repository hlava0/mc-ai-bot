//! Async engine runtime, telemetry streaming, live knowledge/rule conditioning,
//! background continual RL training with zero-disconnect `.onnx` hot-swap,
//! and WebSocket IPC transport (`mc-bot-protocol`).

use crate::input::{HeadlessInputSink, InputBackend, OsInputAdapter};
use crate::knowledge::KnowledgeConditioner;
use crate::legitimacy::LegitimacyGuard;
use crate::llm_brain::{BotDirective, BrainContextSnapshot, LlmBrain, LlmResult};
use crate::mc_client::{
    classify_mc_item, LootCategory, McClientHandle, McControlCommand, OpenContainerState,
};
use crate::mind::MindStore;
use crate::motor::{HumanMotorController, MotorIntent};
use crate::onnx_runtime::{LivePolicyHandle, OnnxError, OnnxPolicyModel, PolicyWeights};
use crate::pathfinding::{ServerJoinSession, SpeedBridgeController};
use crate::perception::{
    look_angles, wrap_angle_deg, LegitObservation, OwnPlayerState, PerceptionPipeline, SceneEntity,
    Vec3,
};
use crate::replay::{compute_shaped_reward, PrioritizedReplayBuffer, Transition};
use crate::rl_trainer::ContinualRlTrainer;
use crate::simulator::{ArenaConfig, HeadlessArenaSim};
use futures_util::{SinkExt, StreamExt};
use mc_bot_protocol::{
    BotHello, BotLifecycleState, BotStateEvent, CheckpointSwapped, CombatRuleset, CommandAck,
    LifecycleCommand, ProtocolEnvelope, ProtocolPayload, TelemetryFrame, TrainingTrigger,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;
use tokio::sync::{mpsc, RwLock};
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{info, warn};

pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("ONNX error: {0}")]
    Onnx(#[from] OnnxError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Protocol JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("WebSocket error: {0}")]
    WebSocket(#[from] tokio_tungstenite::tungstenite::Error),
    #[error("Self-check failed: {0}")]
    SelfCheck(String),
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub bot_id: String,
    pub profile_name: String,
    pub manager_ws: Option<String>,
    pub data_dir: PathBuf,
    pub mc_version: String,
    pub combat_ruleset: CombatRuleset,
    pub server_host: String,
    pub server_port: u16,
    pub auth_username: String,
    pub simulation_mode: bool,
    pub checkpoint_path: Option<PathBuf>,
    pub tick_hz: u64,
    pub standalone_ticks: Option<u64>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            bot_id: "bot-local-1".to_string(),
            profile_name: "duelist-default".to_string(),
            manager_ws: None,
            data_dir: PathBuf::from("./data/bot-local-1"),
            mc_version: "1.21.4".to_string(),
            combat_ruleset: CombatRuleset::Era1_9Plus,
            server_host: "127.0.0.1".to_string(),
            server_port: 25565,
            auth_username: "LegitPlayer".to_string(),
            simulation_mode: true,
            checkpoint_path: None,
            tick_hz: 30,
            standalone_ticks: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfCheckReport {
    pub ok: bool,
    pub engine_version: String,
    pub onnx_roundtrip_ok: bool,
    pub sha256_verified: bool,
    pub hot_swap_latency_us: u64,
    pub legitimacy_compliant: bool,
    pub max_reach_blocks: f32,
    pub fov_degrees: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneSummary {
    pub bot_id: String,
    pub ruleset: CombatRuleset,
    pub ticks_executed: u64,
    pub kills: u32,
    pub deaths: u32,
    pub wins: u32,
    pub losses: u32,
    pub hit_accuracy_pct: f32,
    pub cumulative_reward: f32,
    pub replay_buffer_size: usize,
    pub active_onnx_version: String,
    pub active_onnx_path: String,
    pub legitimacy_compliant: bool,
}

enum InputDriver {
    Headless(HeadlessInputSink),
    Os(OsInputAdapter),
}

impl InputDriver {
    fn emit(&mut self, event: &crate::motor::MotorEvent) {
        match self {
            InputDriver::Headless(s) => s.emit(event),
            InputDriver::Os(o) => o.emit(event),
        }
    }
}

#[derive(Debug, Clone)]
enum ShulkerPhase {
    Approach,
    Opening { ticks_waited: u16 },
    Looting { container_id: i32, next_slot: i16, wait_ticks: u8 },
    Closing { container_id: i32, wait_ticks: u8 },
    Equipping { step: u8, wait_ticks: u8 },
}

#[derive(Debug, Clone)]
struct ShulkerGearTask {
    pos: [i32; 3],
    phase: ShulkerPhase,
}

enum BgTrainerEvent {
    Outbound(ProtocolPayload),
    PriorityUpdate {
        indices: Vec<usize>,
        td_errors: Vec<f32>,
    },
    ChatBrainResult(LlmResult),
}

pub struct BotEngineRunner {
    config: EngineConfig,
    state: BotLifecycleState,
    policy_handle: LivePolicyHandle,
    trainer: Arc<Mutex<ContinualRlTrainer>>,
    replay: PrioritizedReplayBuffer,
    knowledge: KnowledgeConditioner,
    guard: LegitimacyGuard,
    perception: PerceptionPipeline,
    motor: HumanMotorController,
    tactics: crate::tactics::DualEraTacticalPolicy,
    sim: HeadlessArenaSim,
    input: InputDriver,
    join_session: ServerJoinSession,
    mc_client: Option<Arc<McClientHandle>>,
    llm_brain: Arc<RwLock<LlmBrain>>,
    mind_store: MindStore,
    active_directive: BotDirective,
    sparring_authorized: bool,
    combat_threat_until_tick: u64,
    active_threat_tag: Option<String>,
    last_threat_callout_tick: u64,
    shulker_task: Option<ShulkerGearTask>,
    known_shulkers: Vec<[i32; 3]>,
    looted_shulkers: HashSet<[i32; 3]>,
    pending_outbound: Vec<ProtocolPayload>,
    pending_directives: VecDeque<BotDirective>,
    live_bridge: SpeedBridgeController,
    orbit_ticks: u32,
    last_obs: Option<LegitObservation>,
    last_tactic: String,
    last_rationale: String,
    last_rule_ids: Vec<String>,
    last_doc_ids: Vec<String>,
    episode_reward: f32,
    cumulative_reward: f32,
    tick_counter: u64,
}

impl BotEngineRunner {
    /// Initializes the bot engine, guaranteeing a real `.onnx` checkpoint exists on disk.
    pub fn new(config: EngineConfig) -> Result<Self, TransportError> {
        std::fs::create_dir_all(&config.data_dir)?;
        let ckpt_dir = config.data_dir.join("checkpoints");
        std::fs::create_dir_all(&ckpt_dir)?;

        let seed = fnv_seed(&config.bot_id);
        let init_path = ckpt_dir.join("v0-init.onnx");

        let initial_model = if let Some(pinned) = &config.checkpoint_path {
            let ver = pinned
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pinned")
                .to_string();
            OnnxPolicyModel::load_onnx(ver, pinned)?
        } else if init_path.exists() {
            match OnnxPolicyModel::load_onnx("v0-init", &init_path) {
                Ok(m) => m,
                Err(_) => {
                    let w = PolicyWeights::random_init(seed);
                    OnnxPolicyModel::save_onnx("v0-init", &init_path, &w)?
                }
            }
        } else {
            let w = PolicyWeights::random_init(seed);
            OnnxPolicyModel::save_onnx("v0-init", &init_path, &w)?
        };

        let initial_weights = initial_model.weights.clone();
        let policy_handle = LivePolicyHandle::new(initial_model);
        let trainer = Arc::new(Mutex::new(ContinualRlTrainer::new(&ckpt_dir, &initial_weights)));
        let replay = PrioritizedReplayBuffer::new(
            16_384,
            Some(config.data_dir.join("replay.jsonl")),
            seed.wrapping_add(1),
        );

        let sim = HeadlessArenaSim::new(ArenaConfig {
            ruleset: config.combat_ruleset,
            with_pillars: false,
            enable_crystal_hazards: true,
            enable_mlg_events: false,
            opponent_tag: "duelist-bot".to_string(),
            seed: seed.wrapping_add(2),
        });

        let input = if config.simulation_mode {
            InputDriver::Headless(HeadlessInputSink::new())
        } else {
            InputDriver::Os(OsInputAdapter::default())
        };

        let initial_state = if config.simulation_mode {
            BotLifecycleState::Playing
        } else {
            BotLifecycleState::Idle
        };

        let initial_directive = if config.simulation_mode {
            BotDirective::AutonomousPvp
        } else {
            BotDirective::StopHold
        };

        let mind_store = MindStore::load_or_init(
            &config.data_dir,
            &config.bot_id,
            &config.profile_name,
        )?;

        Ok(Self {
            config,
            state: initial_state,
            policy_handle,
            trainer,
            replay,
            knowledge: KnowledgeConditioner::new(),
            guard: LegitimacyGuard::new(),
            perception: PerceptionPipeline::default(),
            motor: HumanMotorController::new(seed.wrapping_add(3)),
            tactics: crate::tactics::DualEraTacticalPolicy::new(seed.wrapping_add(4)),
            sim,
            input,
            join_session: ServerJoinSession::default(),
            mc_client: None,
            llm_brain: Arc::new(RwLock::new(LlmBrain::from_env())),
            mind_store,
            active_directive: initial_directive,
            sparring_authorized: false,
            combat_threat_until_tick: 0,
            active_threat_tag: None,
            last_threat_callout_tick: 0,
            shulker_task: None,
            known_shulkers: Vec::new(),
            looted_shulkers: HashSet::new(),
            pending_outbound: Vec::new(),
            pending_directives: VecDeque::new(),
            live_bridge: SpeedBridgeController::default(),
            orbit_ticks: 0,
            last_obs: None,
            last_tactic: "initializing".to_string(),
            last_rationale: "Engine initialized; awaiting first tactical tick".to_string(),
            last_rule_ids: vec!["default-pvp".to_string()],
            last_doc_ids: Vec::new(),
            episode_reward: 0.0,
            cumulative_reward: 0.0,
            tick_counter: 0,
        })
    }

    fn sync_protected_names(&self) {
        if let Some(mc) = &self.mc_client {
            if self.sparring_authorized {
                mc.set_protected_names(Vec::new());
            } else {
                mc.set_protected_names(vec![self.mind_store.commander_name().to_string()]);
            }
        }
    }

    /// Performs an immediate runtime + ONNX roundtrip + hot-swap + legitimacy self-check (`--check-ready`).
    pub fn verify_self_check(data_dir: &Path) -> Result<SelfCheckReport, TransportError> {
        let check_dir = data_dir.join("self_check");
        std::fs::create_dir_all(&check_dir)?;
        let onnx_path = check_dir.join("self_check.onnx");

        let w1 = PolicyWeights::random_init(777);
        let saved = OnnxPolicyModel::save_onnx("v0-check", &onnx_path, &w1)?;
        let loaded = OnnxPolicyModel::load_onnx("v0-check", &onnx_path)?;

        let weights_match = saved.weights.flatten() == loaded.weights.flatten();
        let sha_match = saved.sha256 == loaded.sha256 && !saved.sha256.is_empty();
        if !weights_match || !sha_match {
            return Err(TransportError::SelfCheck(
                "ONNX weight or SHA-256 roundtrip mismatch".into(),
            ));
        }

        let handle = LivePolicyHandle::new(saved);
        let w2 = PolicyWeights::random_init(778);
        let next_model = OnnxPolicyModel::save_onnx("v1-check", &onnx_path, &w2)?;
        let (_, _, swap_latency_us) = handle.hot_swap(next_model);

        let guard = LegitimacyGuard::new();
        let att = guard.attestation();
        let report = guard.report();

        let _ = std::fs::remove_dir_all(&check_dir);

        Ok(SelfCheckReport {
            ok: report.compliant && att.packet_spoofing_disabled,
            engine_version: ENGINE_VERSION.to_string(),
            onnx_roundtrip_ok: weights_match,
            sha256_verified: sha_match,
            hot_swap_latency_us: swap_latency_us,
            legitimacy_compliant: report.compliant,
            max_reach_blocks: att.max_reach_blocks,
            fov_degrees: att.fov_degrees,
        })
    }

    pub fn policy_handle(&self) -> LivePolicyHandle {
        self.policy_handle.clone()
    }

    pub fn state(&self) -> BotLifecycleState {
        self.state
    }

    pub fn knowledge_mut(&mut self) -> &mut KnowledgeConditioner {
        &mut self.knowledge
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    /// Executes `ticks` headless simulation steps and returns summary metrics.
    pub fn run_standalone(&mut self, ticks: u64) -> StandaloneSummary {
        self.state = BotLifecycleState::Playing;
        let dt_ms = (1000 / self.config.tick_hz.clamp(1, 60)).max(10);
        for _ in 0..ticks {
            self.step_simulation_tick(dt_ms);
        }
        let model = self.policy_handle.current();
        StandaloneSummary {
            bot_id: self.config.bot_id.clone(),
            ruleset: self.sim.ruleset,
            ticks_executed: ticks,
            kills: self.sim.kills,
            deaths: self.sim.deaths,
            wins: self.sim.wins,
            losses: self.sim.losses,
            hit_accuracy_pct: self.sim.hit_accuracy_pct(),
            cumulative_reward: self.cumulative_reward,
            replay_buffer_size: self.replay.len(),
            active_onnx_version: model.version.clone(),
            active_onnx_path: model.path.to_string_lossy().into_owned(),
            legitimacy_compliant: self.guard.report().compliant,
        }
    }

    /// Runs the full async runtime loop, connecting to `--manager-ws` with automatic backoff reconnect.
    pub async fn run(&mut self) -> Result<(), TransportError> {
        let Some(ws_url) = self.config.manager_ws.clone() else {
            let ticks = self.config.standalone_ticks.unwrap_or(60);
            let summary = self.run_standalone(ticks);
            println!("{}", serde_json::to_string_pretty(&summary)?);
            return Ok(());
        };

        let mut backoff_ms = 500u64;
        loop {
            info!(bot_id = %self.config.bot_id, url = %ws_url, "connecting to bot-manager WS");
            match connect_async(&ws_url).await {
                Ok((ws_stream, _)) => {
                    backoff_ms = 500;
                    info!(bot_id = %self.config.bot_id, "connected to bot-manager WS");
                    let should_stop = self.run_connected_session(ws_stream).await?;
                    if should_stop {
                        info!(bot_id = %self.config.bot_id, "stopping bot-engine cleanly");
                        return Ok(());
                    }
                    warn!(bot_id = %self.config.bot_id, "WS session ended; reconnecting");
                }
                Err(err) => {
                    warn!(bot_id = %self.config.bot_id, error = %err, backoff_ms, "WS connect failed; retrying");
                }
            }
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            backoff_ms = (backoff_ms * 2).min(5_000);
        }
    }

    async fn run_connected_session<S>(&mut self, ws_stream: S) -> Result<bool, TransportError>
    where
        S: futures_util::Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
            + futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
            + Unpin,
    {
        let (mut ws_tx, mut ws_rx) = ws_stream.split();
        let (bg_tx, mut bg_rx) = mpsc::unbounded_channel::<BgTrainerEvent>();

        // Auto-connect to live Minecraft 26.2 server when not in simulation mode
        if !self.config.simulation_mode && self.mc_client.is_none() {
            self.mc_client = Some(Arc::new(McClientHandle::connect(
                self.config.server_host.clone(),
                self.config.server_port,
                self.config.auth_username.clone(),
            )));
            self.sync_protected_names();
            self.state = BotLifecycleState::Connecting;
        }

        // Immediately send BotHello, initial StateChanged, and SyncMind
        let hello = self.build_hello();
        self.send_envelope(&mut ws_tx, hello).await?;
        let state_evt = ProtocolPayload::StateChanged(BotStateEvent {
            state: self.state,
            reason: "Bot engine connected".to_string(),
            server_address: Some(format!("{}:{}", self.config.server_host, self.config.server_port)),
        });
        self.send_envelope(&mut ws_tx, state_evt).await?;
        self.send_envelope(
            &mut ws_tx,
            ProtocolPayload::SyncMind(self.mind_store.mind().clone()),
        )
        .await?;

        let tick_hz = self.config.tick_hz.clamp(1, 60);
        let dt_ms = (1000 / tick_hz).max(10);
        let telemetry_stride = (tick_hz / 8).max(1);
        let mut ticker = tokio::time::interval(Duration::from_millis(dt_ms));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut should_stop = false;

        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    // Advance server join / macro state machine if active
                    if matches!(
                        self.state,
                        BotLifecycleState::Connecting
                            | BotLifecycleState::InLobby
                            | BotLifecycleState::InQueue
                    ) || self.join_session.state == BotLifecycleState::Playing
                    {
                        let (new_st, maybe_cmd) = self.join_session.step(self.config.simulation_mode);
                        if let Some(cmd) = maybe_cmd {
                            self.input.emit(&crate::motor::MotorEvent::ChatCommand { text: cmd });
                        }
                        if let Some(st) = new_st {
                            if st != self.state {
                                self.state = st;
                                self.send_envelope(
                                    &mut ws_tx,
                                    ProtocolPayload::StateChanged(BotStateEvent {
                                        state: st,
                                        reason: format!("Server join session transitioned to {st:?}"),
                                        server_address: self.join_session.target_server.clone(),
                                    }),
                                ).await?;
                            }
                        }
                    }

                    // If live Minecraft TCP client entered Play state, transition to Playing
                    if let Some(mc) = &self.mc_client {
                        let in_play = mc.state.lock().map(|s| s.in_play).unwrap_or(false);
                        if in_play && self.state == BotLifecycleState::Connecting {
                            self.state = BotLifecycleState::Playing;
                            let _ = self.send_envelope(
                                &mut ws_tx,
                                ProtocolPayload::StateChanged(BotStateEvent {
                                    state: BotLifecycleState::Playing,
                                    reason: "Joined live Minecraft 26.2 server".to_string(),
                                    server_address: Some(format!("{}:{}", self.config.server_host, self.config.server_port)),
                                }),
                            ).await;
                        }
                    }

                    // Drain live Minecraft in-game chat and dispatch to fast Language Brain
                    if let Some(mc) = &self.mc_client {
                        let chat_msgs = mc.drain_incoming_chat();
                        for (sender, msg) in chat_msgs {
                            self.spawn_chat_brain(sender, msg, bg_tx.clone());
                        }
                    }

                    if self.state == BotLifecycleState::Playing {
                        if self.mc_client.is_some() {
                            self.step_live_mc_tick(dt_ms);
                            let pending: Vec<ProtocolPayload> = self.pending_outbound.drain(..).collect();
                            for payload in pending {
                                if self.send_envelope(&mut ws_tx, payload).await.is_err() {
                                    break;
                                }
                            }
                        } else {
                            self.step_simulation_tick(dt_ms);
                        }
                    } else {
                        self.tick_counter += 1;
                    }

                    if self.tick_counter % telemetry_stride == 0 {
                        let frame = self.build_telemetry_frame();
                        if self.send_envelope(&mut ws_tx, ProtocolPayload::Telemetry(frame)).await.is_err() {
                            break;
                        }
                    }
                }

                Some(bg_ev) = bg_rx.recv() => {
                    match bg_ev {
                        BgTrainerEvent::Outbound(payload) => {
                            if self.send_envelope(&mut ws_tx, payload).await.is_err() {
                                break;
                            }
                        }
                        BgTrainerEvent::PriorityUpdate { indices, td_errors } => {
                            self.replay.update_priorities(&indices, &td_errors);
                        }
                        BgTrainerEvent::ChatBrainResult(res) => {
                            let cur_pos = if let Some(mc) = &self.mc_client {
                                mc.state
                                    .lock()
                                    .map(|s| s.player.position.to_array())
                                    .unwrap_or_else(|_| self.sim.player.position.to_array())
                            } else {
                                self.sim.player.position.to_array()
                            };

                            if res.directive.is_some() {
                                self.mind_store.record_order(
                                    &res.sender,
                                    &res.user_message,
                                    &res.directive_label,
                                );
                            }
                            if let Some(fact) = res.remember_fact.clone() {
                                self.mind_store.remember_fact(fact);
                            }
                            if let Some(wp_name) = res.save_waypoint.clone() {
                                self.mind_store.set_waypoint(wp_name, cur_pos);
                            }

                            let actions_queue: Vec<BotDirective> = if !res.actions.is_empty() {
                                res.actions
                            } else {
                                res.directive.into_iter().collect()
                            };
                            if !actions_queue.is_empty() {
                                self.pending_directives.clear();
                                let mut iter = actions_queue.into_iter();
                                if let Some(first) = iter.next() {
                                    self.apply_chat_directive(first);
                                }
                                self.pending_directives.extend(iter);
                            }
                            self.sync_protected_names();

                            let styled_reply = self.mind_store.style_reply(&res.bot_reply);
                            self.mind_store.record_conversation(
                                &res.sender,
                                &res.user_message,
                                &styled_reply,
                            );
                            let _ = self.mind_store.save();

                            if let Some(mc) = &self.mc_client {
                                mc.send_chat(styled_reply.clone());
                            }
                            if self
                                .send_envelope(
                                    &mut ws_tx,
                                    ProtocolPayload::SyncMind(self.mind_store.mind().clone()),
                                )
                                .await
                                .is_err()
                            {
                                break;
                            }
                            let payload = ProtocolPayload::ChatReply {
                                sender: res.sender,
                                user_message: res.user_message,
                                bot_reply: styled_reply,
                                directive: res.directive_label,
                                latency_ms: res.latency_ms,
                                backend: res.backend,
                            };
                            if self.send_envelope(&mut ws_tx, payload).await.is_err() {
                                break;
                            }
                        }
                    }
                }

                incoming = ws_rx.next() => {
                    match incoming {
                        Some(Ok(Message::Text(text))) => {
                            match ProtocolEnvelope::from_json(text.as_str()) {
                                Ok(env) => {
                                    let (responses, stop_now) = self.handle_inbound(env, &bg_tx);
                                    for resp in responses {
                                        if self.send_envelope(&mut ws_tx, resp).await.is_err() {
                                            return Ok(should_stop);
                                        }
                                    }
                                    if stop_now {
                                        should_stop = true;
                                        let _ = ws_tx.close().await;
                                        break;
                                    }
                                }
                                Err(e) => {
                                    warn!(error = %e, "ignoring malformed protocol envelope");
                                }
                            }
                        }
                        Some(Ok(Message::Ping(data))) => {
                            let _ = ws_tx.send(Message::Pong(data)).await;
                        }
                        Some(Ok(Message::Close(_))) | None => {
                            break;
                        }
                        Some(Err(e)) => {
                            warn!(error = %e, "WS receive error");
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(should_stop)
    }

    async fn send_envelope<S>(&self, ws_tx: &mut S, payload: ProtocolPayload) -> Result<(), TransportError>
    where
        S: futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
    {
        let env = ProtocolEnvelope::new(&self.config.bot_id, payload);
        let json = env.to_json()?;
        ws_tx.send(Message::Text(json.into())).await?;
        Ok(())
    }

    fn build_hello(&self) -> ProtocolPayload {
        let model = self.policy_handle.current();
        ProtocolPayload::Hello(BotHello {
            profile_name: self.config.profile_name.clone(),
            engine_version: ENGINE_VERSION.to_string(),
            mc_version: self.config.mc_version.clone(),
            combat_ruleset: self.sim.ruleset,
            active_checkpoint: model.version.clone(),
            simulation_mode: self.config.simulation_mode,
            legitimacy: self.guard.attestation(),
        })
    }

    fn handle_inbound(
        &mut self,
        env: ProtocolEnvelope,
        bg_tx: &mpsc::UnboundedSender<BgTrainerEvent>,
    ) -> (Vec<ProtocolPayload>, bool) {
        let mut out = Vec::new();
        let mut stop_now = false;
        let cmd_id = env.message_id;

        match env.payload {
            ProtocolPayload::Ping { nonce } => {
                out.push(ProtocolPayload::Pong { nonce });
            }

            ProtocolPayload::LifecycleCommand(cmd) => match cmd {
                LifecycleCommand::Start {
                    server_address,
                    simulation_mode,
                } => {
                    self.config.simulation_mode = simulation_mode;
                    if let Some(addr) = &server_address {
                        if let Some((h, p)) = addr.split_once(':') {
                            self.config.server_host = h.to_string();
                            if let Ok(port) = p.parse::<u16>() {
                                self.config.server_port = port;
                            }
                        } else {
                            self.config.server_host = addr.clone();
                        }
                    }
                    self.state = if simulation_mode {
                        self.mc_client = None;
                        self.active_directive = BotDirective::AutonomousPvp;
                        BotLifecycleState::Playing
                    } else {
                        self.sparring_authorized = false;
                        self.active_directive = BotDirective::StopHold;
                        self.mc_client = Some(Arc::new(McClientHandle::connect(
                            self.config.server_host.clone(),
                            self.config.server_port,
                            self.config.auth_username.clone(),
                        )));
                        self.sync_protected_names();
                        BotLifecycleState::Connecting
                    };
                    out.push(ProtocolPayload::CommandAck(CommandAck {
                        command_id: cmd_id,
                        ok: true,
                        message: format!("Started bot in {:?} mode", self.state),
                    }));
                    out.push(ProtocolPayload::StateChanged(BotStateEvent {
                        state: self.state,
                        reason: "Lifecycle Start command executed".to_string(),
                        server_address,
                    }));
                }

                LifecycleCommand::Pause { reason } => {
                    self.state = BotLifecycleState::Paused;
                    for ev in self.motor.release_all_keys() {
                        self.input.emit(&ev);
                    }
                    let msg = reason.unwrap_or_else(|| "Paused by manager".to_string());
                    out.push(ProtocolPayload::CommandAck(CommandAck {
                        command_id: cmd_id,
                        ok: true,
                        message: msg.clone(),
                    }));
                    out.push(ProtocolPayload::StateChanged(BotStateEvent {
                        state: BotLifecycleState::Paused,
                        reason: msg,
                        server_address: None,
                    }));
                }

                LifecycleCommand::Stop { graceful } => {
                    self.state = BotLifecycleState::Stopping;
                    self.mc_client = None;
                    for ev in self.motor.release_all_keys() {
                        self.input.emit(&ev);
                    }
                    out.push(ProtocolPayload::CommandAck(CommandAck {
                        command_id: cmd_id,
                        ok: true,
                        message: format!("Stopping bot (graceful={graceful})"),
                    }));
                    out.push(ProtocolPayload::StateChanged(BotStateEvent {
                        state: BotLifecycleState::Stopping,
                        reason: format!("Lifecycle Stop command (graceful={graceful})"),
                        server_address: None,
                    }));
                    stop_now = true;
                }

                LifecycleCommand::JoinServer {
                    host,
                    port,
                    mc_version,
                    auth_username,
                    ruleset,
                } => {
                    self.config.server_host = host.clone();
                    self.config.server_port = port;
                    self.config.mc_version = mc_version.clone();
                    self.config.auth_username = auth_username.clone();
                    self.config.combat_ruleset = ruleset;
                    self.sim.ruleset = ruleset;
                    self.join_session.begin_join(
                        &host,
                        port,
                        &mc_version,
                        &auth_username,
                        Vec::new(),
                    );
                    if !self.config.simulation_mode {
                        self.sparring_authorized = false;
                        self.mc_client = Some(Arc::new(McClientHandle::connect(
                            host.clone(),
                            port,
                            auth_username.clone(),
                        )));
                        self.sync_protected_names();
                    }
                    self.state = BotLifecycleState::Connecting;
                    let addr = format!("{host}:{port}");
                    out.push(ProtocolPayload::CommandAck(CommandAck {
                        command_id: cmd_id,
                        ok: true,
                        message: format!("Joining {addr} ({mc_version}, {ruleset:?})"),
                    }));
                    out.push(ProtocolPayload::StateChanged(BotStateEvent {
                        state: BotLifecycleState::Connecting,
                        reason: format!("Connecting to {addr}"),
                        server_address: Some(addr),
                    }));
                }

                LifecycleCommand::RunMacro {
                    macro_name,
                    commands,
                    delay_ms,
                } => {
                    self.join_session.queue_macro(commands, delay_ms);
                    out.push(ProtocolPayload::CommandAck(CommandAck {
                        command_id: cmd_id,
                        ok: true,
                        message: format!("Queued macro '{macro_name}'"),
                    }));
                    out.push(ProtocolPayload::StateChanged(BotStateEvent {
                        state: self.state,
                        reason: format!("Executing macro '{macro_name}'"),
                        server_address: self.join_session.target_server.clone(),
                    }));
                }
            },

            ProtocolPayload::InjectKnowledge(injection) => {
                let doc_id = injection.doc_id.clone();
                let chunk_count = injection.chunks.len();
                self.knowledge.inject_knowledge(injection);
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: format!("Injected knowledge doc '{doc_id}' ({chunk_count} chunks)"),
                }));
            }

            ProtocolPayload::InjectTacticalRules(rules) => {
                let ruleset_id = rules.ruleset_id.clone();
                self.knowledge.update_tactical_rules(rules);
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: format!("Applied tactical ruleset '{ruleset_id}' live"),
                }));
            }

            ProtocolPayload::TriggerTraining(trigger) => {
                let job_id = trigger.job_id.clone();
                self.spawn_background_training(trigger, bg_tx.clone());
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: format!("Queued background continual RL training job '{job_id}'"),
                }));
            }

            ProtocolPayload::PromoteCheckpoint(promo) => {
                match OnnxPolicyModel::load_onnx(&promo.version, &promo.onnx_path) {
                    Ok(model) => {
                        let (prev_ver, active_ver, latency_us) = self.policy_handle.hot_swap(model);
                        out.push(ProtocolPayload::CheckpointSwapped(CheckpointSwapped {
                            previous_version: prev_ver,
                            active_version: active_ver.clone(),
                            onnx_path: promo.onnx_path,
                            swap_latency_us: latency_us,
                            zero_disconnect: true,
                        }));
                        out.push(ProtocolPayload::CommandAck(CommandAck {
                            command_id: cmd_id,
                            ok: true,
                            message: format!(
                                "Promoted checkpoint '{active_ver}' in {latency_us}us (rollback={})",
                                promo.rollback
                            ),
                        }));
                    }
                    Err(e) => {
                        out.push(ProtocolPayload::CommandAck(CommandAck {
                            command_id: cmd_id,
                            ok: false,
                            message: format!("Checkpoint promotion failed: {e}"),
                        }));
                    }
                }
            }

            ProtocolPayload::ChatDirective { sender, message } => {
                self.spawn_chat_brain(sender.clone(), message.clone(), bg_tx.clone());
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: format!("Interpreting chat directive from '{sender}'"),
                }));
            }

            ProtocolPayload::LlmConfigUpdate(cfg) => {
                let model_label = format!("{}:{}", cfg.provider, cfg.model);
                let brain = self.llm_brain.clone();
                tokio::spawn(async move {
                    let mut guard = brain.write().await;
                    guard.update_config(cfg);
                });
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: format!("Updated fast Language AI config ({model_label})"),
                }));
            }

            ProtocolPayload::UpdateMind(new_mind) => {
                self.mind_store.replace_mind(new_mind);
                let _ = self.mind_store.save();
                self.sync_protected_names();
                out.push(ProtocolPayload::SyncMind(self.mind_store.mind().clone()));
                out.push(ProtocolPayload::CommandAck(CommandAck {
                    command_id: cmd_id,
                    ok: true,
                    message: "Updated bot mind & persona".to_string(),
                }));
            }

            _ => {}
        }

        (out, stop_now)
    }

    fn spawn_background_training(
        &mut self,
        trigger: TrainingTrigger,
        bg_tx: mpsc::UnboundedSender<BgTrainerEvent>,
    ) {
        let base_weights = self.policy_handle.current().weights.clone();
        let batch_size = trigger.batch_size.max(8);
        let (indices, transitions, is_weights) = self.replay.sample_prioritized(batch_size, 0.4);
        let trainer_arc = self.trainer.clone();
        let policy_handle = self.policy_handle.clone();

        tokio::task::spawn_blocking(move || {
            let mut trainer = trainer_arc.lock().expect("trainer mutex poisoned");
            let res = trainer.train_job(
                &trigger,
                &base_weights,
                &transitions,
                &is_weights,
                |progress| {
                    let _ = bg_tx.send(BgTrainerEvent::Outbound(ProtocolPayload::TrainingProgress(
                        progress,
                    )));
                },
            );

            match res {
                Ok((new_model, ckpt_info, td_errors)) => {
                    if !indices.is_empty() {
                        let _ = bg_tx.send(BgTrainerEvent::PriorityUpdate { indices, td_errors });
                    }
                    if trigger.auto_promote {
                        let (prev_ver, active_ver, latency_us) = policy_handle.hot_swap(new_model);
                        let _ = bg_tx.send(BgTrainerEvent::Outbound(
                            ProtocolPayload::CheckpointSwapped(CheckpointSwapped {
                                previous_version: prev_ver,
                                active_version: active_ver,
                                onnx_path: ckpt_info.onnx_path,
                                swap_latency_us: latency_us,
                                zero_disconnect: true,
                            }),
                        ));
                    }
                }
                Err(e) => {
                    let _ = bg_tx.send(BgTrainerEvent::Outbound(ProtocolPayload::TrainingProgress(
                        mc_bot_protocol::TrainingProgress {
                            job_id: trigger.job_id,
                            algorithm: trigger.algorithm,
                            epoch: 0,
                            total_epochs: trigger.epochs,
                            policy_loss: 0.0,
                            value_loss: 0.0,
                            kl_divergence: 0.0,
                            ewc_penalty: 0.0,
                            mean_episode_reward: 0.0,
                            completed: true,
                            produced_checkpoint: None,
                            error: Some(e.to_string()),
                        },
                    )));
                }
            }
        });
    }

    fn spawn_chat_brain(
        &self,
        sender: String,
        message: String,
        bg_tx: mpsc::UnboundedSender<BgTrainerEvent>,
    ) {
        let mut nearby_players = Vec::new();
        let (bot_pos, bot_hp) = if let Some(mc) = &self.mc_client {
            if let Ok(live) = mc.state.lock() {
                let p = live.player.position;
                for ent in live.entities.values() {
                    let d = p.distance(ent.position);
                    nearby_players.push((ent.tag.clone(), ent.position.to_array(), d));
                }
                (p.to_array(), live.player.hp)
            } else {
                (self.sim.player.position.to_array(), self.sim.player.hp)
            }
        } else {
            let p = self.sim.player.position;
            let d = p.distance(self.sim.opponent.position);
            nearby_players.push((
                self.sim.opponent.tag.clone(),
                self.sim.opponent.position.to_array(),
                d,
            ));
            (p.to_array(), self.sim.player.hp)
        };

        let (nearby_shulkers, inv_summary) = if let Some(mc) = &self.mc_client {
            (mc.known_shulkers(), mc.inventory_summary())
        } else {
            (self.known_shulkers.clone(), String::new())
        };
        let ctx = BrainContextSnapshot::build_with_mind(
            &sender,
            bot_pos,
            bot_hp,
            self.sim.ruleset,
            nearby_players,
            &self.knowledge,
            self.mind_store.mind(),
        )
        .with_live_world(nearby_shulkers, inv_summary);
        let brain = self.llm_brain.clone();
        tokio::spawn(async move {
            let guard = brain.read().await;
            let res = guard.interpret(&message, &ctx).await;
            let _ = bg_tx.send(BgTrainerEvent::ChatBrainResult(res));
        });
    }

    fn apply_chat_directive(&mut self, dir: BotDirective) {
        match dir {
            BotDirective::SwitchRuleset { ruleset } => {
                self.config.combat_ruleset = ruleset;
                self.sim.ruleset = ruleset;
            }
            BotDirective::FightPlayer {
                target_name,
                preferred_tactic,
            } => {
                self.sparring_authorized = match &target_name {
                    Some(name) => self.mind_store.is_commander(name),
                    None => true,
                };
                self.active_directive = BotDirective::FightPlayer {
                    target_name,
                    preferred_tactic,
                };
            }
            BotDirective::StopHold => {
                self.sparring_authorized = false;
                self.active_threat_tag = None;
                self.shulker_task = None;
                self.pending_directives.clear();
                self.active_directive = BotDirective::StopHold;
                for ev in self.motor.release_all_keys() {
                    self.input.emit(&ev);
                    if let Some(mc) = &self.mc_client {
                        mc.emit_motor(ev);
                    }
                }
            }
            BotDirective::GearUpShulker => {
                self.sparring_authorized = false;
                self.shulker_task = None;
                self.looted_shulkers.clear();
                self.active_directive = BotDirective::GearUpShulker;
            }
            other => {
                self.sparring_authorized = false;
                self.active_directive = other;
            }
        }
    }

    /// Executes one legitimate 30 Hz perception -> directive/policy -> human motor tick against the live Minecraft server.
    fn step_live_mc_tick(&mut self, dt_ms: u64) {
        self.tick_counter += 1;
        let Some(mc) = self.mc_client.clone() else {
            return;
        };

        let (player, raw_entities, own_entity_id, open_container, player_inventory) = {
            let Ok(live) = mc.state.lock() else {
                return;
            };
            if !live.in_play {
                return;
            }
            let ents: Vec<_> = live.entities.values().cloned().collect();
            (
                live.player.clone(),
                ents,
                live.own_entity_id,
                live.open_container.clone(),
                live.player_inventory.clone(),
            )
        };

        self.sim.player.position = player.position;
        self.sim.player.yaw_deg = player.yaw_deg;
        self.sim.player.pitch_deg = player.pitch_deg;
        self.sim.player.hp = player.hp;
        self.sim.player.hunger = player.hunger;

        // 1. React to live damage events (self-defense & leader protection)
        for dmg in mc.drain_damage_events() {
            let hit_us = Some(dmg.victim_eid) == own_entity_id;
            let hit_leader = dmg
                .victim_name
                .as_deref()
                .map(|n| self.mind_store.is_commander(n))
                .unwrap_or(false);
            if hit_us || hit_leader {
                if let Some(attacker) = dmg.attacker_name {
                    if !self.mind_store.is_commander(&attacker) {
                        let protecting_leader = !hit_us && hit_leader;
                        self.mind_store.record_aggression(&attacker, protecting_leader);
                        let _ = self.mind_store.save();
                        self.pending_outbound
                            .push(ProtocolPayload::SyncMind(self.mind_store.mind().clone()));

                        let same_threat = self.active_threat_tag.as_deref() == Some(attacker.as_str());
                        if !same_threat || self.tick_counter.saturating_sub(self.last_threat_callout_tick) > 150 {
                            self.last_threat_callout_tick = self.tick_counter;
                            let victim_label = if protecting_leader {
                                self.mind_store.commander_name().to_string()
                            } else {
                                "me".to_string()
                            };
                            mc.send_chat(format!("{attacker} attacked {victim_label}! Engaging!"));
                        }

                        self.active_threat_tag = Some(attacker.clone());
                        self.combat_threat_until_tick = self.tick_counter + 750;
                        self.sparring_authorized = false;
                        self.sync_protected_names();
                        self.shulker_task = None;
                        self.active_directive = BotDirective::DefendTarget {
                            threat_name: attacker,
                            protecting_leader,
                        };
                    }
                }
            }
        }

        // 2. Sync known chunk/block-entity Shulkers & react to newly placed Shulker Boxes within 6.5 blocks when not in combat
        for pos in mc.known_shulkers() {
            if !self.known_shulkers.contains(&pos) {
                self.known_shulkers.push(pos);
            }
        }
        for pos in mc.drain_detected_shulkers() {
            if !self.known_shulkers.contains(&pos) {
                self.known_shulkers.push(pos);
            }
            let center = Vec3::new(pos[0] as f32 + 0.5, pos[1] as f32 + 0.5, pos[2] as f32 + 0.5);
            let dist = player.position.distance(center);
            if dist <= 6.5
                && !self.looted_shulkers.contains(&pos)
                && self.shulker_task.is_none()
                && !matches!(
                    self.active_directive,
                    BotDirective::DefendTarget { .. } | BotDirective::FightPlayer { .. }
                )
            {
                self.shulker_task = Some(ShulkerGearTask {
                    pos,
                    phase: ShulkerPhase::Approach,
                });
                self.active_directive = BotDirective::GearUpShulker;
            }
        }

        let find_entity = |name_opt: &Option<String>| -> Option<&SceneEntity> {
            if let Some(name) = name_opt {
                let lower = name.to_lowercase();
                if let Some(exact) = raw_entities.iter().find(|e| e.tag.to_lowercase() == lower) {
                    return Some(exact);
                }
            }
            raw_entities.iter().min_by(|a, b| {
                let da = player.position.distance(a.position);
                let db = player.position.distance(b.position);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
        };

        let eye = player.eye_position();
        let mut intent = MotorIntent::default();
        let mut tactic_label = self.active_directive.short_label();
        let mut rationale_text = format!("Executing chat directive: {tactic_label}");

        let directive = self.active_directive.clone();
        match directive {
            BotDirective::StopHold => {
                if let Some(target) = find_entity(&None) {
                    let dist = player.position.distance(target.position);
                    if dist <= 12.0 {
                        let (yaw, pitch) = look_angles(
                            eye,
                            Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                        );
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        intent.target_id = Some(target.id.clone());
                    }
                }
            }
            BotDirective::FollowPlayer {
                target_name,
                distance,
            } => {
                if let Some(target) = find_entity(&target_name) {
                    let dist = player.position.distance(target.position);
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.target_id = Some(target.id.clone());
                    if dist > distance {
                        intent.move_w = true;
                        intent.sprint = dist > distance + 2.0;
                    }
                    rationale_text = format!(
                        "Following {} (dist={:.1}m, target={:.1}m)",
                        target.tag, dist, distance
                    );
                } else {
                    rationale_text = "Follow active: waiting for target player in range".to_string();
                }
            }
            BotDirective::LookAtPlayer { target_name } => {
                if let Some(target) = find_entity(&target_name) {
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.target_id = Some(target.id.clone());
                }
            }
            BotDirective::OrbitPlayer {
                target_name,
                radius,
            } => {
                self.orbit_ticks = self.orbit_ticks.wrapping_add(1);
                if let Some(target) = find_entity(&target_name) {
                    let dist = player.position.distance(target.position);
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.target_id = Some(target.id.clone());
                    intent.move_a = (self.orbit_ticks / 45) % 2 == 0;
                    intent.move_d = !intent.move_a;
                    intent.move_w = dist > radius + 0.6;
                    intent.move_s = dist < radius - 0.6;
                }
            }
            BotDirective::GoTo { x, y, z } => {
                let goal = Vec3::new(x, y, z);
                let dx = goal.x - player.position.x;
                let dz = goal.z - player.position.z;
                let horiz = (dx * dx + dz * dz).sqrt();
                if horiz <= 1.2 {
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = format!("Arrived at ({x:.1}, {y:.1}, {z:.1})");
                } else {
                    let (yaw, pitch) = look_angles(eye, Vec3::new(goal.x, goal.y + 1.4, goal.z));
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.move_w = true;
                    intent.sprint = horiz > 3.5;
                }
            }
            BotDirective::GuardPosition { x, y, z, radius } => {
                let anchor = Vec3::new(x, y, z);
                let dx = anchor.x - player.position.x;
                let dz = anchor.z - player.position.z;
                let horiz = (dx * dx + dz * dz).sqrt();
                if horiz > radius {
                    let (yaw, pitch) = look_angles(eye, Vec3::new(anchor.x, anchor.y + 1.4, anchor.z));
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.move_w = true;
                } else if let Some(target) = find_entity(&None) {
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                }
            }
            BotDirective::Retreat { .. } => {
                if let Some(target) = find_entity(&None) {
                    let (yaw, _) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(wrap_angle_deg(yaw + 180.0));
                    intent.target_pitch_deg = Some(0.0);
                }
                intent.move_w = true;
                intent.sprint = true;
            }
            BotDirective::Jump { remaining_jumps } => {
                intent.jump = self.tick_counter % 14 == 0;
                if self.tick_counter % 14 == 0 {
                    if remaining_jumps <= 1 {
                        self.active_directive = BotDirective::StopHold;
                    } else {
                        self.active_directive = BotDirective::Jump {
                            remaining_jumps: remaining_jumps - 1,
                        };
                    }
                }
            }
            BotDirective::Crouch { enabled } => {
                intent.sneak = enabled;
            }
            BotDirective::HotbarSelect { slot } => {
                intent.desired_slot = Some(slot);
                self.active_directive = BotDirective::StopHold;
            }
            BotDirective::UseItem { slot, right_click } => {
                intent.desired_slot = slot;
                intent.want_rmb = right_click;
                self.active_directive = BotDirective::StopHold;
            }
            BotDirective::SpeedBridge { ticks_remaining } => {
                if let Some((b_intent, note)) =
                    self.live_bridge
                        .compute_intent(&player, &self.sim.voxels, player.yaw_deg)
                {
                    intent = b_intent;
                    rationale_text = note;
                }
                if ticks_remaining <= 1 {
                    self.active_directive = BotDirective::StopHold;
                } else {
                    self.active_directive = BotDirective::SpeedBridge {
                        ticks_remaining: ticks_remaining - 1,
                    };
                }
            }
            BotDirective::FightPlayer { .. } | BotDirective::AutonomousPvp => {
                let (target_name, preferred_tactic) = match directive {
                    BotDirective::FightPlayer {
                        target_name,
                        preferred_tactic,
                    } => (target_name, preferred_tactic),
                    _ => (None, None),
                };

                // CRITICAL LEADER PROTECTION: never target commander unless sparring_authorized
                let allowed_entities: Vec<_> = if self.sparring_authorized {
                    raw_entities.clone()
                } else {
                    raw_entities
                        .iter()
                        .filter(|e| !self.mind_store.is_commander(&e.tag))
                        .cloned()
                        .collect()
                };

                let filtered_entities: Vec<_> = if let Some(ref nm) = target_name {
                    let lower = nm.to_lowercase();
                    let matches: Vec<_> = allowed_entities
                        .iter()
                        .filter(|e| e.tag.to_lowercase() == lower)
                        .cloned()
                        .collect();
                    if matches.is_empty() {
                        allowed_entities
                    } else {
                        matches
                    }
                } else {
                    allowed_entities
                };

                let (c_intent, c_tactic, c_rationale) =
                    self.run_live_combat_policy(&player, &filtered_entities, preferred_tactic);
                intent = c_intent;
                tactic_label = c_tactic;
                rationale_text = c_rationale;
            }
            BotDirective::DefendTarget {
                threat_name,
                protecting_leader,
            } => {
                let threat_lower = threat_name.to_lowercase();
                let threat_entities: Vec<_> = raw_entities
                    .iter()
                    .filter(|e| {
                        e.tag.to_lowercase() == threat_lower && !self.mind_store.is_commander(&e.tag)
                    })
                    .cloned()
                    .collect();

                if threat_entities.is_empty() || self.tick_counter > self.combat_threat_until_tick {
                    self.active_threat_tag = None;
                    self.active_directive = BotDirective::StopHold;
                    mc.send_chat("Threat neutralized. Returning to standby.".to_string());
                    rationale_text = "Threat neutralized; returning to standby".to_string();
                } else {
                    let (c_intent, c_tactic, c_rationale) =
                        self.run_live_combat_policy(&player, &threat_entities, None);
                    intent = c_intent;
                    tactic_label = c_tactic;
                    let role = if protecting_leader {
                        self.mind_store.commander_name()
                    } else {
                        "self"
                    };
                    rationale_text = format!("Defending {role} vs {threat_name}: {c_rationale}");
                }
            }
            BotDirective::GearUpShulker => {
                self.step_shulker_gear_up(
                    &player,
                    &open_container,
                    &player_inventory,
                    &mc,
                    &mut intent,
                    &mut rationale_text,
                );
            }
            BotDirective::SwitchRuleset { ruleset } => {
                self.config.combat_ruleset = ruleset;
                self.sim.ruleset = ruleset;
                self.active_directive = BotDirective::StopHold;
            }
        }

        self.motor.submit_intent(intent, &mut self.guard);
        let motor_events = self
            .motor
            .step(dt_ms, player.yaw_deg, player.pitch_deg, &mut self.guard);
        for ev in &motor_events {
            self.input.emit(ev);
            mc.emit_motor(ev.clone());
        }

        self.last_tactic = tactic_label;
        self.last_rationale = rationale_text;

        if matches!(self.active_directive, BotDirective::StopHold) {
            if let Some(next_dir) = self.pending_directives.pop_front() {
                self.apply_chat_directive(next_dir);
            }
        }
    }

    fn run_live_combat_policy(
        &mut self,
        player: &OwnPlayerState,
        filtered_entities: &[SceneEntity],
        preferred_tactic: Option<String>,
    ) -> (MotorIntent, String, String) {
        let first_tag = filtered_entities.first().map(|e| e.tag.as_str());
        let mut kctx = self.knowledge.query_context(
            self.sim.ruleset,
            player.hp,
            first_tag,
            false,
            filtered_entities
                .first()
                .map(|e| player.position.distance(e.position)),
        );
        if let Some(t) = preferred_tactic {
            kctx.preferred_tactic_hint = Some(t);
        }
        let obs = self.perception.observe(
            player,
            filtered_entities,
            &self.sim.voxels,
            self.sim.ruleset,
            &kctx.conditioning_vec,
            &mut self.guard,
        );
        let decision = self.tactics.decide(
            &obs,
            &self.sim.voxels,
            &self.policy_handle,
            &self.knowledge,
            &kctx,
            &mut self.guard,
            false,
        );
        self.last_rule_ids = decision.active_rule_ids;
        self.last_doc_ids = decision.active_knowledge_doc_ids;
        self.last_obs = Some(obs);
        (
            decision.motor_intent,
            decision.action.name().to_string(),
            decision.rationale,
        )
    }

    fn step_shulker_gear_up(
        &mut self,
        player: &OwnPlayerState,
        open_container: &Option<OpenContainerState>,
        player_inventory: &HashMap<u16, (i32, i32)>,
        mc: &McClientHandle,
        intent: &mut MotorIntent,
        rationale_text: &mut String,
    ) {
        if self.shulker_task.is_none() {
            let nearest = self
                .known_shulkers
                .iter()
                .filter_map(|&pos| {
                    let center = Vec3::new(pos[0] as f32 + 0.5, pos[1] as f32 + 0.5, pos[2] as f32 + 0.5);
                    let d = player.position.distance(center);
                    if d <= 24.0 {
                        let unlooted_bonus = if self.looted_shulkers.contains(&pos) { 100.0 } else { 0.0 };
                        Some((pos, d + unlooted_bonus))
                    } else {
                        None
                    }
                })
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(p, _)| p);

            if let Some(pos) = nearest {
                self.shulker_task = Some(ShulkerGearTask {
                    pos,
                    phase: ShulkerPhase::Approach,
                });
            } else {
                mc.send_chat("No shulker box detected nearby.".to_string());
                self.active_directive = BotDirective::StopHold;
                *rationale_text = "No shulker box detected nearby".to_string();
                return;
            }
        }

        let Some(mut task) = self.shulker_task.take() else {
            return;
        };
        let eye = player.eye_position();
        let center = Vec3::new(
            task.pos[0] as f32 + 0.5,
            task.pos[1] as f32 + 0.5,
            task.pos[2] as f32 + 0.5,
        );
        let (yaw, pitch) = look_angles(eye, center);
        intent.target_yaw_deg = Some(yaw);
        intent.target_pitch_deg = Some(pitch);

        let mut keep_task = true;
        match task.phase {
            ShulkerPhase::Approach => {
                let dist = eye.distance(center);
                if dist > 3.0 {
                    intent.move_w = true;
                    intent.sprint = dist > 4.5;
                    *rationale_text = format!(
                        "Approaching shulker at ({}, {}, {}) (dist={dist:.1}m)",
                        task.pos[0], task.pos[1], task.pos[2]
                    );
                } else {
                    mc.send_control(McControlCommand::OpenBlock {
                        x: task.pos[0],
                        y: task.pos[1],
                        z: task.pos[2],
                    });
                    task.phase = ShulkerPhase::Opening { ticks_waited: 0 };
                    *rationale_text = "Opening shulker box".to_string();
                }
            }
            ShulkerPhase::Opening { ticks_waited } => {
                if let Some(oc) = open_container.as_ref().filter(|c| c.container_id != 0) {
                    task.phase = ShulkerPhase::Looting {
                        container_id: oc.container_id,
                        next_slot: 0,
                        wait_ticks: 0,
                    };
                    *rationale_text = "Looting shulker contents".to_string();
                } else if ticks_waited >= 25 {
                    mc.send_chat("Could not open shulker box.".to_string());
                    self.active_directive = BotDirective::StopHold;
                    *rationale_text = "Timed out opening shulker box".to_string();
                    keep_task = false;
                } else {
                    task.phase = ShulkerPhase::Opening {
                        ticks_waited: ticks_waited + 1,
                    };
                }
            }
            ShulkerPhase::Looting {
                container_id,
                mut next_slot,
                wait_ticks,
            } => {
                if wait_ticks % 2 == 0 {
                    if next_slot < 27 {
                        let state_id = open_container
                            .as_ref()
                            .filter(|c| c.container_id == container_id)
                            .map(|c| c.state_id)
                            .unwrap_or(0);
                        mc.send_control(McControlCommand::QuickMoveSlot {
                            container_id,
                            state_id,
                            slot: next_slot,
                        });
                        next_slot += 1;
                    }
                    if next_slot >= 27 {
                        task.phase = ShulkerPhase::Closing {
                            container_id,
                            wait_ticks: 0,
                        };
                    } else {
                        task.phase = ShulkerPhase::Looting {
                            container_id,
                            next_slot,
                            wait_ticks: wait_ticks.wrapping_add(1),
                        };
                    }
                } else {
                    task.phase = ShulkerPhase::Looting {
                        container_id,
                        next_slot,
                        wait_ticks: wait_ticks.wrapping_add(1),
                    };
                }
                *rationale_text = format!("Looting shulker slot {next_slot}/27");
            }
            ShulkerPhase::Closing {
                container_id,
                wait_ticks,
            } => {
                if wait_ticks == 0 {
                    mc.send_control(McControlCommand::CloseContainer { container_id });
                }
                if wait_ticks >= 2 {
                    task.phase = ShulkerPhase::Equipping {
                        step: 0,
                        wait_ticks: 0,
                    };
                } else {
                    task.phase = ShulkerPhase::Closing {
                        container_id,
                        wait_ticks: wait_ticks + 1,
                    };
                }
                *rationale_text = "Closing shulker box".to_string();
            }
            ShulkerPhase::Equipping { step, wait_ticks } => {
                if wait_ticks % 2 == 0 {
                    match step {
                        0..=3 => {
                            let armor_slot = 5 + step as u16;
                            let current_tier = player_inventory
                                .get(&armor_slot)
                                .map(|&(id, _)| match classify_mc_item(id) {
                                    LootCategory::Armor(sk, t) if sk == step => t,
                                    _ => 0,
                                })
                                .unwrap_or(0);
                            let best = (9u16..45)
                                .filter_map(|s| {
                                    let &(id, _) = player_inventory.get(&s)?;
                                    match classify_mc_item(id) {
                                        LootCategory::Armor(sk, t) if sk == step && t > current_tier => {
                                            Some((s, t))
                                        }
                                        _ => None,
                                    }
                                })
                                .max_by_key(|&(_, t)| t);
                            if let Some((best_slot, _)) = best {
                                mc.send_control(McControlCommand::QuickMoveSlot {
                                    container_id: 0,
                                    state_id: 0,
                                    slot: best_slot as i16,
                                });
                            }
                            task.phase = ShulkerPhase::Equipping {
                                step: step + 1,
                                wait_ticks: wait_ticks.wrapping_add(1),
                            };
                        }
                        4 => {
                            let has_offhand_totem = player_inventory
                                .get(&45)
                                .map(|&(id, _)| matches!(classify_mc_item(id), LootCategory::Totem))
                                .unwrap_or(false);
                            if !has_offhand_totem {
                                if let Some(totem_slot) = (9u16..45).find(|s| {
                                    player_inventory
                                        .get(s)
                                        .map(|&(id, _)| matches!(classify_mc_item(id), LootCategory::Totem))
                                        .unwrap_or(false)
                                }) {
                                    mc.send_control(McControlCommand::SwapSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: totem_slot as i16,
                                        button: 40,
                                    });
                                }
                            }
                            task.phase = ShulkerPhase::Equipping {
                                step: 5,
                                wait_ticks: wait_ticks.wrapping_add(1),
                            };
                        }
                        5 => {
                            let best_weapon = (9u16..45)
                                .filter_map(|s| {
                                    let &(id, _) = player_inventory.get(&s)?;
                                    match classify_mc_item(id) {
                                        LootCategory::Weapon(tier) => Some((s, tier)),
                                        _ => None,
                                    }
                                })
                                .max_by_key(|&(_, t)| t);
                            if let Some((best_slot, _)) = best_weapon {
                                if best_slot != 36 {
                                    mc.send_control(McControlCommand::SwapSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: best_slot as i16,
                                        button: 0,
                                    });
                                }
                                intent.desired_slot = Some(1);
                            }
                            task.phase = ShulkerPhase::Equipping {
                                step: 6,
                                wait_ticks: wait_ticks.wrapping_add(1),
                            };
                        }
                        _ => {
                            self.looted_shulkers.insert(task.pos);
                            let commander = self.mind_store.commander_name().to_string();
                            self.mind_store.record_gear_help(&commander);
                            let _ = self.mind_store.save();
                            self.pending_outbound
                                .push(ProtocolPayload::SyncMind(self.mind_store.mind().clone()));
                            mc.send_chat("Geared up from shulker! Returning to standby.".to_string());
                            self.active_directive = BotDirective::StopHold;
                            *rationale_text = "Geared up from shulker; returning to standby".to_string();
                            keep_task = false;
                        }
                    }
                } else {
                    task.phase = ShulkerPhase::Equipping {
                        step,
                        wait_ticks: wait_ticks.wrapping_add(1),
                    };
                }
            }
        }

        if keep_task {
            self.shulker_task = Some(task);
        }
    }

    /// Executes a single legitimate perception -> knowledge -> policy -> motor -> sim -> replay tick.
    pub fn step_simulation_tick(&mut self, dt_ms: u64) {
        self.tick_counter += 1;

        let raw_entities = self.sim.raw_entities();
        let opp_dist = self
            .sim
            .player
            .eye_position()
            .distance(self.sim.opponent.position);
        let kctx = self.knowledge.query_context(
            self.sim.ruleset,
            self.sim.player.hp,
            Some(&self.sim.opponent.tag),
            self.sim.opponent.shield_active,
            Some(opp_dist),
        );

        let obs = self.perception.observe(
            &self.sim.player,
            &raw_entities,
            &self.sim.voxels,
            self.sim.ruleset,
            &kctx.conditioning_vec,
            &mut self.guard,
        );

        let decision = self.tactics.decide(
            &obs,
            &self.sim.voxels,
            &self.policy_handle,
            &self.knowledge,
            &kctx,
            &mut self.guard,
            true,
        );

        self.motor
            .submit_intent(decision.motor_intent.clone(), &mut self.guard);
        let motor_events = self.motor.step(
            dt_ms,
            self.sim.player.yaw_deg,
            self.sim.player.pitch_deg,
            &mut self.guard,
        );
        for ev in &motor_events {
            self.input.emit(ev);
            if let Some(mc) = &self.mc_client {
                mc.emit_motor(ev.clone());
            }
        }

        if let Some(mc) = &self.mc_client {
            if let Ok(live) = mc.state.lock() {
                if live.in_play {
                    self.sim.player.position = live.player.position;
                    self.sim.player.yaw_deg = live.player.yaw_deg;
                    self.sim.player.pitch_deg = live.player.pitch_deg;
                    self.sim.player.hp = live.player.hp;
                    self.sim.player.hunger = live.player.hunger;
                    if let Some(nearest) = live.entities.values().next() {
                        self.sim.opponent.position = nearest.position;
                        self.sim.opponent.tag = nearest.tag.clone();
                    }
                }
            }
        }

        let (mut signals, done) = self.sim.step(&motor_events, dt_ms);
        if decision.sprint_reset_active {
            signals.sprint_reset_executed = true;
        }
        if decision.mlg_saved {
            signals.mlg_clutch_saved = true;
        }
        let reward = compute_shaped_reward(&signals);
        self.episode_reward += reward;
        self.cumulative_reward += reward;

        // Observe next state after simulator physics step for accurate transition tuple
        let next_raw = self.sim.raw_entities();
        let next_kctx = self.knowledge.query_context(
            self.sim.ruleset,
            self.sim.player.hp,
            Some(&self.sim.opponent.tag),
            self.sim.opponent.shield_active,
            Some(
                self.sim
                    .player
                    .eye_position()
                    .distance(self.sim.opponent.position),
            ),
        );
        let next_obs = self.perception.observe(
            &self.sim.player,
            &next_raw,
            &self.sim.voxels,
            self.sim.ruleset,
            &next_kctx.conditioning_vec,
            &mut self.guard,
        );

        self.replay.push(Transition {
            state: obs.encoded_state.to_vec(),
            action: decision.action_index,
            old_log_prob: decision.log_prob,
            old_value: decision.value_estimate,
            reward,
            next_state: next_obs.encoded_state.to_vec(),
            done,
            priority: 0.0,
        });

        self.last_tactic = decision.action.name().to_string();
        self.last_rationale = decision.rationale;
        self.last_rule_ids = decision.active_rule_ids;
        self.last_doc_ids = decision.active_knowledge_doc_ids;
        self.last_obs = Some(next_obs);

        if done {
            self.sim.reset_episode();
            self.episode_reward = 0.0;
            for ev in self.motor.release_all_keys() {
                self.input.emit(&ev);
            }
        }
    }

    pub fn build_telemetry_frame(&self) -> TelemetryFrame {
        let model = self.policy_handle.current();
        let target_distance = self
            .last_obs
            .as_ref()
            .and_then(|o| o.primary_target.as_ref().map(|t| t.distance));

        TelemetryFrame {
            tick: self.tick_counter,
            state: self.state,
            hp: self.sim.player.hp,
            absorption: self.sim.player.absorption,
            hunger: self.sim.player.hunger,
            cps: self.motor.current_cps(),
            mean_angular_velocity_deg_s: self.motor.mean_angular_velocity_deg_s(),
            reaction_latency_ms: self.motor.last_reaction_ms(),
            hit_accuracy_pct: self.sim.hit_accuracy_pct(),
            kills: self.sim.kills,
            deaths: self.sim.deaths,
            kd_ratio: self.sim.kd_ratio(),
            wins: self.sim.wins,
            losses: self.sim.losses,
            win_rate_pct: self.sim.win_rate_pct(),
            active_onnx_version: model.version.clone(),
            active_onnx_path: model.path.to_string_lossy().into_owned(),
            combat_ruleset: self.sim.ruleset,
            active_tactic: self.last_tactic.clone(),
            decision_rationale: self.last_rationale.clone(),
            episode_reward: self.episode_reward,
            cumulative_reward: self.cumulative_reward,
            replay_buffer_size: self.replay.len(),
            position: self.sim.player.position.to_array(),
            yaw_deg: self.sim.player.yaw_deg,
            pitch_deg: self.sim.player.pitch_deg,
            target_distance,
            active_rule_ids: self.last_rule_ids.clone(),
            active_knowledge_doc_ids: self.last_doc_ids.clone(),
            legitimacy: self.guard.report(),
        }
    }
}

fn fnv_seed(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash.max(1)
}

//! Async engine runtime, telemetry streaming, live knowledge/rule conditioning,
//! background continual RL training with zero-disconnect `.onnx` hot-swap,
//! and WebSocket IPC transport (`mc-bot-protocol`).

use crate::combat_engine::{
    CombatUtilityConfig, CombatUtilityEvaluator, EnvironmentState, PvpCombatExecutor,
};
use crate::crafting::{self, CraftStep, Ingredient};
use crate::input::{HeadlessInputSink, InputBackend, OsInputAdapter};
use crate::knowledge::KnowledgeConditioner;
use crate::legitimacy::LegitimacyGuard;
use crate::llm_brain::{
    BotDirective, BrainContextSnapshot, ContainerKind, ContainerOp, LlmBrain, LlmResult, SocialEmote,
};
use crate::mc_client::{
    armor_piece_info, classify_mc_item, food_nutrition_tier, is_elytra, is_placeable_block_item,
    item_matches_query, mc_item_name, weapon_tier, LootCategory, McClientHandle, McControlCommand,
    OpenContainerState,
};
use crate::mind::MindStore;
use crate::motor::{HumanMotorController, MotorIntent};
use crate::onnx_runtime::{LivePolicyHandle, OnnxError, OnnxPolicyModel, PolicyWeights};
use crate::pathfinding::{ChunkAStarNavigator, ServerJoinSession, SpeedBridgeController};
use crate::perception::{
    look_angles, wrap_angle_deg, EntityKind, LegitObservation, OwnPlayerState, PerceptionPipeline,
    SceneEntity, Vec3, VisibleVoxelMap,
};
use crate::world_sense::{BlockKind, ChunkWorld, EnvironmentSense};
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

#[derive(Debug, Clone)]
enum InventoryTaskKind {
    EquipArmor {
        step: u8,
        sub: u8,
        held_slot: Option<u16>,
        filter: Option<String>,
        include_offhand: bool,
        include_weapon: bool,
    },
    UnequipArmor {
        step: u8,
        filter: Option<String>,
    },
    Eat {
        eating_ticks: u8,
        prefer_gapple: bool,
    },
    Organize {
        step: u8,
    },
}

#[derive(Debug, Clone)]
struct InventoryTask {
    kind: InventoryTaskKind,
    wait_ticks: u8,
    notes: Vec<String>,
}

#[derive(Debug, Clone)]
enum ContainerPhase {
    PlaceWait(u8),
    Approach,
    Opening(u16),
    Transfer {
        container_id: i32,
        container_slots: i16,
        cursor: i16,
        wait: u8,
        moved: u16,
    },
    Closing(i32, u8),
}

#[derive(Debug, Clone)]
struct ContainerTask {
    op: ContainerOp,
    item_query: Option<String>,
    target_pos: [i32; 3],
    phase: ContainerPhase,
}

#[derive(Debug, Clone)]
enum CraftPhase {
    NeedTablePlace(u8),
    ApproachTable,
    OpenTable(u16),
    Execute {
        step_idx: usize,
        rep: i32,
        cell_idx: usize,
        sub: u8,
        wait: u8,
        held_src_slot: Option<i16>,
    },
    Closing(i32, u8),
}

#[derive(Debug, Clone)]
struct CraftingTask {
    steps: Vec<CraftStep>,
    table_pos: Option<[i32; 3]>,
    phase: CraftPhase,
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
    inv_task: Option<InventoryTask>,
    container_task: Option<ContainerTask>,
    craft_task: Option<CraftingTask>,
    known_shulkers: Vec<[i32; 3]>,
    looted_shulkers: HashSet<[i32; 3]>,
    pending_outbound: Vec<ProtocolPayload>,
    pending_directives: VecDeque<BotDirective>,
    live_bridge: SpeedBridgeController,
    chunk_nav: ChunkAStarNavigator,
    orbit_ticks: u32,
    social_emote_ticks: u16,
    social_return_directive: Option<BotDirective>,
    directive_timer_ticks: u16,
    relative_goal: Option<Vec3>,
    turn_target: Option<(f32, f32)>,
    pillar_remaining: u8,
    shots_remaining: u8,
    bow_draw_ticks: u8,
    mining_target: Option<[i32; 3]>,
    mining_ticks: u16,
    queued_chat_replies: VecDeque<(u64, String)>,
    utility_evaluator: CombatUtilityEvaluator,
    pvp_executor: PvpCombatExecutor,
    reflex_last_callout_tick: u64,
    reflex_return_directive: Option<BotDirective>,
    combat_start_tick: u64,
    combat_was_player_threat: bool,
    idle_glance_ticks: u32,
    idle_glance_yaw: f32,
    idle_glance_pitch: f32,
    kb_jump_rolled_tick: u64,
    kb_jump_approved: bool,
    last_env_summary: String,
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
            inv_task: None,
            container_task: None,
            craft_task: None,
            known_shulkers: Vec::new(),
            looted_shulkers: HashSet::new(),
            pending_outbound: Vec::new(),
            pending_directives: VecDeque::new(),
            live_bridge: SpeedBridgeController::default(),
            chunk_nav: ChunkAStarNavigator::default(),
            orbit_ticks: 0,
            social_emote_ticks: 0,
            social_return_directive: None,
            directive_timer_ticks: 0,
            relative_goal: None,
            turn_target: None,
            pillar_remaining: 0,
            shots_remaining: 0,
            bow_draw_ticks: 0,
            mining_target: None,
            mining_ticks: 0,
            queued_chat_replies: VecDeque::new(),
            utility_evaluator: CombatUtilityEvaluator::new(CombatUtilityConfig::default()),
            pvp_executor: PvpCombatExecutor::default(),
            reflex_last_callout_tick: 0,
            reflex_return_directive: None,
            combat_start_tick: 0,
            combat_was_player_threat: false,
            idle_glance_ticks: 0,
            idle_glance_yaw: 0.0,
            idle_glance_pitch: 0.0,
            kb_jump_rolled_tick: 0,
            kb_jump_approved: false,
            last_env_summary: String::new(),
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

                            if self.mc_client.is_some() {
                                let char_delay = (styled_reply.chars().count() as u64 / 6).min(12);
                                let send_at = self.tick_counter + 14 + char_delay;
                                self.queued_chat_replies
                                    .push_back((send_at, styled_reply.clone()));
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
        let mut nearby_mobs = Vec::new();
        let (bot_pos, bot_hp, bot_hunger) = if let Some(mc) = &self.mc_client {
            if let Ok(live) = mc.state.lock() {
                let p = live.player.position;
                for ent in live.entities.values() {
                    let d = p.distance(ent.position);
                    match ent.kind {
                        EntityKind::Player => {
                            nearby_players.push((ent.tag.clone(), ent.position.to_array(), d));
                        }
                        EntityKind::Mob if d <= 20.0 => {
                            nearby_mobs.push((ent.tag.clone(), d));
                        }
                        _ => {}
                    }
                }
                (p.to_array(), live.player.hp, live.player.hunger)
            } else {
                (self.sim.player.position.to_array(), self.sim.player.hp, 20)
            }
        } else {
            let p = self.sim.player.position;
            let d = p.distance(self.sim.opponent.position);
            nearby_players.push((
                self.sim.opponent.tag.clone(),
                self.sim.opponent.position.to_array(),
                d,
            ));
            (p.to_array(), self.sim.player.hp, 20)
        };

        let (nearby_shulkers, inv_summary, (worn_armor, offhand_item, bag_items, unequipped_armor), held_item) =
            if let Some(mc) = &self.mc_client {
                (mc.known_shulkers(), mc.inventory_summary(), mc.inventory_details(), mc.held_item_name())
            } else {
                (self.known_shulkers.clone(), String::new(), (Vec::new(), None, Vec::new(), Vec::new()), None)
            };
        let commander_ref = self.mind_store.commander_name();
        let activity_label = match &self.active_directive {
            BotDirective::FollowPlayer { target_name, .. } => {
                format!("following {}", target_name.as_deref().unwrap_or(commander_ref))
            }
            BotDirective::ComeToPlayer { target_name, .. } => {
                format!("walking to {}", target_name.as_deref().unwrap_or(commander_ref))
            }
            BotDirective::MoveRelative { .. } | BotDirective::MoveDirection { .. } => {
                "moving as asked".to_string()
            }
            BotDirective::Turn { .. } => "turning around".to_string(),
            BotDirective::Wait { .. } => "waiting a second".to_string(),
            BotDirective::HoldShield { .. } => "holding shield up".to_string(),
            BotDirective::AttackOnce { .. } => "landing a quick hit".to_string(),
            BotDirective::AttackMob { mob_query, .. } => {
                format!("hunting {}", mob_query.as_deref().unwrap_or("mob"))
            }
            BotDirective::ShootBow { .. } => "aiming bow".to_string(),
            BotDirective::ThrowPearl { .. } => "throwing ender pearl".to_string(),
            BotDirective::PlaceBlock { .. } => "placing blocks".to_string(),
            BotDirective::BreakBlock { .. } => "mining block".to_string(),
            BotDirective::SayChat { .. } => "talking in chat".to_string(),
            BotDirective::GoTo { x, y, z } => format!("heading to ({x:.0}, {y:.0}, {z:.0})"),
            BotDirective::GuardPosition { .. } => "guarding the area".to_string(),
            BotDirective::FightPlayer { target_name, .. } => {
                format!("sparring {}", target_name.as_deref().unwrap_or("opponent"))
            }
            BotDirective::DefendTarget { threat_name, .. } => format!("dealing with {threat_name}"),
            BotDirective::GearUpShulker => "gearing up from a shulker".to_string(),
            BotDirective::EquipInventory { .. } => "equipping armor from my inventory".to_string(),
            BotDirective::CraftItem { item_query, .. } => format!("crafting {item_query}"),
            BotDirective::ContainerAction { .. } => "checking a container".to_string(),
            BotDirective::OrbitPlayer { .. } => "circling around".to_string(),
            BotDirective::Crouch { enabled: true } => "crouching".to_string(),
            BotDirective::SpeedBridge { .. } => "bridging".to_string(),
            _ => "chilling nearby".to_string(),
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
        .with_live_world(nearby_shulkers, inv_summary)
        .with_environment(self.last_env_summary.clone())
        .with_activity(activity_label)
        .with_inventory_details(worn_armor, offhand_item, bag_items, unequipped_armor)
        .with_world_vitals(bot_hunger, nearby_mobs)
        .with_held_item(held_item);
        let brain = self.llm_brain.clone();
        tokio::spawn(async move {
            let guard = brain.read().await;
            let res = guard.interpret(&message, &ctx).await;
            let _ = bg_tx.send(BgTrainerEvent::ChatBrainResult(res));
        });
    }

    fn apply_chat_directive(&mut self, dir: BotDirective) {
        self.directive_timer_ticks = 0;
        self.relative_goal = None;
        self.turn_target = None;
        self.pillar_remaining = 0;
        self.shots_remaining = 0;
        self.bow_draw_ticks = 0;
        self.mining_target = None;
        self.mining_ticks = 0;
        if let Some(mc) = &self.mc_client {
            if mc.state.lock().map_or(false, |s| s.using_item) {
                mc.send_control(McControlCommand::StopUsingItem);
            }
        }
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
            BotDirective::AttackOnce { target_name } => {
                self.sparring_authorized = match &target_name {
                    Some(name) => self.mind_store.is_commander(name),
                    None => true,
                };
                self.directive_timer_ticks = 90;
                self.active_directive = BotDirective::AttackOnce { target_name };
            }
            BotDirective::ShootBow { target_name, shots } => {
                self.sparring_authorized = match &target_name {
                    Some(name) => self.mind_store.is_commander(name),
                    None => true,
                };
                self.shots_remaining = shots.clamp(1, 5);
                self.bow_draw_ticks = 0;
                self.directive_timer_ticks = 160;
                self.active_directive = BotDirective::ShootBow { target_name, shots };
            }
            BotDirective::Wait { ticks } => {
                self.sparring_authorized = false;
                self.directive_timer_ticks = ticks.max(1);
                self.active_directive = BotDirective::Wait { ticks };
            }
            BotDirective::HoldShield { ticks } => {
                self.sparring_authorized = false;
                self.directive_timer_ticks = ticks.max(10);
                self.active_directive = BotDirective::HoldShield { ticks };
            }
            BotDirective::PlaceBlock {
                query,
                target_offset,
                pillar_height,
            } => {
                self.sparring_authorized = false;
                self.pillar_remaining = pillar_height;
                self.directive_timer_ticks = 90;
                self.active_directive = BotDirective::PlaceBlock {
                    query,
                    target_offset,
                    pillar_height,
                };
            }
            BotDirective::MoveRelative { .. } | BotDirective::MoveDirection { .. } => {
                self.sparring_authorized = false;
                self.chunk_nav.reset();
                self.directive_timer_ticks = 180;
                self.active_directive = dir;
            }
            BotDirective::Turn { .. } => {
                self.sparring_authorized = false;
                self.directive_timer_ticks = 30;
                self.active_directive = dir;
            }
            BotDirective::StopHold => {
                self.sparring_authorized = false;
                self.utility_evaluator.config.sword_only_smp = false;
                self.active_threat_tag = None;
                self.shulker_task = None;
                self.inv_task = None;
                self.container_task = None;
                self.craft_task = None;
                self.pending_directives.clear();
                self.reflex_return_directive = None;
                self.social_return_directive = None;
                self.chunk_nav.reset();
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
                self.inv_task = None;
                self.container_task = None;
                self.craft_task = None;
                self.looted_shulkers.clear();
                self.chunk_nav.reset();
                self.active_directive = BotDirective::GearUpShulker;
            }
            BotDirective::EquipInventory { .. }
            | BotDirective::UnequipArmor { .. }
            | BotDirective::OrganizeInventory
            | BotDirective::EatFood { .. }
            | BotDirective::EquipItem { .. }
            | BotDirective::DropItem { .. }
            | BotDirective::SwapHands => {
                self.sparring_authorized = false;
                self.shulker_task = None;
                self.inv_task = None;
                self.container_task = None;
                self.craft_task = None;
                self.active_directive = dir;
            }
            BotDirective::ContainerAction { .. } | BotDirective::CraftItem { .. } => {
                self.sparring_authorized = false;
                self.shulker_task = None;
                self.inv_task = None;
                self.container_task = None;
                self.craft_task = None;
                self.chunk_nav.reset();
                self.active_directive = dir;
            }
            BotDirective::FollowPlayer { .. }
            | BotDirective::ComeToPlayer { .. }
            | BotDirective::GoTo { .. }
            | BotDirective::GuardPosition { .. } => {
                self.sparring_authorized = false;
                self.chunk_nav.reset();
                self.directive_timer_ticks = 240;
                self.active_directive = dir;
            }
            BotDirective::SocialReact { target_name, emote } => {
                self.social_emote_ticks = 0;
                self.social_return_directive = match emote {
                    SocialEmote::WaveCrouch | SocialEmote::Nod => {
                        if matches!(
                            self.active_directive,
                            BotDirective::FollowPlayer { .. }
                                | BotDirective::GuardPosition { .. }
                                | BotDirective::StopHold
                        ) {
                            Some(self.active_directive.clone())
                        } else {
                            None
                        }
                    }
                    SocialEmote::LookBehind | SocialEmote::StepAside => None,
                };
                self.active_directive = BotDirective::SocialReact { target_name, emote };
            }
            other => {
                self.sparring_authorized = false;
                self.directive_timer_ticks = 180;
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

        while let Some((send_at, _)) = self.queued_chat_replies.front() {
            if self.tick_counter >= *send_at {
                if let Some((_, msg)) = self.queued_chat_replies.pop_front() {
                    mc.send_chat(msg);
                }
            } else {
                break;
            }
        }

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

        let commander_name = self.mind_store.commander_name().to_string();
        let sense_opt = mc.sense_environment(&commander_name);
        let pvp_snap_opt = mc.snapshot_for_pvp();
        if let Some((ref env, _, _, _, _)) = sense_opt {
            self.last_env_summary = env.summary_text.clone();
        }
        let live_voxels = sense_opt
            .as_ref()
            .map(|(_, v, _, _, _)| v.clone())
            .unwrap_or_else(|| self.sim.voxels.clone());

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
                        self.combat_start_tick = self.tick_counter;
                        self.combat_was_player_threat = true;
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
        let in_combat = matches!(
            self.active_directive,
            BotDirective::FightPlayer { .. }
                | BotDirective::DefendTarget { .. }
                | BotDirective::AutonomousPvp
        );
        let mut reflex_override = false;

        // 2b. Unified utility-scored survival / blast-defense / healing check outside active combat
        let is_user_item_task = matches!(
            self.active_directive,
            BotDirective::EquipInventory { .. }
                | BotDirective::UnequipArmor { .. }
                | BotDirective::OrganizeInventory
                | BotDirective::EatFood { .. }
                | BotDirective::EquipItem { .. }
                | BotDirective::DropItem { .. }
                | BotDirective::SwapHands
                | BotDirective::ContainerAction { .. }
                | BotDirective::CraftItem { .. }
                | BotDirective::ComeToPlayer { .. }
                | BotDirective::MoveRelative { .. }
                | BotDirective::MoveDirection { .. }
                | BotDirective::Turn { .. }
                | BotDirective::Wait { .. }
                | BotDirective::HoldShield { .. }
                | BotDirective::AttackOnce { .. }
                | BotDirective::AttackMob { .. }
                | BotDirective::ShootBow { .. }
                | BotDirective::ThrowPearl { .. }
                | BotDirective::PlaceBlock { .. }
                | BotDirective::BreakBlock { .. }
                | BotDirective::SayChat { .. }
                | BotDirective::Jump { .. }
                | BotDirective::GoTo { .. }
                | BotDirective::SpeedBridge { .. }
        );
        if !in_combat && self.shulker_task.is_none() {
            if let Some(ref snap) = pvp_snap_opt {
                let surv_env = EnvironmentState::build_full(
                    self.tick_counter,
                    &snap.player,
                    &snap.chunk_world,
                    &snap.entities,
                    &snap.entity_types,
                    &snap.entity_telemetry,
                    &snap.player_inventory,
                    &[],
                    &self.utility_evaluator.config,
                    &snap.self_telemetry,
                );
                if let Some(eval) = self.utility_evaluator.evaluate_survival_only(&surv_env) {
                    let allow_preempt = !is_user_item_task
                        || matches!(
                            eval.chosen.action,
                            crate::combat_engine::CombatCandidateAction::RestockTotem { .. }
                                | crate::combat_engine::CombatCandidateAction::FallClutch { .. }
                                | crate::combat_engine::CombatCandidateAction::HazardEscape
                                | crate::combat_engine::CombatCandidateAction::PearlEscape { .. }
                                | crate::combat_engine::CombatCandidateAction::DefensivePearlHang { .. }
                                | crate::combat_engine::CombatCandidateAction::BlastFeetDefense
                        );
                    if allow_preempt {
                        reflex_override = true;
                        let exec = self.pvp_executor.execute(
                            &eval,
                            &surv_env,
                            &mut self.utility_evaluator,
                            dt_ms,
                        );
                        for cmd in exec.commands {
                            mc.send_control(cmd);
                        }
                        intent = exec.intent;
                        tactic_label = exec.tactic_label;
                        rationale_text = exec.rationale;
                    }
                }
            }
        }

        // 2c. Auto hostile-mob defense (self & commander) during Standby / Follow
        if !reflex_override && self.shulker_task.is_none() {
            if let Some((ref env, _, _, _, _)) = sense_opt {
                if matches!(
                    self.active_directive,
                    BotDirective::StopHold | BotDirective::FollowPlayer { .. }
                ) {
                    let auto_threat = env
                        .hostile_near_commander
                        .as_ref()
                        .map(|(n, _)| (n.clone(), true))
                        .or_else(|| {
                            env.nearest_hostile_mob
                                .as_ref()
                                .filter(|(_, _, d, _)| *d <= 6.0)
                                .map(|(n, _, _, _)| (n.clone(), false))
                        });
                    if let Some((threat_name, protecting_leader)) = auto_threat {
                        self.reflex_return_directive = Some(self.active_directive.clone());
                        self.active_threat_tag = Some(threat_name.clone());
                        self.combat_start_tick = self.tick_counter;
                        self.combat_was_player_threat = false;
                        self.combat_threat_until_tick = self.tick_counter + 600;
                        self.active_directive = BotDirective::DefendTarget {
                            threat_name: threat_name.clone(),
                            protecting_leader,
                        };
                        if self.tick_counter.saturating_sub(self.reflex_last_callout_tick) > 450 {
                            self.reflex_last_callout_tick = self.tick_counter;
                            let who = if protecting_leader {
                                commander_name.as_str()
                            } else {
                                "me"
                            };
                            let callouts = [
                                format!("got a {threat_name} near {who}, handling it"),
                                format!("clearing out {threat_name} right here"),
                                format!("{threat_name} jumped in, taking care of it"),
                            ];
                            let idx = (self.tick_counter as usize) % callouts.len();
                            mc.send_chat(callouts[idx].clone());
                        }
                    }
                }
            }
        }

        let env_ref = sense_opt.as_ref().map(|(e, _, _, _, _)| e);
        let chunks_ref = pvp_snap_opt.as_ref().map(|s| &s.chunk_world);

        if !reflex_override {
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
                    } else {
                        self.idle_glance_ticks = self.idle_glance_ticks.wrapping_add(1);
                        if self.idle_glance_ticks % 95 == 1 {
                            let h = fnv_seed(&self.config.bot_id)
                                .wrapping_add(self.tick_counter * 1103515245);
                            self.idle_glance_yaw = wrap_angle_deg(player.yaw_deg + (((h % 70) as f32) - 35.0));
                            self.idle_glance_pitch = (((h >> 8) % 18) as f32) - 9.0;
                        }
                        intent.target_yaw_deg = Some(self.idle_glance_yaw);
                        intent.target_pitch_deg = Some(self.idle_glance_pitch);
                    }
                } else {
                    self.idle_glance_ticks = self.idle_glance_ticks.wrapping_add(1);
                    if self.idle_glance_ticks % 95 == 1 {
                        let h = fnv_seed(&self.config.bot_id)
                            .wrapping_add(self.tick_counter * 1103515245);
                        self.idle_glance_yaw = wrap_angle_deg(player.yaw_deg + (((h % 80) as f32) - 40.0));
                        self.idle_glance_pitch = (((h >> 8) % 18) as f32) - 9.0;
                    }
                    intent.target_yaw_deg = Some(self.idle_glance_yaw);
                    intent.target_pitch_deg = Some(self.idle_glance_pitch);
                }
            }
            BotDirective::FollowPlayer {
                target_name,
                distance,
            } => {
                if let Some(target) = find_entity(&target_name) {
                    let dist = player.position.distance(target.position);
                    if dist > distance {
                        if let Some(chunks) = chunks_ref {
                            intent = self.chunk_nav.step_toward(
                                &player,
                                chunks,
                                env_ref,
                                target.position,
                                dist > distance + 2.0,
                            );
                        } else {
                            let (yaw, pitch) = look_angles(
                                eye,
                                Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                            );
                            intent.target_yaw_deg = Some(yaw);
                            intent.target_pitch_deg = Some(pitch);
                            intent.move_w = true;
                            intent.sprint = dist > distance + 2.0;
                        }
                        intent.target_id = Some(target.id.clone());
                    } else {
                        let (yaw, pitch) = look_angles(
                            eye,
                            Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                        );
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        intent.target_id = Some(target.id.clone());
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
                let dy = (goal.y - player.position.y).abs();
                if horiz <= 1.2 && dy <= 1.5 {
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = format!("Arrived at ({x:.1}, {y:.1}, {z:.1})");
                } else if let Some(chunks) = chunks_ref {
                    intent = self.chunk_nav.step_toward(
                        &player,
                        chunks,
                        env_ref,
                        goal,
                        horiz > 3.5,
                    );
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
                    if let Some(chunks) = chunks_ref {
                        intent = self.chunk_nav.step_toward(
                            &player,
                            chunks,
                            env_ref,
                            anchor,
                            horiz > radius + 3.0,
                        );
                    } else {
                        let (yaw, pitch) = look_angles(eye, Vec3::new(anchor.x, anchor.y + 1.4, anchor.z));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        intent.move_w = true;
                    }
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
                        .compute_intent(&player, &live_voxels, player.yaw_deg)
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
                let (target_name, sword_only_smp) = match &directive {
                    BotDirective::FightPlayer {
                        target_name,
                        preferred_tactic,
                    } => (
                        target_name.clone(),
                        preferred_tactic.as_deref() == Some("sword_smp"),
                    ),
                    _ => (None, false),
                };
                self.utility_evaluator.config.sword_only_smp = sword_only_smp;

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

                if let Some(ref snap) = pvp_snap_opt {
                    let (c_intent, c_tactic, c_rationale) = self.evaluate_and_execute_pvp(
                        snap,
                        &filtered_entities,
                        &live_voxels,
                        &mc,
                        dt_ms,
                    );
                    intent = c_intent;
                    tactic_label = c_tactic;
                    rationale_text = c_rationale;
                }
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

                let too_far_while_following = !self.combat_was_player_threat
                    && matches!(self.reflex_return_directive, Some(BotDirective::FollowPlayer { .. }))
                    && env_ref.is_some_and(|e| e.commander_dist.is_some_and(|d| d > 10.0));

                if too_far_while_following {
                    self.active_threat_tag = None;
                    let restore = self
                        .reflex_return_directive
                        .take()
                        .unwrap_or(BotDirective::StopHold);
                    self.active_directive = restore;
                    rationale_text = "Staying tethered to commander; breaking off mob chase".to_string();
                } else if threat_entities.is_empty() || self.tick_counter > self.combat_threat_until_tick {
                    self.active_threat_tag = None;
                    let restore = self
                        .reflex_return_directive
                        .take()
                        .unwrap_or(BotDirective::StopHold);
                    self.active_directive = restore;
                    let combat_dur = self.tick_counter.saturating_sub(self.combat_start_tick);
                    if (self.combat_was_player_threat || combat_dur >= 90)
                        && self.tick_counter.saturating_sub(self.reflex_last_callout_tick) > 450
                    {
                        self.reflex_last_callout_tick = self.tick_counter;
                        mc.send_chat("all clear".to_string());
                    }
                    rationale_text = "Threat neutralized; returning to previous posture".to_string();
                } else if let Some(ref snap) = pvp_snap_opt {
                    let (c_intent, c_tactic, c_rationale) = self.evaluate_and_execute_pvp(
                        snap,
                        &threat_entities,
                        &live_voxels,
                        &mc,
                        dt_ms,
                    );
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
            BotDirective::SocialReact { target_name, emote } => {
                self.social_emote_ticks = self.social_emote_ticks.saturating_add(1);
                if let Some(target) = find_entity(&target_name) {
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                }
                let t = self.social_emote_ticks;
                let done = match emote {
                    SocialEmote::WaveCrouch => {
                        intent.sneak = (2..=6).contains(&t) || (10..=14).contains(&t);
                        t >= 20
                    }
                    SocialEmote::Nod => {
                        intent.target_pitch_deg = Some(if (2..=6).contains(&t) {
                            22.0
                        } else if (7..=11).contains(&t) {
                            -10.0
                        } else if (12..=15).contains(&t) {
                            18.0
                        } else {
                            0.0
                        });
                        t >= 18
                    }
                    SocialEmote::LookBehind => {
                        intent.target_yaw_deg = Some(wrap_angle_deg(player.yaw_deg + 170.0));
                        intent.target_pitch_deg = Some(0.0);
                        t >= 18
                    }
                    SocialEmote::StepAside => {
                        intent.move_d = t <= 12;
                        t >= 14
                    }
                };
                if done {
                    self.active_directive = self
                        .social_return_directive
                        .take()
                        .unwrap_or(BotDirective::StopHold);
                }
                rationale_text = format!("Social emote {emote:?}");
            }
            BotDirective::GearUpShulker => {
                self.step_shulker_gear_up(
                    &player,
                    &open_container,
                    &player_inventory,
                    chunks_ref,
                    env_ref,
                    &mc,
                    &mut intent,
                    &mut rationale_text,
                );
            }
            BotDirective::EquipInventory {
                filter,
                include_offhand,
                include_weapon,
            } => {
                self.step_equip_inventory(
                    &player_inventory,
                    &mc,
                    filter,
                    include_offhand,
                    include_weapon,
                    &mut intent,
                    &mut rationale_text,
                );
            }
            BotDirective::UnequipArmor { filter } => {
                self.step_unequip_armor(&player_inventory, &mc, filter, &mut rationale_text);
            }
            BotDirective::OrganizeInventory => {
                self.step_organize_inventory(&player_inventory, &mc, &mut rationale_text);
            }
            BotDirective::EquipItem { query, offhand } => {
                let matched = (9u16..45)
                    .filter_map(|s| {
                        let &(id, cnt) = player_inventory.get(&s)?;
                        if cnt > 0 && item_matches_query(id, &query) {
                            let tier = armor_piece_info(id)
                                .map(|(_, t)| t)
                                .or_else(|| weapon_tier(id))
                                .unwrap_or(1);
                            Some((s, id, tier))
                        } else {
                            None
                        }
                    })
                    .max_by_key(|&(_, _, tier)| tier);

                if let Some((slot, id, _)) = matched {
                    let clean_name = mc_item_name(id).replace('_', " ");
                    if offhand {
                        mc.send_control(McControlCommand::SwapSlot {
                            container_id: 0,
                            state_id: 0,
                            slot: slot as i16,
                            button: 40,
                        });
                        mc.send_chat(format!("put {clean_name} in offhand"));
                    } else if (36..=44).contains(&slot) {
                        intent.desired_slot = Some((slot - 35) as u8);
                        mc.send_chat(format!("holding {clean_name}"));
                    } else {
                        mc.send_control(McControlCommand::SwapSlot {
                            container_id: 0,
                            state_id: 0,
                            slot: slot as i16,
                            button: 0,
                        });
                        intent.desired_slot = Some(1);
                        mc.send_chat(format!("pulled out {clean_name}"));
                    }
                } else {
                    mc.send_chat(format!("don't have any {query} in my inventory right now"));
                }
                self.active_directive = BotDirective::StopHold;
                rationale_text = format!("EquipItem({query}, offhand={offhand})");
            }
            BotDirective::DropItem {
                query,
                all,
                recipient,
            } => {
                if let Some(target) = find_entity(&recipient) {
                    let (yaw, pitch) = look_angles(
                        eye,
                        Vec3::new(target.position.x, target.position.y + 1.5, target.position.z),
                    );
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                }
                let slot_match = (9u16..=45)
                    .filter_map(|s| {
                        let &(id, cnt) = player_inventory.get(&s)?;
                        if cnt > 0 && item_matches_query(id, &query) {
                            Some((s, id, cnt))
                        } else {
                            None
                        }
                    })
                    .next();
                if let Some((slot, id, cnt)) = slot_match {
                    let clean = mc_item_name(id).replace('_', " ");
                    mc.send_control(McControlCommand::DropSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: slot as i16,
                        whole_stack: all,
                    });
                    if all && cnt > 1 {
                        mc.send_chat(format!("dropped {cnt}x {clean}"));
                    } else {
                        mc.send_chat(format!("dropped {clean}"));
                    }
                } else {
                    mc.send_chat(format!("i don't have any {query} to drop"));
                }
                self.active_directive = BotDirective::StopHold;
                rationale_text = format!("DropItem({query})");
            }
            BotDirective::SwapHands => {
                mc.send_control(McControlCommand::SwapOffhand);
                self.active_directive = BotDirective::StopHold;
                rationale_text = "Swapped hands".to_string();
            }
            BotDirective::EatFood { prefer_gapple } => {
                self.step_eat_food(
                    &player_inventory,
                    prefer_gapple,
                    &mc,
                    &mut intent,
                    &mut rationale_text,
                );
            }
            BotDirective::ContainerAction {
                kind,
                op,
                item_query,
            } => {
                self.step_container_action(
                    &player,
                    &open_container,
                    &player_inventory,
                    chunks_ref,
                    env_ref,
                    kind,
                    op,
                    item_query,
                    &mc,
                    &mut intent,
                    &mut rationale_text,
                );
            }
            BotDirective::CraftItem { item_query, count } => {
                self.step_craft_item(
                    &player,
                    &open_container,
                    &player_inventory,
                    chunks_ref,
                    env_ref,
                    &item_query,
                    count,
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
            BotDirective::ComeToPlayer {
                target_name,
                distance,
                offset_behind,
            } => {
                let target_player = target_name
                    .as_deref()
                    .and_then(|nm| {
                        let nl = nm.to_lowercase();
                        raw_entities.iter().find(|e| e.kind == EntityKind::Player && e.tag.to_lowercase() == nl)
                    })
                    .or_else(|| {
                        raw_entities
                            .iter()
                            .filter(|e| e.kind == EntityKind::Player)
                            .min_by(|a, b| {
                                player
                                    .position
                                    .distance(a.position)
                                    .partial_cmp(&player.position.distance(b.position))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                    });
                if let Some(target) = target_player {
                    let goal = if offset_behind > 0.2 {
                        let tyaw = pvp_snap_opt
                            .as_ref()
                            .and_then(|s| {
                                s.entities
                                    .iter()
                                    .find(|(_, e)| e.id == target.id)
                                    .and_then(|(eid, _)| s.entity_telemetry.get(eid))
                                    .map(|t| t.yaw_deg)
                            })
                            .unwrap_or(player.yaw_deg);
                        let yrad = tyaw.to_radians();
                        Vec3::new(
                            target.position.x + yrad.sin() * offset_behind,
                            target.position.y,
                            target.position.z - yrad.cos() * offset_behind,
                        )
                    } else {
                        target.position
                    };
                    let horiz = ((goal.x - player.position.x).powi(2) + (goal.z - player.position.z).powi(2)).sqrt();
                    let reach_thresh = if offset_behind > 0.2 { 1.1 } else { distance };
                    if horiz <= reach_thresh || self.directive_timer_ticks <= 1 {
                        let (yaw, pitch) = look_angles(eye, Vec3::new(target.position.x, target.position.y + 1.5, target.position.z));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        self.active_directive = BotDirective::StopHold;
                        rationale_text = format!("Arrived near {}", target.tag);
                    } else {
                        self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                        if let Some(chunks) = chunks_ref {
                            intent = self.chunk_nav.step_toward(&player, chunks, env_ref, goal, horiz > reach_thresh + 2.5);
                        } else {
                            let (yaw, pitch) = look_angles(eye, Vec3::new(goal.x, goal.y + 1.4, goal.z));
                            intent.target_yaw_deg = Some(yaw);
                            intent.target_pitch_deg = Some(pitch);
                            intent.move_w = true;
                            intent.sprint = horiz > reach_thresh + 2.5;
                        }
                        rationale_text = format!("Moving to {} ({horiz:.1}m)", target.tag);
                    }
                } else {
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = "No target player nearby".to_string();
                }
            }
            BotDirective::MoveRelative {
                forward,
                right,
                sprint,
                jump,
            } => {
                let goal = *self.relative_goal.get_or_insert_with(|| {
                    let yrad = player.yaw_deg.to_radians();
                    let sin_y = yrad.sin();
                    let cos_y = yrad.cos();
                    let fx = -sin_y;
                    let fz = cos_y;
                    let rx = -cos_y;
                    let rz = -sin_y;
                    Vec3::new(
                        player.position.x + fx * forward + rx * right,
                        player.position.y,
                        player.position.z + fz * forward + rz * right,
                    )
                });
                let horiz = ((goal.x - player.position.x).powi(2) + (goal.z - player.position.z).powi(2)).sqrt();
                if horiz <= 0.7 || self.directive_timer_ticks <= 1 {
                    self.relative_goal = None;
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = "Finished relative movement".to_string();
                } else {
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if let Some(chunks) = chunks_ref {
                        intent = self.chunk_nav.step_toward(&player, chunks, env_ref, goal, sprint);
                    } else {
                        let (yaw, pitch) = look_angles(eye, Vec3::new(goal.x, goal.y + 1.4, goal.z));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        intent.move_w = true;
                        intent.sprint = sprint;
                    }
                    if jump && player.on_ground && self.tick_counter % 12 == 0 {
                        intent.jump = true;
                    }
                    rationale_text = format!("Moving to relative target ({horiz:.1}m left)");
                }
            }
            BotDirective::MoveDirection {
                cardinal,
                blocks,
                sprint,
            } => {
                let goal = *self.relative_goal.get_or_insert_with(|| {
                    let (dx, dz) = match cardinal.as_str() {
                        "north" => (0.0, -blocks),
                        "south" => (0.0, blocks),
                        "east" => (blocks, 0.0),
                        "west" => (-blocks, 0.0),
                        _ => (0.0, -blocks),
                    };
                    Vec3::new(player.position.x + dx, player.position.y, player.position.z + dz)
                });
                let horiz = ((goal.x - player.position.x).powi(2) + (goal.z - player.position.z).powi(2)).sqrt();
                if horiz <= 0.8 || self.directive_timer_ticks <= 1 {
                    self.relative_goal = None;
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = format!("Finished walking {cardinal}");
                } else {
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if let Some(chunks) = chunks_ref {
                        intent = self.chunk_nav.step_toward(&player, chunks, env_ref, goal, sprint);
                    } else {
                        let (yaw, pitch) = look_angles(eye, Vec3::new(goal.x, goal.y + 1.4, goal.z));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        intent.move_w = true;
                        intent.sprint = sprint;
                    }
                    rationale_text = format!("Walking {cardinal} ({horiz:.1}m left)");
                }
            }
            BotDirective::Turn {
                yaw_delta_deg,
                pitch_deg,
                look_dir,
            } => {
                let (ty, tp) = *self.turn_target.get_or_insert_with(|| {
                    let target_yaw = if let Some(delta) = yaw_delta_deg {
                        wrap_angle_deg(player.yaw_deg + delta)
                    } else if let Some(ref d) = look_dir {
                        match d.as_str() {
                            "north" => 180.0,
                            "south" => 0.0,
                            "east" => -90.0,
                            "west" => 90.0,
                            "around" => wrap_angle_deg(player.yaw_deg + 180.0),
                            _ => player.yaw_deg,
                        }
                    } else {
                        player.yaw_deg
                    };
                    let target_pitch = pitch_deg.unwrap_or(player.pitch_deg).clamp(-89.0, 89.0);
                    (target_yaw, target_pitch)
                });
                intent.target_yaw_deg = Some(ty);
                intent.target_pitch_deg = Some(tp);
                self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                let dy = wrap_angle_deg(ty - player.yaw_deg).abs();
                let dp = (tp - player.pitch_deg).abs();
                if (dy < 4.0 && dp < 4.0) || self.directive_timer_ticks == 0 {
                    self.turn_target = None;
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = "Completed turn".to_string();
                } else {
                    rationale_text = format!("Turning (yaw={ty:.0}°, pitch={tp:.0}°)");
                }
            }
            BotDirective::Wait { .. } => {
                if self.directive_timer_ticks <= 1 {
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = "Wait finished".to_string();
                } else {
                    self.directive_timer_ticks -= 1;
                    rationale_text = format!("Waiting ({} ticks left)", self.directive_timer_ticks);
                }
            }
            BotDirective::HoldShield { .. } => {
                let off_is_shield = player_inventory.get(&45).map_or(false, |&(id, cnt)| cnt > 0 && mc_item_name(id) == "shield");
                if !off_is_shield {
                    if let Some((slot, _, _)) = (9u16..45)
                        .filter_map(|s| {
                            let &(id, cnt) = player_inventory.get(&s)?;
                            if cnt > 0 && mc_item_name(id) == "shield" { Some((s, id, cnt)) } else { None }
                        })
                        .next()
                    {
                        mc.send_control(McControlCommand::SwapSlot {
                            container_id: 0,
                            state_id: 0,
                            slot: slot as i16,
                            button: 40,
                        });
                    } else {
                        mc.send_chat("no shield on me right now".to_string());
                        self.active_directive = BotDirective::StopHold;
                        rationale_text = "No shield in inventory".to_string();
                    }
                }
                if matches!(self.active_directive, BotDirective::HoldShield { .. }) {
                    if !mc.state.lock().map_or(false, |s| s.using_item) {
                        mc.send_control(McControlCommand::UseHeldItem { hand: 1 });
                    }
                    intent.want_rmb = true;
                    if let Some(target) = find_entity(&None) {
                        let (yaw, pitch) = look_angles(eye, Vec3::new(target.position.x, target.position.y + 1.4, target.position.z));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                    }
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if self.directive_timer_ticks == 0 {
                        mc.send_control(McControlCommand::StopUsingItem);
                        self.active_directive = BotDirective::StopHold;
                        rationale_text = "Lowered shield".to_string();
                    } else {
                        rationale_text = format!("Holding shield ({} ticks left)", self.directive_timer_ticks);
                    }
                }
            }
            BotDirective::AttackOnce { target_name } => {
                if let Some(target) = find_entity(&target_name) {
                    let d = player.position.distance(target.position);
                    let (yaw, pitch) = look_angles(eye, Vec3::new(target.position.x, target.position.y + 1.1, target.position.z));
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    intent.target_id = Some(target.id.clone());
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if d <= 2.95 {
                        if let Some(eid) = mc.state.lock().ok().and_then(|s| {
                            s.entities.iter().find(|(_, e)| e.tag.eq_ignore_ascii_case(&target.tag)).map(|(&id, _)| id)
                        }) {
                            mc.send_control(McControlCommand::AttackEntity { entity_id: eid });
                        }
                        self.sparring_authorized = false;
                        self.sync_protected_names();
                        self.active_directive = BotDirective::StopHold;
                        rationale_text = format!("Landed single hit on {}", target.tag);
                    } else if self.directive_timer_ticks == 0 {
                        self.sparring_authorized = false;
                        self.sync_protected_names();
                        self.active_directive = BotDirective::StopHold;
                    } else if let Some(chunks) = chunks_ref {
                        intent = self.chunk_nav.step_toward(&player, chunks, env_ref, target.position, d > 4.0);
                    } else {
                        intent.move_w = true;
                        intent.sprint = d > 4.0;
                    }
                } else {
                    self.sparring_authorized = false;
                    self.sync_protected_names();
                    self.active_directive = BotDirective::StopHold;
                }
            }
            BotDirective::AttackMob { mob_query, .. } => {
                let q_lower = mob_query.as_deref().unwrap_or("mob").to_lowercase();
                let mut mob_targets: Vec<_> = raw_entities
                    .iter()
                    .filter(|e| {
                        e.kind == EntityKind::Mob
                            && (q_lower == "mob" || q_lower == "monster" || q_lower == "hostile" || e.tag.to_lowercase().contains(&q_lower))
                    })
                    .cloned()
                    .collect();
                mob_targets.sort_by(|a, b| {
                    player
                        .position
                        .distance(a.position)
                        .partial_cmp(&player.position.distance(b.position))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                if mob_targets.is_empty() || self.directive_timer_ticks <= 1 {
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = "No matching mobs nearby".to_string();
                } else {
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if let Some(ref snap) = pvp_snap_opt {
                        let (c_intent, c_tactic, c_rationale) = self.evaluate_and_execute_pvp(
                            snap,
                            &mob_targets[..1],
                            &live_voxels,
                            &mc,
                            dt_ms,
                        );
                        intent = c_intent;
                        tactic_label = c_tactic;
                        rationale_text = c_rationale;
                    }
                }
            }
            BotDirective::ShootBow { target_name, .. } => {
                let bow_slot = (36u16..=44)
                    .filter_map(|s| {
                        let &(id, cnt) = player_inventory.get(&s)?;
                        if cnt > 0 && mc_item_name(id) == "bow" { Some((s - 35) as u8) } else { None }
                    })
                    .next();
                let target_ent = target_name
                    .as_deref()
                    .and_then(|q| {
                        let ql = q.to_lowercase();
                        raw_entities.iter().find(|e| e.tag.to_lowercase().contains(&ql))
                    })
                    .or_else(|| find_entity(&None));
                if let (Some(hb), Some(target)) = (bow_slot, target_ent) {
                    mc.send_control(McControlCommand::SelectSlot { slot: hb });
                    intent.desired_slot = Some(hb);
                    let d = player.position.distance(target.position);
                    let pitch_comp = -(d * 0.45).clamp(0.0, 14.0);
                    let (yaw, base_pitch) = look_angles(eye, Vec3::new(target.position.x, target.position.y + 1.3, target.position.z));
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some((base_pitch + pitch_comp).clamp(-85.0, 85.0));
                    if self.bow_draw_ticks == 0 {
                        mc.send_control(McControlCommand::UseHeldItem { hand: 0 });
                    }
                    self.bow_draw_ticks += 1;
                    self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                    if self.bow_draw_ticks >= 32 {
                        mc.send_control(McControlCommand::StopUsingItem);
                        self.bow_draw_ticks = 0;
                        self.shots_remaining = self.shots_remaining.saturating_sub(1);
                        if self.shots_remaining == 0 || self.directive_timer_ticks == 0 {
                            self.sparring_authorized = false;
                            self.sync_protected_names();
                            self.active_directive = BotDirective::StopHold;
                            rationale_text = format!("Fired bow at {}", target.tag);
                        }
                    } else {
                        rationale_text = format!("Drawing bow ({}/32) on {}", self.bow_draw_ticks, target.tag);
                    }
                } else {
                    if bow_slot.is_none() {
                        mc.send_chat("no bow in my hotbar right now".to_string());
                    }
                    self.sparring_authorized = false;
                    self.sync_protected_names();
                    self.active_directive = BotDirective::StopHold;
                }
            }
            BotDirective::ThrowPearl { target_name, x, y, z } => {
                let pearl_slot = (36u16..=44)
                    .filter_map(|s| {
                        let &(id, cnt) = player_inventory.get(&s)?;
                        if cnt > 0 && mc_item_name(id) == "ender_pearl" { Some((s - 35) as u8) } else { None }
                    })
                    .next();
                if let Some(hb) = pearl_slot {
                    if let Some(tx) = x {
                        let ty = y.unwrap_or(player.position.y);
                        let tz = z.unwrap_or(player.position.z);
                        let (yaw, pitch) = look_angles(eye, Vec3::new(tx, ty + 1.0, tz));
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some((pitch - 8.0).clamp(-80.0, 45.0));
                    } else if let Some(ref tn) = target_name {
                        if let Some(t) = find_entity(&Some(tn.clone())) {
                            let (yaw, pitch) = look_angles(eye, Vec3::new(t.position.x, t.position.y + 1.0, t.position.z));
                            intent.target_yaw_deg = Some(yaw);
                            intent.target_pitch_deg = Some((pitch - 6.0).clamp(-80.0, 45.0));
                        }
                    }
                    mc.send_control(McControlCommand::SelectSlot { slot: hb });
                    mc.send_control(McControlCommand::UseHeldItem { hand: 0 });
                } else {
                    mc.send_chat("no ender pearls on my hotbar".to_string());
                }
                self.active_directive = BotDirective::StopHold;
                rationale_text = "Executed ThrowPearl".to_string();
            }
            BotDirective::PlaceBlock {
                query,
                target_offset,
                ..
            } => {
                let hb_opt = (36u16..=44)
                    .filter_map(|s| {
                        let &(id, cnt) = player_inventory.get(&s)?;
                        if cnt <= 0 {
                            return None;
                        }
                        let matched = query
                            .as_deref()
                            .filter(|q| *q != "block" && *q != "blocks")
                            .map_or_else(|| is_placeable_block_item(id), |q| item_matches_query(id, q));
                        if matched { Some((s - 35) as u8) } else { None }
                    })
                    .next();
                if let Some(hb) = hb_opt {
                    mc.send_control(McControlCommand::SelectSlot { slot: hb });
                    intent.desired_slot = Some(hb);
                    if self.pillar_remaining > 0 {
                        intent.target_pitch_deg = Some(86.0);
                        intent.target_yaw_deg = Some(player.yaw_deg);
                        if player.on_ground && self.tick_counter % 10 == 0 {
                            intent.jump = true;
                            let fx = player.position.x.floor() as i32;
                            let fy = player.position.y.floor() as i32 - 1;
                            let fz = player.position.z.floor() as i32;
                            mc.send_control(McControlCommand::PlaceBlockAt { x: fx, y: fy, z: fz, face: 1 });
                            self.pillar_remaining -= 1;
                            if self.pillar_remaining == 0 {
                                self.active_directive = BotDirective::StopHold;
                            }
                        }
                        self.directive_timer_ticks = self.directive_timer_ticks.saturating_sub(1);
                        if self.directive_timer_ticks == 0 {
                            self.active_directive = BotDirective::StopHold;
                        }
                        rationale_text = format!("Pillaring up ({} remaining)", self.pillar_remaining);
                    } else {
                        let yrad = player.yaw_deg.to_radians();
                        let fx = -yrad.sin();
                        let fz = yrad.cos();
                        let rx = -yrad.cos();
                        let rz = -yrad.sin();
                        let wx = (player.position.x + rx * target_offset[0] as f32 + fx * target_offset[2] as f32).floor() as i32;
                        let wy = player.position.y.floor() as i32 + target_offset[1];
                        let wz = (player.position.z + rz * target_offset[0] as f32 + fz * target_offset[2] as f32).floor() as i32;
                        mc.send_control(McControlCommand::PlaceBlockAt { x: wx, y: wy - 1, z: wz, face: 1 });
                        self.active_directive = BotDirective::StopHold;
                        rationale_text = format!("Placed block at ({wx},{wy},{wz})");
                    }
                } else {
                    mc.send_chat("no building blocks on my hotbar".to_string());
                    self.active_directive = BotDirective::StopHold;
                }
            }
            BotDirective::BreakBlock { target_offset, .. } => {
                let target_blk = *self.mining_target.get_or_insert_with(|| {
                    let yrad = player.yaw_deg.to_radians();
                    let fx = -yrad.sin();
                    let fz = yrad.cos();
                    let rx = -yrad.cos();
                    let rz = -yrad.sin();
                    let wx = (player.position.x + rx * target_offset[0] as f32 + fx * target_offset[2] as f32).floor() as i32;
                    let mut wy = player.position.y.floor() as i32 + target_offset[1];
                    let wz = (player.position.z + rz * target_offset[0] as f32 + fz * target_offset[2] as f32).floor() as i32;
                    if let Some(chunks) = chunks_ref {
                        if !chunks.is_solid(wx, wy, wz) && chunks.is_solid(wx, wy + 1, wz) {
                            wy += 1;
                        }
                    }
                    [wx, wy, wz]
                });
                let (yaw, pitch) = look_angles(
                    eye,
                    Vec3::new(target_blk[0] as f32 + 0.5, target_blk[1] as f32 + 0.5, target_blk[2] as f32 + 0.5),
                );
                intent.target_yaw_deg = Some(yaw);
                intent.target_pitch_deg = Some(pitch);
                if self.mining_ticks == 0 {
                    mc.send_control(McControlCommand::StartBreakBlock {
                        x: target_blk[0],
                        y: target_blk[1],
                        z: target_blk[2],
                        face: 1,
                    });
                } else if self.mining_ticks % 6 == 0 {
                    mc.send_control(McControlCommand::SwingHand);
                }
                self.mining_ticks += 1;
                if self.mining_ticks >= 24 {
                    mc.send_control(McControlCommand::FinishBreakBlock {
                        x: target_blk[0],
                        y: target_blk[1],
                        z: target_blk[2],
                        face: 1,
                    });
                    self.mining_target = None;
                    self.mining_ticks = 0;
                    self.active_directive = BotDirective::StopHold;
                    rationale_text = format!("Broke block at ({},{},{})", target_blk[0], target_blk[1], target_blk[2]);
                } else {
                    rationale_text = format!("Mining ({},{},{}) ({}/24)", target_blk[0], target_blk[1], target_blk[2], self.mining_ticks);
                }
            }
            BotDirective::SayChat { text } => {
                mc.send_chat(text);
                self.active_directive = BotDirective::StopHold;
                rationale_text = "Sent requested chat message".to_string();
            }
        }
        }

        // 3. Non-combat terrain assist + humanized KB jump-reset in combat
        if let Some((ref env, _, phys_tick, last_kb_tick, last_kb_mag)) = sense_opt {
            if !reflex_override && !in_combat && intent.move_w {
                if env.in_water {
                    intent.jump = true;
                } else if env.ledge_ahead_jumpable && player.on_ground {
                    intent.jump = true;
                } else if env.wall_ahead {
                    if env.open_left {
                        intent.move_a = true;
                    } else if env.open_right {
                        intent.move_d = true;
                    }
                } else if (env.cliff_ahead || env.hazard_ahead)
                    && !matches!(self.active_directive, BotDirective::Retreat { .. } | BotDirective::SpeedBridge { .. })
                {
                    intent.move_w = false;
                    intent.sprint = false;
                    if env.open_left {
                        intent.move_a = true;
                    } else if env.open_right {
                        intent.move_d = true;
                    }
                }
            }

            if !reflex_override && in_combat {
                if last_kb_tick > 0
                    && phys_tick > last_kb_tick
                    && phys_tick.saturating_sub(last_kb_tick) <= 3
                    && last_kb_mag > 0.15
                    && player.on_ground
                {
                    if self.kb_jump_rolled_tick != last_kb_tick {
                        self.kb_jump_rolled_tick = last_kb_tick;
                        let roll = (last_kb_tick.wrapping_mul(6364136223846793005) >> 33) % 100;
                        self.kb_jump_approved = roll < 55;
                    }
                    if self.kb_jump_approved {
                        intent.jump = true;
                        intent.sprint = true;
                    }
                }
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

    fn evaluate_and_execute_pvp(
        &mut self,
        snap: &crate::mc_client::LivePvpSnapshot,
        allowed_targets: &[SceneEntity],
        live_voxels: &VisibleVoxelMap,
        mc: &McClientHandle,
        dt_ms: u64,
    ) -> (MotorIntent, String, String) {
        let env = EnvironmentState::build_full(
            self.tick_counter,
            &snap.player,
            &snap.chunk_world,
            &snap.entities,
            &snap.entity_types,
            &snap.entity_telemetry,
            &snap.player_inventory,
            allowed_targets,
            &self.utility_evaluator.config,
            &snap.self_telemetry,
        );
        let eval = self.utility_evaluator.evaluate(&env);
        let exec = self
            .pvp_executor
            .execute(&eval, &env, &mut self.utility_evaluator, dt_ms);
        for cmd in exec.commands {
            mc.send_control(cmd);
        }

        let kctx = self.knowledge.query_context(
            self.sim.ruleset,
            snap.player.hp,
            allowed_targets.first().map(|e| e.tag.as_str()),
            false,
            env.primary_target.as_ref().map(|t| t.dist),
        );
        self.last_rule_ids = kctx.active_rule_ids;
        self.last_doc_ids = kctx.active_doc_ids;
        let obs = self.perception.observe(
            &snap.player,
            allowed_targets,
            live_voxels,
            self.sim.ruleset,
            &kctx.conditioning_vec,
            &mut self.guard,
        );
        self.last_obs = Some(obs);

        (exec.intent, exec.tactic_label, exec.rationale)
    }

    fn step_shulker_gear_up(
        &mut self,
        player: &OwnPlayerState,
        open_container: &Option<OpenContainerState>,
        player_inventory: &HashMap<u16, (i32, i32)>,
        chunks_ref: Option<&ChunkWorld>,
        env_ref: Option<&EnvironmentSense>,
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
                    if let Some(chunks) = chunks_ref {
                        *intent = self.chunk_nav.step_toward(
                            player,
                            chunks,
                            env_ref,
                            center,
                            dist > 4.5,
                        );
                    } else {
                        intent.move_w = true;
                        intent.sprint = dist > 4.5;
                    }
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
                                .and_then(|&(id, _)| armor_piece_info(id).filter(|&(s, _)| s == step))
                                .map(|(_, t)| t)
                                .unwrap_or(0);
                            let best = (9u16..45)
                                .filter_map(|s| {
                                    let &(id, _) = player_inventory.get(&s)?;
                                    let (sk, t) = armor_piece_info(id)?;
                                    if sk == step && t > current_tier {
                                        Some((s, t))
                                    } else {
                                        None
                                    }
                                })
                                .max_by_key(|&(_, t)| t);
                            if let Some((best_slot, _)) = best {
                                if current_tier == 0 {
                                    mc.send_control(McControlCommand::QuickMoveSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: best_slot as i16,
                                    });
                                } else {
                                    // Occupied armor slot swap: pickup new -> swap onto armor_slot -> return old
                                    mc.send_control(McControlCommand::PickupSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: best_slot as i16,
                                        button: 0,
                                    });
                                    mc.send_control(McControlCommand::PickupSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: armor_slot as i16,
                                        button: 0,
                                    });
                                    mc.send_control(McControlCommand::PickupSlot {
                                        container_id: 0,
                                        state_id: 0,
                                        slot: best_slot as i16,
                                        button: 0,
                                    });
                                }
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

    fn step_equip_inventory(
        &mut self,
        player_inventory: &HashMap<u16, (i32, i32)>,
        mc: &McClientHandle,
        filter: Option<String>,
        include_offhand: bool,
        include_weapon: bool,
        intent: &mut MotorIntent,
        rationale_text: &mut String,
    ) {
        if self.inv_task.is_none() {
            self.inv_task = Some(InventoryTask {
                kind: InventoryTaskKind::EquipArmor {
                    step: 0,
                    sub: 0,
                    held_slot: None,
                    filter,
                    include_offhand,
                    include_weapon,
                },
                wait_ticks: 0,
                notes: Vec::new(),
            });
        }
        let Some(mut task) = self.inv_task.take() else {
            return;
        };
        let InventoryTaskKind::EquipArmor {
            mut step,
            mut sub,
            mut held_slot,
            ref filter,
            include_offhand,
            include_weapon,
        } = task.kind
        else {
            return;
        };

        if task.wait_ticks > 0 {
            task.wait_ticks -= 1;
            self.inv_task = Some(task);
            return;
        }

        let mut done = false;
        match step {
            0..=3 => {
                let armor_slot = 5 + step as u16;
                let want_elytra = step == 1
                    && filter
                        .as_deref()
                        .is_some_and(|f| f.to_lowercase().contains("elytra"));
                let piece_ok = match filter.as_deref() {
                    Some("helmet") => step == 0,
                    Some("chestplate") | Some("elytra") => step == 1,
                    Some("leggings") => step == 2,
                    Some("boots") => step == 3,
                    _ => true,
                };

                if !piece_ok {
                    step += 1;
                } else if sub == 0 {
                    let current_tier = player_inventory
                        .get(&armor_slot)
                        .and_then(|&(id, _)| armor_piece_info(id).filter(|&(s, _)| s == step))
                        .map(|(_, t)| t)
                        .unwrap_or(0);
                    let best = (9u16..45)
                        .filter_map(|s| {
                            let &(id, cnt) = player_inventory.get(&s)?;
                            if cnt <= 0 {
                                return None;
                            }
                            if let Some(ref f) = filter {
                                if !item_matches_query(id, f) {
                                    return None;
                                }
                            }
                            if want_elytra && is_elytra(id) {
                                return Some((s, id, 10u8));
                            }
                            let (sk, t) = armor_piece_info(id)?;
                            if sk == step && (t > current_tier || want_elytra || filter.is_some()) {
                                Some((s, id, t))
                            } else {
                                None
                            }
                        })
                        .max_by_key(|&(_, _, t)| t);

                    if let Some((best_slot, item_id, _)) = best {
                        task.notes.push(mc_item_name(item_id).replace('_', " "));
                        let occupied = player_inventory
                            .get(&armor_slot)
                            .map_or(false, |&(id, cnt)| id > 0 && cnt > 0);
                        if !occupied {
                            mc.send_control(McControlCommand::QuickMoveSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: best_slot as i16,
                            });
                            task.wait_ticks = 2;
                            step += 1;
                        } else {
                            mc.send_control(McControlCommand::PickupSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: best_slot as i16,
                                button: 0,
                            });
                            held_slot = Some(best_slot);
                            sub = 1;
                            task.wait_ticks = 2;
                        }
                    } else {
                        step += 1;
                    }
                } else if sub == 1 {
                    mc.send_control(McControlCommand::PickupSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: armor_slot as i16,
                        button: 0,
                    });
                    sub = 2;
                    task.wait_ticks = 2;
                } else {
                    if let Some(old_dst) = held_slot {
                        mc.send_control(McControlCommand::PickupSlot {
                            container_id: 0,
                            state_id: 0,
                            slot: old_dst as i16,
                            button: 0,
                        });
                    }
                    held_slot = None;
                    sub = 0;
                    step += 1;
                    task.wait_ticks = 2;
                }
            }
            4 => {
                if include_offhand {
                    let has_off = player_inventory
                        .get(&45)
                        .map_or(false, |&(id, _)| matches!(classify_mc_item(id), LootCategory::Totem) || id == 1325);
                    if !has_off {
                        if let Some(s) = (9u16..45).find(|slot| {
                            player_inventory.get(slot).map_or(false, |&(id, cnt)| {
                                cnt > 0 && (id == 1333 || id == 1325)
                            })
                        }) {
                            let id = player_inventory[&s].0;
                            task.notes.push(format!("offhand {}", mc_item_name(id).replace('_', " ")));
                            mc.send_control(McControlCommand::SwapSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: s as i16,
                                button: 40,
                            });
                        }
                    }
                }
                step = 5;
                task.wait_ticks = 2;
            }
            5 => {
                if include_weapon {
                    let best_w = (9u16..45)
                        .filter_map(|s| {
                            let &(id, cnt) = player_inventory.get(&s)?;
                            if cnt > 0 {
                                weapon_tier(id).map(|t| (s, id, t))
                            } else {
                                None
                            }
                        })
                        .max_by_key(|&(_, _, t)| t);
                    if let Some((best_slot, id, _)) = best_w {
                        task.notes.push(mc_item_name(id).replace('_', " "));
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
                }
                step = 6;
                task.wait_ticks = 2;
            }
            _ => {
                if !task.notes.is_empty() {
                    mc.send_chat(format!("equipped {} from inventory", task.notes.join(", ")));
                } else {
                    let wearing_any = (5u16..=8).any(|s| {
                        player_inventory
                            .get(&s)
                            .map_or(false, |&(id, cnt)| id > 0 && cnt > 0)
                    });
                    if wearing_any {
                        mc.send_chat("already wearing the best armor in my inventory".to_string());
                    } else if !self.known_shulkers.is_empty() {
                        mc.send_chat("no armor in my inventory right now (there's a shulker nearby if you want me to loot it)".to_string());
                    } else {
                        mc.send_chat("no armor in my inventory right now".to_string());
                    }
                }
                self.active_directive = BotDirective::StopHold;
                done = true;
            }
        }

        *rationale_text = format!("Equipping from inventory (step={step})");
        if !done {
            task.kind = InventoryTaskKind::EquipArmor {
                step,
                sub,
                held_slot,
                filter: filter.clone(),
                include_offhand,
                include_weapon,
            };
            self.inv_task = Some(task);
        }
    }

    fn step_unequip_armor(
        &mut self,
        player_inventory: &HashMap<u16, (i32, i32)>,
        mc: &McClientHandle,
        filter: Option<String>,
        rationale_text: &mut String,
    ) {
        if self.inv_task.is_none() {
            self.inv_task = Some(InventoryTask {
                kind: InventoryTaskKind::UnequipArmor { step: 0, filter },
                wait_ticks: 0,
                notes: Vec::new(),
            });
        }
        let Some(mut task) = self.inv_task.take() else {
            return;
        };
        let InventoryTaskKind::UnequipArmor {
            mut step,
            ref filter,
        } = task.kind
        else {
            return;
        };
        if task.wait_ticks > 0 {
            task.wait_ticks -= 1;
            self.inv_task = Some(task);
            return;
        }
        if step < 4 {
            let armor_slot = 5 + step as u16;
            if let Some(&(id, cnt)) = player_inventory.get(&armor_slot) {
                if id > 0 && cnt > 0 && filter.as_deref().map_or(true, |f| item_matches_query(id, f)) {
                    task.notes.push(mc_item_name(id).replace('_', " "));
                    mc.send_control(McControlCommand::QuickMoveSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: armor_slot as i16,
                    });
                    task.wait_ticks = 2;
                }
            }
            step += 1;
            task.kind = InventoryTaskKind::UnequipArmor {
                step,
                filter: filter.clone(),
            };
            self.inv_task = Some(task);
            *rationale_text = "Unequipping armor".to_string();
        } else {
            if task.notes.is_empty() {
                mc.send_chat("wasn't wearing matching armor".to_string());
            } else {
                mc.send_chat(format!("took off {}", task.notes.join(", ")));
            }
            self.active_directive = BotDirective::StopHold;
            *rationale_text = "Finished unequipping armor".to_string();
        }
    }

    fn step_organize_inventory(
        &mut self,
        player_inventory: &HashMap<u16, (i32, i32)>,
        mc: &McClientHandle,
        rationale_text: &mut String,
    ) {
        if self.inv_task.is_none() {
            self.inv_task = Some(InventoryTask {
                kind: InventoryTaskKind::Organize { step: 0 },
                wait_ticks: 0,
                notes: Vec::new(),
            });
        }
        let Some(mut task) = self.inv_task.take() else {
            return;
        };
        let InventoryTaskKind::Organize { mut step } = task.kind else {
            return;
        };
        if task.wait_ticks > 0 {
            task.wait_ticks -= 1;
            self.inv_task = Some(task);
            return;
        }
        // step 0..=7 maps best role items to hotbar slots 1..9 & offhand
        let target: Option<(u16, i8)> = match step {
            0 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && mc_item_name(id).ends_with("_sword")))
                .max_by_key(|s| weapon_tier(player_inventory[s].0).unwrap_or(0))
                .map(|s| (s, 0)),
            1 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && mc_item_name(id).ends_with("_axe")))
                .max_by_key(|s| weapon_tier(player_inventory[s].0).unwrap_or(0))
                .map(|s| (s, 1)),
            2 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && matches!(id, 922 | 1370 | 1082)))
                .next()
                .map(|s| (s, 2)),
            3 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && food_nutrition_tier(id).is_some()))
                .max_by_key(|s| food_nutrition_tier(player_inventory[s].0).unwrap_or(0))
                .map(|s| (s, 3)),
            4 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && id == 1144))
                .next()
                .map(|s| (s, 5)),
            5 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && id == 1041))
                .next()
                .map(|s| (s, 6)),
            6 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && matches!(id, 62..=74 | 349)))
                .next()
                .map(|s| (s, 7)),
            7 => (9u16..45)
                .filter(|s| player_inventory.get(s).map_or(false, |&(id, c)| c > 0 && matches!(id, 1333 | 1325)))
                .next()
                .map(|s| (s, 40)),
            _ => None,
        };
        if let Some((slot, button)) = target {
            let expected_slot = if button == 40 { 45 } else { 36 + button as u16 };
            if slot != expected_slot {
                mc.send_control(McControlCommand::SwapSlot {
                    container_id: 0,
                    state_id: 0,
                    slot: slot as i16,
                    button,
                });
                task.wait_ticks = 2;
            }
        }
        if step < 8 {
            step += 1;
            task.kind = InventoryTaskKind::Organize { step };
            self.inv_task = Some(task);
        } else {
            mc.send_chat("sorted hotbar and offhand".to_string());
            self.active_directive = BotDirective::StopHold;
        }
        *rationale_text = format!("Organizing inventory (step={step})");
    }

    fn step_eat_food(
        &mut self,
        player_inventory: &HashMap<u16, (i32, i32)>,
        prefer_gapple: bool,
        mc: &McClientHandle,
        intent: &mut MotorIntent,
        rationale_text: &mut String,
    ) {
        if self.inv_task.is_none() {
            let best_food = (9u16..45)
                .filter_map(|s| {
                    let &(id, cnt) = player_inventory.get(&s)?;
                    if cnt <= 0 {
                        return None;
                    }
                    let tier = food_nutrition_tier(id)?;
                    let bonus = if prefer_gapple && (id == 1014 || id == 1015) { 20 } else { 0 };
                    Some((s, id, tier + bonus))
                })
                .max_by_key(|&(_, _, score)| score);

            if let Some((slot, _id, _)) = best_food {
                let target_hb = if (36..=44).contains(&slot) {
                    (slot - 35) as u8
                } else {
                    mc.send_control(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: slot as i16,
                        button: 3,
                    });
                    4
                };
                intent.desired_slot = Some(target_hb);
                mc.send_control(McControlCommand::SelectSlot { slot: target_hb });
                mc.send_control(McControlCommand::UseHeldItem { hand: 0 });
                self.inv_task = Some(InventoryTask {
                    kind: InventoryTaskKind::Eat {
                        eating_ticks: 0,
                        prefer_gapple,
                    },
                    wait_ticks: 0,
                    notes: Vec::new(),
                });
                *rationale_text = "Started eating food".to_string();
                return;
            } else {
                mc.send_chat("out of food right now".to_string());
                self.active_directive = BotDirective::StopHold;
                *rationale_text = "No food in inventory".to_string();
                return;
            }
        }
        let Some(mut task) = self.inv_task.take() else {
            return;
        };
        if let InventoryTaskKind::Eat {
            mut eating_ticks,
            prefer_gapple: pg,
        } = task.kind
        {
            eating_ticks += 1;
            if eating_ticks >= 52 {
                mc.send_control(McControlCommand::StopUsingItem);
                self.active_directive = BotDirective::StopHold;
                *rationale_text = "Finished eating".to_string();
            } else {
                task.kind = InventoryTaskKind::Eat {
                    eating_ticks,
                    prefer_gapple: pg,
                };
                self.inv_task = Some(task);
                *rationale_text = format!("Eating ({eating_ticks}/52)");
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_container_action(
        &mut self,
        player: &OwnPlayerState,
        open_container: &Option<OpenContainerState>,
        player_inventory: &HashMap<u16, (i32, i32)>,
        chunks_ref: Option<&ChunkWorld>,
        env_ref: Option<&EnvironmentSense>,
        kind: ContainerKind,
        op: ContainerOp,
        item_query: Option<String>,
        mc: &McClientHandle,
        intent: &mut MotorIntent,
        rationale_text: &mut String,
    ) {
        let Some(chunks) = chunks_ref else {
            mc.send_chat("chunks not loaded yet, give me a sec".to_string());
            self.active_directive = BotDirective::StopHold;
            return;
        };

        if self.container_task.is_none() {
            let block_kind = match kind {
                ContainerKind::EnderChest => BlockKind::EnderChest,
                ContainerKind::Chest => BlockKind::Chest,
                ContainerKind::Shulker => BlockKind::Shulker,
            };
            if let Some(pos) = chunks.find_nearest_block(player.position, block_kind, 24) {
                self.container_task = Some(ContainerTask {
                    op,
                    item_query,
                    target_pos: pos,
                    phase: ContainerPhase::Approach,
                });
            } else if kind == ContainerKind::EnderChest {
                if let Some((slot, _)) = player_inventory
                    .iter()
                    .find(|(_, &(id, cnt))| id == 467 && cnt > 0)
                {
                    if let Some(spot) = chunks.find_adjacent_place_spot(player.position) {
                        if (*slot) >= 36 && (*slot) <= 44 {
                            intent.desired_slot = Some(((*slot) - 35) as u8);
                        } else {
                            mc.send_control(McControlCommand::SwapSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: *slot as i16,
                                button: 7,
                            });
                            intent.desired_slot = Some(8);
                        }
                        let (yaw, pitch) = look_angles(
                            player.eye_position(),
                            Vec3::new(spot[0] as f32 + 0.5, spot[1] as f32, spot[2] as f32 + 0.5),
                        );
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        mc.send_control(McControlCommand::PlaceBlockAt {
                            x: spot[0],
                            y: spot[1] - 1,
                            z: spot[2],
                            face: 1,
                        });
                        self.container_task = Some(ContainerTask {
                            op,
                            item_query,
                            target_pos: spot,
                            phase: ContainerPhase::PlaceWait(0),
                        });
                        *rationale_text = "Placing ender chest from inventory".to_string();
                        return;
                    }
                }
                mc.send_chat("don't see an ender chest nearby and don't have one on me".to_string());
                self.active_directive = BotDirective::StopHold;
                return;
            } else {
                let lbl = if kind == ContainerKind::Shulker { "shulker" } else { "chest" };
                mc.send_chat(format!("don't see any {lbl} nearby"));
                self.active_directive = BotDirective::StopHold;
                return;
            }
        }

        let Some(mut task) = self.container_task.take() else {
            return;
        };
        let eye = player.eye_position();
        let center = Vec3::new(
            task.target_pos[0] as f32 + 0.5,
            task.target_pos[1] as f32 + 0.5,
            task.target_pos[2] as f32 + 0.5,
        );
        let mut keep = true;

        match task.phase {
            ContainerPhase::PlaceWait(t) => {
                if t >= 4 {
                    task.phase = ContainerPhase::Approach;
                } else {
                    task.phase = ContainerPhase::PlaceWait(t + 1);
                }
            }
            ContainerPhase::Approach => {
                let dist = eye.distance(center);
                if dist > 3.2 {
                    *intent = self.chunk_nav.step_toward(player, chunks, env_ref, center, dist > 4.5);
                    *rationale_text = format!("Walking to container at {:?} ({dist:.1}m)", task.target_pos);
                } else {
                    let (yaw, pitch) = look_angles(eye, center);
                    intent.target_yaw_deg = Some(yaw);
                    intent.target_pitch_deg = Some(pitch);
                    mc.send_control(McControlCommand::OpenBlock {
                        x: task.target_pos[0],
                        y: task.target_pos[1],
                        z: task.target_pos[2],
                    });
                    task.phase = ContainerPhase::Opening(0);
                }
            }
            ContainerPhase::Opening(t) => {
                if let Some(oc) = open_container.as_ref().filter(|c| c.container_id != 0) {
                    let container_slots: i16 = match oc.menu_type {
                        0 => 9,
                        1 => 18,
                        2 | 20 => 27,
                        3 => 36,
                        4 => 45,
                        5 => 54,
                        _ => 27,
                    };
                    if task.op == ContainerOp::Inspect {
                        let mut counts: std::collections::BTreeMap<String, i32> = std::collections::BTreeMap::new();
                        for s in 0..(container_slots as u16) {
                            if let Some(&(id, cnt)) = oc.slots.get(&s) {
                                if id > 0 && cnt > 0 {
                                    *counts.entry(mc_item_name(id).replace('_', " ")).or_insert(0) += cnt;
                                }
                            }
                        }
                        if counts.is_empty() {
                            mc.send_chat("looks empty inside".to_string());
                        } else {
                            let desc: Vec<String> = counts
                                .into_iter()
                                .take(6)
                                .map(|(n, c)| if c > 1 { format!("{c}x {n}") } else { n })
                                .collect();
                            mc.send_chat(format!("inside: {}", desc.join(", ")));
                        }
                        task.phase = ContainerPhase::Closing(oc.container_id, 0);
                    } else {
                        let start = if task.op == ContainerOp::Deposit { container_slots } else { 0 };
                        task.phase = ContainerPhase::Transfer {
                            container_id: oc.container_id,
                            container_slots,
                            cursor: start,
                            wait: 0,
                            moved: 0,
                        };
                    }
                } else if t > 45 {
                    mc.send_chat("couldn't open that container (might be blocked)".to_string());
                    self.active_directive = BotDirective::StopHold;
                    keep = false;
                } else {
                    task.phase = ContainerPhase::Opening(t + 1);
                }
            }
            ContainerPhase::Transfer {
                container_id,
                container_slots,
                mut cursor,
                mut wait,
                mut moved,
            } => {
                if wait > 0 {
                    wait -= 1;
                    task.phase = ContainerPhase::Transfer {
                        container_id,
                        container_slots,
                        cursor,
                        wait,
                        moved,
                    };
                } else {
                    let end = if task.op == ContainerOp::Deposit {
                        container_slots + 36
                    } else {
                        container_slots
                    };
                    let mut sent_click = false;
                    while cursor < end {
                        let slot_idx = cursor;
                        cursor += 1;
                        let item_in_slot = open_container
                            .as_ref()
                            .and_then(|oc| oc.slots.get(&(slot_idx as u16)).copied())
                            .or_else(|| {
                                if task.op == ContainerOp::Deposit && slot_idx >= container_slots {
                                    let p_slot = 9 + (slot_idx - container_slots) as u16;
                                    player_inventory.get(&p_slot).copied()
                                } else {
                                    None
                                }
                            });
                        if let Some((id, cnt)) = item_in_slot {
                            if id > 0 && cnt > 0 {
                                let matches = if let Some(ref q) = task.item_query {
                                    item_matches_query(id, q)
                                } else if task.op == ContainerOp::Deposit {
                                    armor_piece_info(id).is_none()
                                        && weapon_tier(id).is_none()
                                        && !matches!(id, 1333 | 1014 | 1015 | 1144)
                                } else {
                                    armor_piece_info(id).is_some()
                                        || weapon_tier(id).is_some()
                                        || food_nutrition_tier(id).is_some()
                                        || matches!(id, 1333 | 1144 | 349 | 1312 | 1428 | 1321 | 1325)
                                };
                                if matches {
                                    let state_id = open_container
                                        .as_ref()
                                        .filter(|c| c.container_id == container_id)
                                        .map(|c| c.state_id)
                                        .unwrap_or(0);
                                    mc.send_control(McControlCommand::QuickMoveSlot {
                                        container_id,
                                        state_id,
                                        slot: slot_idx,
                                    });
                                    moved += 1;
                                    sent_click = true;
                                    wait = 2;
                                    break;
                                }
                            }
                        }
                    }
                    if sent_click && cursor < end {
                        task.phase = ContainerPhase::Transfer {
                            container_id,
                            container_slots,
                            cursor,
                            wait,
                            moved,
                        };
                    } else {
                        let msg = if moved > 0 {
                            if task.op == ContainerOp::Deposit {
                                format!("stashed {moved} stack(s) away")
                            } else {
                                format!("grabbed {moved} stack(s)")
                            }
                        } else {
                            "nothing matching to move".to_string()
                        };
                        mc.send_chat(msg);
                        task.phase = ContainerPhase::Closing(container_id, 0);
                    }
                }
            }
            ContainerPhase::Closing(cid, w) => {
                if w == 0 {
                    mc.send_control(McControlCommand::CloseContainer { container_id: cid });
                }
                if w >= 2 {
                    self.active_directive = BotDirective::StopHold;
                    keep = false;
                } else {
                    task.phase = ContainerPhase::Closing(cid, w + 1);
                }
            }
        }

        if keep {
            self.container_task = Some(task);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_craft_item(
        &mut self,
        player: &OwnPlayerState,
        open_container: &Option<OpenContainerState>,
        player_inventory: &HashMap<u16, (i32, i32)>,
        chunks_ref: Option<&ChunkWorld>,
        env_ref: Option<&EnvironmentSense>,
        item_query: &str,
        count: u8,
        mc: &McClientHandle,
        intent: &mut MotorIntent,
        rationale_text: &mut String,
    ) {
        if self.craft_task.is_none() {
            let nearby_table = chunks_ref
                .and_then(|c| c.find_nearest_block(player.position, BlockKind::CraftingTable, 18));
            match crafting::plan_craft_steps(
                item_query,
                count.max(1) as i32,
                player_inventory,
                nearby_table.is_some(),
            ) {
                Ok((steps, needs_table)) => {
                    let phase = if needs_table && nearby_table.is_some() {
                        CraftPhase::ApproachTable
                    } else if steps.first().is_some_and(|s| s.grid.is_3x3()) && nearby_table.is_none() {
                        CraftPhase::NeedTablePlace(0)
                    } else {
                        CraftPhase::Execute {
                            step_idx: 0,
                            rep: 0,
                            cell_idx: 0,
                            sub: 0,
                            wait: 0,
                            held_src_slot: None,
                        }
                    };
                    self.craft_task = Some(CraftingTask {
                        steps,
                        table_pos: nearby_table,
                        phase,
                    });
                }
                Err(err_msg) => {
                    mc.send_chat(err_msg);
                    self.active_directive = BotDirective::StopHold;
                    return;
                }
            }
        }

        let Some(mut task) = self.craft_task.take() else {
            return;
        };
        let mut keep = true;
        let eye = player.eye_position();

        match task.phase {
            CraftPhase::NeedTablePlace(w) => {
                if w == 0 {
                    let table_slot = (9u16..45).find(|s| {
                        player_inventory
                            .get(s)
                            .map_or(false, |&(id, cnt)| id == 360 && cnt > 0)
                    });
                    if let (Some(slot), Some(chunks)) = (table_slot, chunks_ref) {
                        if let Some(spot) = chunks.find_adjacent_place_spot(player.position) {
                            if (36..=44).contains(&slot) {
                                intent.desired_slot = Some((slot - 35) as u8);
                            } else {
                                mc.send_control(McControlCommand::SwapSlot {
                                    container_id: 0,
                                    state_id: 0,
                                    slot: slot as i16,
                                    button: 7,
                                });
                                intent.desired_slot = Some(8);
                            }
                            let (yaw, pitch) = look_angles(
                                eye,
                                Vec3::new(spot[0] as f32 + 0.5, spot[1] as f32, spot[2] as f32 + 0.5),
                            );
                            intent.target_yaw_deg = Some(yaw);
                            intent.target_pitch_deg = Some(pitch);
                            mc.send_control(McControlCommand::PlaceBlockAt {
                                x: spot[0],
                                y: spot[1] - 1,
                                z: spot[2],
                                face: 1,
                            });
                            task.table_pos = Some(spot);
                            task.phase = CraftPhase::NeedTablePlace(1);
                        } else {
                            mc.send_chat("no spot right next to me to place a crafting table".to_string());
                            self.active_directive = BotDirective::StopHold;
                            keep = false;
                        }
                    } else {
                        mc.send_chat("need a crafting table to craft that".to_string());
                        self.active_directive = BotDirective::StopHold;
                        keep = false;
                    }
                } else if w >= 4 {
                    task.phase = CraftPhase::ApproachTable;
                } else {
                    task.phase = CraftPhase::NeedTablePlace(w + 1);
                }
            }
            CraftPhase::ApproachTable => {
                if let (Some(pos), Some(chunks)) = (task.table_pos, chunks_ref) {
                    let center = Vec3::new(pos[0] as f32 + 0.5, pos[1] as f32 + 0.5, pos[2] as f32 + 0.5);
                    let dist = eye.distance(center);
                    if dist > 3.2 {
                        *intent = self.chunk_nav.step_toward(player, chunks, env_ref, center, dist > 4.5);
                    } else {
                        let (yaw, pitch) = look_angles(eye, center);
                        intent.target_yaw_deg = Some(yaw);
                        intent.target_pitch_deg = Some(pitch);
                        mc.send_control(McControlCommand::OpenBlock {
                            x: pos[0],
                            y: pos[1],
                            z: pos[2],
                        });
                        task.phase = CraftPhase::OpenTable(0);
                    }
                } else {
                    mc.send_chat("couldn't locate crafting table".to_string());
                    self.active_directive = BotDirective::StopHold;
                    keep = false;
                }
            }
            CraftPhase::OpenTable(t) => {
                if let Some(oc) = open_container.as_ref().filter(|c| c.container_id != 0 && c.menu_type == 12) {
                    let _ = oc;
                    task.phase = CraftPhase::Execute {
                        step_idx: 0,
                        rep: 0,
                        cell_idx: 0,
                        sub: 0,
                        wait: 0,
                        held_src_slot: None,
                    };
                } else if t > 45 {
                    mc.send_chat("couldn't open crafting table".to_string());
                    self.active_directive = BotDirective::StopHold;
                    keep = false;
                } else {
                    task.phase = CraftPhase::OpenTable(t + 1);
                }
            }
            CraftPhase::Execute {
                mut step_idx,
                mut rep,
                mut cell_idx,
                mut sub,
                mut wait,
                mut held_src_slot,
            } => {
                if wait > 0 {
                    wait -= 1;
                    task.phase = CraftPhase::Execute {
                        step_idx,
                        rep,
                        cell_idx,
                        sub,
                        wait,
                        held_src_slot,
                    };
                } else if step_idx >= task.steps.len() {
                    let done_name = task
                        .steps
                        .last()
                        .map(|s| s.recipe_name.replace('_', " "))
                        .unwrap_or_else(|| item_query.to_string());
                    mc.send_chat(format!("crafted {done_name}!"));
                    if let Some(oc) = open_container.as_ref().filter(|c| c.container_id != 0) {
                        task.phase = CraftPhase::Closing(oc.container_id, 0);
                    } else {
                        self.active_directive = BotDirective::StopHold;
                        keep = false;
                    }
                } else {
                    let step = task.steps[step_idx].clone();
                    // Transition from 2x2 sub-steps (e.g., crafted crafting_table) to 3x3 table if needed
                    let table_open = open_container
                        .as_ref()
                        .is_some_and(|c| c.container_id != 0 && c.menu_type == 12);
                    if step.grid.is_3x3() && !table_open {
                        if task.table_pos.is_some() {
                            task.phase = CraftPhase::ApproachTable;
                        } else {
                            task.phase = CraftPhase::NeedTablePlace(0);
                        }
                    } else {
                        let (cid, sid, inv_range_start, inv_map): (i32, i32, u16, &HashMap<u16, (i32, i32)>) =
                            if step.grid.is_3x3() {
                                let oc = open_container.as_ref().unwrap();
                                (oc.container_id, oc.state_id, 10, &oc.slots)
                            } else {
                                (0, 0, 9, player_inventory)
                            };
                        let cells = step.grid.cells();
                        while cell_idx < cells.len() && cells[cell_idx].is_none() {
                            cell_idx += 1;
                        }
                        if cell_idx >= cells.len() {
                            // Collect crafted item from slot 0
                            mc.send_control(McControlCommand::QuickMoveSlot {
                                container_id: cid,
                                state_id: sid,
                                slot: 0,
                            });
                            rep += 1;
                            cell_idx = 0;
                            sub = 0;
                            held_src_slot = None;
                            wait = 3;
                            if rep >= step.times {
                                step_idx += 1;
                                rep = 0;
                            }
                            task.phase = CraftPhase::Execute {
                                step_idx,
                                rep,
                                cell_idx,
                                sub,
                                wait,
                                held_src_slot,
                            };
                        } else {
                            let needed: Ingredient = cells[cell_idx].unwrap();
                            let grid_slot = 1 + cell_idx as i16;
                            if sub == 0 {
                                let src = (inv_range_start..(inv_range_start + 36)).find(|s| {
                                    inv_map
                                        .get(s)
                                        .map_or(false, |&(id, c)| c > 0 && needed.matches_item(id))
                                });
                                if let Some(src_u16) = src {
                                    mc.send_control(McControlCommand::PickupSlot {
                                        container_id: cid,
                                        state_id: sid,
                                        slot: src_u16 as i16,
                                        button: 0,
                                    });
                                    held_src_slot = Some(src_u16 as i16);
                                    sub = 1;
                                    wait = 2;
                                    task.phase = CraftPhase::Execute {
                                        step_idx,
                                        rep,
                                        cell_idx,
                                        sub,
                                        wait,
                                        held_src_slot,
                                    };
                                } else {
                                    mc.send_chat("ran out of ingredients mid-craft".to_string());
                                    self.active_directive = BotDirective::StopHold;
                                    keep = false;
                                }
                            } else if sub == 1 {
                                mc.send_control(McControlCommand::PickupSlot {
                                    container_id: cid,
                                    state_id: sid,
                                    slot: grid_slot,
                                    button: 1,
                                });
                                sub = 2;
                                wait = 2;
                                task.phase = CraftPhase::Execute {
                                    step_idx,
                                    rep,
                                    cell_idx,
                                    sub,
                                    wait,
                                    held_src_slot,
                                };
                            } else {
                                if let Some(ret_slot) = held_src_slot {
                                    let had_more = inv_map
                                        .get(&(ret_slot as u16))
                                        .map_or(false, |&(_, c)| c > 0);
                                    // If PickupSlot(0) lifted all items and placed 1, remaining cursor count isn't in inv_map; returning click is safe on empty slot!
                                    let _ = had_more;
                                    mc.send_control(McControlCommand::PickupSlot {
                                        container_id: cid,
                                        state_id: sid,
                                        slot: ret_slot,
                                        button: 0,
                                    });
                                }
                                held_src_slot = None;
                                sub = 0;
                                cell_idx += 1;
                                wait = 2;
                                task.phase = CraftPhase::Execute {
                                    step_idx,
                                    rep,
                                    cell_idx,
                                    sub,
                                    wait,
                                    held_src_slot,
                                };
                            }
                        }
                    }
                }
            }
            CraftPhase::Closing(cid, w) => {
                if w == 0 {
                    mc.send_control(McControlCommand::CloseContainer { container_id: cid });
                }
                if w >= 2 {
                    self.active_directive = BotDirective::StopHold;
                    keep = false;
                } else {
                    task.phase = CraftPhase::Closing(cid, w + 1);
                }
            }
        }

        if let Some(ref _t) = self.craft_task {
            // noop
        } else if keep {
            *rationale_text = format!("Crafting {item_query}");
            self.craft_task = Some(task);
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

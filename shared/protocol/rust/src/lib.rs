use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub const PROTOCOL_VERSION: &str = "1.0.0";
pub const EMBEDDING_DIM: usize = 64;

/// Returns current UNIX epoch time in milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Top-level wire envelope for all IPC / WebSocket messages between bot-manager and bot-engine.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct ProtocolEnvelope {
    pub protocol_version: String,
    pub message_id: String,
    pub bot_id: String,
    pub timestamp_ms: u64,
    pub payload: ProtocolPayload,
}

impl ProtocolEnvelope {
    pub fn new(bot_id: impl Into<String>, payload: ProtocolPayload) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION.to_string(),
            message_id: Uuid::new_v4().to_string(),
            bot_id: bot_id.into(),
            timestamp_ms: now_ms(),
            payload,
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

/// Discriminated union of all protocol messages.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum ProtocolPayload {
    // Handshake & health
    Hello(BotHello),
    Ping { nonce: u64 },
    Pong { nonce: u64 },

    // Manager -> Bot lifecycle commands
    LifecycleCommand(LifecycleCommand),

    // Bot -> Manager status & acknowledgements
    StateChanged(BotStateEvent),
    CommandAck(CommandAck),

    // Real-time telemetry frames
    Telemetry(TelemetryFrame),

    // Continual RL training & checkpoint management
    TriggerTraining(TrainingTrigger),
    TrainingProgress(TrainingProgress),
    PromoteCheckpoint(CheckpointPromotion),
    CheckpointSwapped(CheckpointSwapped),

    // Live knowledge & tactical rule injection
    InjectKnowledge(KnowledgeInjection),
    InjectTacticalRules(TacticalRuleSet),

    // Fast Language AI chat directives & configuration
    ChatDirective {
        sender: String,
        message: String,
    },
    ChatReply {
        sender: String,
        user_message: String,
        bot_reply: String,
        directive: String,
        latency_ms: u64,
        backend: String,
    },
    LlmConfigUpdate(LlmModelConfig),

    // Per-bot persistent mind, persona & episodic memory sync
    SyncMind(BotMind),
    UpdateMind(BotMind),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CombatRuleset {
    Era1_8,
    Era1_9Plus,
}

impl Default for CombatRuleset {
    fn default() -> Self {
        Self::Era1_9Plus
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BotLifecycleState {
    Starting,
    Idle,
    Connecting,
    InLobby,
    InQueue,
    Playing,
    Paused,
    Stopping,
    Error,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RlAlgorithm {
    Ppo,
    Grpo,
}

impl Default for RlAlgorithm {
    fn default() -> Self {
        Self::Ppo
    }
}

/// Static + runtime attestation that the bot-engine obeys strict anti-cheat boundaries.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct LegitimacyAttestation {
    pub packet_spoofing_disabled: bool,
    pub max_reach_blocks: f32,
    pub fov_degrees: f32,
    pub line_of_sight_required: bool,
    pub min_reaction_latency_ms: u32,
    pub max_reaction_latency_ms: u32,
    pub max_cps_cap: f32,
    pub human_motor_trajectory_enforced: bool,
}

impl Default for LegitimacyAttestation {
    fn default() -> Self {
        Self {
            packet_spoofing_disabled: true,
            max_reach_blocks: 3.0,
            fov_degrees: 90.0,
            line_of_sight_required: true,
            min_reaction_latency_ms: 140,
            max_reaction_latency_ms: 220,
            max_cps_cap: 14.0,
            human_motor_trajectory_enforced: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BotHello {
    pub profile_name: String,
    pub engine_version: String,
    pub mc_version: String,
    pub combat_ruleset: CombatRuleset,
    pub active_checkpoint: String,
    pub simulation_mode: bool,
    pub legitimacy: LegitimacyAttestation,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum LifecycleCommand {
    Start {
        server_address: Option<String>,
        simulation_mode: bool,
    },
    Pause {
        reason: Option<String>,
    },
    Stop {
        graceful: bool,
    },
    JoinServer {
        host: String,
        port: u16,
        mc_version: String,
        auth_username: String,
        ruleset: CombatRuleset,
    },
    RunMacro {
        macro_name: String,
        commands: Vec<String>,
        delay_ms: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BotStateEvent {
    pub state: BotLifecycleState,
    pub reason: String,
    pub server_address: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct CommandAck {
    pub command_id: String,
    pub ok: bool,
    pub message: String,
}

/// Per-frame legitimacy metrics verified inside bot-engine before emitting any motor event.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct LegitimacyReport {
    pub compliant: bool,
    pub violations_blocked: u64,
    pub last_reach_blocks: f32,
    pub last_target_in_fov: bool,
    pub last_target_has_los: bool,
    pub human_reaction_ms: f32,
    pub cps_variance_ok: bool,
}

impl Default for LegitimacyReport {
    fn default() -> Self {
        Self {
            compliant: true,
            violations_blocked: 0,
            last_reach_blocks: 0.0,
            last_target_in_fov: true,
            last_target_has_los: true,
            human_reaction_ms: 175.0,
            cps_variance_ok: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct TelemetryFrame {
    pub tick: u64,
    pub state: BotLifecycleState,
    pub hp: f32,
    pub absorption: f32,
    pub hunger: u8,
    pub cps: f32,
    pub mean_angular_velocity_deg_s: f32,
    pub reaction_latency_ms: f32,
    pub hit_accuracy_pct: f32,
    pub kills: u32,
    pub deaths: u32,
    pub kd_ratio: f32,
    pub wins: u32,
    pub losses: u32,
    pub win_rate_pct: f32,
    pub active_onnx_version: String,
    pub active_onnx_path: String,
    pub combat_ruleset: CombatRuleset,
    pub active_tactic: String,
    pub decision_rationale: String,
    pub episode_reward: f32,
    pub cumulative_reward: f32,
    pub replay_buffer_size: usize,
    pub position: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub target_distance: Option<f32>,
    pub active_rule_ids: Vec<String>,
    pub active_knowledge_doc_ids: Vec<String>,
    pub legitimacy: LegitimacyReport,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct TrainingTrigger {
    pub job_id: String,
    pub algorithm: RlAlgorithm,
    pub epochs: u32,
    pub batch_size: usize,
    pub kl_beta: f32,
    pub ewc_lambda: f32,
    pub learning_rate: f32,
    pub checkpoint_tag: Option<String>,
    pub auto_promote: bool,
}

impl Default for TrainingTrigger {
    fn default() -> Self {
        Self {
            job_id: Uuid::new_v4().to_string(),
            algorithm: RlAlgorithm::Ppo,
            epochs: 4,
            batch_size: 32,
            kl_beta: 0.05,
            ewc_lambda: 0.4,
            learning_rate: 3e-4,
            checkpoint_tag: None,
            auto_promote: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct CheckpointInfo {
    pub version: String,
    pub onnx_path: String,
    pub created_at_ms: u64,
    pub algorithm: RlAlgorithm,
    pub mean_reward: f32,
    pub kl_divergence: f32,
    pub ewc_penalty: f32,
    pub file_size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct TrainingProgress {
    pub job_id: String,
    pub algorithm: RlAlgorithm,
    pub epoch: u32,
    pub total_epochs: u32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub kl_divergence: f32,
    pub ewc_penalty: f32,
    pub mean_episode_reward: f32,
    pub completed: bool,
    pub produced_checkpoint: Option<CheckpointInfo>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct CheckpointPromotion {
    pub version: String,
    pub onnx_path: String,
    pub rollback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct CheckpointSwapped {
    pub previous_version: String,
    pub active_version: String,
    pub onnx_path: String,
    pub swap_latency_us: u64,
    pub zero_disconnect: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct KnowledgeChunkPayload {
    pub chunk_id: String,
    pub heading: String,
    pub text: String,
    pub embedding: Vec<f32>,
    pub tags: Vec<String>,
    pub relevance_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct KnowledgeInjection {
    pub doc_id: String,
    pub title: String,
    pub chunks: Vec<KnowledgeChunkPayload>,
    pub replace_existing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct HotbarSlotPriority {
    pub item_kind: String,
    pub slot: u8,
    pub priority: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct SpacingThresholds {
    pub optimal_engage_blocks: f32,
    pub disengage_blocks: f32,
    pub strafe_switch_distance: f32,
    pub projectile_min_blocks: f32,
    pub crystal_safe_radius_blocks: f32,
}

impl Default for SpacingThresholds {
    fn default() -> Self {
        Self {
            optimal_engage_blocks: 2.75,
            disengage_blocks: 4.5,
            strafe_switch_distance: 2.4,
            projectile_min_blocks: 4.0,
            crystal_safe_radius_blocks: 5.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct HealingTriggers {
    pub gapple_hp_threshold: f32,
    pub splash_potion_hp_threshold: f32,
    pub retreat_hp_threshold: f32,
    pub pearl_escape_hp_threshold: f32,
}

impl Default for HealingTriggers {
    fn default() -> Self {
        Self {
            gapple_hp_threshold: 12.0,
            splash_potion_hp_threshold: 8.5,
            retreat_hp_threshold: 7.0,
            pearl_escape_hp_threshold: 5.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct OpponentRule {
    pub rule_id: String,
    pub match_tag: String,
    pub preferred_tactic: String,
    pub aggression_bias: f32,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct CombatToggles {
    pub enable_w_tap: bool,
    pub enable_s_tap: bool,
    pub enable_jump_reset: bool,
    pub enable_sprint_crits: bool,
    pub enable_shield_axe_swap: bool,
    pub enable_rod_combo: bool,
    pub enable_mlg_water: bool,
    pub enable_speed_bridge: bool,
    pub enable_crystal_safety: bool,
}

impl Default for CombatToggles {
    fn default() -> Self {
        Self {
            enable_w_tap: true,
            enable_s_tap: true,
            enable_jump_reset: true,
            enable_sprint_crits: true,
            enable_shield_axe_swap: true,
            enable_rod_combo: true,
            enable_mlg_water: true,
            enable_speed_bridge: true,
            enable_crystal_safety: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct TacticalRuleSet {
    pub ruleset_id: String,
    pub hotbar_priorities: Vec<HotbarSlotPriority>,
    pub spacing: SpacingThresholds,
    pub healing: HealingTriggers,
    pub opponent_rules: Vec<OpponentRule>,
    pub combat_toggles: CombatToggles,
    pub notes: Option<String>,
}

impl Default for TacticalRuleSet {
    fn default() -> Self {
        Self {
            ruleset_id: "default-pvp".to_string(),
            hotbar_priorities: vec![
                HotbarSlotPriority { item_kind: "sword".into(), slot: 1, priority: 10 },
                HotbarSlotPriority { item_kind: "axe".into(), slot: 2, priority: 9 },
                HotbarSlotPriority { item_kind: "fishing_rod".into(), slot: 3, priority: 8 },
                HotbarSlotPriority { item_kind: "golden_apple".into(), slot: 4, priority: 9 },
                HotbarSlotPriority { item_kind: "splash_heal".into(), slot: 5, priority: 8 },
                HotbarSlotPriority { item_kind: "ender_pearl".into(), slot: 6, priority: 7 },
                HotbarSlotPriority { item_kind: "water_bucket".into(), slot: 7, priority: 10 },
                HotbarSlotPriority { item_kind: "blocks".into(), slot: 8, priority: 6 },
                HotbarSlotPriority { item_kind: "shield".into(), slot: 9, priority: 7 },
            ],
            spacing: SpacingThresholds::default(),
            healing: HealingTriggers::default(),
            opponent_rules: Vec::new(),
            combat_toggles: CombatToggles::default(),
            notes: Some("Default balanced legitimate PvP tactical profile".into()),
        }
    }
}

fn default_thinking_level() -> String {
    "medium".to_string()
}

/// Fast language-model configuration for natural-language chat control.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct LlmModelConfig {
    pub provider: String, // "auto", "local", "gemini", "gemini-cli", "ollama", "openai"
    pub model: String,
    pub api_url: Option<String>,
    pub api_key: Option<String>,
    #[serde(default = "default_thinking_level")]
    pub thinking_level: String, // "low", "medium", "high", "xhigh"
    #[serde(default)]
    pub thinking_budget: u32,
    pub max_tokens: u32,
    pub timeout_ms: u64,
}

impl Default for LlmModelConfig {
    fn default() -> Self {
        Self {
            provider: "auto".to_string(),
            model: "gemini-4-hydrogen".to_string(),
            api_url: None,
            api_key: None,
            thinking_level: default_thinking_level(),
            thinking_budget: 0,
            max_tokens: 384,
            timeout_ms: 8000,
        }
    }
}

/// Behavioral traits (0.0..=1.0) shaping combat posture, speech, and caution.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct PersonaTraits {
    pub aggression: f32,
    pub caution: f32,
    pub loyalty: f32,
    pub chattiness: f32,
}

impl Default for PersonaTraits {
    fn default() -> Self {
        Self {
            aggression: 0.55,
            caution: 0.65,
            loyalty: 0.95,
            chattiness: 0.70,
        }
    }
}

/// Unique identity and personality profile of a bot.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BotPersona {
    pub codename: String,
    pub role: String,
    pub commander: String,
    pub speech_style: String,
    pub bio: String,
    pub traits: PersonaTraits,
}

impl Default for BotPersona {
    fn default() -> Self {
        Self {
            codename: "Vanguard".to_string(),
            role: "Shielded Vanguard & Leader Guard".to_string(),
            commander: "LeapSec".to_string(),
            speech_style: "tactical, loyal, concise".to_string(),
            bio: "Disciplined Minecraft 26.2 soldier protecting commander LeapSec and looting supply shulkers cleanly.".to_string(),
            traits: PersonaTraits::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct ConversationEntry {
    pub sender: String,
    pub user_message: String,
    pub bot_reply: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct OrderEntry {
    pub sender: String,
    pub order: String,
    pub directive: String,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct PlayerReputation {
    pub player_name: String,
    pub is_commander: bool,
    pub trust_score: f32,
    pub times_attacked_us: u32,
    pub times_attacked_leader: u32,
    pub times_geared_us: u32,
    pub wins_against: u32,
    pub losses_against: u32,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Default)]
pub struct EpisodicMemory {
    pub recent_orders: Vec<OrderEntry>,
    pub conversation_history: Vec<ConversationEntry>,
    pub remembered_facts: Vec<String>,
    pub personal_waypoints: std::collections::BTreeMap<String, [f32; 3]>,
}

/// Complete persistent mind, memory, persona, and reputation graph per bot.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BotMind {
    pub bot_id: String,
    pub bot_name: String,
    pub persona: BotPersona,
    pub memory: EpisodicMemory,
    pub reputations: std::collections::BTreeMap<String, PlayerReputation>,
    pub updated_at_ms: u64,
}

impl Default for BotMind {
    fn default() -> Self {
        let mut reputations = std::collections::BTreeMap::new();
        reputations.insert(
            "LeapSec".to_string(),
            PlayerReputation {
                player_name: "LeapSec".to_string(),
                is_commander: true,
                trust_score: 1.0,
                times_attacked_us: 0,
                times_attacked_leader: 0,
                times_geared_us: 0,
                wins_against: 0,
                losses_against: 0,
                notes: "Squad Commander".to_string(),
            },
        );
        Self {
            bot_id: "bot-default".to_string(),
            bot_name: "Vanguard".to_string(),
            persona: BotPersona::default(),
            memory: EpisodicMemory::default(),
            reputations,
            updated_at_ms: now_ms(),
        }
    }
}

/// Persistent bot configuration profile shared between manager and engine CLI/IPC.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BotProfile {
    pub bot_id: String,
    pub name: String,
    pub auth_username: String,
    pub server_host: String,
    pub server_port: u16,
    pub mc_version: String,
    pub combat_ruleset: CombatRuleset,
    pub lobby_macros: Vec<String>,
    pub pinned_checkpoint: Option<String>,
    pub simulation_mode: bool,
    pub auto_reconnect: bool,
}

/// Generates the canonical JSON Schema for `ProtocolEnvelope`.
pub fn protocol_json_schema() -> serde_json::Value {
    let schema = schemars::schema_for!(ProtocolEnvelope);
    serde_json::to_value(&schema).expect("schema serialization should never fail")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_key_messages() {
        let envelopes = vec![
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::Hello(BotHello {
                    profile_name: "duelist-alpha".into(),
                    engine_version: "1.0.0".into(),
                    mc_version: "1.21.4".into(),
                    combat_ruleset: CombatRuleset::Era1_9Plus,
                    active_checkpoint: "v0-init".into(),
                    simulation_mode: true,
                    legitimacy: LegitimacyAttestation::default(),
                }),
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::LifecycleCommand(LifecycleCommand::JoinServer {
                    host: "play.example.net".into(),
                    port: 25565,
                    mc_version: "1.8.9".into(),
                    auth_username: "PlayerOne".into(),
                    ruleset: CombatRuleset::Era1_8,
                }),
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::TriggerTraining(TrainingTrigger::default()),
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::InjectTacticalRules(TacticalRuleSet::default()),
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::InjectKnowledge(KnowledgeInjection {
                    doc_id: "guide-1".into(),
                    title: "1.8 W-Tap Mechanics".into(),
                    chunks: vec![KnowledgeChunkPayload {
                        chunk_id: "guide-1#0".into(),
                        heading: "Sprint Reset".into(),
                        text: "Release W briefly after landing a hit to reset sprint knockback.".into(),
                        embedding: vec![0.1; EMBEDDING_DIM],
                        tags: vec!["w_tap".into(), "1.8".into()],
                        relevance_score: 0.95,
                    }],
                    replace_existing: true,
                }),
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::ChatDirective {
                    sender: "LeapSec".into(),
                    message: "follow me".into(),
                },
            ),
            ProtocolEnvelope::new(
                "bot-1",
                ProtocolPayload::LlmConfigUpdate(LlmModelConfig::default()),
            ),
            ProtocolEnvelope::new("bot-1", ProtocolPayload::SyncMind(BotMind::default())),
            ProtocolEnvelope::new("bot-1", ProtocolPayload::UpdateMind(BotMind::default())),
        ];

        for env in envelopes {
            let json = env.to_json().expect("serialize");
            let decoded = ProtocolEnvelope::from_json(&json).expect("deserialize");
            assert_eq!(env, decoded);
        }
    }

    #[test]
    fn json_schema_is_valid() {
        let schema = protocol_json_schema();
        assert_eq!(schema["title"], "ProtocolEnvelope");
        assert!(schema["definitions"].is_object());
    }
}

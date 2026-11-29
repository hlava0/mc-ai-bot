// TypeScript bindings for mc-bot-protocol v1.0.0
// Single source of truth mirrored from shared/protocol/rust/src/lib.rs

export const PROTOCOL_VERSION = "1.0.0" as const;
export const EMBEDDING_DIM = 64 as const;

export type CombatRuleset = "era1_8" | "era1_9_plus";

export type BotLifecycleState =
  | "starting"
  | "idle"
  | "connecting"
  | "in_lobby"
  | "in_queue"
  | "playing"
  | "paused"
  | "stopping"
  | "error";

export type RlAlgorithm = "ppo" | "grpo";

export interface LegitimacyAttestation {
  packet_spoofing_disabled: boolean;
  max_reach_blocks: number;
  fov_degrees: number;
  line_of_sight_required: boolean;
  min_reaction_latency_ms: number;
  max_reaction_latency_ms: number;
  max_cps_cap: number;
  human_motor_trajectory_enforced: boolean;
}

export interface BotHello {
  profile_name: string;
  engine_version: string;
  mc_version: string;
  combat_ruleset: CombatRuleset;
  active_checkpoint: string;
  simulation_mode: boolean;
  legitimacy: LegitimacyAttestation;
}

export type LifecycleCommand =
  | { action: "start"; server_address: string | null; simulation_mode: boolean }
  | { action: "pause"; reason: string | null }
  | { action: "stop"; graceful: boolean }
  | {
      action: "join_server";
      host: string;
      port: number;
      mc_version: string;
      auth_username: string;
      ruleset: CombatRuleset;
    }
  | {
      action: "run_macro";
      macro_name: string;
      commands: string[];
      delay_ms: number;
    };

export interface BotStateEvent {
  state: BotLifecycleState;
  reason: string;
  server_address: string | null;
}

export interface CommandAck {
  command_id: string;
  ok: boolean;
  message: string;
}

export interface LegitimacyReport {
  compliant: boolean;
  violations_blocked: number;
  last_reach_blocks: number;
  last_target_in_fov: boolean;
  last_target_has_los: boolean;
  human_reaction_ms: number;
  cps_variance_ok: boolean;
}

export interface TelemetryFrame {
  tick: number;
  state: BotLifecycleState;
  hp: number;
  absorption: number;
  hunger: number;
  cps: number;
  mean_angular_velocity_deg_s: number;
  reaction_latency_ms: number;
  hit_accuracy_pct: number;
  kills: number;
  deaths: number;
  kd_ratio: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  active_onnx_version: string;
  active_onnx_path: string;
  combat_ruleset: CombatRuleset;
  active_tactic: string;
  decision_rationale: string;
  episode_reward: number;
  cumulative_reward: number;
  replay_buffer_size: number;
  position: [number, number, number];
  yaw_deg: number;
  pitch_deg: number;
  target_distance: number | null;
  active_rule_ids: string[];
  active_knowledge_doc_ids: string[];
  legitimacy: LegitimacyReport;
}

export interface TrainingTrigger {
  job_id: string;
  algorithm: RlAlgorithm;
  epochs: number;
  batch_size: number;
  kl_beta: number;
  ewc_lambda: number;
  learning_rate: number;
  checkpoint_tag: string | null;
  auto_promote: boolean;
}

export interface CheckpointInfo {
  version: string;
  onnx_path: string;
  created_at_ms: number;
  algorithm: RlAlgorithm;
  mean_reward: number;
  kl_divergence: number;
  ewc_penalty: number;
  file_size_bytes: number;
  sha256: string;
}

export interface TrainingProgress {
  job_id: string;
  algorithm: RlAlgorithm;
  epoch: number;
  total_epochs: number;
  policy_loss: number;
  value_loss: number;
  kl_divergence: number;
  ewc_penalty: number;
  mean_episode_reward: number;
  completed: boolean;
  produced_checkpoint: CheckpointInfo | null;
  error: string | null;
}

export interface CheckpointPromotion {
  version: string;
  onnx_path: string;
  rollback: boolean;
}

export interface CheckpointSwapped {
  previous_version: string;
  active_version: string;
  onnx_path: string;
  swap_latency_us: number;
  zero_disconnect: boolean;
}

export interface KnowledgeChunkPayload {
  chunk_id: string;
  heading: string;
  text: string;
  embedding: number[];
  tags: string[];
  relevance_score: number;
}

export interface KnowledgeInjection {
  doc_id: string;
  title: string;
  chunks: KnowledgeChunkPayload[];
  replace_existing: boolean;
}

export interface HotbarSlotPriority {
  item_kind: string;
  slot: number;
  priority: number;
}

export interface SpacingThresholds {
  optimal_engage_blocks: number;
  disengage_blocks: number;
  strafe_switch_distance: number;
  projectile_min_blocks: number;
  crystal_safe_radius_blocks: number;
}

export interface HealingTriggers {
  gapple_hp_threshold: number;
  splash_potion_hp_threshold: number;
  retreat_hp_threshold: number;
  pearl_escape_hp_threshold: number;
}

export interface OpponentRule {
  rule_id: string;
  match_tag: string;
  preferred_tactic: string;
  aggression_bias: number;
  notes: string;
}

export interface CombatToggles {
  enable_w_tap: boolean;
  enable_s_tap: boolean;
  enable_jump_reset: boolean;
  enable_sprint_crits: boolean;
  enable_shield_axe_swap: boolean;
  enable_rod_combo: boolean;
  enable_mlg_water: boolean;
  enable_speed_bridge: boolean;
  enable_crystal_safety: boolean;
}

export interface TacticalRuleSet {
  ruleset_id: string;
  hotbar_priorities: HotbarSlotPriority[];
  spacing: SpacingThresholds;
  healing: HealingTriggers;
  opponent_rules: OpponentRule[];
  combat_toggles: CombatToggles;
  notes: string | null;
}

export interface LlmModelConfig {
  provider: string;
  model: string;
  api_url: string | null;
  api_key: string | null;
  thinking_level: string;
  thinking_budget: number;
  max_tokens: number;
  timeout_ms: number;
}

export interface ChatReply {
  sender: string;
  user_message: string;
  bot_reply: string;
  directive: string;
  latency_ms: number;
  backend: string;
}

export interface PersonaTraits {
  aggression: number;
  caution: number;
  loyalty: number;
  chattiness: number;
}

export interface BotPersona {
  codename: string;
  role: string;
  commander: string;
  speech_style: string;
  bio: string;
  traits: PersonaTraits;
}

export interface ConversationEntry {
  sender: string;
  user_message: string;
  bot_reply: string;
  timestamp_ms: number;
}

export interface OrderEntry {
  sender: string;
  order: string;
  directive: string;
  timestamp_ms: number;
}

export interface PlayerReputation {
  player_name: string;
  is_commander: boolean;
  trust_score: number;
  times_attacked_us: number;
  times_attacked_leader: number;
  times_geared_us: number;
  wins_against: number;
  losses_against: number;
  notes: string;
}

export interface EpisodicMemory {
  recent_orders: OrderEntry[];
  conversation_history: ConversationEntry[];
  remembered_facts: string[];
  personal_waypoints: Record<string, [number, number, number]>;
}

export interface BotMind {
  bot_id: string;
  bot_name: string;
  persona: BotPersona;
  memory: EpisodicMemory;
  reputations: Record<string, PlayerReputation>;
  updated_at_ms: number;
}

export interface BotProfile {
  bot_id: string;
  name: string;
  auth_username: string;
  server_host: string;
  server_port: number;
  mc_version: string;
  combat_ruleset: CombatRuleset;
  lobby_macros: string[];
  pinned_checkpoint: string | null;
  simulation_mode: boolean;
  auto_reconnect: boolean;
}

export type ProtocolPayload =
  | { type: "hello"; data: BotHello }
  | { type: "ping"; data: { nonce: number } }
  | { type: "pong"; data: { nonce: number } }
  | { type: "lifecycle_command"; data: LifecycleCommand }
  | { type: "state_changed"; data: BotStateEvent }
  | { type: "command_ack"; data: CommandAck }
  | { type: "telemetry"; data: TelemetryFrame }
  | { type: "trigger_training"; data: TrainingTrigger }
  | { type: "training_progress"; data: TrainingProgress }
  | { type: "promote_checkpoint"; data: CheckpointPromotion }
  | { type: "checkpoint_swapped"; data: CheckpointSwapped }
  | { type: "inject_knowledge"; data: KnowledgeInjection }
  | { type: "inject_tactical_rules"; data: TacticalRuleSet }
  | { type: "chat_directive"; data: { sender: string; message: string } }
  | { type: "chat_reply"; data: ChatReply }
  | { type: "llm_config_update"; data: LlmModelConfig }
  | { type: "sync_mind"; data: BotMind }
  | { type: "update_mind"; data: BotMind };

export interface ProtocolEnvelope {
  protocol_version: string;
  message_id: string;
  bot_id: string;
  timestamp_ms: number;
  payload: ProtocolPayload;
}

export function isProtocolEnvelope(value: unknown): value is ProtocolEnvelope {
  if (!value || typeof value !== "object") return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.protocol_version === "string" &&
    typeof v.message_id === "string" &&
    typeof v.bot_id === "string" &&
    typeof v.timestamp_ms === "number" &&
    typeof v.payload === "object" &&
    v.payload !== null &&
    typeof (v.payload as Record<string, unknown>).type === "string"
  );
}

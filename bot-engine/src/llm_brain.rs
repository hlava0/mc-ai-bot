//! Two-Tier Language AI Command Brain for natural-language Minecraft chat control.
//!
//! - **Tier 1 (Gemini 4 Hydrogen Medium Thinking + Multi-Step Actions):**
//!   Calls the current Gemini Interactions API (`POST https://generativelanguage.googleapis.com/v1/interactions`)
//!   with `model: "gemini-4-hydrogen"`, `thinking_level: "medium"`, structured JSON output (`actions[]` +
//!   conversational `reply`), OAuth (`Authorization: Bearer`) or API key (`x-goog-api-key`), plus
//!   `gemini-api` CLI, Ollama, and OpenAI-compatible support.
//! - **Tier 2 (<1 ms Built-In Local NLU + Clean Knowledge RAG):** Zero-key fallback command parser
//!   and Q&A responder when no external credential is active.

use crate::knowledge::local_embed_text;
use crate::knowledge::{cosine_similarity, KnowledgeConditioner};
use mc_bot_protocol::{BotMind, CombatRuleset, LlmModelConfig};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BotDirective {
    StopHold,
    AutonomousPvp,
    FollowPlayer {
        target_name: Option<String>,
        distance: f32,
    },
    FightPlayer {
        target_name: Option<String>,
        preferred_tactic: Option<String>,
    },
    GoTo {
        x: f32,
        y: f32,
        z: f32,
    },
    GuardPosition {
        x: f32,
        y: f32,
        z: f32,
        radius: f32,
    },
    LookAtPlayer {
        target_name: Option<String>,
    },
    OrbitPlayer {
        target_name: Option<String>,
        radius: f32,
    },
    Retreat {
        distance: f32,
    },
    Jump {
        remaining_jumps: u8,
    },
    Crouch {
        enabled: bool,
    },
    HotbarSelect {
        slot: u8,
    },
    UseItem {
        slot: Option<u8>,
        right_click: bool,
    },
    SpeedBridge {
        ticks_remaining: u16,
    },
    SwitchRuleset {
        ruleset: CombatRuleset,
    },
    GearUpShulker,
    DefendTarget {
        threat_name: String,
        protecting_leader: bool,
    },
    SocialReact {
        target_name: Option<String>,
        emote: SocialEmote,
    },
    EquipInventory {
        filter: Option<String>,
        include_offhand: bool,
        include_weapon: bool,
    },
    UnequipArmor {
        filter: Option<String>,
    },
    EquipItem {
        query: String,
        offhand: bool,
    },
    OrganizeInventory,
    EatFood {
        prefer_gapple: bool,
    },
    DropItem {
        query: String,
        all: bool,
        recipient: Option<String>,
    },
    SwapHands,
    ContainerAction {
        kind: ContainerKind,
        op: ContainerOp,
        item_query: Option<String>,
    },
    CraftItem {
        item_query: String,
        count: u8,
    },
    ComeToPlayer {
        target_name: Option<String>,
        distance: f32,
        offset_behind: f32,
    },
    MoveRelative {
        forward: f32,
        right: f32,
        sprint: bool,
        jump: bool,
    },
    MoveDirection {
        cardinal: String,
        blocks: f32,
        sprint: bool,
    },
    Turn {
        yaw_delta_deg: Option<f32>,
        pitch_deg: Option<f32>,
        look_dir: Option<String>,
    },
    Wait {
        ticks: u16,
    },
    HoldShield {
        ticks: u16,
    },
    AttackOnce {
        target_name: Option<String>,
    },
    AttackMob {
        mob_query: Option<String>,
        count: u8,
    },
    ShootBow {
        target_name: Option<String>,
        shots: u8,
    },
    ThrowPearl {
        target_name: Option<String>,
        x: Option<f32>,
        y: Option<f32>,
        z: Option<f32>,
    },
    PlaceBlock {
        query: Option<String>,
        target_offset: [i32; 3],
        pillar_height: u8,
    },
    BreakBlock {
        target_offset: [i32; 3],
        block_query: Option<String>,
    },
    SayChat {
        text: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContainerKind {
    EnderChest,
    Chest,
    Shulker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContainerOp {
    Withdraw,
    Deposit,
    Restock,
    Inspect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SocialEmote {
    WaveCrouch,
    Nod,
    LookBehind,
    StepAside,
}

impl BotDirective {
    pub fn short_label(&self) -> String {
        match self {
            BotDirective::StopHold => "stop_hold".to_string(),
            BotDirective::AutonomousPvp => "autonomous_pvp".to_string(),
            BotDirective::FollowPlayer { target_name, .. } => format!(
                "follow({})",
                target_name.as_deref().unwrap_or("nearest")
            ),
            BotDirective::FightPlayer {
                target_name,
                preferred_tactic,
            } => format!(
                "fight({}, {})",
                target_name.as_deref().unwrap_or("nearest"),
                preferred_tactic.as_deref().unwrap_or("auto")
            ),
            BotDirective::GoTo { x, y, z } => format!("goto({x:.1},{y:.1},{z:.1})"),
            BotDirective::GuardPosition { x, y, z, .. } => format!("guard({x:.1},{y:.1},{z:.1})"),
            BotDirective::LookAtPlayer { target_name } => {
                format!("look({})", target_name.as_deref().unwrap_or("nearest"))
            }
            BotDirective::OrbitPlayer { target_name, .. } => {
                format!("orbit({})", target_name.as_deref().unwrap_or("nearest"))
            }
            BotDirective::Retreat { distance } => format!("retreat({distance:.1}m)"),
            BotDirective::Jump { remaining_jumps } => format!("jump({remaining_jumps})"),
            BotDirective::Crouch { enabled } => format!("crouch({enabled})"),
            BotDirective::HotbarSelect { slot } => format!("hotbar({slot})"),
            BotDirective::UseItem { slot, .. } => format!("use_item({slot:?})"),
            BotDirective::SpeedBridge { .. } => "speed_bridge".to_string(),
            BotDirective::SwitchRuleset { ruleset } => format!("ruleset({ruleset:?})"),
            BotDirective::GearUpShulker => "gear_up_shulker".to_string(),
            BotDirective::DefendTarget {
                threat_name,
                protecting_leader,
            } => format!("defend({threat_name}, leader={protecting_leader})"),
            BotDirective::SocialReact { target_name, emote } => format!(
                "social({emote:?},{})",
                target_name.as_deref().unwrap_or("self")
            ),
            BotDirective::EquipInventory { filter, .. } => format!(
                "equip_inv({})",
                filter.as_deref().unwrap_or("all")
            ),
            BotDirective::UnequipArmor { filter } => format!(
                "unequip_armor({})",
                filter.as_deref().unwrap_or("all")
            ),
            BotDirective::EquipItem { query, offhand } => {
                format!("equip_item({query}, offhand={offhand})")
            }
            BotDirective::OrganizeInventory => "organize_inv".to_string(),
            BotDirective::EatFood { prefer_gapple } => format!("eat(gapple={prefer_gapple})"),
            BotDirective::DropItem { query, all, .. } => format!("drop({query}, all={all})"),
            BotDirective::SwapHands => "swap_hands".to_string(),
            BotDirective::ContainerAction { kind, op, .. } => format!("container({kind:?},{op:?})"),
            BotDirective::CraftItem { item_query, count } => format!("craft({count}x {item_query})"),
            BotDirective::ComeToPlayer {
                target_name,
                offset_behind,
                ..
            } => format!(
                "come({}{})",
                target_name.as_deref().unwrap_or("nearest"),
                if *offset_behind > 0.2 { ",behind" } else { "" }
            ),
            BotDirective::MoveRelative { forward, right, .. } => {
                format!("move_rel(f={forward:.1},r={right:.1})")
            }
            BotDirective::MoveDirection {
                cardinal, blocks, ..
            } => format!("move_dir({cardinal},{blocks:.1})"),
            BotDirective::Turn {
                yaw_delta_deg,
                pitch_deg,
                look_dir,
            } => format!(
                "turn({}{}{})",
                look_dir.as_deref().unwrap_or(""),
                yaw_delta_deg.map(|d| format!(" {d:+.0}°")).unwrap_or_default(),
                pitch_deg.map(|p| format!(" p={p:.0}°")).unwrap_or_default()
            ),
            BotDirective::Wait { ticks } => format!("wait({ticks}t)"),
            BotDirective::HoldShield { ticks } => format!("shield({ticks}t)"),
            BotDirective::AttackOnce { target_name } => {
                format!("hit_once({})", target_name.as_deref().unwrap_or("nearest"))
            }
            BotDirective::AttackMob { mob_query, count } => format!(
                "attack_mob({}x {})",
                count,
                mob_query.as_deref().unwrap_or("hostile")
            ),
            BotDirective::ShootBow { target_name, shots } => format!(
                "bow({shots}x {})",
                target_name.as_deref().unwrap_or("nearest")
            ),
            BotDirective::ThrowPearl { target_name, .. } => {
                format!("pearl({})", target_name.as_deref().unwrap_or("forward"))
            }
            BotDirective::PlaceBlock {
                query,
                pillar_height,
                ..
            } => {
                if *pillar_height > 0 {
                    format!("pillar({pillar_height})")
                } else {
                    format!("place({})", query.as_deref().unwrap_or("block"))
                }
            }
            BotDirective::BreakBlock { block_query, .. } => {
                format!("break({})", block_query.as_deref().unwrap_or("block"))
            }
            BotDirective::SayChat { text } => format!("say({})", truncate_chat(text, 24)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BrainContextSnapshot {
    pub sender: String,
    pub bot_pos: [f32; 3],
    pub bot_hp: f32,
    pub ruleset: CombatRuleset,
    pub nearby_players: Vec<(String, [f32; 3], f32)>,
    pub knowledge_snippets: Vec<(String, String, Vec<f32>)>, // (heading, text, emb)
    pub persona_codename: String,
    pub persona_role: String,
    pub commander: String,
    pub speech_style: String,
    pub remembered_facts: Vec<String>,
    pub waypoints: BTreeMap<String, [f32; 3]>,
    pub reputations: Vec<(String, f32, u32, u32, u32)>, // (name, trust_score, attacked_us, attacked_leader, geared_us)
    pub recent_conversation: Vec<(String, String, String)>, // (sender, user_msg, bot_reply)
    pub nearby_shulkers: Vec<[i32; 3]>,
    pub inventory_summary: String,
    pub env_summary: String,
    pub current_activity: String,
    pub worn_armor: Vec<String>,
    pub offhand_item: Option<String>,
    pub held_item: Option<String>,
    pub bag_items: Vec<(String, i32)>,
    pub unequipped_armor: Vec<String>,
    pub bot_hunger: u8,
    pub nearby_mobs: Vec<(String, f32)>,
}

impl BrainContextSnapshot {
    pub fn build(
        sender: &str,
        bot_pos: [f32; 3],
        bot_hp: f32,
        ruleset: CombatRuleset,
        nearby_players: Vec<(String, [f32; 3], f32)>,
        knowledge: &KnowledgeConditioner,
    ) -> Self {
        Self::build_with_mind(
            sender,
            bot_pos,
            bot_hp,
            ruleset,
            nearby_players,
            knowledge,
            &BotMind::default(),
        )
    }

    pub fn build_with_mind(
        sender: &str,
        bot_pos: [f32; 3],
        bot_hp: f32,
        ruleset: CombatRuleset,
        nearby_players: Vec<(String, [f32; 3], f32)>,
        knowledge: &KnowledgeConditioner,
        mind: &BotMind,
    ) -> Self {
        let kctx = knowledge.query_context(ruleset, bot_hp, Some(sender), false, None);
        let snippets = kctx
            .top_guidance_snippets
            .into_iter()
            .map(|s| {
                let (h, b) = s.split_once(": ").unwrap_or(("Guide", s.as_str()));
                let emb = local_embed_text(&s);
                (h.to_string(), b.to_string(), emb)
            })
            .collect();
        let reputations = mind
            .reputations
            .values()
            .map(|r| {
                (
                    r.player_name.clone(),
                    r.trust_score,
                    r.times_attacked_us,
                    r.times_attacked_leader,
                    r.times_geared_us,
                )
            })
            .collect();
        Self {
            sender: sender.to_string(),
            bot_pos,
            bot_hp,
            ruleset,
            nearby_players,
            knowledge_snippets: snippets,
            persona_codename: mind.persona.codename.clone(),
            persona_role: mind.persona.role.clone(),
            commander: mind.persona.commander.clone(),
            speech_style: mind.persona.speech_style.clone(),
            remembered_facts: mind.memory.remembered_facts.clone(),
            waypoints: mind.memory.personal_waypoints.clone(),
            reputations,
            recent_conversation: mind
                .memory
                .conversation_history
                .iter()
                .rev()
                .take(6)
                .rev()
                .map(|c| (c.sender.clone(), c.user_message.clone(), c.bot_reply.clone()))
                .collect(),
            nearby_shulkers: Vec::new(),
            inventory_summary: String::new(),
            env_summary: String::new(),
            current_activity: String::new(),
            worn_armor: Vec::new(),
            offhand_item: None,
            held_item: None,
            bag_items: Vec::new(),
            unequipped_armor: Vec::new(),
            bot_hunger: 20,
            nearby_mobs: Vec::new(),
        }
    }

    pub fn with_live_world(
        mut self,
        nearby_shulkers: Vec<[i32; 3]>,
        inventory_summary: String,
    ) -> Self {
        self.nearby_shulkers = nearby_shulkers;
        self.inventory_summary = inventory_summary;
        self
    }

    pub fn with_environment(mut self, env_summary: String) -> Self {
        self.env_summary = env_summary;
        self
    }

    pub fn with_activity(mut self, activity: String) -> Self {
        self.current_activity = activity;
        self
    }

    pub fn with_inventory_details(
        mut self,
        worn_armor: Vec<String>,
        offhand_item: Option<String>,
        bag_items: Vec<(String, i32)>,
        unequipped_armor: Vec<String>,
    ) -> Self {
        self.worn_armor = worn_armor;
        self.offhand_item = offhand_item;
        self.bag_items = bag_items;
        self.unequipped_armor = unequipped_armor;
        self
    }

    pub fn with_world_vitals(
        mut self,
        hunger: u8,
        nearby_mobs: Vec<(String, f32)>,
    ) -> Self {
        self.bot_hunger = hunger;
        self.nearby_mobs = nearby_mobs;
        self
    }

    pub fn with_held_item(mut self, held_item: Option<String>) -> Self {
        self.held_item = held_item;
        self
    }
}

#[derive(Debug, Clone)]
pub struct LlmResult {
    pub sender: String,
    pub user_message: String,
    pub bot_reply: String,
    pub directive: Option<BotDirective>,
    pub actions: Vec<BotDirective>,
    pub directive_label: String,
    pub latency_ms: u64,
    pub backend: String,
    pub remember_fact: Option<String>,
    pub save_waypoint: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct LlmJsonActionItem {
    #[serde(rename = "type", alias = "directive")]
    action_type: Option<String>,
    target: Option<String>,
    query: Option<String>,
    text: Option<String>,
    direction: Option<String>,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    dx: Option<i32>,
    dy: Option<i32>,
    dz: Option<i32>,
    forward: Option<f32>,
    right: Option<f32>,
    distance: Option<f32>,
    offset_behind: Option<f32>,
    seconds: Option<f32>,
    yaw_delta: Option<f32>,
    pitch: Option<f32>,
    slot: Option<u8>,
    count: Option<u8>,
    pillar_height: Option<u8>,
    tactic: Option<String>,
    all: Option<bool>,
    offhand: Option<bool>,
    sprint: Option<bool>,
    jump: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LlmJsonResponse {
    directive: Option<String>,
    target: Option<String>,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    slot: Option<u8>,
    tactic: Option<String>,
    #[serde(default)]
    actions: Vec<LlmJsonActionItem>,
    reply: Option<String>,
    #[serde(default)]
    remember_fact: Option<String>,
    #[serde(default)]
    save_waypoint: Option<String>,
}

#[derive(Clone)]
pub struct LlmBrain {
    pub config: LlmModelConfig,
    http: reqwest::Client,
}

impl LlmBrain {
    pub fn from_env() -> Self {
        let mut cfg = LlmModelConfig::default();
        if let Ok(p) = std::env::var("LLM_PROVIDER") {
            if !p.trim().is_empty() {
                cfg.provider = p.trim().to_lowercase();
            }
        }
        if let Ok(m) = std::env::var("LLM_MODEL") {
            if !m.trim().is_empty() {
                cfg.model = m.trim().to_string();
            }
        }
        if let Ok(u) = std::env::var("LLM_API_URL") {
            if !u.trim().is_empty() {
                cfg.api_url = Some(u.trim().to_string());
            }
        }
        if let Ok(k) = std::env::var("LLM_API_KEY")
            .or_else(|_| std::env::var("GEMINI_ACCESS_TOKEN"))
            .or_else(|_| std::env::var("GEMINI_API_KEY"))
        {
            if !k.trim().is_empty() {
                cfg.api_key = Some(k.trim().to_string());
            }
        }
        if let Ok(tl) = std::env::var("LLM_THINKING_LEVEL") {
            if !tl.trim().is_empty() {
                cfg.thinking_level = tl.trim().to_lowercase();
            }
        }
        if let Ok(tb) = std::env::var("LLM_THINKING_BUDGET") {
            if let Ok(v) = tb.parse::<u32>() {
                cfg.thinking_budget = v;
            }
        }
        Self::new(cfg)
    }

    pub fn new(config: LlmModelConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms.clamp(400, 30_000)))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { config, http }
    }

    pub fn update_config(&mut self, config: LlmModelConfig) {
        self.http = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms.clamp(400, 30_000)))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        self.config = config;
    }

    /// Interprets a player's chat message using Tier 1 (Gemini 4 Hydrogen / LLM API if configured)
    /// and falls back seamlessly to Tier 2 (<1ms local NLU + RAG).
    pub async fn interpret(&self, message: &str, ctx: &BrainContextSnapshot) -> LlmResult {
        let start = Instant::now();
        let trimmed = message.trim();

        let use_tier1 = match self.config.provider.as_str() {
            "local" => false,
            "gemini-cli" => true,
            "gemini" | "openai" => self.config.api_key.as_deref().map_or(false, |k| !k.is_empty()),
            "ollama" => self.config.api_url.as_deref().map_or(false, |u| !u.is_empty()),
            _ => {
                // "auto"
                self.config.api_key.as_deref().map_or(false, |k| !k.is_empty())
                    || self.config.api_url.as_deref().map_or(false, |u| !u.is_empty())
            }
        };

        if use_tier1 {
            match self.call_fast_llm_api(trimmed, ctx).await {
                Ok(res) => {
                    let elapsed = start.elapsed().as_millis() as u64;
                    return LlmResult {
                        latency_ms: elapsed,
                        ..res
                    };
                }
                Err(err) => {
                    tracing::warn!("Tier 1 LLM failed ({err}); falling back to local-semantic");
                }
            }
        }

        let sem = interpret_semantic_sentence(trimmed, ctx);
        LlmResult {
            sender: ctx.sender.clone(),
            user_message: trimmed.to_string(),
            bot_reply: sem.bot_reply,
            directive: sem.actions.first().cloned(),
            actions: sem.actions,
            directive_label: sem.directive_label,
            latency_ms: start.elapsed().as_millis() as u64,
            backend: "local-semantic".to_string(),
            remember_fact: sem.remember_fact,
            save_waypoint: sem.save_waypoint,
        }
    }

    async fn call_fast_llm_api(
        &self,
        message: &str,
        ctx: &BrainContextSnapshot,
    ) -> Result<LlmResult, String> {
        let recent_facts = if ctx.remembered_facts.is_empty() {
            "none".to_string()
        } else {
            let start = ctx.remembered_facts.len().saturating_sub(6);
            ctx.remembered_facts[start..].join("; ")
        };
        let waypoints_str = if ctx.waypoints.is_empty() {
            "none".to_string()
        } else {
            ctx.waypoints
                .iter()
                .take(6)
                .map(|(k, p)| format!("{k}=[{:.0},{:.0},{:.0}]", p[0], p[1], p[2]))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let shulkers_str = if ctx.nearby_shulkers.is_empty() {
            "none".to_string()
        } else {
            ctx.nearby_shulkers
                .iter()
                .take(4)
                .map(|p| format!("[{},{},{}]", p[0], p[1], p[2]))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let nearby_str = if ctx.nearby_players.is_empty() {
            "none".to_string()
        } else {
            ctx.nearby_players
                .iter()
                .take(6)
                .map(|(n, p, d)| format!("{n}@{:.1}m([{:.0},{:.0},{:.0}])", d, p[0], p[1], p[2]))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let convo_str = if ctx.recent_conversation.is_empty() {
            String::new()
        } else {
            ctx.recent_conversation
                .iter()
                .map(|(s, u, b)| format!("{s}: {u} -> You: {b}"))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let mobs_str = if ctx.nearby_mobs.is_empty() {
            "none".to_string()
        } else {
            ctx.nearby_mobs
                .iter()
                .take(6)
                .map(|(n, d)| format!("{n}@{d:.1}m"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let bag_str = if ctx.bag_items.is_empty() {
            "empty".to_string()
        } else {
            ctx.bag_items
                .iter()
                .take(14)
                .map(|(n, c)| if *c > 1 { format!("{c}x {n}") } else { n.clone() })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let sys_prompt = format!(
            "You are {} ({}), playing Minecraft 26.2 alongside {} (your close squad leader). Voice/vibe: {}. \
             Understand ANY freeform English sentence, slang, typos, indirect phrasing, or multi-step instruction from {} and convert it into exact sequential `actions[]` PLUS a short natural teammate chat `reply` (<=135 chars, no bracket tags, no command menus). \
             Strict anti-cheat legitimacy (only vanilla client movement, <=3.0m reach, human aim). Never attack {} unless explicitly asked to hit/spar/fight. \
             Distinguish equipping items already in YOUR inventory (`equip_inv` / `equip_item`) vs looting an external container (`gear_up` / `ender_chest_*` / `chest_*`). Never search for a shulker when asked to equip armor in your inventory! \
             When actions follow arrival at a player (e.g. 'come to me and give me...', 'stand behind me and hold shield'), use finite `come_here` (optionally with `offset_behind`: 2.0) instead of infinite `follow`. For relative walks use `move_relative` (`forward`, `right`, `sprint`, `jump`); for compass walks use `move_direction` (`direction`, `distance`); for turns/looking use `turn` (`yaw_delta`, `pitch`, `direction`); for combat constraints like 'no crystals' set `tactic: \"sword_smp\"`. \
             Live state: pos=[{:.1},{:.1},{:.1}], hp={:.1}/20, hunger={}/20, activity=[{}], ruleset={:?}, env=[{}], held=[{}], offhand=[{}], worn=[{}], bag=[{}], unequipped_armor=[{}], shulkers=[{}], nearby_players=[{}], nearby_mobs=[{}], waypoints=[{}], memories=[{}]. \
             Allowed action types: stop_hold, autonomous_pvp, follow, come_here, move_relative, move_direction, turn, wait, hold_shield, attack_once, attack_mob, shoot_bow, throw_pearl, place_block, break_block, say_chat, fight, goto, guard, defend, look, orbit, retreat, jump, crouch, stand, hotbar, use_item, speed_bridge, gear_up, equip_inv, unequip_armor, equip_item, offhand, organize_inv, eat, drop, swap_hands, craft, ender_chest_withdraw, ender_chest_deposit, chest_withdraw, chest_deposit, ruleset_1_8, ruleset_1_9, wave_crouch, nod, look_behind, step_aside. \
             Output strict JSON matching the schema.",
            ctx.persona_codename,
            ctx.persona_role,
            ctx.commander,
            ctx.speech_style,
            ctx.sender,
            ctx.commander,
            ctx.bot_pos[0],
            ctx.bot_pos[1],
            ctx.bot_pos[2],
            ctx.bot_hp,
            ctx.bot_hunger,
            if ctx.current_activity.is_empty() { "chilling" } else { &ctx.current_activity },
            ctx.ruleset,
            if ctx.env_summary.is_empty() { "standard" } else { &ctx.env_summary },
            ctx.held_item.as_deref().unwrap_or("nothing"),
            ctx.offhand_item.as_deref().unwrap_or("nothing"),
            if ctx.worn_armor.is_empty() { "none".to_string() } else { ctx.worn_armor.join(", ") },
            bag_str,
            if ctx.unequipped_armor.is_empty() { "none".to_string() } else { ctx.unequipped_armor.join(", ") },
            shulkers_str,
            nearby_str,
            mobs_str,
            waypoints_str,
            recent_facts,
        );

        let user_input = if convo_str.is_empty() {
            format!("{}: {}", ctx.sender, message)
        } else {
            format!("Recent chat:\n{convo_str}\n\nCurrent message from {}: {}", ctx.sender, message)
        };

        let provider = if self.config.provider == "auto" {
            if self.config.api_url.as_deref().map_or(false, |u| u.contains("11434")) {
                "ollama"
            } else if self.config.api_key.is_some() {
                "gemini"
            } else {
                "local"
            }
        } else {
            self.config.provider.as_str()
        };

        let model = normalize_gemini_model(&self.config.model);
        let thinking_level = normalize_thinking_level(&self.config.thinking_level);

        let response_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "reply": { "type": "string", "description": "Natural concise Minecraft chat reply (<=135 chars)." },
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": { "type": "string" },
                            "target": { "type": ["string", "null"] },
                            "query": { "type": ["string", "null"] },
                            "text": { "type": ["string", "null"] },
                            "direction": { "type": ["string", "null"] },
                            "x": { "type": ["number", "null"] },
                            "y": { "type": ["number", "null"] },
                            "z": { "type": ["number", "null"] },
                            "dx": { "type": ["integer", "null"] },
                            "dy": { "type": ["integer", "null"] },
                            "dz": { "type": ["integer", "null"] },
                            "forward": { "type": ["number", "null"] },
                            "right": { "type": ["number", "null"] },
                            "distance": { "type": ["number", "null"] },
                            "offset_behind": { "type": ["number", "null"] },
                            "seconds": { "type": ["number", "null"] },
                            "yaw_delta": { "type": ["number", "null"] },
                            "pitch": { "type": ["number", "null"] },
                            "slot": { "type": ["integer", "null"] },
                            "count": { "type": ["integer", "null"] },
                            "pillar_height": { "type": ["integer", "null"] },
                            "tactic": { "type": ["string", "null"] },
                            "all": { "type": ["boolean", "null"] },
                            "offhand": { "type": ["boolean", "null"] },
                            "sprint": { "type": ["boolean", "null"] },
                            "jump": { "type": ["boolean", "null"] }
                        },
                        "required": ["type"]
                    }
                },
                "remember_fact": { "type": ["string", "null"] },
                "save_waypoint": { "type": ["string", "null"] }
            },
            "required": ["reply", "actions"]
        });

        let raw_text = match provider {
            "gemini" => {
                let token = self.config.api_key.as_deref().ok_or("missing gemini api key or oauth token")?;
                let url = self
                    .config
                    .api_url
                    .as_deref()
                    .filter(|u| !u.is_empty())
                    .unwrap_or("https://generativelanguage.googleapis.com/v1/interactions");

                let body = serde_json::json!({
                    "model": model,
                    "system_instruction": sys_prompt,
                    "input": user_input,
                    "generation_config": {
                        "thinking_level": thinking_level,
                        "max_output_tokens": self.config.max_tokens.clamp(128, 1024)
                    },
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": response_schema
                    },
                    "store": false
                });

                let mut req = self.http.post(url).json(&body);
                let trimmed_tok = token.trim();
                if let Some(bearer) = trimmed_tok.strip_prefix("Bearer ").or_else(|| trimmed_tok.strip_prefix("bearer ")) {
                    req = req.bearer_auth(bearer.trim());
                } else if trimmed_tok.starts_with("ya29.") {
                    req = req.bearer_auth(trimmed_tok);
                } else {
                    req = req.header("x-goog-api-key", trimmed_tok);
                }

                let resp = req.send().await.map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    let st = resp.status();
                    let err_body = resp.text().await.unwrap_or_default();
                    return Err(format!("gemini interactions status {st}: {err_body}"));
                }
                let val: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
                parse_gemini_interactions_text(&val).ok_or("missing gemini interaction output text")?
            }
            "gemini-cli" => {
                let body_json = serde_json::json!({
                    "generation_config": {
                        "thinking_level": thinking_level,
                        "max_output_tokens": self.config.max_tokens.clamp(128, 1024)
                    },
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": response_schema
                    },
                    "store": false
                });
                let output = tokio::time::timeout(
                    Duration::from_millis(self.config.timeout_ms.clamp(1000, 30_000)),
                    tokio::process::Command::new("gemini-api")
                        .arg("generate")
                        .arg(&user_input)
                        .arg("-m")
                        .arg(&model)
                        .arg("--system")
                        .arg(&sys_prompt)
                        .arg("--stream=false")
                        .arg("-o")
                        .arg("json")
                        .arg("--no-interactive")
                        .arg("--body")
                        .arg(body_json.to_string())
                        .output(),
                )
                .await
                .map_err(|_| "gemini-api cli timeout".to_string())?
                .map_err(|e| format!("failed to launch gemini-api: {e}"))?;

                if !output.status.success() {
                    return Err(format!(
                        "gemini-api exited {}: {}",
                        output.status,
                        String::from_utf8_lossy(&output.stderr)
                    ));
                }
                let val: serde_json::Value =
                    serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())?;
                parse_gemini_interactions_text(&val).ok_or("missing gemini-api output text")?
            }
            "ollama" => {
                let base = self
                    .config
                    .api_url
                    .as_deref()
                    .unwrap_or("http://127.0.0.1:11434");
                let url = format!("{}/api/chat", base.trim_end_matches('/'));
                let body = serde_json::json!({
                    "model": self.config.model,
                    "stream": false,
                    "think": thinking_level != "low",
                    "format": "json",
                    "options": { "temperature": 0.2, "num_predict": self.config.max_tokens },
                    "messages": [
                        { "role": "system", "content": sys_prompt },
                        { "role": "user", "content": user_input }
                    ]
                });
                let resp = self
                    .http
                    .post(&url)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    return Err(format!("ollama status {}", resp.status()));
                }
                let val: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
                val["message"]["content"]
                    .as_str()
                    .ok_or("missing ollama message content")?
                    .to_string()
            }
            "openai" => {
                let key = self.config.api_key.as_deref().ok_or("missing openai api key")?;
                let url = self
                    .config
                    .api_url
                    .as_deref()
                    .unwrap_or("https://api.openai.com/v1/chat/completions");
                let body = serde_json::json!({
                    "model": self.config.model,
                    "temperature": 0.2,
                    "max_tokens": self.config.max_tokens,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": sys_prompt },
                        { "role": "user", "content": user_input }
                    ]
                });
                let resp = self
                    .http
                    .post(url)
                    .bearer_auth(key)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    return Err(format!("openai status {}", resp.status()));
                }
                let val: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
                val["choices"][0]["message"]["content"]
                    .as_str()
                    .ok_or("missing openai content")?
                    .to_string()
            }
            _ => return Err("local provider".into()),
        };

        parse_llm_json_response(&raw_text, message, ctx, format!("{provider}:{model}"))
    }

    fn map_action_item(item: LlmJsonActionItem, ctx: &BrainContextSnapshot) -> Option<BotDirective> {
        let kind = item.action_type?;
        let k = kind.trim().to_lowercase();
        let target = item.target.clone();
        let tgt = target.clone().or_else(|| Some(ctx.sender.clone()));
        let query_or_target = item.query.clone().or_else(|| target.clone()).or_else(|| item.tactic.clone());
        match k.as_str() {
            "stop" | "stop_hold" | "wait_forever" | "stay" | "stand_down" | "at_ease" | "stand_still" => {
                Some(BotDirective::StopHold)
            }
            "autonomous_pvp" | "auto" => Some(BotDirective::AutonomousPvp),
            "follow" => Some(BotDirective::FollowPlayer {
                target_name: tgt,
                distance: item.distance.unwrap_or(2.8).clamp(1.2, 8.0),
            }),
            "come_here" | "come" | "approach" => Some(BotDirective::ComeToPlayer {
                target_name: tgt,
                distance: item.distance.unwrap_or(1.8).clamp(1.0, 6.0),
                offset_behind: item.offset_behind.unwrap_or(0.0).clamp(0.0, 5.0),
            }),
            "move_relative" | "step" | "walk_relative" => Some(BotDirective::MoveRelative {
                forward: item.forward.unwrap_or_else(|| item.distance.unwrap_or(3.0)),
                right: item.right.unwrap_or(0.0),
                sprint: item.sprint.unwrap_or(false),
                jump: item.jump.unwrap_or(false),
            }),
            "move_direction" | "walk_direction" => Some(BotDirective::MoveDirection {
                cardinal: item.direction.unwrap_or_else(|| "north".to_string()).to_lowercase(),
                blocks: item.distance.unwrap_or(5.0).clamp(1.0, 64.0),
                sprint: item.sprint.unwrap_or(false),
            }),
            "turn" | "face" => Some(BotDirective::Turn {
                yaw_delta_deg: item.yaw_delta,
                pitch_deg: item.pitch,
                look_dir: item.direction,
            }),
            "wait" | "pause" => {
                let secs = item.seconds.unwrap_or(2.0).clamp(0.3, 30.0);
                Some(BotDirective::Wait {
                    ticks: (secs * 30.0).round() as u16,
                })
            }
            "hold_shield" | "shield" | "block" => {
                let secs = item.seconds.unwrap_or(2.5).clamp(0.5, 30.0);
                Some(BotDirective::HoldShield {
                    ticks: (secs * 30.0).round() as u16,
                })
            }
            "attack_once" | "hit_once" | "punch" | "tap" => Some(BotDirective::AttackOnce {
                target_name: tgt,
            }),
            "attack_mob" | "kill_mob" | "hunt_mob" => Some(BotDirective::AttackMob {
                mob_query: query_or_target,
                count: item.count.unwrap_or(1).max(1),
            }),
            "shoot_bow" | "bow" | "shoot" => Some(BotDirective::ShootBow {
                target_name: target,
                shots: item.count.unwrap_or(1).clamp(1, 5),
            }),
            "throw_pearl" | "pearl" => Some(BotDirective::ThrowPearl {
                target_name: target,
                x: item.x,
                y: item.y,
                z: item.z,
            }),
            "place_block" | "place" | "pillar" => Some(BotDirective::PlaceBlock {
                query: item.query.or(item.tactic),
                target_offset: [
                    item.dx.unwrap_or(0),
                    item.dy.unwrap_or(0),
                    item.dz.unwrap_or(if item.pillar_height.unwrap_or(0) > 0 { 0 } else { 1 }),
                ],
                pillar_height: item.pillar_height.unwrap_or(0),
            }),
            "break_block" | "break" | "mine" | "dig" => Some(BotDirective::BreakBlock {
                target_offset: [
                    item.dx.unwrap_or(0),
                    item.dy.unwrap_or(0),
                    item.dz.unwrap_or(1),
                ],
                block_query: item.query.or(item.tactic),
            }),
            "say_chat" | "say" => Some(BotDirective::SayChat {
                text: item.text.or(query_or_target).unwrap_or_else(|| "yo".to_string()),
            }),
            "fight" | "pvp" | "attack" | "duel" => Some(BotDirective::FightPlayer {
                target_name: tgt,
                preferred_tactic: item.tactic,
            }),
            "goto" | "go_to" | "move" => Some(BotDirective::GoTo {
                x: item.x.unwrap_or(ctx.bot_pos[0]),
                y: item.y.unwrap_or(ctx.bot_pos[1]),
                z: item.z.unwrap_or(ctx.bot_pos[2]),
            }),
            "guard" => Some(BotDirective::GuardPosition {
                x: item.x.unwrap_or(ctx.bot_pos[0]),
                y: item.y.unwrap_or(ctx.bot_pos[1]),
                z: item.z.unwrap_or(ctx.bot_pos[2]),
                radius: 4.0,
            }),
            "defend" | "defend_target" => Some(BotDirective::DefendTarget {
                threat_name: target.unwrap_or_else(|| "threat".to_string()),
                protecting_leader: item
                    .tactic
                    .as_deref()
                    .map_or(false, |t| t.to_lowercase().contains("leader")),
            }),
            "look" => Some(BotDirective::LookAtPlayer { target_name: tgt }),
            "orbit" | "circle" => Some(BotDirective::OrbitPlayer {
                target_name: tgt,
                radius: item.distance.unwrap_or(3.2),
            }),
            "retreat" | "escape" => Some(BotDirective::Retreat {
                distance: item.distance.unwrap_or(10.0),
            }),
            "jump" => Some(BotDirective::Jump {
                remaining_jumps: item.count.unwrap_or(3).clamp(1, 10),
            }),
            "crouch" | "sneak" => Some(BotDirective::Crouch { enabled: true }),
            "stand" => Some(BotDirective::Crouch { enabled: false }),
            "hotbar" => Some(BotDirective::HotbarSelect {
                slot: item.slot.unwrap_or(1).clamp(1, 9),
            }),
            "use_item" => Some(BotDirective::UseItem {
                slot: item.slot,
                right_click: true,
            }),
            "speed_bridge" | "bridge" => Some(BotDirective::SpeedBridge {
                ticks_remaining: 90,
            }),
            "gear_up" | "gear_up_shulker" | "loot_shulker" => Some(BotDirective::GearUpShulker),
            "ruleset_1_8" => Some(BotDirective::SwitchRuleset {
                ruleset: CombatRuleset::Era1_8,
            }),
            "ruleset_1_9" => Some(BotDirective::SwitchRuleset {
                ruleset: CombatRuleset::Era1_9Plus,
            }),
            "wave" | "wave_crouch" | "social_react" => Some(BotDirective::SocialReact {
                target_name: tgt,
                emote: SocialEmote::WaveCrouch,
            }),
            "nod" => Some(BotDirective::SocialReact {
                target_name: tgt,
                emote: SocialEmote::Nod,
            }),
            "look_behind" => Some(BotDirective::SocialReact {
                target_name: None,
                emote: SocialEmote::LookBehind,
            }),
            "turn_around" => Some(BotDirective::Turn {
                yaw_delta_deg: Some(180.0),
                pitch_deg: None,
                look_dir: Some("around".to_string()),
            }),
            "step_aside" | "excuse" => Some(BotDirective::SocialReact {
                target_name: tgt,
                emote: SocialEmote::StepAside,
            }),
            "equip_inv" | "equip_inventory" | "equip_armor" => Some(BotDirective::EquipInventory {
                filter: item.tactic.or(item.query),
                include_offhand: item.offhand.unwrap_or(false),
                include_weapon: false,
            }),
            "unequip_armor" | "take_off_armor" => Some(BotDirective::UnequipArmor {
                filter: item.tactic.or(item.query),
            }),
            "equip_item" | "hold_item" => Some(BotDirective::EquipItem {
                query: query_or_target.unwrap_or_else(|| "sword".to_string()),
                offhand: item.offhand.unwrap_or(false),
            }),
            "offhand" => Some(BotDirective::EquipItem {
                query: query_or_target.unwrap_or_else(|| "totem".to_string()),
                offhand: true,
            }),
            "organize_inv" | "organize" | "sort_inventory" => Some(BotDirective::OrganizeInventory),
            "eat" | "eat_food" => Some(BotDirective::EatFood {
                prefer_gapple: item
                    .tactic
                    .as_deref()
                    .or(item.query.as_deref())
                    .is_some_and(|t| t.contains("gapple") || t.contains("apple")),
            }),
            "drop" | "drop_item" => Some(BotDirective::DropItem {
                query: query_or_target.unwrap_or_else(|| "all".to_string()),
                all: item.all.unwrap_or(false),
                recipient: Some(ctx.sender.clone()),
            }),
            "swap_hands" => Some(BotDirective::SwapHands),
            "craft" => Some(BotDirective::CraftItem {
                item_query: query_or_target.unwrap_or_else(|| "planks".to_string()),
                count: item.count.or(item.slot).unwrap_or(1).max(1),
            }),
            "ender_chest_withdraw" => Some(BotDirective::ContainerAction {
                kind: ContainerKind::EnderChest,
                op: ContainerOp::Withdraw,
                item_query: query_or_target,
            }),
            "ender_chest_deposit" => Some(BotDirective::ContainerAction {
                kind: ContainerKind::EnderChest,
                op: ContainerOp::Deposit,
                item_query: query_or_target,
            }),
            "chest_withdraw" => Some(BotDirective::ContainerAction {
                kind: ContainerKind::Chest,
                op: ContainerOp::Withdraw,
                item_query: query_or_target,
            }),
            "chest_deposit" => Some(BotDirective::ContainerAction {
                kind: ContainerKind::Chest,
                op: ContainerOp::Deposit,
                item_query: query_or_target,
            }),
            _ => None,
        }
    }

    fn map_action_fields(
        kind: &str,
        target: Option<String>,
        x: Option<f32>,
        y: Option<f32>,
        z: Option<f32>,
        slot: Option<u8>,
        tactic: Option<String>,
        ctx: &BrainContextSnapshot,
    ) -> Option<BotDirective> {
        Self::map_action_item(
            LlmJsonActionItem {
                action_type: Some(kind.to_string()),
                target,
                x,
                y,
                z,
                slot,
                tactic,
                ..Default::default()
            },
            ctx,
        )
    }

    /// Sub-millisecond semantic NLU + Knowledge RAG responder (multi-clause, zero API key required).
    pub fn interpret_local_fast(
        &self,
        message: &str,
        ctx: &BrainContextSnapshot,
    ) -> (Option<BotDirective>, String) {
        let sem = interpret_semantic_sentence(message.trim(), ctx);
        (sem.actions.into_iter().next(), sem.bot_reply)
    }
}

#[derive(Debug, Default, Clone)]
struct SentenceModifiers {
    no_crystals: bool,
    dont_stop: bool,
    dont_die: bool,
    sprint_hint: bool,
}

struct NormalizedSentence {
    original: String,
    norm: String,
    had_polite_wrapper: bool,
    modifiers: SentenceModifiers,
}

struct ClauseSlots {
    nums: Vec<f32>,
    blocks: Option<f32>,
    seconds: Option<f32>,
    degrees: Option<f32>,
    times: Option<u8>,
    cardinal: Option<String>,
    rel_dir: Option<String>,
    behind_target: bool,
    target_player: Option<String>,
    mob: Option<String>,
    item_query: Option<String>,
}

struct SemanticSentenceOutput {
    actions: Vec<BotDirective>,
    bot_reply: String,
    directive_label: String,
    remember_fact: Option<String>,
    save_waypoint: Option<String>,
}

fn word_to_number(tok: &str) -> Option<f32> {
    match tok {
        "once" | "one" => Some(1.0),
        "twice" | "two" | "couple" => Some(2.0),
        "thrice" | "three" | "few" => Some(3.0),
        "four" => Some(4.0),
        "five" => Some(5.0),
        "six" => Some(6.0),
        "seven" => Some(7.0),
        "eight" => Some(8.0),
        "nine" => Some(9.0),
        "ten" => Some(10.0),
        "fifteen" => Some(15.0),
        "twenty" => Some(20.0),
        "thirty" => Some(30.0),
        "forty" => Some(40.0),
        "forty-five" => Some(45.0),
        "ninety" => Some(90.0),
        _ => None,
    }
}

fn normalize_natural_sentence(raw: &str) -> NormalizedSentence {
    let trimmed = raw.trim().to_string();
    let mut s = trimmed.to_lowercase().replace('’', "'");

    // Expand common contractions first before word-by-word normalization.
    for (pat, rep) in [
        ("don't", "do not"),
        ("dont", "do not"),
        ("can't", "can not"),
        ("cant", "can not"),
        ("won't", "will not"),
        ("wont", "will not"),
        ("you're", "you are"),
        ("youre", "you are"),
        ("what's", "what is"),
        ("whats", "what is"),
        ("who's", "who is"),
        ("whos", "who is"),
        ("i'm", "i am"),
        ("it's", "it is"),
        ("ender_chest", "ender chest"),
    ] {
        s = s.replace(pat, rep);
    }

    // Token-level slang & typo normalization preserving numbers (like -60) and clause punctuation.
    let mut tokens_out: Vec<String> = Vec::new();
    for raw_tok in s.split_whitespace() {
        let lead: String = raw_tok
            .chars()
            .take_while(|c| !c.is_alphanumeric() && *c != '-' && *c != '.')
            .collect();
        let after_lead = &raw_tok[lead.len()..];
        let trail_len = after_lead
            .chars()
            .rev()
            .take_while(|c| !c.is_alphanumeric())
            .count();
        let core_end = after_lead.len()
            - after_lead
                .chars()
                .rev()
                .take(trail_len)
                .map(|c| c.len_utf8())
                .sum::<usize>();
        let core = &after_lead[..core_end];
        let trail = &after_lead[core_end..];

        let repl = match core {
            "u" => "you",
            "ur" => "your",
            "r" => "are",
            "rn" => "right now",
            "gimme" => "give me",
            "lemme" => "let me",
            "wanna" => "want to",
            "gonna" => "going to",
            "cmon" => "come on",
            "plz" | "pls" | "please" => "",
            "obbi" | "obby" => "obsidian",
            "echest" => "ender chest",
            "shulk" => "shulker",
            "inv" => "inventory",
            "egap" => "golden apple",
            _ => core,
        };
        if repl.is_empty() {
            if !trail.is_empty() {
                if let Some(last) = tokens_out.last_mut() {
                    last.push_str(trail);
                }
            }
            continue;
        }
        tokens_out.push(format!("{lead}{repl}{trail}"));
    }
    let had_please = trimmed.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|t| matches!(t, "please" | "plz" | "pls"));
    let mut norm = tokens_out.join(" ");

    // Strip polite imperative wrappers (e.g. "hey bro can u please ...?") without affecting normal Q&A.
    let mut had_polite_wrapper = false;
    let greeting_prefixes = [
        "hey bro ", "yo bro ", "hey dude ", "hey man ", "yo dude ", "hey ", "yo ", "bro ", "dude ", "man ",
    ];
    let modal_prefixes = [
        "can you ", "could you ", "would you ", "will you ", "i need you to ", "i want you to ",
        "need you to ", "want you to ", "try to ", "go ahead and ", "make sure you ", "make sure to ",
    ];
    let mut stripped_modal = None;
    for mp in modal_prefixes {
        if let Some(rest) = norm.strip_prefix(mp) {
            stripped_modal = Some(rest.trim().to_string());
            break;
        }
    }
    if stripped_modal.is_none() {
        for gp in greeting_prefixes {
            if let Some(after_g) = norm.strip_prefix(gp) {
                for mp in modal_prefixes {
                    if let Some(rest) = after_g.trim_start().strip_prefix(mp) {
                        stripped_modal = Some(rest.trim().to_string());
                        break;
                    }
                }
            }
            if stripped_modal.is_some() {
                break;
            }
        }
    }
    if let Some(rest) = stripped_modal {
        norm = rest.trim_end_matches('?').trim().to_string();
        had_polite_wrapper = true;
    } else if had_please && norm.ends_with('?') && has_clause_action_cue(norm.trim_end_matches('?')) {
        norm = norm.trim_end_matches('?').trim().to_string();
        had_polite_wrapper = true;
    }

    let modifiers = extract_sentence_modifiers(&mut norm);
    NormalizedSentence {
        original: trimmed,
        norm,
        had_polite_wrapper,
        modifiers,
    }
}

fn extract_sentence_modifiers(norm: &mut String) -> SentenceModifiers {
    let mut mods = SentenceModifiers {
        no_crystals: contains_any(
            norm,
            &[
                "no crystal",
                "no crystals",
                "do not use crystal",
                "do not use crystals",
                "without crystal",
                "without crystals",
                "only sword",
                "only use your sword",
                "sword only",
                "no anchor",
            ],
        ),
        dont_stop: contains_any(norm, &["do not stop", "never stop", "until i say", "until i tell you"]),
        dont_die: contains_any(norm, &["do not die", "try not to die"]),
        sprint_hint: has_any_word(norm, &["sprint", "quickly", "fast", "hurry"])
            || (has_word(norm, "run") && !norm.contains("run away") && !norm.contains("run to")),
    };

    let has_fight_cue = contains_any(norm, &["fight", "pvp", "duel", "1v1", "spar", "attack"]);
    if mods.dont_stop || mods.dont_die || mods.no_crystals {
        for phrase in [
            "and do not stop until i say so",
            "do not stop until i say so",
            "and do not stop until i tell you",
            "do not stop until i tell you",
            "and do not stop",
            "do not stop",
            "until i say so",
            "until i tell you",
            "never stop",
            "and do not die",
            "do not die",
            "try not to die",
            ", no crystals",
            "no crystals",
            "no crystal",
            "without crystals",
            "without crystal",
            "do not use crystals",
            "do not use crystal",
            "only use your sword",
            "only sword",
            "sword only",
        ] {
            if norm.contains(phrase) {
                let candidate = norm.replace(phrase, " ");
                if !candidate.trim().is_empty() {
                    *norm = candidate;
                }
            }
        }
    }
    if has_fight_cue && !norm.contains(" and then ") && !norm.contains(", then ") && !norm.contains(" then ") {
        for phrase in ["also heal up properly", "heal up properly", "also heal up", "heal up"] {
            if norm.contains(phrase) {
                *norm = norm.replace(phrase, " ");
            }
        }
    }
    if mods.no_crystals && norm.contains("use crystal") {
        mods.no_crystals = true;
    }

    *norm = norm
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c: char| c == ',' || c == ';')
        .trim()
        .to_string();
    mods
}

fn has_clause_action_cue(s: &str) -> bool {
    let l = s.trim();
    contains_any(
        l,
        &[
            "equip", "put on", "wear", "take off", "unequip", "follow", "come", "go ",
            "goto", "walk", "move", "step", "run", "sprint", "strafe", "stop", "hold",
            "fight", "attack", "kill", "duel", "spar", "hit", "punch", "tap", "craft",
            "make ", "eat", "heal", "drop", "give ", "toss", "throw", "pass ", "open",
            "deposit", "store", "withdraw", "grab", "gear up", "suit up", "jump",
            "crouch", "sneak", "stand", "look", "turn", "face", "orbit", "circle",
            "retreat", "back off", "guard", "defend", "protect", "organize", "sort",
            "swap", "wait", "pause", "shield", "block", "pillar", "tower", "place",
            "break", "mine", "dig", "shoot", "bow", "pearl", "say ", "tell ", "bridge",
        ],
    ) || contains_any(l, &["twice", "once", "north", "south", "east", "west", "forward", "backward", "blocks"])
}

fn split_sentence_clauses(norm: &str, had_polite_wrapper: bool) -> Vec<String> {
    if (norm.contains('?') && !had_polite_wrapper)
        || norm.starts_with("remember ")
        || norm.starts_with("note that ")
        || norm.starts_with("set waypoint ")
        || norm.starts_with("save waypoint ")
        || norm.starts_with("what ")
        || norm.starts_with("how ")
        || norm.starts_with("why ")
        || norm.starts_with("who ")
        || norm.starts_with("tell me ")
        || norm.starts_with("explain ")
        || norm.starts_with("say ")
        || norm.starts_with("tell everyone ")
        || norm.starts_with("type in chat ")
    {
        return vec![norm.trim().to_string()];
    }

    // Handle "before you X, Y" temporal inversion -> [Y, X]
    if let Some(after_before) = norm.strip_prefix("before ") {
        if let Some(comma) = after_before.find(", ") {
            let x = after_before[..comma].trim().strip_prefix("you ").unwrap_or(after_before[..comma].trim()).trim();
            let y = after_before[comma + 2..].trim();
            if !x.is_empty() && !y.is_empty() && has_clause_action_cue(x) && has_clause_action_cue(y) {
                let mut out = split_sentence_clauses(y, had_polite_wrapper);
                out.extend(split_sentence_clauses(x, had_polite_wrapper));
                return out;
            }
        }
    }

    let mut work: Vec<String> = vec![norm.trim().to_string()];
    for _pass in 0..8 {
        let mut next: Vec<String> = Vec::new();
        let mut did_split = false;
        for frag in work {
            if did_split || frag.starts_with("say ") || frag.starts_with("tell everyone ") || frag.starts_with("type in chat ") {
                next.push(frag);
                continue;
            }
            let mut split_done = false;
            for sep in ["; ", ". ", " and then ", ", then ", " then ", " after that ", " afterwards ", " next "] {
                if let Some(pos) = frag.find(sep) {
                    let left = frag[..pos].trim().trim_end_matches(',').trim();
                    let right = frag[pos + sep.len()..].trim().trim_start_matches(',').trim();
                    if !left.is_empty() && !right.is_empty() {
                        next.push(left.to_string());
                        next.push(right.to_string());
                        split_done = true;
                        did_split = true;
                        break;
                    }
                }
            }
            if split_done {
                continue;
            }
            for sep in [", and ", ", ", " and ", " also "] {
                let mut search_from = 0;
                while let Some(rel) = frag[search_from..].find(sep) {
                    let pos = search_from + rel;
                    let left = frag[..pos].trim();
                    let right = frag[pos + sep.len()..].trim();
                    if !left.is_empty() && !right.is_empty() && has_clause_action_cue(left) && has_clause_action_cue(right) {
                        next.push(left.to_string());
                        next.push(right.to_string());
                        split_done = true;
                        did_split = true;
                        break;
                    }
                    search_from = pos + sep.len();
                }
                if split_done {
                    break;
                }
            }
            if !split_done {
                next.push(frag);
            }
        }
        work = next;
        if !did_split || work.len() >= 10 {
            break;
        }
    }

    work.into_iter()
        .map(|c| c.trim_matches(|ch: char| ch == ',' || ch == ';').trim().to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

impl ClauseSlots {
    fn parse(clause: &str, original: &str, ctx: &BrainContextSnapshot, prev_item: Option<&str>) -> Self {
        let mut nums = extract_numbers(clause);
        let words: Vec<&str> = clause
            .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '.')
            .filter(|t| !t.is_empty())
            .collect();

        let mut blocks = None;
        let mut seconds = None;
        let mut degrees = None;
        let mut times: Option<u8> = None;

        for (i, &w) in words.iter().enumerate() {
            if w == "twice" {
                times = Some(2);
            } else if w == "once" {
                times = Some(1);
            } else if w == "thrice" {
                times = Some(3);
            }
            let val = w.parse::<f32>().ok().or_else(|| word_to_number(w));
            if let Some(v) = val {
                if nums.is_empty() {
                    nums.push(v);
                }
                if let Some(&next_w) = words.get(i + 1) {
                    match next_w {
                        "block" | "blocks" | "step" | "steps" | "meter" | "meters" | "m" => {
                            blocks = Some(v);
                        }
                        "second" | "seconds" | "sec" | "secs" | "s" => {
                            seconds = Some(v);
                        }
                        "degree" | "degrees" | "deg" => {
                            degrees = Some(v);
                        }
                        "time" | "times" | "x" => {
                            times = Some(v.round().clamp(1.0, 20.0) as u8);
                        }
                        _ => {}
                    }
                }
            }
        }
        if blocks.is_none() && contains_any(clause, &["pillar", "tower up", "stack up"]) {
            if let Some(&n) = nums.first() {
                blocks = Some(n);
            }
        }

        let cardinal = ["north", "south", "east", "west"]
            .iter()
            .find(|&&d| has_word(clause, d))
            .map(|&s| s.to_string());

        let rel_dir = if has_any_word(clause, &["forward", "forwards", "ahead", "straight"]) {
            Some("forward".to_string())
        } else if has_any_word(clause, &["backward", "backwards"])
            || (has_word(clause, "back") && !contains_any(clause, &["back off", "watch your back", "got your back"]))
        {
            Some("back".to_string())
        } else if has_word(clause, "left") {
            Some("left".to_string())
        } else if has_word(clause, "right")
            && !clause.contains("right now")
            && !clause.contains("right here")
            && !clause.contains("right behind")
            && !clause.contains("alright")
        {
            Some("right".to_string())
        } else if has_any_word(clause, &["up", "upwards", "sky"]) {
            Some("up".to_string())
        } else if has_any_word(clause, &["down", "downwards", "ground", "feet", "under", "below"]) {
            Some("down".to_string())
        } else if has_word(clause, "around") {
            Some("around".to_string())
        } else {
            None
        };

        let behind_target = clause.contains("behind me")
            || clause.contains("behind him")
            || clause.contains("behind her")
            || (clause.contains("behind ") && !clause.contains("behind you"));

        let target_player = extract_target_name(original, &ctx.nearby_players, &ctx.sender);

        let mob_keywords = [
            "wither skeleton", "zombie", "skeleton", "creeper", "spider", "enderman", "witch",
            "pillager", "slime", "blaze", "ghast", "phantom", "drowned", "husk", "stray",
            "vindicator", "evoker", "piglin", "pig", "cow", "sheep", "chicken", "monster",
            "hostile", "mobs", "mob",
        ];
        let mut mob = mob_keywords
            .iter()
            .find(|&&m| contains_any(clause, &[m]))
            .map(|&s| s.trim_end_matches('s').to_string());
        if mob.as_deref() == Some("mob") && !ctx.nearby_mobs.is_empty() {
            mob = Some("mob".to_string());
        } else if mob.is_none() {
            mob = ctx
                .nearby_mobs
                .iter()
                .map(|(n, _)| n.to_lowercase())
                .find(|n| clause.contains(n));
        }

        let known_items = [
            "enchanted golden apple", "golden apple", "ender pearl", "water bucket",
            "netherite sword", "diamond sword", "iron sword", "stone sword", "wooden sword", "copper sword", "golden sword",
            "netherite axe", "diamond axe", "iron axe", "stone axe", "wooden axe", "copper axe", "golden axe",
            "netherite pickaxe", "diamond pickaxe", "iron pickaxe", "stone pickaxe", "wooden pickaxe",
            "netherite helmet", "diamond helmet", "iron helmet", "netherite chestplate", "diamond chestplate", "iron chestplate",
            "netherite leggings", "diamond leggings", "iron leggings", "netherite boots", "diamond boots", "iron boots",
            "diamond armor", "netherite armor", "iron armor", "crafting table", "ender chest", "shulker box",
            "crying obsidian", "respawn anchor", "totem of undying", "end crystal", "splash potion",
            "cobblestone", "obsidian", "glowstone", "cobweb", "planks", "gapple", "pearl", "shield",
            "totem", "sword", "axe", "mace", "bow", "arrow", "bucket", "obsidian", "blocks", "block",
            "stone", "dirt", "wood", "logs", "log", "armor", "helmet", "chestplate", "leggings", "boots",
        ];
        let mut item_query = known_items
            .iter()
            .find(|&&it| clause.contains(it))
            .map(|&s| s.to_string());
        if item_query.is_none() {
            item_query = ctx
                .bag_items
                .iter()
                .map(|(n, _)| n.to_lowercase())
                .find(|n| clause.contains(n));
        }
        if item_query.is_none() && has_any_word(clause, &["it", "that", "them", "those"]) {
            if let Some(prev) = prev_item {
                item_query = Some(prev.to_string());
            }
        }

        Self {
            nums,
            blocks,
            seconds,
            degrees,
            times,
            cardinal,
            rel_dir,
            behind_target,
            target_player,
            mob,
            item_query,
        }
    }
}

fn find_say_payload(original_clause: &str) -> Option<String> {
    let extracted = extract_after_prefixes(
        original_clause,
        &["tell everyone to ", "tell everyone ", "type in chat ", "say "],
    )?;
    let cleaned = extracted.trim().trim_matches('"').trim_matches('\'').trim().to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn interpret_semantic_sentence(trimmed: &str, ctx: &BrainContextSnapshot) -> SemanticSentenceOutput {
    if trimmed.is_empty() {
        return SemanticSentenceOutput {
            actions: Vec::new(),
            bot_reply: format!("{} ready. Tell me what to do!", ctx.persona_codename),
            directive_label: "answer_only".to_string(),
            remember_fact: None,
            save_waypoint: None,
        };
    }

    let ns = normalize_natural_sentence(trimmed);
    let raw_clauses = split_sentence_clauses(&ns.norm, ns.had_polite_wrapper);
    let multi_clause = raw_clauses.len() > 1;

    let mut actions: Vec<BotDirective> = Vec::new();
    let mut replies: Vec<String> = Vec::new();
    let mut remember_fact = None;
    let mut save_waypoint = None;
    let mut prev_item: Option<String> = None;

    for clause in &raw_clauses {
        let orig_for_clause = if raw_clauses.len() == 1 {
            ns.original.as_str()
        } else {
            clause.as_str()
        };
        let (dir_list, reply, rem, wp) = interpret_clause_semantic(
            clause,
            orig_for_clause,
            ctx,
            &ns.modifiers,
            &mut prev_item,
            !multi_clause && !ns.had_polite_wrapper,
        );
        actions.extend(dir_list);
        if !reply.is_empty() && !replies.iter().any(|r| r == &reply) {
            replies.push(reply);
        }
        if remember_fact.is_none() {
            remember_fact = rem;
        }
        if save_waypoint.is_none() {
            save_waypoint = wp;
        }
    }

    // If a non-final action is infinite FollowPlayer, convert it into finite ComeToPlayer so following clauses run!
    if actions.len() > 1 {
        let last_idx = actions.len() - 1;
        for (idx, act) in actions.iter_mut().enumerate() {
            if idx < last_idx {
                if let BotDirective::FollowPlayer { target_name, distance } = act {
                    *act = BotDirective::ComeToPlayer {
                        target_name: target_name.clone(),
                        distance: *distance,
                        offset_behind: 0.0,
                    };
                }
            }
        }
    }

    let bot_reply = if replies.is_empty() {
        "on it".to_string()
    } else {
        truncate_chat(&replies.join(" — "), 135)
    };
    let directive_label = if actions.is_empty() {
        "answer_only".to_string()
    } else {
        actions
            .iter()
            .map(|a| a.short_label())
            .collect::<Vec<_>>()
            .join(" -> ")
    };

    SemanticSentenceOutput {
        actions,
        bot_reply,
        directive_label,
        remember_fact,
        save_waypoint,
    }
}

fn interpret_clause_semantic(
    clause: &str,
    original_clause: &str,
    ctx: &BrainContextSnapshot,
    modifiers: &SentenceModifiers,
    prev_item: &mut Option<String>,
    allow_banter_or_rag_fallback: bool,
) -> (Vec<BotDirective>, String, Option<String>, Option<String>) {
    let lower = clause.trim();
    if lower.is_empty() {
        return (Vec::new(), String::new(), None, None);
    }

    let slots = ClauseSlots::parse(lower, original_clause, ctx, prev_item.as_deref());
    let explicit_target = slots.target_player.clone();
    let armor_words = ["armor", "armour", "helmet", "helm", "chestplate", "leggings", "boots", "elytra"];

    // 0a. Persona / Identity
    if contains_any(lower, &["who are you", "introduce", "persona", "what is your name"]) {
        let reply = format!(
            "I'm {}, {}. Commander: {} ({}).",
            ctx.persona_codename, ctx.persona_role, ctx.commander, ctx.speech_style
        );
        return (Vec::new(), truncate_chat(&reply, 135), None, None);
    }

    // 0b. Memories & waypoints
    if contains_any(lower, &["what do you remember", "memories", "waypoints", "list waypoints"]) {
        let facts_str = if ctx.remembered_facts.is_empty() {
            "Facts: none".to_string()
        } else {
            let start = ctx.remembered_facts.len().saturating_sub(3);
            format!("Facts({}): {}", ctx.remembered_facts.len(), ctx.remembered_facts[start..].join("; "))
        };
        let wp_str = if ctx.waypoints.is_empty() {
            "Waypoints: none".to_string()
        } else {
            let list: Vec<String> = ctx
                .waypoints
                .iter()
                .take(4)
                .map(|(k, p)| format!("{k}@({:.0},{:.0},{:.0})", p[0], p[1], p[2]))
                .collect();
            format!("Waypoints: {}", list.join(", "))
        };
        return (Vec::new(), truncate_chat(&format!("{facts_str} | {wp_str}"), 135), None, None);
    }

    // 0c. Reputation / Grudge query
    if contains_any(lower, &["who attacked", "grudge", "reputation", "trust"]) {
        return (Vec::new(), truncate_chat(&summarize_reputations(ctx), 135), None, None);
    }

    // 0c2. Live environment / situation awareness
    if contains_any(
        lower,
        &[
            "where are you", "what do you see", "surroundings", "status", "report",
            "scan", "environment", "are you okay", "how much hp",
        ],
    ) {
        let reply = if !ctx.env_summary.is_empty() {
            format!("At ({:.0},{:.0},{:.0}): {}", ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2], ctx.env_summary)
        } else {
            format!(
                "At ({:.0},{:.0},{:.0}), HP {:.1}/20, nearby={}.",
                ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2], ctx.bot_hp, ctx.nearby_players.len()
            )
        };
        return (Vec::new(), truncate_chat(&reply, 135), None, None);
    }

    // 0d. Remember a fact
    if let Some(fact) = extract_after_prefixes(original_clause.trim(), &["remember that ", "remember ", "note that "]) {
        if !fact.is_empty() {
            let reply = format!("Remembered: \"{}\".", truncate_chat(&fact, 70));
            return (Vec::new(), reply, Some(fact), None);
        }
    }

    // 0e. Save waypoint
    if let Some(wp_name) = extract_after_prefixes(original_clause.trim(), &["set waypoint ", "save waypoint "]) {
        let clean_wp = wp_name
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .to_string();
        if !clean_wp.is_empty() {
            let reply = format!(
                "Saved waypoint '{}' at ({:.1}, {:.1}, {:.1}).",
                clean_wp, ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2]
            );
            return (Vec::new(), reply, None, Some(clean_wp));
        }
    }

    // 0f. Uncrouch / stand up / negated crouch
    if contains_any(lower, &["uncrouch", "stand up", "stop sneak", "do not crouch", "do not sneak", "stop crouching"]) {
        return (vec![BotDirective::Crouch { enabled: false }], "Standing up.".to_string(), None, None);
    }

    // 0g. Explicit combat/follow negation guard
    if contains_any(
        lower,
        &[
            "do not attack", "do not fight", "do not hit", "stop hitting", "stop fighting",
            "stop attacking", "leave him alone", "leave her alone", "leave them alone",
            "do not follow", "stop following", "no fighting",
        ],
    ) {
        return (vec![BotDirective::StopHold], "backing off, standing down".to_string(), None, None);
    }

    // 0h. Held-item & Inventory Q&A
    if contains_any(lower, &["holding", "in your hand", "in your mainhand", "what item are you"]) {
        let main_s = ctx.held_item.as_deref().unwrap_or("nothing");
        let reply = if let Some(off) = &ctx.offhand_item {
            format!("holding {main_s} in mainhand, {off} in offhand")
        } else {
            format!("holding {main_s} right now")
        };
        return (Vec::new(), truncate_chat(&reply, 130), None, None);
    }
    if contains_any(
        lower,
        &[
            "what is in your inventory", "show inventory", "show me your inventory",
            "what do you have", "what gear do you have", "what armor", "are you wearing",
            "what are you wearing",
        ],
    ) {
        let worn_str = if ctx.worn_armor.is_empty() { "none".to_string() } else { ctx.worn_armor.join(", ") };
        let off_str = ctx.offhand_item.as_deref().unwrap_or("none");
        let bag_str = if ctx.bag_items.is_empty() {
            "empty".to_string()
        } else {
            ctx.bag_items
                .iter()
                .take(6)
                .map(|(n, c)| if *c > 1 { format!("{c}x {n}") } else { n.clone() })
                .collect::<Vec<_>>()
                .join(", ")
        };
        return (
            Vec::new(),
            truncate_chat(&format!("wearing: {worn_str} | offhand: {off_str} | bag: {bag_str}"), 135),
            None,
            None,
        );
    }
    if contains_any(lower, &["do you have", "got any", "have any", "how many"])
        && !lower.starts_with("how do ")
        && !lower.starts_with("how to ")
    {
        let query_term = extract_after_prefixes(
            lower,
            &["do you have a ", "do you have an ", "do you have ", "got any ", "have any ", "how many "],
        )
        .unwrap_or_default()
        .trim_end_matches('?')
        .trim()
        .to_string();
        let norm_q = query_term.trim_end_matches('s');
        let mut found = Vec::new();
        for item in &ctx.worn_armor {
            if item.to_lowercase().contains(norm_q) {
                found.push(format!("{item} (worn)"));
            }
        }
        if let Some(off) = &ctx.offhand_item {
            if off.to_lowercase().contains(norm_q) {
                found.push(format!("{off} (offhand)"));
            }
        }
        for (name, cnt) in &ctx.bag_items {
            if name.to_lowercase().contains(norm_q) {
                found.push(if *cnt > 1 { format!("{cnt}x {name}") } else { name.clone() });
            }
        }
        let reply = if found.is_empty() {
            format!("nah, no {query_term} on me right now")
        } else {
            format!("yeah i have {}", found.join(", "))
        };
        return (Vec::new(), truncate_chat(&reply, 130), None, None);
    }

    // 0i. Live world & hunger Q&A
    if contains_any(lower, &["who is around", "anyone nearby", "any mobs", "any shulkers"]) {
        let players = if ctx.nearby_players.is_empty() {
            "no players".to_string()
        } else {
            ctx.nearby_players.iter().take(4).map(|(n, _, d)| format!("{n} ({d:.0}m)")).collect::<Vec<_>>().join(", ")
        };
        let mobs = if ctx.nearby_mobs.is_empty() {
            "no mobs".to_string()
        } else {
            ctx.nearby_mobs.iter().take(3).map(|(n, d)| format!("{n}@{d:.0}m")).collect::<Vec<_>>().join(", ")
        };
        let shulkers = if ctx.nearby_shulkers.is_empty() {
            String::new()
        } else {
            format!(" | {} shulker(s)", ctx.nearby_shulkers.len())
        };
        return (Vec::new(), truncate_chat(&format!("around me: {players} | {mobs}{shulkers}"), 135), None, None);
    }
    if contains_any(lower, &["are you hungry", "you hungry", "hunger"]) {
        let reply = if ctx.bot_hunger <= 16 {
            format!("yeah a little hungry ({}/20 food)", ctx.bot_hunger)
        } else {
            format!("good on food ({}/20)", ctx.bot_hunger)
        };
        return (Vec::new(), reply, None, None);
    }

    // 0j. High-level PvP Prep Macro ("get ready for a 1v1" / "prep for pvp")
    if contains_any(lower, &["get ready", "prep for", "prepare for", "ready up"])
        && contains_any(lower, &["1v1", "pvp", "combat", "duel", "fight", "battle"])
    {
        return (
            vec![
                BotDirective::EquipInventory {
                    filter: None,
                    include_offhand: true,
                    include_weapon: true,
                },
                BotDirective::OrganizeInventory,
            ],
            "suiting up and sorting hotbar for pvp".to_string(),
            None,
            None,
        );
    }

    // 1. SayChat
    if contains_any(lower, &["say ", "tell everyone ", "type in chat "])
        && !lower.contains("until i say")
    {
        if let Some(text) = find_say_payload(original_clause) {
            return (
                vec![BotDirective::SayChat { text: text.clone() }],
                truncate_chat(&format!("saying \"{text}\""), 120),
                None,
                None,
            );
        }
    }

    // 2. Finite timed Wait / Pause
    if (has_any_word(lower, &["wait", "pause"]) || contains_any(lower, &["hold on", "stay for"]))
        && (slots.seconds.is_some() || has_any_word(lower, &["pause", "moment", "sec", "second", "seconds"]))
    {
        let secs = slots.seconds.or(slots.nums.first().copied()).unwrap_or(1.5).clamp(0.3, 30.0);
        let ticks = (secs * 30.0).round() as u16;
        return (vec![BotDirective::Wait { ticks }], format!("waiting {secs:.1}s"), None, None);
    }

    // 3. Shield raise / block
    if (has_word(lower, "shield") || lower.contains("block with"))
        && (has_any_word(lower, &["hold", "raise", "up", "block", "keep", "use"]) || slots.seconds.is_some())
        && !contains_any(lower, &["fight", "attack", "duel", "offhand", "equip", "drop", "give"])
    {
        let secs = slots.seconds.or(slots.nums.first().copied()).unwrap_or(2.5).clamp(0.5, 30.0);
        let ticks = (secs * 30.0).round() as u16;
        return (
            vec![BotDirective::HoldShield { ticks }],
            format!("holding shield up for {secs:.1}s"),
            None,
            None,
        );
    }

    // 4. Stop / Hold position
    if contains_any(
        lower,
        &[
            "stop", "stay", "wait", "freeze", "halt", "chill", "passive",
            "stand down", "stand still", "hold still", "do not move", "at ease",
        ],
    ) {
        return (
            vec![BotDirective::StopHold],
            format!("Holding position ({:.1}, {:.1}, {:.1}).", ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2]),
            None,
            None,
        );
    }

    // 5. Stand behind / Come to player / Follow
    if slots.behind_target
        && has_any_word(lower, &["stand", "get", "come", "walk", "go", "move", "stay"])
    {
        let who = explicit_target.clone();
        let reply = format!("moving behind {}", who.as_deref().unwrap_or(&ctx.sender));
        return (
            vec![BotDirective::ComeToPlayer {
                target_name: who,
                distance: 1.6,
                offset_behind: 2.0,
            }],
            reply,
            None,
            None,
        );
    }
    if has_any_word(lower, &["follow", "tail"])
        || contains_any(
            lower,
            &[
                "come here", "come to me", "come over", "walk over to", "walk to me",
                "with me", "bring yourself", "come up", "up here", "climb up",
                "get up here", "walk up", "come down", "stick with me", "tag along",
                "stay close", "give me space", "back up a bit", "on me",
            ],
        )
    {
        let who = explicit_target.clone();
        let reply = format!("omw right behind you, {}!", who.as_deref().unwrap_or(&ctx.sender));
        let dist = if contains_any(lower, &["stay close", "tight", "right next to me"]) {
            2.0
        } else if contains_any(lower, &["give me space", "back up a bit"]) {
            4.8
        } else {
            2.8
        };
        return (
            vec![BotDirective::FollowPlayer {
                target_name: who,
                distance: dist,
            }],
            reply,
            None,
            None,
        );
    }

    // 6. Spatial body-language social reactions
    if contains_any(
        lower,
        &["step aside", "move aside", "out of the way", "excuse me", "you are in the way", "scoot"],
    ) || lower == "move"
    {
        return (
            vec![BotDirective::SocialReact {
                target_name: explicit_target.or_else(|| Some(ctx.sender.clone())),
                emote: SocialEmote::StepAside,
            }],
            "oh my bad, stepping out of your way".to_string(),
            None,
            None,
        );
    }
    if contains_any(lower, &["behind you", "look back", "look behind", "watch your back"]) {
        return (
            vec![BotDirective::SocialReact {
                target_name: None,
                emote: SocialEmote::LookBehind,
            }],
            "turning around to check behind me".to_string(),
            None,
            None,
        );
    }
    if contains_any(lower, &["are you stuck", "you stuck"]) {
        let env_hint = if ctx.env_summary.is_empty() { "clear terrain" } else { ctx.env_summary.as_str() };
        return (
            vec![BotDirective::Jump { remaining_jumps: 2 }],
            truncate_chat(&format!("trying to clear path now ({env_hint})"), 130),
            None,
            None,
        );
    }

    // 7. Pillar / Place Block
    if contains_any(lower, &["pillar", "tower up", "stack up"]) {
        let height = slots.blocks.or(slots.nums.first().copied()).unwrap_or(2.0).round().clamp(1.0, 16.0) as u8;
        if let Some(ref q) = slots.item_query {
            *prev_item = Some(q.clone());
        }
        return (
            vec![BotDirective::PlaceBlock {
                query: slots.item_query,
                target_offset: [0, -1, 0],
                pillar_height: height,
            }],
            format!("pillaring up {height} blocks"),
            None,
            None,
        );
    }
    if has_any_word(lower, &["place", "put", "build"])
        && !lower.contains("offhand")
        && !contains_any(lower, &["chest", "barrel", "shulker", "put on"])
        && !contains_any(lower, &armor_words)
        && (contains_any(lower, &["block", "cobblestone", "obsidian", "planks", "cobweb", "glowstone", "dirt", "stone", "at your feet", "under you", "in front"])
            || slots.item_query.as_deref().is_some_and(|q| {
                contains_any(q, &["obsidian", "cobblestone", "planks", "cobweb", "glowstone", "block", "stone", "dirt", "wood"])
            }))
    {
        let offset = if contains_any(lower, &["feet", "under", "below", "down"]) {
            [0, -1, 0]
        } else if slots.rel_dir.as_deref() == Some("left") {
            [-1, 0, 0]
        } else if slots.rel_dir.as_deref() == Some("right") {
            [1, 0, 0]
        } else {
            [0, 0, 1]
        };
        let q = slots.item_query.clone();
        if let Some(ref qs) = q {
            *prev_item = Some(qs.clone());
        }
        let reply = format!("placing {}", q.as_deref().unwrap_or("a block"));
        return (
            vec![BotDirective::PlaceBlock {
                query: q,
                target_offset: offset,
                pillar_height: 0,
            }],
            reply,
            None,
            None,
        );
    }

    // 8. Break / Mine / Dig Block
    if has_any_word(lower, &["break", "mine", "dig"])
        && (contains_any(lower, &["block", "front", "under", "feet", "down", "ahead", "up", "above", "below", "stone", "cobblestone", "obsidian", "wood", "log", "planks", "dirt", "cobweb"])
            || slots.item_query.is_some())
    {
        let offset = if contains_any(lower, &["down", "under", "feet", "below"]) {
            [0, -1, 0]
        } else if contains_any(lower, &["above", "ceiling", "roof"]) || slots.rel_dir.as_deref() == Some("up") {
            [0, 2, 0]
        } else {
            [0, 0, 1]
        };
        return (
            vec![BotDirective::BreakBlock {
                target_offset: offset,
                block_query: slots.item_query,
            }],
            "breaking that block now".to_string(),
            None,
            None,
        );
    }

    // 9. Crafting
    if !lower.starts_with("how ")
        && !lower.contains("craft?")
        && has_any_word(lower, &["craft", "make"])
        && !contains_any(lower, &["make sure", "make way", "make sense"])
    {
        if let Some(raw_q) = extract_after_prefixes(
            lower,
            &["craft me a ", "craft me ", "craft a ", "craft some ", "craft ", "make me a ", "make me some ", "make me ", "make a ", "make some ", "make "],
        ) {
            let count = slots.nums.first().map(|n| (*n as i32).clamp(1, 64) as u8).unwrap_or(1);
            let item_q = raw_q
                .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '_')
                .to_string();
            if !item_q.is_empty() {
                *prev_item = Some(item_q.clone());
                return (
                    vec![BotDirective::CraftItem {
                        item_query: item_q.clone(),
                        count,
                    }],
                    truncate_chat(&format!("let me check mats to craft {item_q}"), 130),
                    None,
                    None,
                );
            }
        }
    }

    // 10. Ender Chest / Chests / Barrels
    if !lower.starts_with("how ")
        && !lower.starts_with("what ")
        && contains_any(lower, &["ender chest", "chest", "barrel"])
        && !lower.contains("chestplate")
    {
        let kind = if lower.contains("ender chest") {
            ContainerKind::EnderChest
        } else {
            ContainerKind::Chest
        };
        let op = if contains_any(lower, &["deposit", "store", "stash", "put in", "put inside"]) {
            ContainerOp::Deposit
        } else if contains_any(lower, &["check", "what is in", "inspect", "open"]) {
            ContainerOp::Inspect
        } else if contains_any(lower, &["restock", "regear"]) {
            ContainerOp::Restock
        } else {
            ContainerOp::Withdraw
        };
        let item_query = extract_after_prefixes(
            lower,
            &["deposit ", "store ", "stash ", "take ", "grab ", "get ", "withdraw ", "put "],
        )
        .map(|s| {
            s.split(" into ")
                .next()
                .unwrap_or(&s)
                .split(" from ")
                .next()
                .unwrap_or(&s)
                .split(" in ")
                .next()
                .unwrap_or(&s)
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty() && !contains_any(s, &["chest", "barrel"]));
        if let Some(ref q) = item_query {
            *prev_item = Some(q.clone());
        }
        let klabel = if kind == ContainerKind::EnderChest { "ender chest" } else { "chest" };
        return (
            vec![BotDirective::ContainerAction { kind, op, item_query }],
            format!("checking nearest {klabel} now"),
            None,
            None,
        );
    }

    // 11. Shulker looting OR Inventory Armor Equip/Unequip/Organize
    let mentions_shulker = contains_any(lower, &["shulker", "from box", "supply box"]);
    if mentions_shulker && contains_any(lower, &["gear", "loot", "grab", "open", "get", "equip", "restock"]) {
        return (
            vec![BotDirective::GearUpShulker],
            "Heading to supply shulker to gear up cleanly.".to_string(),
            None,
            None,
        );
    }

    let has_equip_verb = contains_any(lower, &["equip", "put on", "wear", "suit up", "throw on", "slap on"]);
    let has_unequip_verb = contains_any(lower, &["take off", "unequip", "strip", "remove"]);

    if has_unequip_verb && contains_any(lower, &armor_words) {
        let filter = ["helmet", "chestplate", "leggings", "boots", "elytra"]
            .iter()
            .find(|&&w| lower.contains(w))
            .map(|s| (*s).to_string());
        return (vec![BotDirective::UnequipArmor { filter }], "taking off that armor now".to_string(), None, None);
    }

    if has_equip_verb && (contains_any(lower, &armor_words) || contains_any(lower, &["inventory", "bag", "gear", "suit"])) {
        let filter = if lower.contains("helmet") || lower.contains("helm") {
            Some("helmet".to_string())
        } else if lower.contains("chestplate") {
            Some("chestplate".to_string())
        } else if lower.contains("legging") {
            Some("leggings".to_string())
        } else if lower.contains("boot") {
            Some("boots".to_string())
        } else if lower.contains("elytra") {
            Some("elytra".to_string())
        } else {
            ["netherite", "diamond", "iron", "gold", "copper", "chainmail", "leather"]
                .iter()
                .find(|&&m| lower.contains(m))
                .map(|s| (*s).to_string())
        };
        let include_weapon = contains_any(lower, &["weapon", "sword", "axe", "everything", "all gear"]);
        let include_offhand = contains_any(lower, &["totem", "shield", "offhand", "everything", "all gear"]);
        return (
            vec![BotDirective::EquipInventory {
                filter,
                include_offhand,
                include_weapon,
            }],
            "putting on the armor from my inventory now".to_string(),
            None,
            None,
        );
    }

    if contains_any(lower, &["gear up", "suit up", "get gear", "grab gear"]) {
        if !ctx.unequipped_armor.is_empty() && !mentions_shulker {
            return (
                vec![BotDirective::EquipInventory {
                    filter: None,
                    include_offhand: true,
                    include_weapon: true,
                }],
                "gearing up from my inventory now".to_string(),
                None,
                None,
            );
        }
        return (
            vec![BotDirective::GearUpShulker],
            "Heading to supply shulker to gear up cleanly.".to_string(),
            None,
            None,
        );
    }

    if contains_any(lower, &["organize", "sort"])
        && contains_any(lower, &["inventory", "hotbar", "bag", "gear"])
    {
        return (vec![BotDirective::OrganizeInventory], "sorting my hotbar and inventory now".to_string(), None, None);
    }

    // 12. Pearl throw
    if lower.contains("pearl")
        && (has_any_word(lower, &["throw", "toss", "shoot", "use", "go", "to", "at", "over", "escape", "away"]) || lower.starts_with("pearl"))
        && !contains_any(lower, &["drop", "give", "do you have", "got any"])
    {
        let (x, y, z) = if slots.nums.len() >= 2 {
            (
                Some(slots.nums[0]),
                Some(if slots.nums.len() >= 3 { slots.nums[1] } else { ctx.bot_pos[1] }),
                Some(if slots.nums.len() >= 3 { slots.nums[2] } else { slots.nums[1] }),
            )
        } else {
            (None, None, None)
        };
        let target_name = if x.is_none() && contains_any(lower, &["me", "him", "her", "to"]) {
            explicit_target.clone()
        } else {
            None
        };
        return (
            vec![BotDirective::ThrowPearl { target_name, x, y, z }],
            "throwing ender pearl now".to_string(),
            None,
            None,
        );
    }

    // 13. Bow shooting
    if (has_any_word(lower, &["shoot", "snipe"])
        || (has_word(lower, "bow") && has_any_word(lower, &["with", "use", "fire", "him", "me", "at", "target", "mob"])))
        && !contains_any(lower, &["craft", "drop", "give"])
    {
        let target = if let Some(ref m) = slots.mob {
            Some(m.clone())
        } else {
            explicit_target.clone()
        };
        let shots = slots.times.unwrap_or(1).clamp(1, 5);
        return (
            vec![BotDirective::ShootBow {
                target_name: target.clone(),
                shots,
            }],
            format!("drawing bow on {}", target.as_deref().unwrap_or("target")),
            None,
            None,
        );
    }

    // 14. Single attack ("hit me once", "punch once", "tap me")
    if has_any_word(lower, &["hit", "punch", "tap", "smack", "slap"])
        && (slots.times == Some(1) || contains_any(lower, &["once", "one time", "a single"]))
    {
        let label = explicit_target.as_deref().unwrap_or(&ctx.sender).to_string();
        return (
            vec![BotDirective::AttackOnce { target_name: explicit_target }],
            format!("landing one hit on {label}"),
            None,
            None,
        );
    }

    // 15. Attack Mob ("kill that zombie", "clear the mobs")
    if slots.mob.is_some()
        && has_any_word(lower, &["kill", "attack", "fight", "clear", "slay", "hunt", "hit"])
    {
        let mq = slots.mob.clone();
        let label = mq.as_deref().unwrap_or("mob").to_string();
        let count = slots.times.or_else(|| slots.nums.first().map(|n| n.round().clamp(1.0, 10.0) as u8)).unwrap_or(1);
        return (
            vec![BotDirective::AttackMob { mob_query: mq, count }],
            format!("going after {label}"),
            None,
            None,
        );
    }

    // 16. Fight / PvP / Duel
    if contains_any(lower, &["fight", "pvp", "attack", "1v1", "duel", "hit", "kill", "spar"]) {
        let tactic = if modifiers.no_crystals {
            Some("sword_smp".to_string())
        } else if lower.contains("axe") || lower.contains("shield") {
            Some("shield_break_axe".to_string())
        } else if lower.contains("crit") {
            Some("sprint_crit".to_string())
        } else if lower.contains("w-tap") || lower.contains("wtap") || lower.contains("w tap") {
            Some("w_tap_combo".to_string())
        } else if lower.contains("s-tap") || lower.contains("stap") || lower.contains("s tap") {
            Some("s_tap_spacing".to_string())
        } else if lower.contains("rod") {
            Some("rod_combo".to_string())
        } else if lower.contains("sword") && !lower.contains("crystal") && !lower.contains("anchor") {
            Some("sword_smp".to_string())
        } else {
            None
        };
        let who = explicit_target.clone();
        let label = who.as_deref().unwrap_or("target").to_string();
        return (
            vec![BotDirective::FightPlayer {
                target_name: who,
                preferred_tactic: tactic.clone(),
            }],
            format!("Engaging {label} ({}) with legit <=3.0m reach!", tactic.as_deref().unwrap_or("26.2 adaptive PvP")),
            None,
            None,
        );
    }

    // 17. Autonomous PvP
    if contains_any(lower, &["autonomous", "free roam"]) || has_word(lower, "auto") {
        return (vec![BotDirective::AutonomousPvp], "Switched to autonomous PvP/survival policy.".to_string(), None, None);
    }

    // 18. Finite Turn / Look Direction
    if (has_any_word(lower, &["turn", "face"])
        || contains_any(lower, &["look up", "look down", "look left", "look right", "look north", "look south", "look east", "look west", "look around"]))
        && !contains_any(lower, &["face me", "look at"])
    {
        if lower.contains("around") {
            return (
                vec![BotDirective::Turn {
                    yaw_delta_deg: Some(180.0),
                    pitch_deg: None,
                    look_dir: Some("around".to_string()),
                }],
                "turning around".to_string(),
                None,
                None,
            );
        }
        if let Some(ref card) = slots.cardinal {
            return (
                vec![BotDirective::Turn {
                    yaw_delta_deg: None,
                    pitch_deg: None,
                    look_dir: Some(card.clone()),
                }],
                format!("facing {card}"),
                None,
                None,
            );
        }
        if slots.rel_dir.as_deref() == Some("left") || slots.rel_dir.as_deref() == Some("right") {
            let sign = if slots.rel_dir.as_deref() == Some("left") { -1.0 } else { 1.0 };
            let deg = slots.degrees.or(slots.nums.first().copied()).unwrap_or(90.0).clamp(5.0, 180.0);
            let dir_s = slots.rel_dir.clone().unwrap();
            return (
                vec![BotDirective::Turn {
                    yaw_delta_deg: Some(sign * deg),
                    pitch_deg: None,
                    look_dir: Some(dir_s.clone()),
                }],
                format!("turning {dir_s} {deg:.0}°"),
                None,
                None,
            );
        }
        if slots.rel_dir.as_deref() == Some("up") || slots.rel_dir.as_deref() == Some("down") {
            let dir_s = slots.rel_dir.clone().unwrap();
            let pitch = if dir_s == "up" { -65.0 } else { 65.0 };
            return (
                vec![BotDirective::Turn {
                    yaw_delta_deg: None,
                    pitch_deg: Some(pitch),
                    look_dir: Some(dir_s.clone()),
                }],
                format!("looking {dir_s}"),
                None,
                None,
            );
        }
    }

    // 19. GoTo Coords / Waypoints + Compass / Relative Movement
    if contains_any(lower, &["go to", "goto", "walk to", "move to", "run to", "head to", "tp"]) {
        if slots.nums.len() >= 2 {
            let (x, y, z) = if slots.nums.len() >= 3 {
                (slots.nums[0], slots.nums[1], slots.nums[2])
            } else {
                (slots.nums[0], ctx.bot_pos[1], slots.nums[1])
            };
            return (vec![BotDirective::GoTo { x, y, z }], format!("Walking to ({x:.1}, {y:.1}, {z:.1})."), None, None);
        }
        if let Some((wp_name, pos)) = find_matching_waypoint(lower, &ctx.waypoints) {
            return (
                vec![BotDirective::GoTo { x: pos[0], y: pos[1], z: pos[2] }],
                format!("Heading to waypoint '{}' ({:.1}, {:.1}, {:.1}).", wp_name, pos[0], pos[1], pos[2]),
                None,
                None,
            );
        }
    }
    if slots.cardinal.is_some()
        && (has_any_word(lower, &["walk", "go", "move", "run", "sprint", "head", "step"]) || slots.blocks.is_some())
    {
        let card = slots.cardinal.clone().unwrap();
        let dist = slots.blocks.or(slots.nums.first().copied()).unwrap_or(5.0).clamp(1.0, 64.0);
        let sprint = modifiers.sprint_hint || has_any_word(lower, &["run", "sprint"]);
        return (
            vec![BotDirective::MoveDirection {
                cardinal: card.clone(),
                blocks: dist,
                sprint,
            }],
            format!("walking {dist:.0} blocks {card}"),
            None,
            None,
        );
    }
    if matches!(slots.rel_dir.as_deref(), Some("forward" | "back" | "left" | "right"))
        && (has_any_word(lower, &["walk", "go", "move", "run", "sprint", "step", "strafe", "backup"]) || slots.blocks.is_some())
    {
        let dir_s = slots.rel_dir.clone().unwrap();
        let dist = slots.blocks.or(slots.nums.first().copied()).unwrap_or(3.0).clamp(0.5, 48.0);
        let (forward, right) = match dir_s.as_str() {
            "forward" => (dist, 0.0),
            "back" => (-dist, 0.0),
            "left" => (0.0, -dist),
            "right" => (0.0, dist),
            _ => (dist, 0.0),
        };
        let sprint = modifiers.sprint_hint || has_any_word(lower, &["run", "sprint"]);
        let jump = has_word(lower, "jump");
        return (
            vec![BotDirective::MoveRelative {
                forward,
                right,
                sprint,
                jump,
            }],
            format!("moving {dist:.0} blocks {dir_s}"),
            None,
            None,
        );
    }

    // 20. Guard / Defend
    if contains_any(lower, &["defend me", "guard me", "protect me", "watch my back"]) {
        return (
            vec![BotDirective::FollowPlayer {
                target_name: Some(ctx.sender.clone()),
                distance: 3.2,
            }],
            format!("Escorting and defending you, {}.", ctx.sender),
            None,
            None,
        );
    }
    if contains_any(lower, &["guard", "defend", "protect", "watch here"]) {
        if contains_any(lower, &["defend", "protect"]) {
            if let Some((threat, _, _)) = ctx.nearby_players.iter().find(|(name, _, _)| {
                !name.eq_ignore_ascii_case(&ctx.sender)
                    && !name.eq_ignore_ascii_case(&ctx.commander)
                    && lower.contains(&name.to_lowercase())
            }) {
                let protecting_leader = !ctx.commander.is_empty()
                    && (lower.contains(&ctx.commander.to_lowercase()) || ctx.sender.eq_ignore_ascii_case(&ctx.commander));
                return (
                    vec![BotDirective::DefendTarget {
                        threat_name: threat.clone(),
                        protecting_leader,
                    }],
                    format!("Intercepting threat {threat} to defend squad!"),
                    None,
                    None,
                );
            }
        }
        return (
            vec![BotDirective::GuardPosition {
                x: ctx.bot_pos[0],
                y: ctx.bot_pos[1],
                z: ctx.bot_pos[2],
                radius: 4.5,
            }],
            "Guarding this spot.".to_string(),
            None,
            None,
        );
    }

    // 21. Orbit / LookAtPlayer / Retreat
    if contains_any(lower, &["orbit", "circle", "strafe around"]) {
        return (vec![BotDirective::OrbitPlayer { target_name: explicit_target, radius: 3.2 }], "Strafing in a 3.2m orbit!".to_string(), None, None);
    }
    if contains_any(lower, &["look at", "face me", "watch me", "stare"]) {
        return (vec![BotDirective::LookAtPlayer { target_name: explicit_target }], "Looking at you with smooth human tracking.".to_string(), None, None);
    }
    if contains_any(lower, &["retreat", "back off", "run away", "flee", "escape"]) {
        return (vec![BotDirective::Retreat { distance: 10.0 }], "Backing off 10 blocks!".to_string(), None, None);
    }

    // 22. Jump / Crouch / Stand / SpeedBridge
    if has_any_word(lower, &["jump", "hop", "bounce"]) {
        let count = slots
            .times
            .or_else(|| slots.nums.first().map(|v| (*v as i32).clamp(1, 10) as u8))
            .unwrap_or(3);
        return (vec![BotDirective::Jump { remaining_jumps: count }], format!("Jumping {count}x!"), None, None);
    }
    if contains_any(lower, &["crouch", "sneak", "shift"]) {
        return (vec![BotDirective::Crouch { enabled: true }], "Sneaking (Shift held).".to_string(), None, None);
    }
    if has_word(lower, "stand") && !lower.contains("behind") {
        return (vec![BotDirective::Crouch { enabled: false }], "Standing up.".to_string(), None, None);
    }
    if contains_any(lower, &["bridge", "speed bridge", "ninja bridge"]) {
        return (vec![BotDirective::SpeedBridge { ticks_remaining: 90 }], "Speed-bridging with edge crouch timing.".to_string(), None, None);
    }

    // 23. Hotbar / Swap / Drop / Splash / Eat / Offhand / Equip Specific Item
    if contains_any(lower, &["swap hands", "switch hands", "press f"]) {
        return (vec![BotDirective::SwapHands], "swapping mainhand and offhand".to_string(), None, None);
    }
    if contains_any(lower, &["drop ", "give me ", "toss ", "throw me ", "pass me ", "hand me "]) || lower == "drop" {
        let all = contains_any(lower, &["all", "stack", "everything"]);
        let raw_q = extract_after_prefixes(
            lower,
            &[
                "drop me all ", "drop me a ", "drop me an ", "drop me ", "drop all ", "drop a ", "drop ",
                "give me all ", "give me a ", "give me an ", "give me ", "toss me a ", "toss me ", "toss ",
                "throw me a ", "throw me ", "pass me a ", "pass me ", "hand me a ", "hand me ",
            ],
        )
        .unwrap_or_else(|| "all".to_string());
        let mut clean_q = raw_q
            .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '_')
            .trim()
            .to_string();
        if matches!(clean_q.as_str(), "it" | "that" | "them" | "those" | "one") {
            if let Some(prev) = prev_item.as_deref() {
                clean_q = prev.to_string();
            }
        }
        let q = if clean_q.is_empty() { "all".to_string() } else { clean_q };
        *prev_item = Some(q.clone());
        return (
            vec![BotDirective::DropItem {
                query: q.clone(),
                all,
                recipient: explicit_target.or_else(|| Some(ctx.sender.clone())),
            }],
            truncate_chat(&format!("dropping {q} for you"), 125),
            None,
            None,
        );
    }
    if lower.contains("splash") || lower.contains("potion") {
        return (vec![BotDirective::UseItem { slot: Some(5), right_click: true }], "Using heal item in slot 5.".to_string(), None, None);
    }
    if contains_any(lower, &["eat", "gapple", "apple", "heal", "snack", "feed"]) {
        let prefer_gapple = lower.contains("gapple") || lower.contains("golden apple") || lower.contains("heal");
        *prev_item = Some(if prefer_gapple { "golden apple".to_string() } else { "food".to_string() });
        return (
            vec![BotDirective::EatFood { prefer_gapple }],
            if prefer_gapple { "eating a gapple".to_string() } else { "eating some food".to_string() },
            None,
            None,
        );
    }
    if contains_any(lower, &["slot", "hotbar"]) && !slots.nums.is_empty() {
        let slot = (slots.nums[0].round() as i32).clamp(1, 9) as u8;
        return (vec![BotDirective::HotbarSelect { slot }], format!("Switched to hotbar slot {slot}."), None, None);
    }
    if contains_any(lower, &["offhand", "off-hand", "second hand", "other hand"]) {
        let mut item_q = extract_after_prefixes(lower, &["put ", "hold ", "equip ", "swap ", "move ", "offhand "])
            .map(|s| {
                s.split(" in ")
                    .next()
                    .unwrap_or(&s)
                    .split(" to ")
                    .next()
                    .unwrap_or(&s)
                    .trim()
                    .to_string()
            })
            .filter(|s| !s.is_empty() && !s.contains("offhand"))
            .unwrap_or_else(|| {
                if lower.contains("shield") {
                    "shield".to_string()
                } else if lower.contains("gapple") || lower.contains("golden apple") {
                    "gapple".to_string()
                } else {
                    "totem".to_string()
                }
            });
        if matches!(item_q.as_str(), "it" | "that" | "them" | "those") {
            if let Some(prev) = prev_item.as_deref() {
                item_q = prev.to_string();
            }
        }
        *prev_item = Some(item_q.clone());
        return (
            vec![BotDirective::EquipItem { query: item_q.clone(), offhand: true }],
            format!("putting {item_q} in my offhand"),
            None,
            None,
        );
    }
    if has_any_word(lower, &["equip", "hold", "wield"]) || contains_any(lower, &["pull out", "take out"]) {
        let mut item_q = extract_after_prefixes(
            lower,
            &["equip your ", "equip the ", "equip a ", "equip ", "hold your ", "hold the ", "hold a ", "hold ", "pull out ", "take out ", "wield "],
        )
        .map(|s| s.split(" from ").next().unwrap_or(&s).split(" in ").next().unwrap_or(&s).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "armor".to_string());
        if matches!(item_q.as_str(), "it" | "that" | "them" | "those") {
            if let Some(prev) = prev_item.as_deref() {
                item_q = prev.to_string();
            } else if !ctx.unequipped_armor.is_empty() {
                item_q = "armor".to_string();
            } else if let Some((best_bag, _)) = ctx
                .bag_items
                .iter()
                .find(|(n, _)| n.contains("sword") || n.contains("mace") || n.contains("axe") || n.contains("shield"))
                .or_else(|| ctx.bag_items.first())
            {
                item_q = best_bag.clone();
            }
        }
        if item_q.contains("armor") || item_q.contains("armour") || item_q.contains("inventory") || item_q.contains("gear") {
            return (
                vec![BotDirective::EquipInventory {
                    filter: None,
                    include_offhand: false,
                    include_weapon: false,
                }],
                "putting on the armor from my inventory now".to_string(),
                None,
                None,
            );
        }
        *prev_item = Some(item_q.clone());
        return (
            vec![BotDirective::EquipItem { query: item_q.clone(), offhand: false }],
            truncate_chat(&format!("grabbing {item_q} from my inventory"), 125),
            None,
            None,
        );
    }
    if lower.contains("sword") {
        *prev_item = Some("sword".to_string());
        return (vec![BotDirective::HotbarSelect { slot: 1 }], "Equipped Sword (slot 1).".to_string(), None, None);
    }
    if lower.contains("axe") {
        *prev_item = Some("axe".to_string());
        return (vec![BotDirective::HotbarSelect { slot: 2 }], "Equipped Axe (slot 2).".to_string(), None, None);
    }

    // 24. Ruleset switch
    if lower.contains("1.8") {
        return (vec![BotDirective::SwitchRuleset { ruleset: CombatRuleset::Era1_8 }], "Switched to 1.8 PvP ruleset (W-tap/rod).".to_string(), None, None);
    }
    if lower.contains("1.9") || lower.contains("26.2") {
        return (vec![BotDirective::SwitchRuleset { ruleset: CombatRuleset::Era1_9Plus }], "Switched to 26.2 / 1.9+ cooldown PvP ruleset.".to_string(), None, None);
    }

    // 25. Help / Status
    if contains_any(lower, &["help", "commands", "what can you do"]) {
        return (
            Vec::new(),
            "Just tell me naturally what to do (move, gear up, fight, craft, chests, build/break, follow)!".to_string(),
            None,
            None,
        );
    }
    if contains_any(lower, &["status", "hp", "where are you", "coords"]) {
        return (
            Vec::new(),
            format!("HP:{:.1}/20 Pos:({:.1},{:.1},{:.1}) Rules:{:?}", ctx.bot_hp, ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2], ctx.ruleset),
            None,
            None,
        );
    }

    if allow_banter_or_rag_fallback {
        let name = ctx.sender.as_str();
        let activity_desc = if ctx.current_activity.trim().is_empty() {
            "just hanging nearby"
        } else {
            ctx.current_activity.trim()
        };

        if contains_any(lower, &["what are you doing", "whatcha doing", "what you doing", "wyd"]) {
            let reply = if ctx.env_summary.is_empty() {
                format!("{activity_desc}, hp {:.0}/20", ctx.bot_hp)
            } else {
                format!("{activity_desc} ({})", ctx.env_summary)
            };
            return (Vec::new(), truncate_chat(&reply, 130), None, None);
        }
        if contains_any(lower, &["thank you", "good job", "nice job", "w bot", "good bot", "smart"])
            || has_any_word(lower, &["thanks", "thx", "ty"])
            || lower == "nice"
        {
            return (
                vec![BotDirective::SocialReact {
                    target_name: Some(name.to_string()),
                    emote: SocialEmote::Nod,
                }],
                truncate_chat(&format!("anytime {name}, got your back"), 130),
                None,
                None,
            );
        }
        if contains_any(lower, &["how are you", "how is it going", "hows it going", "you good"]) {
            let vibe = if ctx.bot_hp >= 18.0 {
                "all good"
            } else if ctx.bot_hp >= 12.0 {
                "holding up alright"
            } else {
                "a bit scuffed on hp"
            };
            return (
                vec![BotDirective::SocialReact {
                    target_name: Some(name.to_string()),
                    emote: SocialEmote::Nod,
                }],
                truncate_chat(&format!("{vibe}, {activity_desc} ({:.0}/20 hp). you?", ctx.bot_hp), 130),
                None,
                None,
            );
        }
        if has_any_word(lower, &["hi", "hey", "hello", "yo", "sup", "wsg"]) || contains_any(lower, &["what is up"]) {
            return (
                vec![BotDirective::SocialReact {
                    target_name: Some(name.to_string()),
                    emote: SocialEmote::WaveCrouch,
                }],
                truncate_chat(&format!("yo {name}! what's the move?"), 130),
                None,
                None,
            );
        }
        if has_any_word(lower, &["lol", "lmao", "haha", "hehe", "bruh", "fr", "real"]) {
            return (
                vec![BotDirective::SocialReact {
                    target_name: Some(name.to_string()),
                    emote: SocialEmote::Nod,
                }],
                truncate_chat(&format!("fr {name}"), 130),
                None,
                None,
            );
        }
        if has_any_word(lower, &["ok", "okay", "bet", "cool", "alr", "alright", "nice", "gg", "brb"]) {
            return (
                vec![BotDirective::SocialReact {
                    target_name: Some(name.to_string()),
                    emote: SocialEmote::Nod,
                }],
                truncate_chat(&format!("bet {name}, i'm {activity_desc}"), 130),
                None,
                None,
            );
        }

        // Embedding similarity fallback for typo/unseen paraphrases (only if non-question and strong semantic match)
        if !lower.contains('?') {
            if let Some((dir, reply)) = semantic_prototype_fallback(lower, ctx) {
                return (vec![dir], reply, None, None);
            }
        }

        // Knowledge RAG Q&A
        if !ctx.knowledge_snippets.is_empty() && is_knowledge_question(lower) {
            let q_emb = local_embed_text(original_clause);
            let best = ctx
                .knowledge_snippets
                .iter()
                .map(|(h, b, emb)| (cosine_similarity(&q_emb, emb), h, b))
                .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((score, heading, body)) = best {
                if score >= 0.22 {
                    let clean = strip_markdown_inline(&format!("{heading}: {body}"));
                    return (Vec::new(), truncate_chat(&clean, 125), None, None);
                }
            }
        }

        let natural = if lower.contains('?') {
            if !ctx.env_summary.is_empty() {
                format!("not totally sure {name}, rn i'm {activity_desc} ({})", ctx.env_summary)
            } else {
                format!("good question {name}, rn i'm {activity_desc} at {:.0}/20 hp", ctx.bot_hp)
            }
        } else {
            let pool = [
                format!("yeah {name}, i feel you — {activity_desc}"),
                format!("for sure {name}, let me know if you want to move or gear up"),
                format!("haha yeah {name}, right here with you"),
            ];
            let idx = (original_clause.len() + ctx.bot_pos[0].abs() as usize) % pool.len();
            pool[idx].clone()
        };
        return (Vec::new(), truncate_chat(&natural, 130), None, None);
    } else if !lower.contains('?') {
        if let Some((dir, reply)) = semantic_prototype_fallback(lower, ctx) {
            return (vec![dir], reply, None, None);
        }
    }

    (Vec::new(), String::new(), None, None)
}

fn semantic_prototype_fallback(lower: &str, ctx: &BrainContextSnapshot) -> Option<(BotDirective, String)> {
    let emb = local_embed_text(lower);
    let sender = Some(ctx.sender.clone());
    let prototypes: [(&str, BotDirective, &str); 11] = [
        ("walk forward straight ahead", BotDirective::MoveRelative { forward: 3.0, right: 0.0, sprint: false, jump: false }, "moving forward 3 blocks"),
        ("walk backwards reverse behind", BotDirective::MoveRelative { forward: -3.0, right: 0.0, sprint: false, jump: false }, "stepping back 3 blocks"),
        ("turn around spin backwards", BotDirective::Turn { yaw_delta_deg: Some(180.0), pitch_deg: None, look_dir: Some("around".into()) }, "turning around"),
        ("put on armor equip gear", BotDirective::EquipInventory { filter: None, include_offhand: false, include_weapon: false }, "putting on armor from my inventory"),
        ("organize sort inventory hotbar", BotDirective::OrganizeInventory, "sorting my inventory now"),
        ("eat golden apple heal up", BotDirective::EatFood { prefer_gapple: true }, "eating a gapple"),
        ("raise shield block damage", BotDirective::HoldShield { ticks: 75 }, "holding shield up"),
        ("loot supply shulker gear up", BotDirective::GearUpShulker, "checking nearest supply shulker"),
        ("follow behind stay with me", BotDirective::FollowPlayer { target_name: sender.clone(), distance: 2.8 }, "following you"),
        ("stop stay freeze halt", BotDirective::StopHold, "holding position"),
        ("retreat run back escape", BotDirective::Retreat { distance: 10.0 }, "backing off"),
    ];
    let best = prototypes
        .iter()
        .map(|(proto, dir, rep)| (cosine_similarity(&emb, &local_embed_text(proto)), dir, rep))
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))?;
    if best.0 >= 0.36 {
        Some((best.1.clone(), (*best.2).to_string()))
    } else {
        None
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn has_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| tok == word)
}

fn has_any_word(haystack: &str, words: &[&str]) -> bool {
    words.iter().any(|w| has_word(haystack, w))
}

fn extract_after_prefixes(original: &str, prefixes: &[&str]) -> Option<String> {
    for (byte_idx, _) in original.char_indices() {
        let prev_is_alnum = byte_idx > 0
            && original[..byte_idx]
                .chars()
                .next_back()
                .map_or(false, |c| c.is_alphanumeric());
        if prev_is_alnum {
            continue;
        }
        let slice = &original[byte_idx..];
        for prefix in prefixes {
            if slice.len() >= prefix.len()
                && slice.is_char_boundary(prefix.len())
                && slice[..prefix.len()].eq_ignore_ascii_case(prefix)
            {
                let rest = &slice[prefix.len()..];
                let cleaned = rest
                    .trim()
                    .trim_start_matches(|c: char| c == ':' || c == ',' || c == '-')
                    .trim()
                    .to_string();
                return Some(cleaned);
            }
        }
    }
    None
}

fn find_matching_waypoint(
    lower_msg: &str,
    waypoints: &BTreeMap<String, [f32; 3]>,
) -> Option<(String, [f32; 3])> {
    if waypoints.is_empty() {
        return None;
    }
    let phrase = extract_after_prefixes(
        lower_msg,
        &[
            "go to ", "goto ", "walk to ", "move to ", "run to ", "head to ", "tp ",
        ],
    )
    .unwrap_or_else(|| lower_msg.to_string());
    let clean_phrase = phrase
        .trim()
        .trim_end_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .trim();

    if let Some((k, pos)) = waypoints
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(clean_phrase))
    {
        return Some((k.clone(), *pos));
    }

    let mut sorted: Vec<(&String, &[f32; 3])> = waypoints.iter().collect();
    sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    for (k, pos) in sorted {
        let lk = k.to_lowercase();
        if has_word(&phrase, &lk) || phrase.contains(&lk) {
            return Some((k.clone(), *pos));
        }
    }
    None
}

fn summarize_reputations(ctx: &BrainContextSnapshot) -> String {
    let mut grudges: Vec<String> = ctx
        .reputations
        .iter()
        .filter(|(_, trust, atk_us, atk_ldr, _)| *atk_us > 0 || *atk_ldr > 0 || *trust < 0.45)
        .map(|(name, trust, atk_us, atk_ldr, _)| {
            format!("{name}(trust:{trust:.2}, us:{atk_us}, ldr:{atk_ldr})")
        })
        .collect();

    if !grudges.is_empty() {
        grudges.truncate(3);
        return format!("Grudges: {}", grudges.join(", "));
    }

    let allies: Vec<String> = ctx
        .reputations
        .iter()
        .take(3)
        .map(|(name, trust, _, _, geared)| {
            if *geared > 0 {
                format!("{name}(trust:{trust:.2}, gear:{geared})")
            } else {
                format!("{name}(trust:{trust:.2})")
            }
        })
        .collect();

    if allies.is_empty() {
        format!("No grudges recorded. Commander: {}.", ctx.commander)
    } else {
        format!("No grudges. Trust: {}", allies.join(", "))
    }
}

fn extract_numbers(s: &str) -> Vec<f32> {
    s.split(|c: char| !c.is_ascii_digit() && c != '-' && c != '.')
        .filter(|tok| !tok.is_empty() && *tok != "-" && *tok != ".")
        .filter_map(|tok| tok.parse::<f32>().ok())
        .collect()
}

fn extract_target_name(
    msg: &str,
    nearby_players: &[(String, [f32; 3], f32)],
    sender: &str,
) -> Option<String> {
    let lower = msg.to_lowercase();
    for (name, _, _) in nearby_players {
        if lower.contains(&name.to_lowercase()) {
            return Some(name.clone());
        }
    }
    if lower.contains("me") || lower.contains("my") {
        return Some(sender.to_string());
    }
    Some(sender.to_string())
}

fn strip_json_fences(raw: &str) -> &str {
    let s = raw.trim();
    let s = s.strip_prefix("```json").or_else(|| s.strip_prefix("```")).unwrap_or(s);
    let s = s.strip_suffix("```").unwrap_or(s);
    s.trim()
}

pub fn truncate_chat(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn is_knowledge_question(lower: &str) -> bool {
    lower.contains('?')
        || lower.starts_with("how ")
        || lower.starts_with("what ")
        || lower.starts_with("why ")
        || lower.starts_with("when ")
        || lower.starts_with("explain ")
        || lower.starts_with("tell me ")
        || contains_any(
            lower,
            &[
                "restock",
                "echest",
                "ender chest",
                "shulker",
                "sulfur",
                "spear",
                "mace",
                "frostbite",
                "crystal",
                "anchor",
                "26.2",
                "26.3",
                "26.4",
            ],
        )
}

fn strip_markdown_inline(s: &str) -> String {
    s.replace("**", "")
        .replace('`', "")
        .replace("### ", "")
        .replace("## ", "")
        .replace("# ", "")
}

pub fn normalize_gemini_model(raw: &str) -> String {
    let m = raw.trim();
    if m.is_empty()
        || m.starts_with("gemini-2.5")
        || m.starts_with("gemini-2.0")
        || m.starts_with("gemini-1.5")
    {
        "gemini-4-hydrogen".to_string()
    } else {
        m.to_string()
    }
}

pub fn normalize_thinking_level(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "low" => "low".to_string(),
        "medium" => "medium".to_string(),
        "high" => "high".to_string(),
        "xhigh" => "xhigh".to_string(),
        _ => "medium".to_string(),
    }
}

/// Extracts model text from a Gemini Interactions API v1 JSON payload (`output_text` or `steps[]`).
pub fn parse_gemini_interactions_text(val: &serde_json::Value) -> Option<String> {
    if let Some(txt) = val.get("output_text").and_then(|v| v.as_str()) {
        if !txt.trim().is_empty() {
            return Some(txt.to_string());
        }
    }
    if let Some(steps) = val.get("steps").and_then(|v| v.as_array()) {
        let mut out = String::new();
        for step in steps {
            if step.get("type").and_then(|t| t.as_str()) == Some("model_output") {
                if let Some(parts) = step.get("content").and_then(|c| c.as_array()) {
                    for part in parts {
                        if part.get("type").and_then(|t| t.as_str()) == Some("text") {
                            if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                                out.push_str(t);
                            }
                        }
                    }
                }
            }
        }
        if !out.trim().is_empty() {
            return Some(out);
        }
    }
    if let Some(txt) = val["candidates"][0]["content"]["parts"][0]["text"].as_str() {
        if !txt.trim().is_empty() {
            return Some(txt.to_string());
        }
    }
    None
}

/// Parses structured JSON `{ reply, actions[], remember_fact, save_waypoint }` (or legacy `directive`) into `LlmResult`.
pub fn parse_llm_json_response(
    raw_text: &str,
    user_message: &str,
    ctx: &BrainContextSnapshot,
    backend: String,
) -> Result<LlmResult, String> {
    let stripped = strip_json_fences(raw_text);
    let cleaned = if let (Some(s), Some(e)) = (stripped.find('{'), stripped.rfind('}')) {
        if e >= s {
            &stripped[s..=e]
        } else {
            stripped
        }
    } else {
        stripped
    };
    let parsed: LlmJsonResponse =
        serde_json::from_str(cleaned).map_err(|e| format!("bad llm json: {e}"))?;

    let mut actions = Vec::new();
    for item in parsed.actions {
        if let Some(dir) = LlmBrain::map_action_item(item, ctx) {
            actions.push(dir);
        }
    }
    if actions.is_empty() {
        if let Some(kind) = parsed.directive {
            if let Some(dir) = LlmBrain::map_action_fields(
                &kind,
                parsed.target,
                parsed.x,
                parsed.y,
                parsed.z,
                parsed.slot,
                parsed.tactic,
                ctx,
            ) {
                actions.push(dir);
            }
        }
    }

    let directive = actions.first().cloned();
    let directive_label = if actions.is_empty() {
        "answer_only".to_string()
    } else {
        actions
            .iter()
            .map(|a| a.short_label())
            .collect::<Vec<_>>()
            .join(" -> ")
    };

    let remember_fact = parsed
        .remember_fact
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let save_waypoint = parsed
        .save_waypoint
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let bot_reply = parsed
        .reply
        .filter(|r| !r.trim().is_empty())
        .unwrap_or_else(|| format!("OK: {directive_label}"));

    Ok(LlmResult {
        sender: ctx.sender.clone(),
        user_message: user_message.to_string(),
        bot_reply: truncate_chat(&bot_reply, 135),
        directive,
        actions,
        directive_label,
        latency_ms: 0,
        backend,
        remember_fact,
        save_waypoint,
    })
}

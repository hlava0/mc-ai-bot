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

#[derive(Debug, Deserialize)]
struct LlmJsonActionItem {
    #[serde(rename = "type", alias = "directive")]
    action_type: Option<String>,
    target: Option<String>,
    x: Option<f32>,
    y: Option<f32>,
    z: Option<f32>,
    slot: Option<u8>,
    tactic: Option<String>,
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
            if let Ok(res) = self.call_fast_llm_api(trimmed, ctx).await {
                let elapsed = start.elapsed().as_millis() as u64;
                return LlmResult {
                    latency_ms: elapsed,
                    ..res
                };
            }
        }

        let (directive, bot_reply, remember_fact, save_waypoint) =
            self.interpret_local_fast_full(trimmed, ctx);
        let actions = directive.iter().cloned().collect();
        let directive_label = directive
            .as_ref()
            .map(|d| d.short_label())
            .unwrap_or_else(|| "answer_only".to_string());
        LlmResult {
            sender: ctx.sender.clone(),
            user_message: trimmed.to_string(),
            bot_reply,
            directive,
            actions,
            directive_label,
            latency_ms: start.elapsed().as_millis() as u64,
            backend: "local-fast".to_string(),
            remember_fact,
            save_waypoint,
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

        let sys_prompt = format!(
            "You are {} ({}), an intelligent, loyal Minecraft 26.2 soldier bot. Commander: {}. Speech style: {}. \
             You operate with strict anti-cheat legitimacy (only normal client movement, <=3.0m melee reach, human aim). \
             Never attack Commander {} unless explicitly asked to spar. \
             State: pos=[{:.1},{:.1},{:.1}], hp={:.1}/20, ruleset={:?}, inv=[{}], shulkers=[{}], nearby=[{}], waypoints=[{}], memories=[{}]. \
             Respond naturally to {} in chat AND output a multi-step action plan in `actions` (can be empty [] for conversation/Q&A, or multiple sequential actions like [gear_up, follow]). \
             Allowed action types: stop_hold, autonomous_pvp, follow, fight, goto, guard, defend, look, orbit, retreat, jump, crouch, stand, hotbar, use_item, speed_bridge, gear_up, ruleset_1_8, ruleset_1_9. \
             Output strict JSON matching the schema.",
            ctx.persona_codename,
            ctx.persona_role,
            ctx.commander,
            ctx.speech_style,
            ctx.commander,
            ctx.bot_pos[0],
            ctx.bot_pos[1],
            ctx.bot_pos[2],
            ctx.bot_hp,
            ctx.ruleset,
            if ctx.inventory_summary.is_empty() { "standard" } else { &ctx.inventory_summary },
            shulkers_str,
            nearby_str,
            waypoints_str,
            recent_facts,
            ctx.sender,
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
                            "x": { "type": ["number", "null"] },
                            "y": { "type": ["number", "null"] },
                            "z": { "type": ["number", "null"] },
                            "slot": { "type": ["integer", "null"] },
                            "tactic": { "type": ["string", "null"] }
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
        let k = kind.trim().to_lowercase();
        let tgt = target.clone().or_else(|| Some(ctx.sender.clone()));
        match k.as_str() {
            "stop" | "stop_hold" | "wait" | "stay" | "stand_down" | "at_ease" | "stand_still" => {
                Some(BotDirective::StopHold)
            }
            "autonomous_pvp" | "auto" => Some(BotDirective::AutonomousPvp),
            "follow" => Some(BotDirective::FollowPlayer {
                target_name: tgt,
                distance: 2.8,
            }),
            "fight" | "pvp" | "attack" | "duel" => Some(BotDirective::FightPlayer {
                target_name: tgt,
                preferred_tactic: tactic,
            }),
            "goto" | "go_to" | "move" => Some(BotDirective::GoTo {
                x: x.unwrap_or(ctx.bot_pos[0]),
                y: y.unwrap_or(ctx.bot_pos[1]),
                z: z.unwrap_or(ctx.bot_pos[2]),
            }),
            "guard" => Some(BotDirective::GuardPosition {
                x: x.unwrap_or(ctx.bot_pos[0]),
                y: y.unwrap_or(ctx.bot_pos[1]),
                z: z.unwrap_or(ctx.bot_pos[2]),
                radius: 4.0,
            }),
            "defend" | "defend_target" => Some(BotDirective::DefendTarget {
                threat_name: target.unwrap_or_else(|| "threat".to_string()),
                protecting_leader: tactic
                    .as_deref()
                    .map_or(false, |t| t.to_lowercase().contains("leader")),
            }),
            "look" => Some(BotDirective::LookAtPlayer { target_name: tgt }),
            "orbit" | "circle" => Some(BotDirective::OrbitPlayer {
                target_name: tgt,
                radius: 3.2,
            }),
            "retreat" | "escape" => Some(BotDirective::Retreat { distance: 10.0 }),
            "jump" => Some(BotDirective::Jump { remaining_jumps: 3 }),
            "crouch" | "sneak" => Some(BotDirective::Crouch { enabled: true }),
            "stand" => Some(BotDirective::Crouch { enabled: false }),
            "hotbar" => Some(BotDirective::HotbarSelect {
                slot: slot.unwrap_or(1).clamp(1, 9),
            }),
            "use_item" => Some(BotDirective::UseItem {
                slot,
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
            _ => None,
        }
    }

    /// Sub-millisecond local NLU + Knowledge RAG responder (Hydrogen-Low style speed, zero API key required).
    pub fn interpret_local_fast(
        &self,
        message: &str,
        ctx: &BrainContextSnapshot,
    ) -> (Option<BotDirective>, String) {
        let (directive, reply, _, _) = self.interpret_local_fast_full(message, ctx);
        (directive, reply)
    }

    fn interpret_local_fast_full(
        &self,
        message: &str,
        ctx: &BrainContextSnapshot,
    ) -> (
        Option<BotDirective>,
        String,
        Option<String>,
        Option<String>,
    ) {
        let trimmed = message.trim();
        let lower = trimmed.to_lowercase();
        if lower.is_empty() {
            return (
                None,
                format!("{} ready. Tell me what to do!", ctx.persona_codename),
                None,
                None,
            );
        }

        let nums = extract_numbers(&lower);
        let explicit_target = extract_target_name(message, &ctx.nearby_players, &ctx.sender);

        // 0a. Persona / Identity introduction
        if contains_any(
            &lower,
            &["who are you", "introduce", "persona", "what is your name"],
        ) {
            let reply = format!(
                "I'm {}, {}. Commander: {} ({}).",
                ctx.persona_codename, ctx.persona_role, ctx.commander, ctx.speech_style
            );
            return (None, truncate_chat(&reply, 135), None, None);
        }

        // 0b. Recall memories & waypoints (must run before "remember <fact>" / "set waypoint <name>")
        if contains_any(
            &lower,
            &["what do you remember", "memories", "waypoints", "list waypoints"],
        ) {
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
            return (
                None,
                truncate_chat(&format!("{facts_str} | {wp_str}"), 135),
                None,
                None,
            );
        }

        // 0c. Reputation / Grudge query (must run before "attack" in FightPlayer)
        if contains_any(&lower, &["who attacked", "grudge", "reputation", "trust"]) {
            let reply = summarize_reputations(ctx);
            return (None, truncate_chat(&reply, 135), None, None);
        }

        // 0d. Remember a fact ("remember <fact>" / "note that <fact>")
        if let Some(fact) = extract_after_prefixes(trimmed, &["remember that ", "remember ", "note that "]) {
            if !fact.is_empty() {
                let reply = format!("Remembered: \"{}\".", truncate_chat(&fact, 70));
                return (None, reply, Some(fact), None);
            }
        }

        // 0e. Save a waypoint ("set waypoint <name>" / "save waypoint <name>")
        if let Some(wp_name) =
            extract_after_prefixes(trimmed, &["set waypoint ", "save waypoint "])
        {
            let clean_wp = wp_name
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .to_string();
            if !clean_wp.is_empty() {
                let reply = format!(
                    "Saved waypoint '{}' at ({:.1}, {:.1}, {:.1}).",
                    clean_wp, ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2]
                );
                return (None, reply, None, Some(clean_wp));
            }
        }

        // 0f. Uncrouch / stand up (checked before "stop" so "stop sneak" works)
        if contains_any(&lower, &["uncrouch", "stand up", "stop sneak"]) {
            return (
                Some(BotDirective::Crouch { enabled: false }),
                "Standing up.".to_string(),
                None,
                None,
            );
        }

        // 1. Stop / Wait / Stand still / Stand down / At ease
        if contains_any(
            &lower,
            &[
                "stop",
                "stay",
                "wait",
                "freeze",
                "halt",
                "chill",
                "passive",
                "stand down",
                "stand still",
                "hold still",
                "dont move",
                "don't move",
                "at ease",
            ],
        ) {
            return (
                Some(BotDirective::StopHold),
                format!(
                    "Holding position ({:.1}, {:.1}, {:.1}).",
                    ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2]
                ),
                None,
                None,
            );
        }

        // 2. Follow / Come
        if contains_any(
            &lower,
            &["follow", "come here", "come to me", "with me", "bring yourself"],
        ) {
            let who = explicit_target.clone();
            let label = who.as_deref().unwrap_or("you").to_string();
            return (
                Some(BotDirective::FollowPlayer {
                    target_name: who,
                    distance: 2.8,
                }),
                format!("Following {label} (legit sprint/walk)."),
                None,
                None,
            );
        }

        // 3. Gear up from shulker
        if contains_any(&lower, &["gear up", "loot shulker", "get gear", "grab gear"]) {
            return (
                Some(BotDirective::GearUpShulker),
                "Heading to supply shulker to gear up cleanly.".to_string(),
                None,
                None,
            );
        }

        // 4. Fight / PvP / Attack / Duel
        if contains_any(
            &lower,
            &["fight", "pvp", "attack", "1v1", "duel", "hit", "kill", "spar"],
        ) {
            let tactic = if lower.contains("axe") || lower.contains("shield") {
                Some("shield_break_axe".to_string())
            } else if lower.contains("crit") {
                Some("sprint_crit".to_string())
            } else if lower.contains("w-tap") || lower.contains("wtap") || lower.contains("w tap") {
                Some("w_tap_combo".to_string())
            } else if lower.contains("s-tap") || lower.contains("stap") || lower.contains("s tap") {
                Some("s_tap_spacing".to_string())
            } else if lower.contains("rod") {
                Some("rod_combo".to_string())
            } else {
                None
            };
            let who = explicit_target.clone();
            let label = who.as_deref().unwrap_or("target").to_string();
            return (
                Some(BotDirective::FightPlayer {
                    target_name: who,
                    preferred_tactic: tactic.clone(),
                }),
                format!(
                    "Engaging {label} ({}) with legit <=3.0m reach!",
                    tactic.as_deref().unwrap_or("26.2 adaptive PvP")
                ),
                None,
                None,
            );
        }

        // 5. Autonomous arena mode
        if contains_any(&lower, &["auto", "autonomous", "free roam"]) {
            return (
                Some(BotDirective::AutonomousPvp),
                "Switched to autonomous PvP/survival policy.".to_string(),
                None,
                None,
            );
        }

        // 6. Go to coordinates or saved waypoint
        if contains_any(
            &lower,
            &["go to", "goto", "walk to", "move to", "run to", "head to", "tp"],
        ) {
            if nums.len() >= 2 {
                let (x, y, z) = if nums.len() >= 3 {
                    (nums[0], nums[1], nums[2])
                } else {
                    (nums[0], ctx.bot_pos[1], nums[1])
                };
                return (
                    Some(BotDirective::GoTo { x, y, z }),
                    format!("Walking to ({x:.1}, {y:.1}, {z:.1})."),
                    None,
                    None,
                );
            }
            if let Some((wp_name, pos)) = find_matching_waypoint(&lower, &ctx.waypoints) {
                return (
                    Some(BotDirective::GoTo {
                        x: pos[0],
                        y: pos[1],
                        z: pos[2],
                    }),
                    format!(
                        "Heading to waypoint '{}' ({:.1}, {:.1}, {:.1}).",
                        wp_name, pos[0], pos[1], pos[2]
                    ),
                    None,
                    None,
                );
            }
        }

        // 7. Guard / Defend position or target
        if contains_any(&lower, &["guard", "defend", "protect", "watch here"]) {
            if contains_any(&lower, &["defend", "protect"]) {
                if let Some((threat, _, _)) = ctx.nearby_players.iter().find(|(name, _, _)| {
                    !name.eq_ignore_ascii_case(&ctx.sender)
                        && !name.eq_ignore_ascii_case(&ctx.commander)
                        && lower.contains(&name.to_lowercase())
                }) {
                    let protecting_leader = !ctx.commander.is_empty()
                        && (lower.contains(&ctx.commander.to_lowercase())
                            || ctx.sender.eq_ignore_ascii_case(&ctx.commander));
                    return (
                        Some(BotDirective::DefendTarget {
                            threat_name: threat.clone(),
                            protecting_leader,
                        }),
                        format!("Intercepting threat {threat} to defend squad!"),
                        None,
                        None,
                    );
                }
            }
            return (
                Some(BotDirective::GuardPosition {
                    x: ctx.bot_pos[0],
                    y: ctx.bot_pos[1],
                    z: ctx.bot_pos[2],
                    radius: 4.5,
                }),
                "Guarding this spot.".to_string(),
                None,
                None,
            );
        }

        // 8. Orbit / Circle / Strafe
        if contains_any(&lower, &["orbit", "circle", "strafe around"]) {
            let who = explicit_target.clone();
            return (
                Some(BotDirective::OrbitPlayer {
                    target_name: who,
                    radius: 3.2,
                }),
                "Strafing in a 3.2m orbit!".to_string(),
                None,
                None,
            );
        }

        // 9. Look at player
        if contains_any(&lower, &["look at", "face me", "watch me", "stare"]) {
            let who = explicit_target.clone();
            return (
                Some(BotDirective::LookAtPlayer { target_name: who }),
                "Looking at you with smooth human tracking.".to_string(),
                None,
                None,
            );
        }

        // 10. Retreat / Back off
        if contains_any(&lower, &["retreat", "back off", "run away", "flee", "escape"]) {
            return (
                Some(BotDirective::Retreat { distance: 10.0 }),
                "Backing off 10 blocks!".to_string(),
                None,
                None,
            );
        }

        // 11. Jump / Crouch
        if contains_any(&lower, &["jump", "hop", "bounce"]) {
            let count = nums
                .first()
                .map(|v| (*v as i32).clamp(1, 10) as u8)
                .unwrap_or(3);
            return (
                Some(BotDirective::Jump {
                    remaining_jumps: count,
                }),
                format!("Jumping {count}x!"),
                None,
                None,
            );
        }
        if contains_any(&lower, &["crouch", "sneak", "shift"]) {
            return (
                Some(BotDirective::Crouch { enabled: true }),
                "Sneaking (Shift held).".to_string(),
                None,
                None,
            );
        }

        // 12. Speed bridge
        if contains_any(&lower, &["bridge", "speed bridge", "ninja bridge"]) {
            return (
                Some(BotDirective::SpeedBridge {
                    ticks_remaining: 90,
                }),
                "Speed-bridging with edge crouch timing.".to_string(),
                None,
                None,
            );
        }

        // 13. Hotbar / Heal / Use item / Equip
        if contains_any(&lower, &["gapple", "apple", "heal", "potion", "eat"]) {
            let slot = if lower.contains("potion") || lower.contains("splash") {
                5
            } else {
                4
            };
            return (
                Some(BotDirective::UseItem {
                    slot: Some(slot),
                    right_click: true,
                }),
                format!("Using heal item in slot {slot}."),
                None,
                None,
            );
        }
        if contains_any(&lower, &["slot", "hotbar", "equip", "hold"]) && !nums.is_empty() {
            let slot = (nums[0].round() as i32).clamp(1, 9) as u8;
            return (
                Some(BotDirective::HotbarSelect { slot }),
                format!("Switched to hotbar slot {slot}."),
                None,
                None,
            );
        }
        if lower.contains("sword") {
            return (
                Some(BotDirective::HotbarSelect { slot: 1 }),
                "Equipped Sword (slot 1).".to_string(),
                None,
                None,
            );
        }
        if lower.contains("axe") {
            return (
                Some(BotDirective::HotbarSelect { slot: 2 }),
                "Equipped Axe (slot 2).".to_string(),
                None,
                None,
            );
        }
        if has_word(&lower, "equip") {
            return (
                Some(BotDirective::GearUpShulker),
                "Heading to supply shulker to equip gear!".to_string(),
                None,
                None,
            );
        }

        // 14. Ruleset switch
        if lower.contains("1.8") {
            return (
                Some(BotDirective::SwitchRuleset {
                    ruleset: CombatRuleset::Era1_8,
                }),
                "Switched to 1.8 PvP ruleset (W-tap/rod).".to_string(),
                None,
                None,
            );
        }
        if lower.contains("1.9") || lower.contains("26.2") {
            return (
                Some(BotDirective::SwitchRuleset {
                    ruleset: CombatRuleset::Era1_9Plus,
                }),
                "Switched to 26.2 / 1.9+ cooldown PvP ruleset.".to_string(),
                None,
                None,
            );
        }

        // 15. Status / Help
        if contains_any(&lower, &["help", "commands", "what can you do"]) {
            return (
                None,
                "Cmds: follow me, fight me, gear up, goto X Y Z, set waypoint, remember, stop, or ask 26.2 tips!".to_string(),
                None,
                None,
            );
        }
        if contains_any(&lower, &["status", "hp", "where are you", "coords"]) {
            return (
                None,
                format!(
                    "HP:{:.1}/20 Pos:({:.1},{:.1},{:.1}) Rules:{:?}",
                    ctx.bot_hp, ctx.bot_pos[0], ctx.bot_pos[1], ctx.bot_pos[2], ctx.ruleset
                ),
                None,
                None,
            );
        }

        // 16. Natural conversational greetings & appreciation
        let is_commander =
            !ctx.commander.is_empty() && ctx.sender.eq_ignore_ascii_case(&ctx.commander);
        let salutation = if is_commander {
            format!("Commander {}", ctx.sender)
        } else {
            ctx.sender.clone()
        };
        if contains_any(&lower, &["thank you", "good job"])
            || has_word(&lower, "thanks")
            || has_word(&lower, "nice")
        {
            return (
                None,
                truncate_chat(
                    &format!(
                        "Always ready, {salutation}! {} standing by for orders.",
                        ctx.persona_codename
                    ),
                    130,
                ),
                None,
                None,
            );
        }
        if lower.contains("how are you") {
            return (
                None,
                truncate_chat(
                    &format!(
                        "Sharp and ready, {salutation}! HP {:.0}/20, {} on watch.",
                        ctx.bot_hp, ctx.persona_codename
                    ),
                    130,
                ),
                None,
                None,
            );
        }
        if has_any_word(&lower, &["hi", "hey", "hello", "bot", "yo"]) {
            return (
                None,
                truncate_chat(
                    &format!(
                        "Hey {salutation}! {} ({}) ready — say 'follow me', 'gear up', or 'help'.",
                        ctx.persona_codename, ctx.persona_role
                    ),
                    130,
                ),
                None,
                None,
            );
        }

        // 17. Knowledge RAG Q&A (only when message is actually a question/topic query, never on short directives)
        if !ctx.knowledge_snippets.is_empty() && is_knowledge_question(&lower) {
            let q_emb = local_embed_text(message);
            let best = ctx
                .knowledge_snippets
                .iter()
                .map(|(h, b, emb)| (cosine_similarity(&q_emb, emb), h, b))
                .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((score, heading, body)) = best {
                if score >= 0.22 {
                    let clean = strip_markdown_inline(&format!("{heading}: {body}"));
                    return (None, truncate_chat(&clean, 125), None, None);
                }
            }
        }

        // Conversational acknowledgement fallback
        (
            None,
            truncate_chat(
                &format!(
                    "Copy that, {salutation}! Say 'follow me', 'gear up', 'stand still', 'fight me', or ask me anything."
                ),
                125,
            ),
            None,
            None,
        )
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
    let cleaned = strip_json_fences(raw_text);
    let parsed: LlmJsonResponse =
        serde_json::from_str(cleaned).map_err(|e| format!("bad llm json: {e}"))?;

    let mut actions = Vec::new();
    for item in parsed.actions {
        if let Some(kind) = item.action_type {
            if let Some(dir) = LlmBrain::map_action_fields(
                &kind,
                item.target,
                item.x,
                item.y,
                item.z,
                item.slot,
                item.tactic,
                ctx,
            ) {
                actions.push(dir);
            }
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

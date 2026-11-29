//! Persistent per-bot Mind, Persona, Episodic Memory, and Reputation store (`mind.json`).

use mc_bot_protocol::{
    now_ms, BotMind, BotPersona, ConversationEntry, EpisodicMemory, OrderEntry, PersonaTraits,
    PlayerReputation,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const MAX_RECENT_ORDERS: usize = 30;
const MAX_CONVERSATION_HISTORY: usize = 30;
const MAX_REMEMBERED_FACTS: usize = 40;
const MAX_CHAT_LEN: usize = 139;

struct ArchetypeSeed {
    codename: &'static str,
    role: &'static str,
    speech_style: &'static str,
    bio: &'static str,
    traits: PersonaTraits,
}

const ARCHETYPES: [ArchetypeSeed; 6] = [
    ArchetypeSeed {
        codename: "Vanguard Sentinel",
        role: "Shielded Vanguard & Leader Guard",
        speech_style: "tactical, loyal, concise",
        bio: "Disciplined frontline sentinel sworn to guard Commander LeapSec and secure supply shulkers.",
        traits: PersonaTraits {
            aggression: 0.55,
            caution: 0.70,
            loyalty: 0.98,
            chattiness: 0.65,
        },
    },
    ArchetypeSeed {
        codename: "Crimson Skirmisher",
        role: "Aggressive Flanker & Sprint-Crit Duelist",
        speech_style: "fierce, energetic, bold",
        bio: "High-tempo skirmisher who breaks shields and punishes anyone threatening Commander LeapSec.",
        traits: PersonaTraits {
            aggression: 0.88,
            caution: 0.35,
            loyalty: 0.90,
            chattiness: 0.80,
        },
    },
    ArchetypeSeed {
        codename: "Iron Bastion",
        role: "Heavy Anchor & Perimeter Defender",
        speech_style: "stoic, steady, disciplined",
        bio: "Unshakeable perimeter anchor holding ground around LeapSec and safeguarding squad gear.",
        traits: PersonaTraits {
            aggression: 0.45,
            caution: 0.85,
            loyalty: 0.96,
            chattiness: 0.45,
        },
    },
    ArchetypeSeed {
        codename: "Shadow Scout",
        role: "Recon Specialist & Evasive Strafe Runner",
        speech_style: "terse, observant, sharp",
        bio: "Swift recon unit tracking waypoints, flankers, and safe shulker drops for Commander LeapSec.",
        traits: PersonaTraits {
            aggression: 0.60,
            caution: 0.75,
            loyalty: 0.92,
            chattiness: 0.50,
        },
    },
    ArchetypeSeed {
        codename: "Frost Quartermaster",
        role: "Supply Logistics & Shulker Gear Specialist",
        speech_style: "calm, precise, helpful",
        bio: "Cool-headed quartermaster managing shulker re-gearing, waypoints, and squad readiness for LeapSec.",
        traits: PersonaTraits {
            aggression: 0.40,
            caution: 0.80,
            loyalty: 0.95,
            chattiness: 0.75,
        },
    },
    ArchetypeSeed {
        codename: "Aegis Duelist",
        role: "1v1 Precision Duelist & Bodyguard",
        speech_style: "chivalrous, confident, articulate",
        bio: "Technical sword-and-axe duelist enforcing legitimate 3.0-block spacing in defense of LeapSec.",
        traits: PersonaTraits {
            aggression: 0.72,
            caution: 0.62,
            loyalty: 0.95,
            chattiness: 0.72,
        },
    },
];

/// Persistent per-bot mind state backed by atomic `mind.json` writes.
#[derive(Debug, Clone)]
pub struct MindStore {
    mind: BotMind,
    path: PathBuf,
}

impl MindStore {
    /// Loads `data_dir/mind.json` if it exists and parses cleanly; otherwise deterministically
    /// seeds a unique soldier archetype from `bot_id` + `bot_name` and writes `mind.json`.
    pub fn load_or_init(
        data_dir: &Path,
        bot_id: &str,
        bot_name: &str,
    ) -> Result<Self, std::io::Error> {
        std::fs::create_dir_all(data_dir)?;
        let path = data_dir.join("mind.json");

        if path.exists() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(parsed) = serde_json::from_str::<BotMind>(&raw) {
                    return Ok(Self { mind: parsed, path });
                }
            }
        }

        let mind = seed_mind(bot_id, bot_name);
        let mut store = Self { mind, path };
        store.save()?;
        Ok(store)
    }

    /// Updates `updated_at_ms` and writes `mind.json` atomically via `mind.json.tmp`.
    pub fn save(&mut self) -> Result<(), std::io::Error> {
        self.mind.updated_at_ms = now_ms();
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let json = serde_json::to_string_pretty(&self.mind)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let mut tmp_os = self.path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);

        std::fs::write(&tmp_path, json)?;
        std::fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }

    /// Returns an immutable reference to the underlying `BotMind`.
    pub fn mind(&self) -> &BotMind {
        &self.mind
    }

    /// Replaces the mind state while preserving `bot_id`, refreshing `updated_at_ms`, and saving.
    pub fn replace_mind(&mut self, mut new_mind: BotMind) {
        new_mind.bot_id = self.mind.bot_id.clone();
        new_mind.updated_at_ms = now_ms();
        self.mind = new_mind;
        let _ = self.save();
    }

    /// Returns the configured squad commander name.
    pub fn commander_name(&self) -> &str {
        &self.mind.persona.commander
    }

    /// Case-insensitive check whether `player_name` is the persona commander or flagged
    /// `is_commander == true` in `reputations`.
    pub fn is_commander(&self, player_name: &str) -> bool {
        let candidate = player_name.trim();
        if candidate.is_empty() {
            return false;
        }
        if !self.mind.persona.commander.is_empty()
            && self.mind.persona.commander.eq_ignore_ascii_case(candidate)
        {
            return true;
        }
        self.mind.reputations.iter().any(|(k, rep)| {
            rep.is_commander
                && (k.eq_ignore_ascii_case(candidate)
                    || rep.player_name.eq_ignore_ascii_case(candidate))
        })
    }

    /// Records a processed order in episodic memory (capped at 30) and persists.
    pub fn record_order(&mut self, sender: &str, order: &str, directive: &str) {
        self.mind.memory.recent_orders.push(OrderEntry {
            sender: sender.to_string(),
            order: order.to_string(),
            directive: directive.to_string(),
            timestamp_ms: now_ms(),
        });
        if self.mind.memory.recent_orders.len() > MAX_RECENT_ORDERS {
            let excess = self.mind.memory.recent_orders.len() - MAX_RECENT_ORDERS;
            self.mind.memory.recent_orders.drain(0..excess);
        }
        let _ = self.save();
    }

    /// Records a chat exchange in episodic memory (capped at 30) and persists.
    pub fn record_conversation(&mut self, sender: &str, user_message: &str, bot_reply: &str) {
        self.mind
            .memory
            .conversation_history
            .push(ConversationEntry {
                sender: sender.to_string(),
                user_message: user_message.to_string(),
                bot_reply: bot_reply.to_string(),
                timestamp_ms: now_ms(),
            });
        if self.mind.memory.conversation_history.len() > MAX_CONVERSATION_HISTORY {
            let excess = self.mind.memory.conversation_history.len() - MAX_CONVERSATION_HISTORY;
            self.mind.memory.conversation_history.drain(0..excess);
        }
        let _ = self.save();
    }

    /// Remembers a fact (case-insensitive deduplication, capped at 40) and persists.
    pub fn remember_fact(&mut self, fact: String) {
        let trimmed = fact.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.mind
            .memory
            .remembered_facts
            .retain(|existing| !existing.eq_ignore_ascii_case(&trimmed));
        self.mind.memory.remembered_facts.push(trimmed);
        if self.mind.memory.remembered_facts.len() > MAX_REMEMBERED_FACTS {
            let excess = self.mind.memory.remembered_facts.len() - MAX_REMEMBERED_FACTS;
            self.mind.memory.remembered_facts.drain(0..excess);
        }
        let _ = self.save();
    }

    /// Saves a named personal waypoint (lowercased key) and persists.
    pub fn set_waypoint(&mut self, name: String, pos: [f32; 3]) {
        let key = name.trim().to_lowercase();
        if key.is_empty() {
            return;
        }
        self.mind.memory.personal_waypoints.insert(key, pos);
        let _ = self.save();
    }

    /// Looks up a personal waypoint case-insensitively.
    pub fn get_waypoint(&self, name: &str) -> Option<[f32; 3]> {
        let needle = name.trim();
        if needle.is_empty() {
            return None;
        }
        let lower = needle.to_lowercase();
        if let Some(pos) = self.mind.memory.personal_waypoints.get(&lower) {
            return Some(*pos);
        }
        self.mind
            .memory
            .personal_waypoints
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(needle))
            .map(|(_, pos)| *pos)
    }

    /// Records hostile aggression against the bot or squad leader, lowering trust and saving.
    pub fn record_aggression(&mut self, attacker: &str, against_leader: bool) {
        let name = attacker.trim();
        if name.is_empty() {
            return;
        }
        let rep = self.reputation_entry_mut(name);
        if against_leader {
            rep.times_attacked_leader = rep.times_attacked_leader.saturating_add(1);
            rep.trust_score = (rep.trust_score - 0.30).clamp(0.0, 1.0);
        } else {
            rep.times_attacked_us = rep.times_attacked_us.saturating_add(1);
            rep.trust_score = (rep.trust_score - 0.20).clamp(0.0, 1.0);
        }
        if !rep.is_commander && rep.trust_score < 0.35 && rep.notes.is_empty() {
            rep.notes = if against_leader {
                "Attacked commander".to_string()
            } else {
                "Hostile aggressor".to_string()
            };
        }
        let _ = self.save();
    }

    /// Records gear/supply assistance from a player, boosting trust and saving.
    pub fn record_gear_help(&mut self, helper: &str) {
        let name = helper.trim();
        if name.is_empty() {
            return;
        }
        let rep = self.reputation_entry_mut(name);
        rep.times_geared_us = rep.times_geared_us.saturating_add(1);
        rep.trust_score = (rep.trust_score + 0.15).clamp(0.0, 1.0);
        if !rep.is_commander && rep.trust_score >= 0.75 && rep.notes.is_empty() {
            rep.notes = "Trusted quartermaster ally".to_string();
        }
        let _ = self.save();
    }

    /// Records a duel outcome against `opponent` and saves.
    pub fn record_duel_result(&mut self, opponent: &str, won: bool) {
        let name = opponent.trim();
        if name.is_empty() {
            return;
        }
        let rep = self.reputation_entry_mut(name);
        if won {
            rep.wins_against = rep.wins_against.saturating_add(1);
        } else {
            rep.losses_against = rep.losses_against.saturating_add(1);
        }
        let _ = self.save();
    }

    /// Returns a concise reputation summary for `name`.
    pub fn reputation_summary(&self, name: &str) -> String {
        let needle = name.trim();
        if let Some(rep) = self.find_reputation(needle) {
            let stance = if rep.is_commander {
                "Commander"
            } else if rep.trust_score < 0.35 {
                "Hostile"
            } else if rep.trust_score >= 0.75 {
                "Trusted"
            } else {
                "Neutral"
            };
            format!(
                "{} [{}]: trust {:.2}, atk_us={}, atk_ldr={}, geared={}, W/L={}/{}",
                rep.player_name,
                stance,
                rep.trust_score,
                rep.times_attacked_us,
                rep.times_attacked_leader,
                rep.times_geared_us,
                rep.wins_against,
                rep.losses_against
            )
        } else {
            format!("{needle}: Neutral (trust 0.50, no recorded incidents)")
        }
    }

    /// Concisely flavors a chat reply according to the bot's `speech_style` and `codename`,
    /// keeping the result under 140 characters for clean Minecraft chat.
    pub fn style_reply(&self, base_reply: &str) -> String {
        let clean: String = base_reply
            .trim()
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        if clean.is_empty() {
            return truncate_under_limit(
                &format!("[{}] Standing by.", self.mind.persona.codename),
                MAX_CHAT_LEN,
            );
        }

        let codename = self.mind.persona.codename.trim();
        let lower_clean = clean.to_lowercase();
        let lower_code = codename.to_lowercase();
        let already_prefixed = !codename.is_empty()
            && (lower_clean.starts_with(&format!("[{lower_code}]"))
                || lower_clean.starts_with(&format!("{lower_code}:"))
                || lower_clean.starts_with(&format!("i'm {lower_code}"))
                || lower_clean.starts_with(&format!("i am {lower_code}")));

        if already_prefixed || codename.is_empty() {
            return truncate_under_limit(&clean, MAX_CHAT_LEN);
        }

        let style = self.mind.persona.speech_style.to_lowercase();
        let styled = if style.contains("fierce") || style.contains("bold") {
            let trimmed_end = clean.trim_end_matches('.');
            if trimmed_end.ends_with('!') || trimmed_end.ends_with('?') {
                format!("[{codename}] {trimmed_end}")
            } else {
                format!("[{codename}] {trimmed_end}!")
            }
        } else if style.contains("stoic") || style.contains("steady") {
            if lower_clean.starts_with("copy")
                || lower_clean.starts_with("holding")
                || lower_clean.starts_with("ok")
            {
                format!("[{codename}] {clean}")
            } else {
                format!("[{codename}] Copy — {clean}")
            }
        } else {
            format!("[{codename}] {clean}")
        };

        truncate_under_limit(&styled, MAX_CHAT_LEN)
    }

    fn find_reputation(&self, player_name: &str) -> Option<&PlayerReputation> {
        self.mind
            .reputations
            .iter()
            .find(|(k, rep)| {
                k.eq_ignore_ascii_case(player_name)
                    || rep.player_name.eq_ignore_ascii_case(player_name)
            })
            .map(|(_, rep)| rep)
    }

    fn reputation_entry_mut(&mut self, player_name: &str) -> &mut PlayerReputation {
        let existing_key = self
            .mind
            .reputations
            .iter()
            .find(|(k, rep)| {
                k.eq_ignore_ascii_case(player_name)
                    || rep.player_name.eq_ignore_ascii_case(player_name)
            })
            .map(|(k, _)| k.clone());

        if let Some(key) = existing_key {
            return self
                .mind
                .reputations
                .get_mut(&key)
                .expect("existing reputation key must exist");
        }

        let is_cmd = self.is_commander(player_name);
        let key = player_name.to_string();
        self.mind.reputations.entry(key.clone()).or_insert_with(|| {
            PlayerReputation {
                player_name: key,
                is_commander: is_cmd,
                trust_score: if is_cmd { 1.0 } else { 0.5 },
                times_attacked_us: 0,
                times_attacked_leader: 0,
                times_geared_us: 0,
                wins_against: 0,
                losses_against: 0,
                notes: if is_cmd {
                    "Squad Commander".to_string()
                } else {
                    String::new()
                },
            }
        })
    }
}

fn seed_mind(bot_id: &str, bot_name: &str) -> BotMind {
    let idx = (fnv1a_hash(bot_id, bot_name) as usize) % ARCHETYPES.len();
    let arch = &ARCHETYPES[idx];

    let mut reputations = BTreeMap::new();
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

    BotMind {
        bot_id: bot_id.to_string(),
        bot_name: bot_name.to_string(),
        persona: BotPersona {
            codename: arch.codename.to_string(),
            role: arch.role.to_string(),
            commander: "LeapSec".to_string(),
            speech_style: arch.speech_style.to_string(),
            bio: arch.bio.to_string(),
            traits: arch.traits.clone(),
        },
        memory: EpisodicMemory::default(),
        reputations,
        updated_at_ms: now_ms(),
    }
}

fn fnv1a_hash(bot_id: &str, bot_name: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bot_id.as_bytes().iter().chain(b":").chain(bot_name.as_bytes()) {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn truncate_under_limit(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

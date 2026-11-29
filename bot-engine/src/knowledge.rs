//! Dynamic knowledge conditioning & live tactical rule store.
//!
//! Receives `KnowledgeInjection` (embedded Markdown/TXT guide chunks) and `TacticalRuleSet`
//! overrides over `./shared/protocol` and conditions both the ONNX policy input vector and
//! the high-level strategic planner in real time without restarting the bot.

use mc_bot_protocol::{
    CombatRuleset, KnowledgeChunkPayload, KnowledgeInjection, OpponentRule, TacticalRuleSet,
    EMBEDDING_DIM,
};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct StoredGuide {
    pub doc_id: String,
    pub title: String,
    pub chunks: Vec<KnowledgeChunkPayload>,
}

/// Deterministic local text-to-embedding projector (64-dim L2-normalized hashed n-grams)
/// matching the exact embedding space used by `bot-manager`.
pub fn local_embed_text(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; EMBEDDING_DIM];
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
        .filter(|t| t.len() >= 2)
        .collect();

    for token in &tokens {
        let h = fnv1a_64(token.as_bytes());
        let idx = (h as usize) % EMBEDDING_DIM;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;

        // Character trigrams capture tactical terminology stems (shield, gapple, strafe, etc.)
        let bytes = token.as_bytes();
        if bytes.len() >= 3 {
            for w in bytes.windows(3) {
                let bh = fnv1a_64(w);
                let bidx = (bh as usize) % EMBEDDING_DIM;
                let bsign = if (bh >> 63) == 0 { 0.5 } else { -0.5 };
                vec[bidx] += bsign;
            }
        }
    }

    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..len {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-6);
    dot / denom
}

/// Active conditioning result retrieved for the current combat tick.
#[derive(Debug, Clone)]
pub struct KnowledgeContext {
    pub conditioning_vec: [f32; 16],
    pub active_doc_ids: Vec<String>,
    pub active_rule_ids: Vec<String>,
    pub top_guidance_snippets: Vec<String>,
    pub preferred_tactic_hint: Option<String>,
    pub aggression_bias: f32,
}

#[derive(Debug, Clone)]
pub struct KnowledgeConditioner {
    guides: HashMap<String, StoredGuide>,
    rules: TacticalRuleSet,
}

impl Default for KnowledgeConditioner {
    fn default() -> Self {
        Self::new()
    }
}

impl KnowledgeConditioner {
    pub fn new() -> Self {
        Self {
            guides: HashMap::new(),
            rules: TacticalRuleSet::default(),
        }
    }

    pub fn inject_knowledge(&mut self, injection: KnowledgeInjection) {
        if injection.replace_existing {
            self.guides.remove(&injection.doc_id);
        }
        let mut chunks = injection.chunks;
        for c in &mut chunks {
            if c.embedding.len() != EMBEDDING_DIM {
                c.embedding = local_embed_text(&format!("{} {}", c.heading, c.text));
            }
        }
        self.guides.insert(
            injection.doc_id.clone(),
            StoredGuide {
                doc_id: injection.doc_id,
                title: injection.title,
                chunks,
            },
        );
    }

    pub fn update_tactical_rules(&mut self, rules: TacticalRuleSet) {
        self.rules = rules;
    }

    pub fn rules(&self) -> &TacticalRuleSet {
        &self.rules
    }

    pub fn doc_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.guides.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn match_opponent_rule(&self, target_tag: Option<&str>) -> Option<&OpponentRule> {
        let tag = target_tag?.to_lowercase();
        self.rules
            .opponent_rules
            .iter()
            .find(|r| tag.contains(&r.match_tag.to_lowercase()) || r.match_tag == "*")
    }

    /// Queries the injected knowledge store for the current situation and produces:
    /// - a 16-dim conditioning projection for the ONNX policy
    /// - active tactical hints & provenance IDs for decision rationale telemetry
    pub fn query_context(
        &self,
        ruleset: CombatRuleset,
        hp: f32,
        target_tag: Option<&str>,
        target_holding_shield: bool,
        target_distance: Option<f32>,
    ) -> KnowledgeContext {
        let mut situation = String::new();
        match ruleset {
            CombatRuleset::Era1_8 => situation.push_str("1.8 w_tap s_tap sprint_reset rod strafe "),
            CombatRuleset::Era1_9Plus => situation.push_str("1.9 cooldown sprint_crit axe shield "),
        }
        if target_holding_shield {
            situation.push_str("shield axe disable counter ");
        }
        if hp <= self.rules.healing.gapple_hp_threshold {
            situation.push_str("low_hp heal gapple potion pearl retreat ");
        }
        if let Some(d) = target_distance {
            if d > 4.0 {
                situation.push_str("projectile rod spacing approach ");
            } else {
                situation.push_str("melee combo spacing strafe ");
            }
        }
        if let Some(t) = target_tag {
            situation.push_str(t);
        }

        let query_emb = local_embed_text(&situation);
        let mut scored: Vec<(f32, &str, &KnowledgeChunkPayload)> = Vec::new();
        for guide in self.guides.values() {
            for chunk in &guide.chunks {
                let sim = cosine_similarity(&query_emb, &chunk.embedding);
                scored.push((sim * chunk.relevance_score.max(0.1), guide.doc_id.as_str(), chunk));
            }
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut pooled = [0.0f32; EMBEDDING_DIM];
        let mut active_doc_ids = Vec::new();
        let mut top_guidance_snippets = Vec::new();
        let mut preferred_tactic_hint = None;

        for (score, doc_id, chunk) in scored.into_iter().take(3) {
            if !active_doc_ids.iter().any(|d| d == doc_id) {
                active_doc_ids.push(doc_id.to_string());
            }
            let w = score.max(0.1);
            for (i, val) in chunk.embedding.iter().enumerate().take(EMBEDDING_DIM) {
                pooled[i] += val * w;
            }
            top_guidance_snippets.push(format!("{}: {}", chunk.heading, chunk.text));

            if preferred_tactic_hint.is_none() {
                let txt = chunk.text.to_lowercase();
                if target_holding_shield && (txt.contains("axe") || txt.contains("shield")) {
                    preferred_tactic_hint = Some("shield_break_axe".into());
                } else if txt.contains("s-tap") || txt.contains("s_tap") {
                    preferred_tactic_hint = Some("s_tap_spacing".into());
                } else if txt.contains("w-tap") || txt.contains("w_tap") {
                    preferred_tactic_hint = Some("w_tap_combo".into());
                } else if txt.contains("rod") || txt.contains("projectile") {
                    preferred_tactic_hint = Some("rod_combo".into());
                } else if txt.contains("crit") {
                    preferred_tactic_hint = Some("sprint_crit".into());
                }
            }
        }

        // Compress 64-dim pooled knowledge embedding into 16-dim policy conditioning slice
        let mut conditioning_vec = [0.0f32; 16];
        for i in 0..16 {
            let base = i * 4;
            conditioning_vec[i] =
                (pooled[base] + pooled[base + 1] + pooled[base + 2] + pooled[base + 3]) * 0.25;
        }

        let mut active_rule_ids = vec![self.rules.ruleset_id.clone()];
        let mut aggression_bias = 0.0f32;
        if let Some(op_rule) = self.match_opponent_rule(target_tag) {
            active_rule_ids.push(op_rule.rule_id.clone());
            aggression_bias = op_rule.aggression_bias.clamp(-1.0, 1.0);
            if !op_rule.preferred_tactic.is_empty() {
                preferred_tactic_hint = Some(op_rule.preferred_tactic.clone());
            }
        }
        // Encode tactical override signals in final conditioning slots
        conditioning_vec[13] = aggression_bias;
        conditioning_vec[14] = (self.rules.spacing.optimal_engage_blocks / 5.0).clamp(0.0, 1.0);
        conditioning_vec[15] = (self.rules.healing.gapple_hp_threshold / 20.0).clamp(0.0, 1.0);

        KnowledgeContext {
            conditioning_vec,
            active_doc_ids,
            active_rule_ids,
            top_guidance_snippets,
            preferred_tactic_hint,
            aggression_bias,
        }
    }
}

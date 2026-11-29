//! Dual-era (`1.8` & `1.9+`) legitimate PvP tactical policy combining:
//! - Real-time ONNX Runtime Actor-Critic tactical inference (20–50 Hz)
//! - High-level strategic planner conditioned on live injected knowledge & tactical rules
//! - Full combat toolkit: W-tap, S-tap, sprint-reset, counter-strafe, jump-reset KB reduction,
//!   1.9+ swing cooldown sync, sprint-crits, shield-disable axe swap, rod/projectile combos,
//!   pearl/gapple/splash-heal hotbar switching, crystal/anchor blast safety, speed-bridge, MLG water.

use crate::knowledge::{KnowledgeConditioner, KnowledgeContext};
use crate::legitimacy::{LegitimacyGuard, MAX_LEGIT_REACH_BLOCKS};
use crate::motor::MotorIntent;
use crate::onnx_runtime::{softmax, LivePolicyHandle, ACTION_DIM};
use crate::pathfinding::{MlgWaterController, SpeedBridgeController};
use crate::perception::{ItemKind, LegitObservation};
use mc_bot_protocol::CombatRuleset;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// 16 discrete tactical macro-actions emitted by the ONNX policy head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum TacticalAction {
    ApproachStrafeLeft = 0,
    ApproachStrafeRight = 1,
    WTapCombo = 2,
    STapSpacing = 3,
    CounterStrafe = 4,
    JumpResetKb = 5,
    CooldownSyncHit = 6,
    SprintCrit = 7,
    ShieldBreakAxe = 8,
    RodProjectileCombo = 9,
    EatGoldenApple = 10,
    SplashHealPotion = 11,
    EnderPearlEscape = 12,
    CrystalSafetyCover = 13,
    SpeedBridge = 14,
    HoldDefend = 15,
}

impl TacticalAction {
    pub fn from_index(i: usize) -> Self {
        match i % ACTION_DIM {
            0 => Self::ApproachStrafeLeft,
            1 => Self::ApproachStrafeRight,
            2 => Self::WTapCombo,
            3 => Self::STapSpacing,
            4 => Self::CounterStrafe,
            5 => Self::JumpResetKb,
            6 => Self::CooldownSyncHit,
            7 => Self::SprintCrit,
            8 => Self::ShieldBreakAxe,
            9 => Self::RodProjectileCombo,
            10 => Self::EatGoldenApple,
            11 => Self::SplashHealPotion,
            12 => Self::EnderPearlEscape,
            13 => Self::CrystalSafetyCover,
            14 => Self::SpeedBridge,
            _ => Self::HoldDefend,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ApproachStrafeLeft => "approach_strafe_left",
            Self::ApproachStrafeRight => "approach_strafe_right",
            Self::WTapCombo => "w_tap_combo",
            Self::STapSpacing => "s_tap_spacing",
            Self::CounterStrafe => "counter_strafe",
            Self::JumpResetKb => "jump_reset_kb",
            Self::CooldownSyncHit => "cooldown_sync_hit",
            Self::SprintCrit => "sprint_crit",
            Self::ShieldBreakAxe => "shield_break_axe",
            Self::RodProjectileCombo => "rod_projectile_combo",
            Self::EatGoldenApple => "heal_gapple",
            Self::SplashHealPotion => "splash_heal_potion",
            Self::EnderPearlEscape => "ender_pearl_escape",
            Self::CrystalSafetyCover => "crystal_safety_cover",
            Self::SpeedBridge => "speed_bridge",
            Self::HoldDefend => "hold_defend",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PolicyDecision {
    pub action: TacticalAction,
    pub action_index: usize,
    pub log_prob: f32,
    pub value_estimate: f32,
    pub motor_intent: MotorIntent,
    pub rationale: String,
    pub sprint_reset_active: bool,
    pub mlg_saved: bool,
    pub active_rule_ids: Vec<String>,
    pub active_knowledge_doc_ids: Vec<String>,
}

pub struct DualEraTacticalPolicy {
    rng: StdRng,
    strafe_dir_left: bool,
    strafe_flip_ticks: u32,
    strafe_flip_interval: u32,
    w_tap_release_ticks: u8,
    axe_swap_cooldown: u8,
    mlg: MlgWaterController,
    bridge: SpeedBridgeController,
}

impl DualEraTacticalPolicy {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            strafe_dir_left: true,
            strafe_flip_ticks: 0,
            strafe_flip_interval: 28,
            w_tap_release_ticks: 0,
            axe_swap_cooldown: 0,
            mlg: MlgWaterController::default(),
            bridge: SpeedBridgeController::default(),
        }
    }

    /// Evaluates the ONNX tactical policy + strategic planner + knowledge conditioning
    /// to emit a strictly legitimate `MotorIntent` and explainable `decision_rationale`.
    pub fn decide(
        &mut self,
        obs: &LegitObservation,
        voxels: &crate::perception::VisibleVoxelMap,
        policy_handle: &LivePolicyHandle,
        knowledge: &KnowledgeConditioner,
        kctx: &KnowledgeContext,
        guard: &mut LegitimacyGuard,
        explore: bool,
    ) -> PolicyDecision {
        let model = policy_handle.current();
        let (mut logits, value) = model.infer(&obs.encoded_state);

        // Emergency survival check #1: Legitimate MLG water-bucket clutch
        if knowledge.rules().combat_toggles.enable_mlg_water {
            if let Some((intent, rationale, saved)) = self.mlg.check_clutch(&obs.player, voxels) {
                let probs = softmax(&logits);
                let idx = TacticalAction::HoldDefend as usize;
                return PolicyDecision {
                    action: TacticalAction::HoldDefend,
                    action_index: idx,
                    log_prob: probs[idx].max(1e-8).ln(),
                    value_estimate: value,
                    motor_intent: intent,
                    rationale,
                    sprint_reset_active: false,
                    mlg_saved: saved,
                    active_rule_ids: kctx.active_rule_ids.clone(),
                    active_knowledge_doc_ids: kctx.active_doc_ids.clone(),
                };
            }
        }

        // Apply strategic planner & knowledge-conditioned logit biases (soft priors, not cheats)
        self.apply_strategic_biases(obs, knowledge, kctx, &mut logits);

        let probs = softmax(&logits);
        let action_index = if explore {
            sample_categorical(&probs, &mut self.rng)
        } else {
            probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let action = TacticalAction::from_index(action_index);
        let log_prob = probs[action_index].max(1e-8).ln();

        // Translate chosen tactical action into strictly legitimate human keyboard/mouse intent
        let (motor_intent, sprint_reset_active, detail) =
            self.synthesize_motor_intent(action, obs, voxels, knowledge, guard);

        let knowledge_note = if kctx.active_doc_ids.is_empty() {
            String::new()
        } else {
            format!(" | guides=[{}]", kctx.active_doc_ids.join(","))
        };
        let rationale = format!(
            "[{:?}] {} (p={:.2}, v={:.2}) -> {}{} | rules=[{}]",
            obs.ruleset,
            action.name(),
            probs[action_index],
            value,
            detail,
            knowledge_note,
            kctx.active_rule_ids.join(",")
        );

        PolicyDecision {
            action,
            action_index,
            log_prob,
            value_estimate: value,
            motor_intent,
            rationale,
            sprint_reset_active,
            mlg_saved: false,
            active_rule_ids: kctx.active_rule_ids.clone(),
            active_knowledge_doc_ids: kctx.active_doc_ids.clone(),
        }
    }

    fn apply_strategic_biases(
        &self,
        obs: &LegitObservation,
        knowledge: &KnowledgeConditioner,
        kctx: &KnowledgeContext,
        logits: &mut [f32; ACTION_DIM],
    ) {
        let rules = knowledge.rules();
        let t = &rules.combat_toggles;
        let hp = obs.player.hp;

        // Crystal / Respawn Anchor blast safety check
        if t.enable_crystal_safety {
            if let Some(cdist) = obs.nearest_crystal_dist {
                if cdist < rules.spacing.crystal_safe_radius_blocks && !obs.crystal_feet_covered {
                    logits[TacticalAction::CrystalSafetyCover as usize] += 4.5;
                }
            }
        }

        // Healing / escape thresholds from live TacticalRuleSet
        if hp <= rules.healing.pearl_escape_hp_threshold
            && obs.player.find_item_slot(ItemKind::EnderPearl).is_some()
        {
            logits[TacticalAction::EnderPearlEscape as usize] += 4.2;
        } else if hp <= rules.healing.splash_potion_hp_threshold
            && obs.player.find_item_slot(ItemKind::SplashHeal).is_some()
        {
            logits[TacticalAction::SplashHealPotion as usize] += 3.8;
        } else if hp <= rules.healing.gapple_hp_threshold
            && obs.player.find_item_slot(ItemKind::GoldenApple).is_some()
        {
            logits[TacticalAction::EatGoldenApple as usize] += 3.2;
        }

        if let Some(target) = &obs.primary_target {
            let d = target.distance;
            match obs.ruleset {
                CombatRuleset::Era1_8 => {
                    if t.enable_w_tap && d <= rules.spacing.optimal_engage_blocks + 0.35 {
                        logits[TacticalAction::WTapCombo as usize] += 2.1 + kctx.aggression_bias;
                    }
                    if t.enable_s_tap && d < rules.spacing.strafe_switch_distance {
                        logits[TacticalAction::STapSpacing as usize] += 1.6;
                    }
                    if t.enable_rod_combo
                        && d >= rules.spacing.projectile_min_blocks
                        && d <= 7.5
                        && obs.player.find_item_slot(ItemKind::FishingRod).is_some()
                    {
                        logits[TacticalAction::RodProjectileCombo as usize] += 2.3;
                    }
                    if t.enable_jump_reset && obs.player.hurt_time_ticks >= 7 && obs.player.on_ground {
                        logits[TacticalAction::JumpResetKb as usize] += 2.8;
                    }
                }
                CombatRuleset::Era1_9Plus => {
                    if t.enable_shield_axe_swap
                        && target.holding_shield
                        && d <= 3.5
                        && obs.player.find_item_slot(ItemKind::Axe).is_some()
                    {
                        logits[TacticalAction::ShieldBreakAxe as usize] += 3.8;
                    }
                    if t.enable_sprint_crits
                        && obs.player.swing_cooldown_progress >= 0.85
                        && d <= 3.2
                    {
                        logits[TacticalAction::SprintCrit as usize] += 2.2 + kctx.aggression_bias;
                    }
                    if d <= 3.1 && obs.player.swing_cooldown_progress >= 0.92 {
                        logits[TacticalAction::CooldownSyncHit as usize] += 2.4;
                    }
                }
            }

            if d > rules.spacing.optimal_engage_blocks {
                logits[TacticalAction::ApproachStrafeLeft as usize] += 1.4;
                logits[TacticalAction::ApproachStrafeRight as usize] += 1.4;
            } else {
                logits[TacticalAction::CounterStrafe as usize] += 1.2;
            }
        } else if obs.near_edge && t.enable_speed_bridge {
            logits[TacticalAction::SpeedBridge as usize] += 1.5;
        }

        // Apply knowledge-injected strategic hint
        if let Some(hint) = &kctx.preferred_tactic_hint {
            match hint.as_str() {
                "shield_break_axe" => logits[TacticalAction::ShieldBreakAxe as usize] += 1.8,
                "w_tap_combo" => logits[TacticalAction::WTapCombo as usize] += 1.5,
                "s_tap_spacing" => logits[TacticalAction::STapSpacing as usize] += 1.5,
                "rod_combo" => logits[TacticalAction::RodProjectileCombo as usize] += 1.5,
                "sprint_crit" => logits[TacticalAction::SprintCrit as usize] += 1.5,
                _ => {}
            }
        }
    }

    fn synthesize_motor_intent(
        &mut self,
        action: TacticalAction,
        obs: &LegitObservation,
        voxels: &crate::perception::VisibleVoxelMap,
        knowledge: &KnowledgeConditioner,
        guard: &mut LegitimacyGuard,
    ) -> (MotorIntent, bool, String) {
        self.strafe_flip_ticks += 1;
        if self.strafe_flip_ticks >= self.strafe_flip_interval {
            self.strafe_flip_ticks = 0;
            self.strafe_flip_interval = self.rng.gen_range(18..=46);
            self.strafe_dir_left = !self.strafe_dir_left;
        }
        if self.w_tap_release_ticks > 0 {
            self.w_tap_release_ticks -= 1;
        }
        if self.axe_swap_cooldown > 0 {
            self.axe_swap_cooldown -= 1;
        }

        let mut intent = MotorIntent::default();
        let mut sprint_reset_active = false;
        let sword_slot = obs.player.find_item_slot(ItemKind::Sword).or(Some(1));

        // Populate legitimate aim toward visible target if present
        if let Some(target) = &obs.primary_target {
            intent.target_yaw_deg = Some(target.yaw_to_target);
            intent.target_pitch_deg = Some(target.pitch_to_target);
            intent.target_id = Some(target.id.clone());
        }

        // Helper: only permit melee swing when target is strictly within vanilla 3.0-block reach & crosshair
        let can_legit_melee = |guard: &mut LegitimacyGuard, cps: f32| -> bool {
            if let Some(target) = &obs.primary_target {
                if target.distance <= MAX_LEGIT_REACH_BLOCKS && target.angular_error_deg <= 18.0 {
                    return guard.check_melee_attack(target.distance, cps).is_ok();
                }
            }
            false
        };

        let detail = match action {
            TacticalAction::ApproachStrafeLeft => {
                intent.move_w = true;
                intent.move_a = true;
                intent.sprint = true;
                intent.desired_slot = sword_slot;
                "closing distance with left strafe".into()
            }
            TacticalAction::ApproachStrafeRight => {
                intent.move_w = true;
                intent.move_d = true;
                intent.sprint = true;
                intent.desired_slot = sword_slot;
                "closing distance with right strafe".into()
            }
            TacticalAction::WTapCombo => {
                intent.desired_slot = sword_slot;
                let target_cps = if obs.ruleset == CombatRuleset::Era1_8 { 10.0 } else { 2.2 };
                intent.target_cps = target_cps;
                let swing_ready = obs.ruleset == CombatRuleset::Era1_8
                    || obs.player.swing_cooldown_progress >= 0.92;
                let hit_ok = swing_ready && can_legit_melee(guard, target_cps);
                intent.want_lmb = hit_ok;
                if hit_ok && obs.primary_target.as_ref().map_or(false, |t| t.hurt_time_ticks == 0) {
                    // Brief W release (~50-90ms = 2-4 ticks) after landing hit to reset sprint KB
                    self.w_tap_release_ticks = self.rng.gen_range(2..=4);
                    sprint_reset_active = true;
                }
                intent.move_w = self.w_tap_release_ticks == 0;
                intent.sprint = intent.move_w;
                intent.move_a = self.strafe_dir_left;
                intent.move_d = !self.strafe_dir_left;
                format!("W-tap sprint reset (release_ticks={})", self.w_tap_release_ticks)
            }
            TacticalAction::STapSpacing => {
                intent.desired_slot = sword_slot;
                let too_close = obs
                    .primary_target
                    .as_ref()
                    .map_or(false, |t| t.distance < knowledge.rules().spacing.strafe_switch_distance);
                intent.move_s = too_close;
                intent.move_w = !too_close;
                intent.sprint = !too_close;
                let target_cps = if obs.ruleset == CombatRuleset::Era1_8 { 9.5 } else { 2.0 };
                intent.target_cps = target_cps;
                intent.want_lmb = can_legit_melee(guard, target_cps);
                sprint_reset_active = too_close;
                "S-tap spacing control at edge of 3.0m reach".into()
            }
            TacticalAction::CounterStrafe => {
                intent.desired_slot = sword_slot;
                intent.move_w = true;
                intent.sprint = true;
                // Counter opponent lateral velocity
                let opp_vx = obs.primary_target.as_ref().map_or(0.0, |t| t.velocity.x);
                if opp_vx >= 0.0 {
                    intent.move_a = true;
                } else {
                    intent.move_d = true;
                }
                let target_cps = if obs.ruleset == CombatRuleset::Era1_8 { 9.8 } else { 2.0 };
                intent.target_cps = target_cps;
                intent.want_lmb = can_legit_melee(guard, target_cps);
                "counter-strafing opponent lateral velocity".into()
            }
            TacticalAction::JumpResetKb => {
                intent.desired_slot = sword_slot;
                intent.move_w = true;
                intent.sprint = true;
                // Natural human timed jump on hurt reaction tick (~55% chance on hurt ticks 7..=8, never robotic 100%)
                let hurt_window = obs.player.hurt_time_ticks == 7 || obs.player.hurt_time_ticks == 8;
                intent.jump = obs.player.on_ground && hurt_window && self.rng.gen_bool(0.55);
                "humanized jump-reset attempt on knockback tick".into()
            }
            TacticalAction::CooldownSyncHit => {
                intent.desired_slot = sword_slot;
                intent.move_w = true;
                intent.sprint = true;
                intent.target_cps = 1.7;
                intent.want_lmb =
                    obs.player.swing_cooldown_progress >= 0.92 && can_legit_melee(guard, 1.7);
                format!(
                    "1.9+ swing cooldown sync (progress={:.2})",
                    obs.player.swing_cooldown_progress
                )
            }
            TacticalAction::SprintCrit => {
                intent.desired_slot = sword_slot;
                intent.move_w = true;
                intent.jump = obs.player.on_ground;
                // Swing only on downward arc (vy < -0.05) with full cooldown for legitimate crit
                let falling_crit = !obs.player.on_ground && obs.player.velocity.y < -0.05;
                intent.sprint = !falling_crit;
                intent.target_cps = 1.8;
                intent.want_lmb = falling_crit
                    && obs.player.swing_cooldown_progress >= 0.90
                    && can_legit_melee(guard, 1.8);
                "sprint-crit jump arc timed with full cooldown".into()
            }
            TacticalAction::ShieldBreakAxe => {
                let axe_slot = obs.player.find_item_slot(ItemKind::Axe).or(sword_slot);
                intent.desired_slot = axe_slot;
                intent.move_w = true;
                intent.sprint = true;
                intent.target_cps = 1.5;
                intent.want_lmb = can_legit_melee(guard, 1.5);
                self.axe_swap_cooldown = 12;
                "shield-disable axe swap to break opponent block".into()
            }
            TacticalAction::RodProjectileCombo => {
                let rod_slot = obs.player.find_item_slot(ItemKind::FishingRod);
                if let Some(slot) = rod_slot {
                    intent.desired_slot = Some(slot);
                    intent.move_w = true;
                    intent.want_rmb = true;
                    "rod/projectile combo cast to stall opponent momentum".into()
                } else {
                    intent.desired_slot = sword_slot;
                    intent.move_w = true;
                    "rod unavailable, advancing with sword".into()
                }
            }
            TacticalAction::EatGoldenApple => {
                intent.desired_slot = obs.player.find_item_slot(ItemKind::GoldenApple);
                intent.move_s = true;
                intent.want_rmb = true;
                format!("healing with golden apple (hp={:.1})", obs.player.hp)
            }
            TacticalAction::SplashHealPotion => {
                intent.desired_slot = obs.player.find_item_slot(ItemKind::SplashHeal);
                intent.target_pitch_deg = Some(84.0); // Look at own feet legitimately
                intent.want_rmb = true;
                format!("throwing splash healing potion at feet (hp={:.1})", obs.player.hp)
            }
            TacticalAction::EnderPearlEscape => {
                intent.desired_slot = obs.player.find_item_slot(ItemKind::EnderPearl);
                intent.target_yaw_deg = Some(crate::perception::wrap_angle_deg(obs.player.yaw_deg + 140.0));
                intent.target_pitch_deg = Some(-22.0);
                intent.want_rmb = true;
                format!("ender pearl escape at critical hp={:.1}", obs.player.hp)
            }
            TacticalAction::CrystalSafetyCover => {
                intent.desired_slot = obs.player.find_item_slot(ItemKind::Blocks);
                intent.move_s = true;
                intent.sneak = true;
                intent.target_pitch_deg = Some(62.0);
                intent.want_rmb = true;
                "crystal/anchor blast safety: stepping back & placing feet cover block".into()
            }
            TacticalAction::SpeedBridge => {
                if let Some((b_intent, b_note)) =
                    self.bridge.compute_intent(&obs.player, voxels, obs.player.yaw_deg)
                {
                    intent = b_intent;
                    b_note
                } else {
                    "no blocks available for speed-bridge".into()
                }
            }
            TacticalAction::HoldDefend => {
                intent.desired_slot = obs.player.find_item_slot(ItemKind::Shield).or(sword_slot);
                intent.move_a = self.strafe_dir_left;
                intent.move_d = !self.strafe_dir_left;
                intent.want_rmb = obs.player.find_item_slot(ItemKind::Shield).is_some();
                "holding defensive spacing with shield".into()
            }
        };

        (intent, sprint_reset_active, detail)
    }
}

fn sample_categorical(probs: &[f32; ACTION_DIM], rng: &mut StdRng) -> usize {
    let r: f32 = rng.gen();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i;
        }
    }
    ACTION_DIM - 1
}

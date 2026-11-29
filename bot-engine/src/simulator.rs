//! Realistic 3D headless Minecraft PvP & survival arena simulator.
//!
//! Strictly consumes ONLY discrete `MotorEvent`s emitted by `HumanMotorController`
//! to drive the bot's own player physics (`W/A/S/D/Space/Shift/Ctrl`, `MouseDelta`,
//! `MouseClick`, `HotbarSelect`), enforcing vanilla 3.0-block reach, 1.8 vs 1.9+
//! combat cooldowns & crits, shield-disable on axe hit, crystal blast hazards,
//! natural healing, and MLG water-bucket clutch physics.

use crate::legitimacy::MAX_LEGIT_REACH_BLOCKS;
use crate::motor::{KeyCode, MotorEvent, MouseButton};
use crate::perception::{
    look_angles, look_vector, wrap_angle_deg, EntityKind, ItemKind, OwnPlayerState, SceneEntity,
    Vec3, VisibleVoxelMap,
};
use crate::replay::RewardSignals;
use mc_bot_protocol::CombatRuleset;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const ARENA_HALF_EXTENT: i32 = 12; // 24x24 solid floor: x, z in [-12, 11]
pub const ARENA_FLOOR_Y: i32 = 63;
pub const ARENA_STAND_Y: f32 = 64.0;
const GRAVITY_M_S2: f32 = 32.0;
const JUMP_VEL_M_S: f32 = 8.4;

#[derive(Debug, Clone)]
pub struct ArenaConfig {
    pub ruleset: CombatRuleset,
    pub with_pillars: bool,
    pub enable_crystal_hazards: bool,
    pub enable_mlg_events: bool,
    pub opponent_tag: String,
    pub seed: u64,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            ruleset: CombatRuleset::Era1_9Plus,
            with_pillars: false,
            enable_crystal_hazards: true,
            enable_mlg_events: false,
            opponent_tag: "duelist-bot".to_string(),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OpponentState {
    pub id: String,
    pub tag: String,
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw_deg: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub hurt_time_ticks: u8,
    pub shield_active: bool,
    pub shield_cooldown_ticks: u16,
    pub holding_axe: bool,
    pub attack_cooldown_ticks: u16,
    pub on_ground: bool,
    pub strafe_dir: f32,
    pub shield_hold_ticks: u16,
}

#[derive(Debug, Clone)]
pub struct CrystalHazard {
    pub id: String,
    pub position: Vec3,
    pub fuse_ticks: u16,
}

pub struct HeadlessArenaSim {
    pub config: ArenaConfig,
    pub ruleset: CombatRuleset,
    pub voxels: VisibleVoxelMap,
    pub player: OwnPlayerState,
    pub opponent: OpponentState,
    pub crystals: Vec<CrystalHazard>,
    pub placed_water: Option<(i32, i32, i32)>,
    pub tick: u64,
    pub episode_ticks: u64,
    pub kills: u32,
    pub deaths: u32,
    pub wins: u32,
    pub losses: u32,
    pub swings_total: u64,
    pub hits_landed: u64,
    pub combo_streak: u32,
    held_keys: [bool; 7],
    gapple_cooldown_ticks: u16,
    splash_cooldown_ticks: u16,
    pearl_cooldown_ticks: u16,
    recent_hit_tick: Option<u64>,
    sprint_reset_rewarded_for_hit: bool,
    crystal_counter: u64,
    rng: StdRng,
}

impl HeadlessArenaSim {
    pub fn new(config: ArenaConfig) -> Self {
        let mut voxels = VisibleVoxelMap::new();
        voxels.fill_floor(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT - 1, ARENA_FLOOR_Y, -ARENA_HALF_EXTENT, ARENA_HALF_EXTENT - 1);
        if config.with_pillars {
            for dy in 64..=66 {
                voxels.set_solid(4, dy, 0);
                voxels.set_solid(-4, dy, 0);
                voxels.set_solid(0, dy, 5);
                voxels.set_solid(0, dy, -5);
            }
        }

        let rng = StdRng::seed_from_u64(config.seed);
        let ruleset = config.ruleset;
        let mut sim = Self {
            config: config.clone(),
            ruleset,
            voxels,
            player: OwnPlayerState::default(),
            opponent: OpponentState {
                id: "opponent-1".to_string(),
                tag: config.opponent_tag,
                position: Vec3::new(0.0, ARENA_STAND_Y, 4.2),
                velocity: Vec3::ZERO,
                yaw_deg: 180.0,
                hp: 20.0,
                max_hp: 20.0,
                hurt_time_ticks: 0,
                shield_active: false,
                shield_cooldown_ticks: 0,
                holding_axe: false,
                attack_cooldown_ticks: 20,
                on_ground: true,
                strafe_dir: 1.0,
                shield_hold_ticks: 0,
            },
            crystals: Vec::new(),
            placed_water: None,
            tick: 0,
            episode_ticks: 0,
            kills: 0,
            deaths: 0,
            wins: 0,
            losses: 0,
            swings_total: 0,
            hits_landed: 0,
            combo_streak: 0,
            held_keys: [false; 7],
            gapple_cooldown_ticks: 0,
            splash_cooldown_ticks: 0,
            pearl_cooldown_ticks: 0,
            recent_hit_tick: None,
            sprint_reset_rewarded_for_hit: false,
            crystal_counter: 0,
            rng,
        };
        sim.reset_episode();
        sim
    }

    pub fn reset_episode(&mut self) {
        self.player = OwnPlayerState::default();
        self.player.position = Vec3::new(0.0, ARENA_STAND_Y, -2.5);
        self.player.yaw_deg = 0.0; // Facing +Z toward opponent
        self.player.pitch_deg = 0.0;

        self.opponent.position = Vec3::new(0.0, ARENA_STAND_Y, 2.5);
        self.opponent.velocity = Vec3::ZERO;
        self.opponent.yaw_deg = 180.0;
        self.opponent.hp = self.opponent.max_hp;
        self.opponent.hurt_time_ticks = 0;
        self.opponent.shield_active = false;
        self.opponent.shield_cooldown_ticks = 0;
        self.opponent.attack_cooldown_ticks = 18;
        self.opponent.on_ground = true;
        self.opponent.shield_hold_ticks = 0;

        self.crystals.clear();
        self.placed_water = None;
        self.episode_ticks = 0;
        self.combo_streak = 0;
        self.held_keys = [false; 7];
        self.gapple_cooldown_ticks = 0;
        self.splash_cooldown_ticks = 0;
        self.pearl_cooldown_ticks = 0;
        self.recent_hit_tick = None;
        self.sprint_reset_rewarded_for_hit = false;
    }

    /// Places the player into a controlled drop height to test or drill MLG water clutches.
    pub fn trigger_mlg_drop(&mut self, height_blocks: f32) {
        let h = height_blocks.clamp(4.5, 24.0);
        self.player.position = Vec3::new(self.player.position.x, ARENA_STAND_Y + h, self.player.position.z);
        self.player.velocity = Vec3::new(0.0, -4.0, 0.0);
        self.player.on_ground = false;
        self.player.fall_distance = 4.0;
        self.placed_water = None;
    }

    pub fn raw_entities(&self) -> Vec<SceneEntity> {
        let mut out = Vec::with_capacity(1 + self.crystals.len());
        out.push(SceneEntity {
            id: self.opponent.id.clone(),
            tag: self.opponent.tag.clone(),
            kind: EntityKind::Player,
            position: self.opponent.position,
            velocity: self.opponent.velocity,
            holding_shield: self.opponent.shield_active,
            holding_axe: self.opponent.holding_axe,
            hurt_time_ticks: self.opponent.hurt_time_ticks,
            armor_bar_estimate: 15.0,
        });
        for c in &self.crystals {
            out.push(SceneEntity {
                id: c.id.clone(),
                tag: "end_crystal".to_string(),
                kind: EntityKind::EndCrystal,
                position: c.position,
                velocity: Vec3::ZERO,
                holding_shield: false,
                holding_axe: false,
                hurt_time_ticks: 0,
                armor_bar_estimate: 0.0,
            });
        }
        out
    }

    pub fn hit_accuracy_pct(&self) -> f32 {
        if self.swings_total == 0 {
            0.0
        } else {
            ((self.hits_landed as f32 / self.swings_total as f32) * 100.0).min(100.0)
        }
    }

    pub fn kd_ratio(&self) -> f32 {
        self.kills as f32 / (self.deaths.max(1) as f32)
    }

    pub fn win_rate_pct(&self) -> f32 {
        let total = self.wins + self.losses;
        if total == 0 {
            0.0
        } else {
            (self.wins as f32 / total as f32) * 100.0
        }
    }

    /// Applies ONLY discrete `MotorEvent`s from `HumanMotorController`, advances world physics
    /// and opponent sparring AI by `dt_ms`, and returns `(RewardSignals, done)`.
    pub fn step(&mut self, events: &[MotorEvent], dt_ms: u64) -> (RewardSignals, bool) {
        self.tick += 1;
        self.episode_ticks += 1;
        let dt_s = (dt_ms as f32 / 1000.0).clamp(0.005, 0.1);
        let mut signals = RewardSignals::default();
        let mut done = false;

        // Tick down player & opponent cooldowns
        self.player.hurt_time_ticks = self.player.hurt_time_ticks.saturating_sub(1);
        self.player.shield_cooldown_ticks = self.player.shield_cooldown_ticks.saturating_sub(1);
        self.gapple_cooldown_ticks = self.gapple_cooldown_ticks.saturating_sub(1);
        self.splash_cooldown_ticks = self.splash_cooldown_ticks.saturating_sub(1);
        self.pearl_cooldown_ticks = self.pearl_cooldown_ticks.saturating_sub(1);
        self.opponent.hurt_time_ticks = self.opponent.hurt_time_ticks.saturating_sub(1);
        self.opponent.shield_cooldown_ticks = self.opponent.shield_cooldown_ticks.saturating_sub(1);
        self.opponent.attack_cooldown_ticks = self.opponent.attack_cooldown_ticks.saturating_sub(1);

        // 1.9+ attack swing cooldown recovery (~0.625s for sword)
        self.player.swing_cooldown_progress =
            (self.player.swing_cooldown_progress + dt_s / 0.625).min(1.0);

        // 1. Process discrete MotorEvents
        for ev in events {
            match ev {
                MotorEvent::KeyState { key, pressed } => {
                    let idx = key_index(*key);
                    let was_w = self.held_keys[key_index(KeyCode::W)];
                    self.held_keys[idx] = *pressed;
                    if *key == KeyCode::W && was_w && !pressed {
                        // Detect legitimate W-tap sprint reset shortly after landing a hit
                        if let Some(ht) = self.recent_hit_tick {
                            if self.tick.saturating_sub(ht) <= 6 && !self.sprint_reset_rewarded_for_hit {
                                signals.sprint_reset_executed = true;
                                self.sprint_reset_rewarded_for_hit = true;
                            }
                        }
                    }
                }
                MotorEvent::HotbarSelect { slot } => {
                    self.player.active_slot = (*slot).clamp(1, 9);
                    if self.player.active_item() != ItemKind::Shield {
                        self.player.shield_active = false;
                    }
                }
                MotorEvent::MouseDelta {
                    dyaw_deg,
                    dpitch_deg,
                } => {
                    self.player.yaw_deg = wrap_angle_deg(self.player.yaw_deg + *dyaw_deg);
                    self.player.pitch_deg = (self.player.pitch_deg + *dpitch_deg).clamp(-89.9, 89.9);
                }
                MotorEvent::MouseClick { button, .. } => match button {
                    MouseButton::Left => {
                        self.handle_left_click(&mut signals, &mut done);
                    }
                    MouseButton::Right => {
                        self.handle_right_click(&mut signals);
                    }
                },
                MotorEvent::ChatCommand { .. } | MotorEvent::ChatMessage { .. } => {}
            }
        }

        // Derive sprint/sneak flags strictly from held discrete keys
        self.player.sneaking = self.held_keys[key_index(KeyCode::Shift)];
        self.player.sprinting = self.held_keys[key_index(KeyCode::W)]
            && !self.player.sneaking
            && !self.player.shield_active
            && (self.held_keys[key_index(KeyCode::Ctrl)] || self.player.sprinting);

        // 2. Integrate player physics
        self.step_player_physics(dt_s, &mut signals, &mut done);

        // 3. Step sparring opponent AI & physics
        self.step_opponent(dt_s, &mut signals, &mut done);

        // 4. Crystal hazard spawn & detonation
        self.step_crystals(&mut signals, &mut done);

        // Optional MLG drill event
        if self.config.enable_mlg_events && self.episode_ticks > 0 && self.episode_ticks % 220 == 0 && self.player.on_ground {
            self.trigger_mlg_drop(10.0);
        }

        // Spacing reward signal
        let opp_dist = self.player.eye_position().distance(Vec3::new(
            self.opponent.position.x,
            self.opponent.position.y + 1.0,
            self.opponent.position.z,
        ));
        if (2.1..=3.05).contains(&opp_dist) {
            signals.optimal_spacing = true;
        }

        // Episode timeout guard
        if self.episode_ticks >= 600 {
            done = true;
        }

        (signals, done)
    }

    fn handle_left_click(&mut self, signals: &mut RewardSignals, done: &mut bool) {
        self.swings_total += 1;
        let cooldown = self.player.swing_cooldown_progress;
        if self.ruleset == CombatRuleset::Era1_9Plus {
            self.player.swing_cooldown_progress = 0.0;
        }

        let eye = self.player.eye_position();
        let opp_center = Vec3::new(
            self.opponent.position.x,
            self.opponent.position.y + 1.0,
            self.opponent.position.z,
        );
        let dist = eye.distance(opp_center);
        // Strictly enforce vanilla 3.0-block survival reach and LOS
        if dist > MAX_LEGIT_REACH_BLOCKS + 1e-4 {
            return;
        }
        if !self.voxels.has_line_of_sight(eye, opp_center) {
            return;
        }
        let look = look_vector(self.player.yaw_deg, self.player.pitch_deg);
        let to_opp = opp_center.sub(eye).normalize();
        let ang_err = look.dot(to_opp).clamp(-1.0, 1.0).acos().to_degrees();
        if ang_err > 22.0 {
            return;
        }
        if self.opponent.hurt_time_ticks > 2 {
            return;
        }

        let held = self.player.active_item();
        let base_dmg = match (self.ruleset, held) {
            (CombatRuleset::Era1_8, ItemKind::Sword) => 7.0,
            (CombatRuleset::Era1_8, ItemKind::Axe) => 6.0,
            (CombatRuleset::Era1_9Plus, ItemKind::Sword) => 7.0,
            (CombatRuleset::Era1_9Plus, ItemKind::Axe) => 9.0,
            _ => 2.0,
        };

        let mut mult = match self.ruleset {
            CombatRuleset::Era1_8 => 1.0,
            CombatRuleset::Era1_9Plus => 0.2 + 0.8 * cooldown * cooldown,
        };

        let is_crit = !self.player.on_ground
            && self.player.velocity.y < -0.05
            && (self.ruleset == CombatRuleset::Era1_8 || cooldown >= 0.90);
        if is_crit {
            mult *= 1.5;
        }

        // 1.9+ Shield blocking & Axe disable
        if self.ruleset == CombatRuleset::Era1_9Plus && self.opponent.shield_active {
            if held == ItemKind::Axe {
                self.opponent.shield_active = false;
                self.opponent.shield_cooldown_ticks = 100;
                self.opponent.shield_hold_ticks = 0;
                signals.shield_disabled = true;
                self.hits_landed += 1;
                // Vanilla axe disables shield cleanly; apply small stun knockback
                self.apply_knockback_to_opponent(0.22);
                return;
            } else {
                // Blocked by shield: 0 damage, tiny pushback
                self.apply_knockback_to_opponent(0.12);
                return;
            }
        }

        let damage = base_dmg * mult;
        self.opponent.hp = (self.opponent.hp - damage).max(0.0);
        self.opponent.hurt_time_ticks = 10;
        self.hits_landed += 1;
        self.combo_streak += 1;
        self.recent_hit_tick = Some(self.tick);
        self.sprint_reset_rewarded_for_hit = false;

        signals.dealt_hit = true;
        signals.dealt_crit = is_crit;
        signals.combo_streak = self.combo_streak;

        let kb_horiz = if self.player.sprinting { 6.2 } else { 4.2 };
        self.apply_knockback_to_opponent(kb_horiz);

        if self.opponent.hp <= 0.0 {
            self.kills += 1;
            self.wins += 1;
            signals.killed_opponent = true;
            signals.won_match = true;
            *done = true;
        }
    }

    fn apply_knockback_to_opponent(&mut self, horiz_speed: f32) {
        let mut dir = self.opponent.position.sub(self.player.position);
        dir.y = 0.0;
        let n = dir.normalize();
        self.opponent.velocity.x = n.x * horiz_speed;
        self.opponent.velocity.z = n.z * horiz_speed;
        self.opponent.velocity.y = 4.6;
        self.opponent.on_ground = false;
    }

    fn handle_right_click(&mut self, signals: &mut RewardSignals) {
        let active_slot = self.player.active_slot;
        let item = self.player.active_item();
        match item {
            ItemKind::GoldenApple => {
                if self.gapple_cooldown_ticks == 0 && self.consume_slot(active_slot) {
                    self.player.hp = (self.player.hp + 4.0).min(20.0);
                    self.player.absorption = 4.0;
                    self.gapple_cooldown_ticks = 30;
                }
            }
            ItemKind::SplashHeal => {
                if self.splash_cooldown_ticks == 0 && self.consume_slot(active_slot) {
                    self.player.hp = (self.player.hp + 8.0).min(20.0);
                    self.splash_cooldown_ticks = 20;
                }
            }
            ItemKind::EnderPearl => {
                if self.pearl_cooldown_ticks == 0 && self.consume_slot(active_slot) {
                    let dir = look_vector(self.player.yaw_deg, 0.0);
                    let nx = (self.player.position.x + dir.x * 6.0).clamp(-(ARENA_HALF_EXTENT as f32) + 1.0, (ARENA_HALF_EXTENT as f32) - 1.5);
                    let nz = (self.player.position.z + dir.z * 6.0).clamp(-(ARENA_HALF_EXTENT as f32) + 1.0, (ARENA_HALF_EXTENT as f32) - 1.5);
                    self.player.position.x = nx;
                    self.player.position.z = nz;
                    self.player.hp = (self.player.hp - 1.5).max(1.0);
                    self.pearl_cooldown_ticks = 45;
                }
            }
            ItemKind::WaterBucket => {
                let bx = self.player.position.x.floor() as i32;
                let bz = self.player.position.z.floor() as i32;
                if !self.player.on_ground && self.player.fall_distance >= 3.0 && self.player.position.y <= ARENA_STAND_Y + 3.2 {
                    self.placed_water = Some((bx, ARENA_STAND_Y as i32, bz));
                    signals.mlg_clutch_saved = true;
                } else if self.player.on_ground && self.placed_water.is_some() {
                    self.placed_water = None;
                }
            }
            ItemKind::Blocks => {
                if self.consume_slot(active_slot) {
                    // Place tactical cover block 1 block ahead at feet height
                    let fwd = look_vector(self.player.yaw_deg, 0.0);
                    let px = (self.player.position.x + fwd.x * 1.1).floor() as i32;
                    let pz = (self.player.position.z + fwd.z * 1.1).floor() as i32;
                    let py = self.player.position.y.floor() as i32;
                    if px.abs() < ARENA_HALF_EXTENT && pz.abs() < ARENA_HALF_EXTENT {
                        self.voxels.set_solid(px, py, pz);
                    }
                }
            }
            ItemKind::Shield => {
                if self.ruleset == CombatRuleset::Era1_9Plus && self.player.shield_cooldown_ticks == 0 {
                    self.player.shield_active = true;
                }
            }
            ItemKind::FishingRod => {
                let eye = self.player.eye_position();
                let opp_center = Vec3::new(
                    self.opponent.position.x,
                    self.opponent.position.y + 1.0,
                    self.opponent.position.z,
                );
                if eye.distance(opp_center) <= 8.0 && self.voxels.has_line_of_sight(eye, opp_center) {
                    self.opponent.velocity.x *= 0.2;
                    self.opponent.velocity.z *= 0.2;
                    self.opponent.velocity.y = self.opponent.velocity.y.max(2.6);
                    self.opponent.hurt_time_ticks = self.opponent.hurt_time_ticks.max(4);
                }
            }
            _ => {}
        }
    }

    fn consume_slot(&mut self, slot: u8) -> bool {
        if let Some(s) = self.player.hotbar.iter_mut().find(|h| h.slot == slot) {
            if s.count > 0 {
                s.count -= 1;
                return true;
            }
        }
        false
    }

    fn step_player_physics(&mut self, dt_s: f32, signals: &mut RewardSignals, done: &mut bool) {
        let yaw_rad = self.player.yaw_deg.to_radians();
        // Forward (+Z at yaw=0) and left (+X at yaw=0) matching `look_vector`
        let fwd_x = -yaw_rad.sin();
        let fwd_z = yaw_rad.cos();
        let left_x = yaw_rad.cos();
        let left_z = yaw_rad.sin();

        let mut move_fwd = 0.0f32;
        let mut move_left = 0.0f32;
        if self.held_keys[key_index(KeyCode::W)] {
            move_fwd += 1.0;
        }
        if self.held_keys[key_index(KeyCode::S)] {
            move_fwd -= 1.0;
        }
        if self.held_keys[key_index(KeyCode::A)] {
            move_left += 1.0;
        }
        if self.held_keys[key_index(KeyCode::D)] {
            move_left -= 1.0;
        }

        let speed = if self.player.shield_active {
            1.8
        } else if self.player.sneaking {
            1.3
        } else if self.player.sprinting {
            5.6
        } else {
            4.3
        };

        let wish_x = fwd_x * move_fwd + left_x * move_left;
        let wish_z = fwd_z * move_fwd + left_z * move_left;
        let wish_len = (wish_x * wish_x + wish_z * wish_z).sqrt();
        if wish_len > 1e-4 {
            let nx = wish_x / wish_len;
            let nz = wish_z / wish_len;
            self.player.velocity.x = nx * speed;
            self.player.velocity.z = nz * speed;
        } else if self.player.on_ground {
            self.player.velocity.x *= 0.45;
            self.player.velocity.z *= 0.45;
        }

        if self.held_keys[key_index(KeyCode::Space)] && self.player.on_ground {
            self.player.velocity.y = JUMP_VEL_M_S;
            self.player.on_ground = false;
        }

        if !self.player.on_ground {
            self.player.velocity.y -= GRAVITY_M_S2 * dt_s;
        }

        let prev_y = self.player.position.y;
        let was_on_ground = self.player.on_ground;

        let next_x = self.player.position.x + self.player.velocity.x * dt_s;
        let next_z = self.player.position.z + self.player.velocity.z * dt_s;
        let next_y = self.player.position.y + self.player.velocity.y * dt_s;

        // Horizontal collision against arena bounds and solid pillars
        let min_b = -(ARENA_HALF_EXTENT as f32) + 0.5;
        let max_b = (ARENA_HALF_EXTENT as f32) - 0.5;
        let clamped_x = next_x.clamp(min_b, max_b);
        let clamped_z = next_z.clamp(min_b, max_b);
        let py_foot = self.player.position.y.floor() as i32;
        if !self.voxels.is_solid(clamped_x.floor() as i32, py_foot, clamped_z.floor() as i32) {
            self.player.position.x = clamped_x;
            self.player.position.z = clamped_z;
        } else {
            self.player.velocity.x = 0.0;
            self.player.velocity.z = 0.0;
        }

        if next_y < prev_y {
            self.player.fall_distance += prev_y - next_y;
        }

        let bx = self.player.position.x.floor() as i32;
        let bz = self.player.position.z.floor() as i32;
        if next_y <= ARENA_STAND_Y && self.voxels.is_solid(bx, ARENA_FLOOR_Y, bz) {
            self.player.position.y = ARENA_STAND_Y;
            self.player.velocity.y = 0.0;
            self.player.on_ground = true;

            if !was_on_ground {
                let water_saved = self
                    .placed_water
                    .map_or(false, |(wx, _, wz)| (wx - bx).abs() <= 1 && (wz - bz).abs() <= 1);
                if water_saved {
                    signals.mlg_clutch_saved = true;
                } else if self.player.fall_distance > 3.5 {
                    let fall_dmg = (self.player.fall_distance - 3.0).floor().min(20.0);
                    self.damage_player(fall_dmg, signals, done);
                }
            }
            self.player.fall_distance = 0.0;
        } else {
            self.player.position.y = next_y;
            self.player.on_ground = false;
            if next_y < 48.0 {
                self.damage_player(20.0, signals, done);
            }
        }
    }

    fn step_opponent(&mut self, dt_s: f32, signals: &mut RewardSignals, done: &mut bool) {
        if *done {
            return;
        }
        let opp_eye = Vec3::new(
            self.opponent.position.x,
            self.opponent.position.y + 1.62,
            self.opponent.position.z,
        );
        let player_center = Vec3::new(
            self.player.position.x,
            self.player.position.y + 1.0,
            self.player.position.z,
        );
        let (yaw_to_p, _) = look_angles(opp_eye, player_center);
        self.opponent.yaw_deg = yaw_to_p;

        let to_p = player_center.sub(opp_eye);
        let horiz_dist = to_p.horizontal_len();

        // Occasional shield raising in 1.9+
        if self.ruleset == CombatRuleset::Era1_9Plus {
            if self.opponent.shield_hold_ticks > 0 {
                self.opponent.shield_hold_ticks -= 1;
                if self.opponent.shield_hold_ticks == 0 {
                    self.opponent.shield_active = false;
                }
            } else if self.opponent.shield_cooldown_ticks == 0
                && self.tick % 95 == 0
                && horiz_dist < 4.5
            {
                self.opponent.shield_active = true;
                self.opponent.shield_hold_ticks = 24;
            }
        } else {
            self.opponent.shield_active = false;
        }

        // Movement toward optimal spacing + natural strafe oscillation
        if self.tick % 35 == 0 {
            self.opponent.strafe_dir = -self.opponent.strafe_dir;
        }
        if self.opponent.on_ground {
            let dir_xz = if horiz_dist > 1e-3 {
                Vec3::new(to_p.x / horiz_dist, 0.0, to_p.z / horiz_dist)
            } else {
                Vec3::ZERO
            };
            let strafe_xz = Vec3::new(-dir_xz.z * self.opponent.strafe_dir, 0.0, dir_xz.x * self.opponent.strafe_dir);
            let approach = if horiz_dist > 2.75 {
                1.0
            } else if horiz_dist < 2.1 {
                -0.6
            } else {
                0.2
            };
            let move_speed = if self.opponent.shield_active { 1.6 } else { 3.6 };
            self.opponent.velocity.x = (dir_xz.x * approach + strafe_xz.x * 0.55) * move_speed;
            self.opponent.velocity.z = (dir_xz.z * approach + strafe_xz.z * 0.55) * move_speed;
        } else {
            self.opponent.velocity.y -= GRAVITY_M_S2 * dt_s;
        }

        let min_b = -(ARENA_HALF_EXTENT as f32) + 0.5;
        let max_b = (ARENA_HALF_EXTENT as f32) - 0.5;
        self.opponent.position.x = (self.opponent.position.x + self.opponent.velocity.x * dt_s).clamp(min_b, max_b);
        self.opponent.position.z = (self.opponent.position.z + self.opponent.velocity.z * dt_s).clamp(min_b, max_b);
        self.opponent.position.y += self.opponent.velocity.y * dt_s;
        if self.opponent.position.y <= ARENA_STAND_Y {
            self.opponent.position.y = ARENA_STAND_Y;
            self.opponent.velocity.y = 0.0;
            self.opponent.on_ground = true;
        }

        // Sparring attack against player when in vanilla 2.9m reach & LOS
        if !self.opponent.shield_active
            && self.opponent.attack_cooldown_ticks == 0
            && horiz_dist <= 2.9
            && self.voxels.has_line_of_sight(opp_eye, player_center)
            && self.player.hurt_time_ticks == 0
        {
            self.opponent.attack_cooldown_ticks = if self.ruleset == CombatRuleset::Era1_8 { 16 } else { 24 };
            let dmg = if self.player.shield_active && self.ruleset == CombatRuleset::Era1_9Plus {
                0.0
            } else {
                self.rng.gen_range(2.2..=3.8)
            };
            if dmg > 0.0 {
                self.damage_player(dmg, signals, done);
                // Knockback on player (slightly reduced if jump-resetting!)
                let kb = if !self.player.on_ground && self.player.velocity.y > 0.0 {
                    2.6
                } else {
                    4.2
                };
                let push = self.player.position.sub(self.opponent.position).normalize();
                self.player.velocity.x = push.x * kb;
                self.player.velocity.z = push.z * kb;
                if self.player.on_ground {
                    self.player.velocity.y = 4.0;
                    self.player.on_ground = false;
                }
            }
        }
    }

    fn step_crystals(&mut self, signals: &mut RewardSignals, done: &mut bool) {
        if !self.config.enable_crystal_hazards || *done {
            return;
        }
        if self.crystals.is_empty() && self.episode_ticks > 20 && self.episode_ticks % 160 == 0 {
            self.crystal_counter += 1;
            let fwd = look_vector(self.player.yaw_deg, 0.0);
            let cx = (self.player.position.x + fwd.x * 3.4)
                .clamp(-(ARENA_HALF_EXTENT as f32) + 1.0, (ARENA_HALF_EXTENT as f32) - 1.5);
            let cz = (self.player.position.z + fwd.z * 3.4)
                .clamp(-(ARENA_HALF_EXTENT as f32) + 1.0, (ARENA_HALF_EXTENT as f32) - 1.5);
            self.crystals.push(CrystalHazard {
                id: format!("crystal-{}", self.crystal_counter),
                position: Vec3::new(cx, ARENA_STAND_Y, cz),
                fuse_ticks: 35,
            });
        }

        let mut detonated = Vec::new();
        for c in &mut self.crystals {
            c.fuse_ticks = c.fuse_ticks.saturating_sub(1);
            if c.fuse_ticks == 0 {
                detonated.push(c.position);
            }
        }
        self.crystals.retain(|c| c.fuse_ticks > 0);

        for pos in detonated {
            let dist = self.player.position.distance(pos);
            if dist < 5.0 && !self.voxels.has_blast_feet_cover(self.player.position, pos) {
                let blast_dmg = (5.0 * (1.0 - dist / 5.5)).max(1.0);
                self.damage_player(blast_dmg, signals, done);
            }
        }
    }

    fn damage_player(&mut self, mut dmg: f32, signals: &mut RewardSignals, done: &mut bool) {
        if self.player.absorption > 0.0 {
            let absorbed = dmg.min(self.player.absorption);
            self.player.absorption -= absorbed;
            dmg -= absorbed;
        }
        if dmg > 0.0 {
            self.player.hp = (self.player.hp - dmg).max(0.0);
            self.player.hurt_time_ticks = 10;
            self.combo_streak = 0;
            signals.took_damage += dmg;
        }
        if self.player.hp <= 0.0 {
            self.deaths += 1;
            self.losses += 1;
            signals.died = true;
            signals.lost_match = true;
            *done = true;
        }
    }
}

fn key_index(k: KeyCode) -> usize {
    match k {
        KeyCode::W => 0,
        KeyCode::A => 1,
        KeyCode::S => 2,
        KeyCode::D => 3,
        KeyCode::Space => 4,
        KeyCode::Shift => 5,
        KeyCode::Ctrl => 6,
    }
}

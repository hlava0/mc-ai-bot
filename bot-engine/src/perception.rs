//! Legitimate client-side perception pipeline.
//!
//! Only exposes information a normal Minecraft client renders to a human player:
//! - Own player HUD/hotbar/cooldown/physics state
//! - Entities within standard FOV cone and unoccluded 3D voxel line-of-sight
//! - Local visible terrain blocks within normal render distance

use crate::legitimacy::{LegitimacyGuard, MAX_LEGIT_FOV_DEG};
use mc_bot_protocol::CombatRuleset;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const STATE_DIM: usize = 48;
pub const MAX_RENDER_DISTANCE_BLOCKS: f32 = 64.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn horizontal_len(self) -> f32 {
        (self.x * self.x + self.z * self.z).sqrt()
    }

    pub fn distance(self, other: Self) -> f32 {
        self.sub(other).len()
    }

    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            self.scale(1.0 / l)
        } else {
            Self::ZERO
        }
    }

    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ItemKind {
    Empty,
    Sword,
    Axe,
    FishingRod,
    Bow,
    GoldenApple,
    SplashHeal,
    EnderPearl,
    WaterBucket,
    Blocks,
    Shield,
    EndCrystal,
    RespawnAnchor,
}

impl ItemKind {
    pub fn as_tag(self) -> &'static str {
        match self {
            ItemKind::Empty => "empty",
            ItemKind::Sword => "sword",
            ItemKind::Axe => "axe",
            ItemKind::FishingRod => "fishing_rod",
            ItemKind::Bow => "bow",
            ItemKind::GoldenApple => "golden_apple",
            ItemKind::SplashHeal => "splash_heal",
            ItemKind::EnderPearl => "ender_pearl",
            ItemKind::WaterBucket => "water_bucket",
            ItemKind::Blocks => "blocks",
            ItemKind::Shield => "shield",
            ItemKind::EndCrystal => "end_crystal",
            ItemKind::RespawnAnchor => "respawn_anchor",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotbarSlot {
    pub slot: u8, // 1..=9
    pub item: ItemKind,
    pub count: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OwnPlayerState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw_deg: f32,   // Minecraft yaw: 0=+Z, -90=+X, 90=-X, 180=-Z
    pub pitch_deg: f32, // -90=up, +90=down
    pub on_ground: bool,
    pub sprinting: bool,
    pub sneaking: bool,
    pub hp: f32,
    pub absorption: f32,
    pub hunger: u8,
    pub swing_cooldown_progress: f32, // 0.0..=1.0 (1.9+ attack indicator)
    pub hurt_time_ticks: u8,
    pub fall_distance: f32,
    pub active_slot: u8, // 1..=9
    pub shield_active: bool,
    pub shield_cooldown_ticks: u16,
    pub hotbar: Vec<HotbarSlot>,
}

impl Default for OwnPlayerState {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 64.0, 0.0),
            velocity: Vec3::ZERO,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            on_ground: true,
            sprinting: false,
            sneaking: false,
            hp: 20.0,
            absorption: 0.0,
            hunger: 20,
            swing_cooldown_progress: 1.0,
            hurt_time_ticks: 0,
            fall_distance: 0.0,
            active_slot: 1,
            shield_active: false,
            shield_cooldown_ticks: 0,
            hotbar: vec![
                HotbarSlot { slot: 1, item: ItemKind::Sword, count: 1 },
                HotbarSlot { slot: 2, item: ItemKind::Axe, count: 1 },
                HotbarSlot { slot: 3, item: ItemKind::FishingRod, count: 1 },
                HotbarSlot { slot: 4, item: ItemKind::GoldenApple, count: 6 },
                HotbarSlot { slot: 5, item: ItemKind::SplashHeal, count: 4 },
                HotbarSlot { slot: 6, item: ItemKind::EnderPearl, count: 2 },
                HotbarSlot { slot: 7, item: ItemKind::WaterBucket, count: 1 },
                HotbarSlot { slot: 8, item: ItemKind::Blocks, count: 64 },
                HotbarSlot { slot: 9, item: ItemKind::Shield, count: 1 },
            ],
        }
    }
}

impl OwnPlayerState {
    pub fn eye_position(&self) -> Vec3 {
        let eye_h = if self.sneaking { 1.27 } else { 1.62 };
        Vec3::new(self.position.x, self.position.y + eye_h, self.position.z)
    }

    pub fn find_item_slot(&self, kind: ItemKind) -> Option<u8> {
        self.hotbar
            .iter()
            .find(|s| s.item == kind && s.count > 0)
            .map(|s| s.slot)
    }

    pub fn active_item(&self) -> ItemKind {
        self.hotbar
            .iter()
            .find(|s| s.slot == self.active_slot)
            .map(|s| s.item)
            .unwrap_or(ItemKind::Empty)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum EntityKind {
    Player,
    Projectile,
    EndCrystal,
    RespawnAnchor,
    Mob,
}

/// Raw entity in the rendered world before legitimate FOV & LOS filtering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneEntity {
    pub id: String,
    pub tag: String,
    pub kind: EntityKind,
    pub position: Vec3,
    pub velocity: Vec3,
    pub holding_shield: bool,
    pub holding_axe: bool,
    pub hurt_time_ticks: u8,
    pub armor_bar_estimate: f32, // Visible worn armor visually rendered on model
}

/// Entity proven visible within player FOV and unobstructed line-of-sight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisibleEntity {
    pub id: String,
    pub tag: String,
    pub kind: EntityKind,
    pub position: Vec3,
    pub velocity: Vec3,
    pub distance: f32,
    pub yaw_to_target: f32,
    pub pitch_to_target: f32,
    pub angular_error_deg: f32,
    pub in_crosshair: bool,
    pub holding_shield: bool,
    pub holding_axe: bool,
    pub hurt_time_ticks: u8,
}

/// Sparse voxel world representation of visibly loaded blocks.
#[derive(Debug, Clone, Default)]
pub struct VisibleVoxelMap {
    solid_blocks: HashSet<(i32, i32, i32)>,
    hazard_blocks: HashSet<(i32, i32, i32)>, // lava / fire / void edges
}

impl VisibleVoxelMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_solid(&mut self, x: i32, y: i32, z: i32) {
        self.solid_blocks.insert((x, y, z));
    }

    pub fn remove_solid(&mut self, x: i32, y: i32, z: i32) {
        self.solid_blocks.remove(&(x, y, z));
    }

    pub fn set_hazard(&mut self, x: i32, y: i32, z: i32) {
        self.hazard_blocks.insert((x, y, z));
    }

    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        self.solid_blocks.contains(&(x, y, z))
    }

    pub fn is_hazard(&self, x: i32, y: i32, z: i32) -> bool {
        self.hazard_blocks.contains(&(x, y, z))
    }

    pub fn fill_floor(&mut self, min_x: i32, max_x: i32, y: i32, min_z: i32, max_z: i32) {
        for x in min_x..=max_x {
            for z in min_z..=max_z {
                self.set_solid(x, y, z);
            }
        }
    }

    /// Strict 3D voxel raycast (stepped DDA) verifying unobstructed line-of-sight between eye and target.
    pub fn has_line_of_sight(&self, from: Vec3, to: Vec3) -> bool {
        let delta = to.sub(from);
        let dist = delta.len();
        if dist < 0.05 {
            return true;
        }
        let steps = (dist / 0.15).ceil() as usize;
        let inv = 1.0 / (steps as f32);
        for i in 1..steps {
            let t = i as f32 * inv;
            let p = from.add(delta.scale(t));
            let bx = p.x.floor() as i32;
            let by = p.y.floor() as i32;
            let bz = p.z.floor() as i32;
            if self.is_solid(bx, by, bz) {
                return false;
            }
        }
        true
    }

    /// Checks whether the player stands near an unprotected drop-off edge (for speed-bridging / fall safety).
    pub fn near_drop_edge(&self, pos: Vec3) -> bool {
        let bx = pos.x.floor() as i32;
        let by = pos.y.floor() as i32;
        let bz = pos.z.floor() as i32;
        let mut solid_below = 0;
        for dx in -1..=1 {
            for dz in -1..=1 {
                if self.is_solid(bx + dx, by - 1, bz + dz) {
                    solid_below += 1;
                }
            }
        }
        solid_below <= 5
    }

    /// Checks whether a solid cover block exists between feet and a crystal/anchor explosion center.
    pub fn has_blast_feet_cover(&self, feet: Vec3, blast_pos: Vec3) -> bool {
        let dir = blast_pos.sub(feet);
        let dist = dir.horizontal_len();
        if dist < 0.5 {
            return false;
        }
        let step = Vec3::new(dir.x / dist, 0.0, dir.z / dist);
        let check = feet.add(step.scale(0.9));
        self.is_solid(check.x.floor() as i32, feet.y.floor() as i32, check.z.floor() as i32)
    }
}

/// Computes Minecraft-convention look angles (yaw, pitch) from `from` to `to`.
pub fn look_angles(from: Vec3, to: Vec3) -> (f32, f32) {
    let dx = to.x - from.x;
    let dy = to.y - from.y;
    let dz = to.z - from.z;
    let horiz = (dx * dx + dz * dz).sqrt().max(1e-6);
    let yaw = (-dx).atan2(dz).to_degrees();
    let pitch = (-dy).atan2(horiz).to_degrees().clamp(-90.0, 90.0);
    (wrap_angle_deg(yaw), pitch)
}

pub fn wrap_angle_deg(mut deg: f32) -> f32 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg <= -180.0 {
        deg += 360.0;
    }
    deg
}

pub fn look_vector(yaw_deg: f32, pitch_deg: f32) -> Vec3 {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians();
    let cp = pitch.cos();
    Vec3::new(-yaw.sin() * cp, -pitch.sin(), yaw.cos() * cp).normalize()
}

/// Complete legitimate client-side observation for a single tick.
#[derive(Debug, Clone)]
pub struct LegitObservation {
    pub player: OwnPlayerState,
    pub visible_entities: Vec<VisibleEntity>,
    pub primary_target: Option<VisibleEntity>,
    pub nearest_crystal_dist: Option<f32>,
    pub crystal_feet_covered: bool,
    pub near_edge: bool,
    pub ruleset: CombatRuleset,
    pub encoded_state: [f32; STATE_DIM],
}

pub struct PerceptionPipeline {
    pub fov_deg: f32,
    pub max_render_distance: f32,
}

impl Default for PerceptionPipeline {
    fn default() -> Self {
        Self {
            fov_deg: MAX_LEGIT_FOV_DEG,
            max_render_distance: MAX_RENDER_DISTANCE_BLOCKS,
        }
    }
}

impl PerceptionPipeline {
    /// Filters raw world entities strictly by normal FOV cone, render distance, and voxel LOS,
    /// then produces the normalized 48-dim observation tensor conditioned on knowledge context.
    pub fn observe(
        &self,
        player: &OwnPlayerState,
        raw_entities: &[SceneEntity],
        voxels: &VisibleVoxelMap,
        ruleset: CombatRuleset,
        knowledge_summary: &[f32; 16],
        guard: &mut LegitimacyGuard,
    ) -> LegitObservation {
        let eye = player.eye_position();
        let look = look_vector(player.yaw_deg, player.pitch_deg);
        let mut visible = Vec::new();
        let mut nearest_crystal_dist: Option<f32> = None;
        let mut crystal_feet_covered = true;

        for ent in raw_entities {
            let target_center = Vec3::new(ent.position.x, ent.position.y + 1.0, ent.position.z);
            let dist = eye.distance(target_center);
            if dist > self.max_render_distance {
                continue;
            }
            let to_ent = target_center.sub(eye).normalize();
            let cos_ang = look.dot(to_ent).clamp(-1.0, 1.0);
            let ang_err = cos_ang.acos().to_degrees();
            let has_los = voxels.has_line_of_sight(eye, target_center);

            // Enforce strict FOV + LOS via LegitimacyGuard (zero ESP/wallhacks)
            let half_fov = self.fov_deg.min(MAX_LEGIT_FOV_DEG) * 0.5;
            if ang_err > half_fov || !has_los {
                continue;
            }
            // Audit visible target
            let _ = guard.check_target_visibility(ang_err, has_los);

            if matches!(ent.kind, EntityKind::EndCrystal | EntityKind::RespawnAnchor) {
                if nearest_crystal_dist.map_or(true, |d| dist < d) {
                    nearest_crystal_dist = Some(dist);
                    crystal_feet_covered = voxels.has_blast_feet_cover(player.position, ent.position);
                }
            }

            let (yaw_t, pitch_t) = look_angles(eye, target_center);
            visible.push(VisibleEntity {
                id: ent.id.clone(),
                tag: ent.tag.clone(),
                kind: ent.kind,
                position: ent.position,
                velocity: ent.velocity,
                distance: dist,
                yaw_to_target: yaw_t,
                pitch_to_target: pitch_t,
                angular_error_deg: ang_err,
                in_crosshair: ang_err <= 8.5 && dist <= 3.0,
                holding_shield: ent.holding_shield,
                holding_axe: ent.holding_axe,
                hurt_time_ticks: ent.hurt_time_ticks,
            });
        }

        visible.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(std::cmp::Ordering::Equal));
        let primary_target = visible
            .iter()
            .find(|e| matches!(e.kind, EntityKind::Player | EntityKind::Mob))
            .cloned();

        let near_edge = voxels.near_drop_edge(player.position);
        let encoded_state = encode_state_vector(
            player,
            primary_target.as_ref(),
            nearest_crystal_dist,
            crystal_feet_covered,
            near_edge,
            ruleset,
            knowledge_summary,
        );

        LegitObservation {
            player: player.clone(),
            visible_entities: visible,
            primary_target,
            nearest_crystal_dist,
            crystal_feet_covered,
            near_edge,
            ruleset,
            encoded_state,
        }
    }
}

fn encode_state_vector(
    p: &OwnPlayerState,
    target: Option<&VisibleEntity>,
    nearest_crystal_dist: Option<f32>,
    crystal_feet_covered: bool,
    near_edge: bool,
    ruleset: CombatRuleset,
    knowledge_summary: &[f32; 16],
) -> [f32; STATE_DIM] {
    let mut s = [0.0f32; STATE_DIM];
    // [0..16] Own player state
    s[0] = (p.hp / 20.0).clamp(0.0, 1.0);
    s[1] = (p.absorption / 16.0).clamp(0.0, 1.0);
    s[2] = (p.hunger as f32 / 20.0).clamp(0.0, 1.0);
    s[3] = p.swing_cooldown_progress.clamp(0.0, 1.0);
    s[4] = if p.on_ground { 1.0 } else { 0.0 };
    s[5] = if p.sprinting { 1.0 } else { 0.0 };
    s[6] = if p.sneaking { 1.0 } else { 0.0 };
    s[7] = (p.hurt_time_ticks as f32 / 10.0).clamp(0.0, 1.0);
    s[8] = (p.fall_distance / 10.0).clamp(0.0, 1.0);
    s[9] = p.velocity.x.clamp(-2.0, 2.0) * 0.5;
    s[10] = p.velocity.y.clamp(-2.0, 2.0) * 0.5;
    s[11] = p.velocity.z.clamp(-2.0, 2.0) * 0.5;
    s[12] = if p.shield_active { 1.0 } else { 0.0 };
    s[13] = if p.find_item_slot(ItemKind::GoldenApple).is_some() { 1.0 } else { 0.0 };
    s[14] = if p.find_item_slot(ItemKind::SplashHeal).is_some() { 1.0 } else { 0.0 };
    s[15] = if p.find_item_slot(ItemKind::WaterBucket).is_some() { 1.0 } else { 0.0 };

    // [16..32] Visible primary target & hazards
    if let Some(t) = target {
        s[16] = 1.0;
        s[17] = (t.distance / 16.0).clamp(0.0, 1.0);
        s[18] = (wrap_angle_deg(t.yaw_to_target - p.yaw_deg) / 90.0).clamp(-1.0, 1.0);
        s[19] = ((t.pitch_to_target - p.pitch_deg) / 90.0).clamp(-1.0, 1.0);
        s[20] = if t.in_crosshair { 1.0 } else { 0.0 };
        s[21] = if t.holding_shield { 1.0 } else { 0.0 };
        s[22] = if t.holding_axe { 1.0 } else { 0.0 };
        s[23] = (t.hurt_time_ticks as f32 / 10.0).clamp(0.0, 1.0);
        s[24] = t.velocity.x.clamp(-2.0, 2.0) * 0.5;
        s[25] = t.velocity.y.clamp(-2.0, 2.0) * 0.5;
        s[26] = t.velocity.z.clamp(-2.0, 2.0) * 0.5;
    }
    s[27] = nearest_crystal_dist.map(|d| 1.0 - (d / 10.0).clamp(0.0, 1.0)).unwrap_or(0.0);
    s[28] = if crystal_feet_covered { 1.0 } else { 0.0 };
    s[29] = if near_edge { 1.0 } else { 0.0 };
    s[30] = match ruleset {
        CombatRuleset::Era1_8 => 0.0,
        CombatRuleset::Era1_9Plus => 1.0,
    };
    s[31] = if p.find_item_slot(ItemKind::Axe).is_some() { 1.0 } else { 0.0 };

    // [32..48] Dynamic knowledge conditioning projection
    s[32..48].copy_from_slice(knowledge_summary);
    s
}

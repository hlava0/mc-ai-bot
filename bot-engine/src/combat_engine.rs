//! Unified Environmental & Blast-Geometry Perception, Utility-Scoring Decision Engine,
//! and 1.9+ Crystal / Respawn Anchor / Sword PvP Executor.

use crate::mc_client::{EntityTelemetry, McControlCommand, SelfCombatTelemetry};
use crate::motor::MotorIntent;
use crate::perception::{
    look_angles, wrap_angle_deg, EntityKind, OwnPlayerState, SceneEntity, Vec3,
};
use crate::world_sense::{
    analyze_inventory_with_meta, classify_mc_entity_type, is_block_solid, BlockKind, ChunkWorld,
    EntityCategory, InventoryLoadout,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Tunable configuration centralizing utility weights, blast tolerances, reach limits,
/// spacing targets, HP thresholds, and turn speeds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombatUtilityConfig {
    // Domain weights
    pub survival_weight: f32,
    pub blast_defense_weight: f32,
    pub blast_offense_weight: f32,
    pub melee_weight: f32,
    pub healing_weight: f32,
    pub positioning_weight: f32,

    // Blast geometry & risk tolerances
    pub self_preservation_weight: f32,
    pub min_net_blast_advantage: f32,
    pub max_acceptable_self_blast_damage: f32,
    pub crystal_danger_threshold: f32,
    pub lethal_damage_margin: f32,

    // Reach, spacing & terrain thresholds
    pub melee_reach: f32,
    pub melee_optimal_min: f32,
    pub melee_optimal_max: f32,
    pub interact_reach: f32,
    pub blast_optimal_min: f32,
    pub blast_optimal_max: f32,
    pub cliff_drop_threshold: f32,

    // Survival, cooldown & timing parameters
    pub totem_restock_hp: f32,
    pub gapple_hp: f32,
    pub splash_heal_hp: f32,
    pub pearl_escape_hp: f32,
    pub eat_hunger_threshold: u8,
    pub min_attack_cooldown: f32,
    pub max_turn_speed_deg_s: f32,
    pub w_tap_ticks: u8,
    pub hit_crystal_window_ticks: u64,
    pub double_pop_window_ticks: u64,
    pub sword_only_smp: bool,
}

impl Default for CombatUtilityConfig {
    fn default() -> Self {
        Self {
            survival_weight: 2.20,
            blast_defense_weight: 1.75,
            blast_offense_weight: 1.50,
            melee_weight: 1.30,
            healing_weight: 1.25,
            positioning_weight: 0.60,

            self_preservation_weight: 1.35,
            min_net_blast_advantage: 3.5,
            max_acceptable_self_blast_damage: 9.0,
            crystal_danger_threshold: 5.5,
            lethal_damage_margin: 2.0,

            melee_reach: 3.0,
            melee_optimal_min: 2.65,
            melee_optimal_max: 2.95,
            interact_reach: 4.5,
            blast_optimal_min: 3.5,
            blast_optimal_max: 4.5,
            cliff_drop_threshold: 3.0,

            totem_restock_hp: 16.0,
            gapple_hp: 13.5,
            splash_heal_hp: 11.5,
            pearl_escape_hp: 7.0,
            eat_hunger_threshold: 14,
            min_attack_cooldown: 0.90,
            max_turn_speed_deg_s: 540.0,
            w_tap_ticks: 2,
            hit_crystal_window_ticks: 18,
            double_pop_window_ticks: 26,
            sword_only_smp: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MovementProbe {
    pub wall_blocked: bool,
    pub ledge_jumpable: bool,
    pub drop_depth: f32,
    pub cliff_drop: bool,
    pub has_cobweb: bool,
    pub has_lava: bool,
    pub has_fire: bool,
    pub has_sweet_berry: bool,
    pub safety_score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct DirectionalProbes {
    pub forward: MovementProbe,
    pub backward: MovementProbe,
    pub left: MovementProbe,
    pub right: MovementProbe,
    pub cornered: bool,
}

#[derive(Debug, Clone)]
pub struct TargetHitboxLos {
    pub head_los: bool,
    pub torso_los: bool,
    pub feet_los: bool,
    pub any_los: bool,
    pub best_aim_point: Vec3,
}

impl Default for TargetHitboxLos {
    fn default() -> Self {
        Self {
            head_los: false,
            torso_los: false,
            feet_los: false,
            any_los: false,
            best_aim_point: Vec3::ZERO,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TargetTelemetry {
    pub entity_id: i32,
    pub tag: String,
    pub kind: EntityKind,
    pub pos: Vec3,
    pub vel: Vec3,
    pub dist: f32,
    pub on_ground: bool,
    pub airborne: bool,
    pub falling: bool,
    pub eye_look_vec: Vec3,
    pub mainhand_item: Option<i32>,
    pub offhand_item: Option<i32>,
    pub holding_shield: bool,
    pub holding_axe: bool,
    pub has_offhand_totem: bool,
    pub totem_pops: u32,
    pub ticks_since_totem_pop: u64,
    pub hurt_time_ticks: u8,
    pub armor_bar_estimate: f32,
    pub hitbox_los: TargetHitboxLos,
    pub in_cobweb: bool,
    pub feet_support_solid: bool,
    pub last_swing_tick: u64,
    pub shield_disabled_until_tick: u64,
    pub target_facing_us_angle_deg: f32,
    pub is_xp_mending: bool,
    pub is_eating_gapple: bool,
}

#[derive(Debug, Clone)]
pub struct EnemyPearlTrack {
    pub entity_id: i32,
    pub pos: Vec3,
    pub vel: Vec3,
    pub predicted_landing: Vec3,
    pub eta_ticks: f32,
    pub dist_to_self: f32,
}

#[derive(Debug, Clone)]
pub struct IncomingProjectile {
    pub entity_id: i32,
    pub kind_name: String,
    pub pos: Vec3,
    pub vel: Vec3,
    pub dist: f32,
    pub eta_ticks: f32,
    pub estimated_damage: f32,
}

#[derive(Debug, Clone)]
pub struct CrystalThreat {
    pub entity_id: i32,
    pub pos: Vec3,
    pub dist: f32,
    pub self_damage: f32,
    pub target_damage: f32,
    pub net_advantage: f32,
}

#[derive(Debug, Clone)]
pub struct AnchorCandidate {
    pub block_pos: [i32; 3],
    pub charges: u8,
    pub dist: f32,
    pub self_damage: f32,
    pub target_damage: f32,
    pub net_advantage: f32,
}

#[derive(Debug, Clone)]
pub struct BlastPlacement {
    pub place_pos: [i32; 3],
    pub support_pos: [i32; 3],
    pub face: u8,
    pub self_damage: f32,
    pub target_damage: f32,
    pub net_advantage: f32,
}

#[derive(Debug, Clone)]
pub struct EnvironmentState {
    pub tick: u64,
    pub player: OwnPlayerState,
    pub effective_hp: f32,
    pub loadout: InventoryLoadout,
    pub probes: DirectionalProbes,
    pub in_water: bool,
    pub in_lava: bool,
    pub in_fire: bool,
    pub in_cobweb: bool,
    pub in_sweet_berry: bool,
    pub fall_distance_below: f32,
    pub nearest_safe_escape: Option<Vec3>,
    pub primary_target: Option<TargetTelemetry>,
    pub nearby_hostile_count: usize,
    pub incoming_projectiles: Vec<IncomingProjectile>,
    pub active_crystals: Vec<CrystalThreat>,
    pub nearby_anchors: Vec<AnchorCandidate>,
    pub best_crystal_placement: Option<BlastPlacement>,
    pub best_obsidian_crystal_spot: Option<BlastPlacement>,
    pub best_anchor_placement: Option<BlastPlacement>,
    pub best_feet_cover_block: Option<([i32; 3], [i32; 3], u8, f32)>,
    pub max_incoming_blast_damage: f32,
    pub predicted_lethal_incoming_damage: f32,
    pub self_telemetry: SelfCombatTelemetry,
    pub enemy_pearls: Vec<EnemyPearlTrack>,
    pub in_enemy_crit_chain: bool,
    pub target_shield_disabled: bool,
}

impl EnvironmentState {
    /// Builds per-tick perception context (metadata-free convenience wrapper for tests).
    pub fn build(
        tick: u64,
        player: &OwnPlayerState,
        chunks: &ChunkWorld,
        entities: &HashMap<i32, SceneEntity>,
        entity_types: &HashMap<i32, i32>,
        entity_telemetry: &HashMap<i32, EntityTelemetry>,
        inventory: &HashMap<u16, (i32, i32)>,
        allowed_targets: &[SceneEntity],
        cfg: &CombatUtilityConfig,
    ) -> Self {
        Self::build_full(
            tick,
            player,
            chunks,
            entities,
            entity_types,
            entity_telemetry,
            inventory,
            allowed_targets,
            cfg,
            &SelfCombatTelemetry::default(),
        )
    }

    /// Builds per-tick terrain probes, hitbox LOS, crystal/anchor blast geometry, target/pearl telemetry, and live buff/durability state.
    #[allow(clippy::too_many_arguments)]
    pub fn build_full(
        tick: u64,
        player: &OwnPlayerState,
        chunks: &ChunkWorld,
        entities: &HashMap<i32, SceneEntity>,
        entity_types: &HashMap<i32, i32>,
        entity_telemetry: &HashMap<i32, EntityTelemetry>,
        inventory: &HashMap<u16, (i32, i32)>,
        allowed_targets: &[SceneEntity],
        cfg: &CombatUtilityConfig,
        self_telemetry: &SelfCombatTelemetry,
    ) -> Self {
        let loadout = analyze_inventory_with_meta(inventory, &self_telemetry.slot_meta);
        let effective_hp = (player.hp + player.absorption).max(0.0);

        let bx = player.position.x.floor() as i32;
        let by = player.position.y.floor() as i32;
        let bz = player.position.z.floor() as i32;
        let feet = chunks.get_block(bx, by, bz);
        let head = chunks.get_block(bx, by + 1, bz);

        let in_water = feet == BlockKind::Water || head == BlockKind::Water;
        let in_lava = feet == BlockKind::Lava || head == BlockKind::Lava;
        let in_fire = feet == BlockKind::Fire || head == BlockKind::Fire;
        let in_cobweb = feet == BlockKind::Cobweb || head == BlockKind::Cobweb;
        let in_sweet_berry = feet == BlockKind::SweetBerry || head == BlockKind::SweetBerry;

        let chunk_loaded = chunks.has_chunk(bx.div_euclid(16), bz.div_euclid(16));
        let mut fall_distance_below = 0.0f32;
        if chunk_loaded && !player.on_ground {
            for dy in 1..=24 {
                let b = chunks.get_block(bx, by - dy, bz);
                if is_block_solid(b) || b == BlockKind::Water || b == BlockKind::Cobweb {
                    fall_distance_below = (player.position.y - (by - dy + 1) as f32).max(0.0);
                    break;
                }
                if dy == 24 {
                    fall_distance_below = 24.0;
                }
            }
        }

        let nearest_safe_escape = if in_lava || in_fire || in_cobweb || in_sweet_berry {
            find_nearest_safe_escape(bx, by, bz, chunks)
        } else {
            None
        };

        // Select closest allowed combat target (preserving leader protection passed in allowed_targets)
        let mut primary_target = select_primary_target(
            tick,
            player,
            chunks,
            entities,
            entity_telemetry,
            allowed_targets,
        );

        let ref_yaw = primary_target
            .as_ref()
            .map(|t| look_angles(player.eye_position(), t.pos).0)
            .unwrap_or(player.yaw_deg);
        let probes = probe_directions(player.position, ref_yaw, chunks, cfg.cliff_drop_threshold);

        // Ensure hitbox LOS uses live eye position -> head/torso/feet
        if let Some(ref mut tgt) = primary_target {
            tgt.hitbox_los = compute_target_los(player.eye_position(), tgt.pos, chunks);
        }

        // Scan projectiles, airborne ender pearls & active crystals
        let mut incoming_projectiles = Vec::new();
        let mut enemy_pearls = Vec::new();
        let mut active_crystals = Vec::new();
        let mut nearby_hostile_count = 0usize;
        let eye = player.eye_position();
        let target_pos_opt = primary_target.as_ref().map(|t| t.pos);
        let target_armor = primary_target
            .as_ref()
            .map(|t| ((t.armor_bar_estimate / 5.0).round() as u8).clamp(0, 4))
            .unwrap_or(2);

        for (&eid, ent) in entities {
            let etype = entity_types.get(&eid).copied().unwrap_or(156);
            let (_, type_name, cat) = classify_mc_entity_type(etype);
            let dist = player.position.distance(ent.position);

            if matches!(
                cat,
                EntityCategory::Creeper | EntityCategory::HostileMelee | EntityCategory::HostileRanged
            ) && dist <= 18.0
            {
                nearby_hostile_count += 1;
            }

            if etype == 45 && dist <= 12.0 {
                let crystal_center = Vec3::new(ent.position.x, ent.position.y + 0.5, ent.position.z);
                let self_dmg = estimate_blast_damage(
                    crystal_center,
                    6.0,
                    player.position,
                    chunks,
                    loadout.armor_pieces,
                    None,
                );
                let tgt_dmg = target_pos_opt
                    .map(|tp| estimate_blast_damage(crystal_center, 6.0, tp, chunks, target_armor, None))
                    .unwrap_or(0.0);
                let net_adv = tgt_dmg - self_dmg * cfg.self_preservation_weight;
                if eye.distance(Vec3::new(ent.position.x, ent.position.y + 1.0, ent.position.z))
                    <= cfg.interact_reach
                    || self_dmg > 1.0
                {
                    active_crystals.push(CrystalThreat {
                        entity_id: eid,
                        pos: ent.position,
                        dist: eye.distance(Vec3::new(ent.position.x, ent.position.y + 1.0, ent.position.z)),
                        self_damage: self_dmg,
                        target_damage: tgt_dmg,
                        net_advantage: net_adv,
                    });
                }
            }

            let is_threat_proj = matches!(cat, EntityCategory::Projectile)
                || etype == 44 // ender_pearl
                || etype == 133; // primed tnt
            if is_threat_proj && dist <= 16.0 {
                let spd = ent.velocity.len();
                let to_bot = eye.sub(ent.position).normalize();
                if etype == 133 || (spd > 0.12 && ent.velocity.normalize().dot(to_bot) > 0.25) {
                    let eta_ticks = if spd > 0.05 { dist / spd } else { 40.0 };
                    let est_dmg = if etype == 133 {
                        estimate_blast_damage(
                            ent.position,
                            4.0,
                            player.position,
                            chunks,
                            loadout.armor_pieces,
                            None,
                        )
                    } else if etype == 6 || etype == 123 || etype == 136 {
                        7.0
                    } else {
                        2.0
                    };
                    incoming_projectiles.push(IncomingProjectile {
                        entity_id: eid,
                        kind_name: type_name.to_string(),
                        pos: ent.position,
                        vel: ent.velocity,
                        dist,
                        eta_ticks,
                        estimated_damage: est_dmg,
                    });
                }
            }
            if etype == 44 && dist <= 40.0 && ent.velocity.len() > 0.08 {
                let (pred_land, land_eta) = predict_pearl_landing(ent.position, ent.velocity, chunks);
                enemy_pearls.push(EnemyPearlTrack {
                    entity_id: eid,
                    pos: ent.position,
                    vel: ent.velocity,
                    predicted_landing: pred_land,
                    eta_ticks: land_eta,
                    dist_to_self: pred_land.distance(player.position),
                });
            }
        }
        active_crystals.sort_by(|a, b| {
            b.net_advantage
                .partial_cmp(&a.net_advantage)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        incoming_projectiles.sort_by(|a, b| {
            a.dist
                .partial_cmp(&b.dist)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Scan nearby obsidian/bedrock crystal bases, respawn anchors, and placement candidates
        let mut nearby_anchors = Vec::new();
        let mut best_crystal_placement: Option<BlastPlacement> = None;
        let mut best_obsidian_crystal_spot: Option<BlastPlacement> = None;
        let mut best_anchor_placement: Option<BlastPlacement> = None;

        let reach_r = cfg.interact_reach.ceil() as i32;
        let pbx = eye.x.floor() as i32;
        let pby = eye.y.floor() as i32;
        let pbz = eye.z.floor() as i32;

        for dx in -reach_r..=reach_r {
            for dy in -reach_r..=reach_r {
                for dz in -reach_r..=reach_r {
                    let wx = pbx + dx;
                    let wy = pby + dy;
                    let wz = pbz + dz;
                    let center = Vec3::new(wx as f32 + 0.5, wy as f32 + 0.5, wz as f32 + 0.5);
                    let d_eye = eye.distance(center);
                    if d_eye > cfg.interact_reach {
                        continue;
                    }
                    let kind = chunks.get_block(wx, wy, wz);

                    // Respawn anchor already placed
                    if let Some(charges) = kind.anchor_charges() {
                        let self_dmg = estimate_blast_damage(
                            center,
                            5.0,
                            player.position,
                            chunks,
                            loadout.armor_pieces,
                            None,
                        );
                        let tgt_dmg = target_pos_opt
                            .map(|tp| estimate_blast_damage(center, 5.0, tp, chunks, target_armor, None))
                            .unwrap_or(0.0);
                        nearby_anchors.push(AnchorCandidate {
                            block_pos: [wx, wy, wz],
                            charges,
                            dist: d_eye,
                            self_damage: self_dmg,
                            target_damage: tgt_dmg,
                            net_advantage: tgt_dmg - self_dmg * cfg.self_preservation_weight,
                        });
                    }

                    // Existing obsidian/bedrock -> check valid 1x1x2 crystal space above
                    if kind.is_crystal_base()
                        && chunks.get_block(wx, wy + 1, wz) == BlockKind::Air
                        && chunks.get_block(wx, wy + 2, wz) == BlockKind::Air
                        && !crystal_space_blocked_by_entity(wx, wy + 1, wz, entities, entity_types)
                    {
                        if let Some(tp) = target_pos_opt {
                            let c_exp = Vec3::new(wx as f32 + 0.5, wy as f32 + 1.0, wz as f32 + 0.5);
                            let self_dmg = estimate_blast_damage(
                                c_exp,
                                6.0,
                                player.position,
                                chunks,
                                loadout.armor_pieces,
                                None,
                            );
                            let tgt_dmg = estimate_blast_damage(c_exp, 6.0, tp, chunks, target_armor, None);
                            let net_adv = tgt_dmg - self_dmg * cfg.self_preservation_weight;
                            if self_dmg <= cfg.max_acceptable_self_blast_damage
                                && tgt_dmg >= 4.0
                                && best_crystal_placement
                                    .as_ref()
                                    .map_or(true, |b| net_adv > b.net_advantage)
                            {
                                best_crystal_placement = Some(BlastPlacement {
                                    place_pos: [wx, wy + 1, wz],
                                    support_pos: [wx, wy, wz],
                                    face: 1, // UP face of obsidian/bedrock
                                    self_damage: self_dmg,
                                    target_damage: tgt_dmg,
                                    net_advantage: net_adv,
                                });
                            }
                        }
                    }

                    // Air block candidate for placing obsidian (for hit-crystallizing) or respawn anchor
                    if let Some(tp) = target_pos_opt {
                        if kind == BlockKind::Air
                            && !block_intersects_entity(wx, wy, wz, player.position, entities)
                        {
                            if let Some((sup, face)) = find_solid_support(wx, wy, wz, chunks) {
                                let tgt_dist = Vec3::new(wx as f32 + 0.5, wy as f32 + 0.5, wz as f32 + 0.5).distance(tp);
                                if tgt_dist <= 4.5 {
                                    // Candidate Anchor placement at (wx, wy, wz)
                                    let anc_center = Vec3::new(wx as f32 + 0.5, wy as f32 + 0.5, wz as f32 + 0.5);
                                    let anc_self = estimate_blast_damage(
                                        anc_center,
                                        5.0,
                                        player.position,
                                        chunks,
                                        loadout.armor_pieces,
                                        Some([wx, wy, wz]),
                                    );
                                    let anc_tgt = estimate_blast_damage(
                                        anc_center,
                                        5.0,
                                        tp,
                                        chunks,
                                        target_armor,
                                        Some([wx, wy, wz]),
                                    );
                                    let anc_adv = anc_tgt - anc_self * cfg.self_preservation_weight;
                                    if anc_self <= cfg.max_acceptable_self_blast_damage
                                        && anc_tgt >= 4.5
                                        && best_anchor_placement
                                            .as_ref()
                                            .map_or(true, |b| anc_adv > b.net_advantage)
                                    {
                                        best_anchor_placement = Some(BlastPlacement {
                                            place_pos: [wx, wy, wz],
                                            support_pos: sup,
                                            face,
                                            self_damage: anc_self,
                                            target_damage: anc_tgt,
                                            net_advantage: anc_adv,
                                        });
                                    }

                                    // Candidate Obsidian + Crystal spot: requires 1x1x2 air above (wx, wy, wz)
                                    if chunks.get_block(wx, wy + 1, wz) == BlockKind::Air
                                        && chunks.get_block(wx, wy + 2, wz) == BlockKind::Air
                                        && !block_intersects_entity(wx, wy + 1, wz, player.position, entities)
                                    {
                                        let cry_center =
                                            Vec3::new(wx as f32 + 0.5, wy as f32 + 1.0, wz as f32 + 0.5);
                                        let cry_self = estimate_blast_damage(
                                            cry_center,
                                            6.0,
                                            player.position,
                                            chunks,
                                            loadout.armor_pieces,
                                            Some([wx, wy, wz]),
                                        );
                                        let cry_tgt = estimate_blast_damage(
                                            cry_center,
                                            6.0,
                                            tp,
                                            chunks,
                                            target_armor,
                                            Some([wx, wy, wz]),
                                        );
                                        let cry_adv = cry_tgt - cry_self * cfg.self_preservation_weight;
                                        if cry_self <= cfg.max_acceptable_self_blast_damage
                                            && cry_tgt >= 4.5
                                            && best_obsidian_crystal_spot
                                                .as_ref()
                                                .map_or(true, |b| cry_adv > b.net_advantage)
                                        {
                                            best_obsidian_crystal_spot = Some(BlastPlacement {
                                                place_pos: [wx, wy, wz],
                                                support_pos: sup,
                                                face,
                                                self_damage: cry_self,
                                                target_damage: cry_tgt,
                                                net_advantage: cry_adv,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        nearby_anchors.sort_by(|a, b| {
            b.net_advantage
                .partial_cmp(&a.net_advantage)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Highest incoming crystal / charged-anchor threat + best feet-cover block evaluation
        let max_crystal_threat = active_crystals
            .iter()
            .max_by(|a, b| a.self_damage.partial_cmp(&b.self_damage).unwrap_or(std::cmp::Ordering::Equal))
            .map(|c| (Vec3::new(c.pos.x, c.pos.y + 0.5, c.pos.z), 6.0f32, c.self_damage));
        let max_anchor_threat = nearby_anchors
            .iter()
            .filter(|a| a.charges > 0)
            .max_by(|a, b| a.self_damage.partial_cmp(&b.self_damage).unwrap_or(std::cmp::Ordering::Equal))
            .map(|a| {
                (
                    Vec3::new(
                        a.block_pos[0] as f32 + 0.5,
                        a.block_pos[1] as f32 + 0.5,
                        a.block_pos[2] as f32 + 0.5,
                    ),
                    5.0f32,
                    a.self_damage,
                )
            });

        let primary_blast_threat = match (max_crystal_threat, max_anchor_threat) {
            (Some(c), Some(a)) => Some(if c.2 >= a.2 { c } else { a }),
            (Some(c), None) => Some(c),
            (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        let max_incoming_blast_damage = primary_blast_threat.map_or(0.0, |t| t.2);
        let best_feet_cover_block = if let Some((blast_pos, power, base_self_dmg)) = primary_blast_threat {
            if base_self_dmg >= cfg.crystal_danger_threshold {
                find_best_feet_cover_block(
                    blast_pos,
                    power,
                    player.position,
                    chunks,
                    loadout.armor_pieces,
                    entities,
                    base_self_dmg,
                )
            } else {
                None
            }
        } else {
            None
        };

        let melee_threat_dmg = primary_target
            .as_ref()
            .filter(|t| t.dist <= 3.6)
            .map(|t| if t.holding_axe { 9.0 } else { 7.5 })
            .unwrap_or(0.0);
        let proj_dmg = incoming_projectiles
            .first()
            .map(|p| p.estimated_damage)
            .unwrap_or(0.0);
        let predicted_lethal_incoming_damage = max_incoming_blast_damage.max(melee_threat_dmg) + proj_dmg * 0.5;
        let in_enemy_crit_chain = self_telemetry.consecutive_hits_taken >= 2
            || (self_telemetry.consecutive_hits_taken >= 1
                && player.velocity.y > 0.08
                && primary_target.as_ref().map_or(false, |t| t.falling && t.dist <= 3.6));
        let target_shield_disabled = primary_target
            .as_ref()
            .map_or(false, |t| tick < t.shield_disabled_until_tick);

        Self {
            tick,
            player: player.clone(),
            effective_hp,
            loadout,
            probes,
            in_water,
            in_lava,
            in_fire,
            in_cobweb,
            in_sweet_berry,
            fall_distance_below,
            nearest_safe_escape,
            primary_target,
            nearby_hostile_count,
            incoming_projectiles,
            active_crystals,
            nearby_anchors,
            best_crystal_placement,
            best_obsidian_crystal_spot,
            best_anchor_placement,
            best_feet_cover_block,
            max_incoming_blast_damage,
            predicted_lethal_incoming_damage,
            self_telemetry: self_telemetry.clone(),
            enemy_pearls,
            in_enemy_crit_chain,
            target_shield_disabled,
        }
    }
}

/// Raycasts through chunks (0.18m step); optionally treats `extra_solid` as a solid cover block.
pub fn raycast_clear(
    from: Vec3,
    to: Vec3,
    chunks: &ChunkWorld,
    extra_solid: Option<[i32; 3]>,
) -> bool {
    let delta = to.sub(from);
    let dist = delta.len();
    if dist < 0.08 {
        return true;
    }
    let steps = ((dist / 0.18).ceil() as usize).max(2);
    let inv = 1.0 / (steps as f32);
    let origin_block = [
        from.x.floor() as i32,
        from.y.floor() as i32,
        from.z.floor() as i32,
    ];
    for i in 1..steps {
        let p = from.add(delta.scale(i as f32 * inv));
        let bx = p.x.floor() as i32;
        let by = p.y.floor() as i32;
        let bz = p.z.floor() as i32;
        if [bx, by, bz] == origin_block {
            continue;
        }
        if extra_solid == Some([bx, by, bz]) || chunks.is_solid(bx, by, bz) {
            return false;
        }
    }
    true
}

/// Vanilla Minecraft explosion ray-sampling exposure across the entity's AABB (3x5x3 sample grid).
pub fn compute_explosion_exposure(
    explosion_pos: Vec3,
    entity_pos: Vec3,
    chunks: &ChunkWorld,
    extra_solid: Option<[i32; 3]>,
) -> f32 {
    let min_x = entity_pos.x - 0.28;
    let min_y = entity_pos.y + 0.05;
    let min_z = entity_pos.z - 0.28;
    let dx = 0.28f32;
    let dy = 0.42f32;
    let dz = 0.28f32;

    let mut clear_rays = 0u32;
    let mut total_rays = 0u32;
    for ix in 0..3 {
        let sx = min_x + ix as f32 * dx;
        for iy in 0..5 {
            let sy = min_y + iy as f32 * dy;
            for iz in 0..3 {
                let sz = min_z + iz as f32 * dz;
                total_rays += 1;
                if raycast_clear(explosion_pos, Vec3::new(sx, sy, sz), chunks, extra_solid) {
                    clear_rays += 1;
                }
            }
        }
    }
    if total_rays == 0 {
        0.0
    } else {
        clear_rays as f32 / total_rays as f32
    }
}

/// Estimates blast damage using Minecraft's squared-impact curve, AABB ray exposure, and armor reduction.
pub fn estimate_blast_damage(
    explosion_pos: Vec3,
    power: f32,
    entity_pos: Vec3,
    chunks: &ChunkWorld,
    armor_pieces: u8,
    extra_solid: Option<[i32; 3]>,
) -> f32 {
    let double_radius = power * 2.0;
    let body_center = Vec3::new(entity_pos.x, entity_pos.y + 0.9, entity_pos.z);
    let dist = body_center.distance(explosion_pos);
    if dist >= double_radius {
        return 0.0;
    }
    let exposure = compute_explosion_exposure(explosion_pos, entity_pos, chunks, extra_solid);
    if exposure <= 1e-4 {
        return 0.0;
    }
    let impact = ((1.0 - dist / double_radius) * exposure).clamp(0.0, 1.0);
    let raw_damage = (impact * impact + impact) * 0.5 * 7.0 * double_radius + 1.0;
    let armor_mitigation = 1.0 - (armor_pieces.min(4) as f32 * 0.195);
    (raw_damage * armor_mitigation).max(0.0)
}

pub fn compute_target_los(eye: Vec3, target_pos: Vec3, chunks: &ChunkWorld) -> TargetHitboxLos {
    let head = Vec3::new(target_pos.x, target_pos.y + 1.62, target_pos.z);
    let torso = Vec3::new(target_pos.x, target_pos.y + 1.05, target_pos.z);
    let feet = Vec3::new(target_pos.x, target_pos.y + 0.18, target_pos.z);
    let head_los = raycast_clear(eye, head, chunks, None);
    let torso_los = raycast_clear(eye, torso, chunks, None);
    let feet_los = raycast_clear(eye, feet, chunks, None);
    let any_los = head_los || torso_los || feet_los;
    let best_aim_point = if torso_los {
        torso
    } else if head_los {
        head
    } else if feet_los {
        feet
    } else {
        torso
    };
    TargetHitboxLos {
        head_los,
        torso_los,
        feet_los,
        any_los,
        best_aim_point,
    }
}

fn select_primary_target(
    tick: u64,
    player: &OwnPlayerState,
    chunks: &ChunkWorld,
    entities: &HashMap<i32, SceneEntity>,
    entity_telemetry: &HashMap<i32, EntityTelemetry>,
    allowed_targets: &[SceneEntity],
) -> Option<TargetTelemetry> {
    let best_ent = allowed_targets.iter().min_by(|a, b| {
        let da = player.position.distance(a.position);
        let db = player.position.distance(b.position);
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    })?;

    let eid = entities
        .iter()
        .find(|(_, e)| e.id == best_ent.id)
        .map(|(&id, _)| id)
        .or_else(|| best_ent.id.rsplit('-').next()?.parse::<i32>().ok())
        .unwrap_or(0);

    let tel = entity_telemetry.get(&eid).cloned().unwrap_or_default();
    let yr = tel.yaw_deg.to_radians();
    let pr = tel.pitch_deg.to_radians();
    let eye_look_vec = Vec3::new(-yr.sin() * pr.cos(), -pr.sin(), yr.cos() * pr.cos()).normalize();
    let airborne = !tel.on_ground;
    let falling = airborne && best_ent.velocity.y < -0.05;
    let ticks_since_totem_pop = if tel.totem_pops > 0 {
        tick.saturating_sub(tel.last_totem_pop_tick)
    } else {
        u64::MAX
    };

    let tbx = best_ent.position.x.floor() as i32;
    let tby = (best_ent.position.y + 0.1).floor() as i32;
    let tbz = best_ent.position.z.floor() as i32;
    let tgt_feet_blk = chunks.get_block(tbx, tby, tbz);
    let tgt_below_solid = chunks.is_solid(tbx, tby - 1, tbz);

    let target_facing_us_angle_deg = if tel.has_rot_update {
        let to_us = Vec3::new(
            player.position.x - best_ent.position.x,
            0.0,
            player.position.z - best_ent.position.z,
        );
        let look_xz = Vec3::new(eye_look_vec.x, 0.0, eye_look_vec.z);
        if to_us.len() > 0.05 && look_xz.len() > 0.05 {
            look_xz.normalize().dot(to_us.normalize()).clamp(-1.0, 1.0).acos().to_degrees()
        } else {
            0.0
        }
    } else {
        0.0
    };
    let is_xp_mending = (tel.last_xp_mend_tick > 0 && tick.saturating_sub(tel.last_xp_mend_tick) <= 15)
        || (tel.mainhand_item == Some(1247) && tel.pitch_deg >= 50.0);
    let is_eating_gapple = (tel.last_eating_tick > 0 && tick.saturating_sub(tel.last_eating_tick) <= 15)
        || matches!(tel.mainhand_item, Some(1014 | 1015))
        || matches!(tel.offhand_item, Some(1014 | 1015));

    Some(TargetTelemetry {
        entity_id: eid,
        tag: best_ent.tag.clone(),
        kind: best_ent.kind,
        pos: best_ent.position,
        vel: best_ent.velocity,
        dist: player.position.distance(best_ent.position),
        on_ground: tel.on_ground,
        airborne,
        falling,
        eye_look_vec,
        mainhand_item: tel.mainhand_item,
        offhand_item: tel.offhand_item,
        holding_shield: best_ent.holding_shield,
        holding_axe: best_ent.holding_axe,
        has_offhand_totem: tel.offhand_item == Some(1333),
        totem_pops: tel.totem_pops,
        ticks_since_totem_pop,
        hurt_time_ticks: best_ent.hurt_time_ticks,
        armor_bar_estimate: best_ent.armor_bar_estimate,
        hitbox_los: compute_target_los(player.eye_position(), best_ent.position, chunks),
        in_cobweb: tgt_feet_blk == BlockKind::Cobweb,
        feet_support_solid: tgt_below_solid && tgt_feet_blk == BlockKind::Air,
        last_swing_tick: tel.last_swing_tick,
        shield_disabled_until_tick: tel.shield_disabled_until_tick,
        target_facing_us_angle_deg,
        is_xp_mending,
        is_eating_gapple,
    })
}

/// Simulates parabolic Ender Pearl flight (`gravity=0.03`, `drag=0.99`) up to 50 ticks to predict landing.
fn predict_pearl_landing(mut pos: Vec3, mut vel: Vec3, chunks: &ChunkWorld) -> (Vec3, f32) {
    for t in 1..=50 {
        pos = pos.add(vel);
        vel.y -= 0.03;
        vel = vel.scale(0.99);
        let bx = pos.x.floor() as i32;
        let by = pos.y.floor() as i32;
        let bz = pos.z.floor() as i32;
        if chunks.is_solid(bx, by, bz) {
            return (Vec3::new(pos.x, by as f32 + 1.0, pos.z), t as f32);
        }
    }
    (pos, 50.0)
}

/// Iterative ballistic Ender Pearl solver (`v0=1.5`, `g=0.03`, `drag=0.99`) with velocity lead.
pub fn solve_pearl_aim(eye: Vec3, target_pos: Vec3, target_vel: Vec3) -> (f32, f32) {
    let eval_pitch = |goal_yaw: f32, cand_pitch: f32, goal: Vec3| -> (f32, f32) {
        let yr = goal_yaw.to_radians();
        let pr = cand_pitch.to_radians();
        let dir = Vec3::new(-yr.sin() * pr.cos(), -pr.sin(), yr.cos() * pr.cos()).normalize();
        let mut p = eye;
        let mut v = dir.scale(1.5);
        let mut best_d = f32::MAX;
        let mut best_t = 1.0f32;
        for t in 1..=45 {
            p = p.add(v);
            v.y -= 0.03;
            v = v.scale(0.99);
            let d = p.distance(goal);
            if d < best_d {
                best_d = d;
                best_t = t as f32;
            }
            if p.y < goal.y - 2.0 && v.y < 0.0 {
                break;
            }
        }
        (best_d, best_t)
    };

    let mut t_est = (eye.distance(target_pos) / 1.45).clamp(1.0, 26.0);
    let mut goal_pos = target_pos;
    for _ in 0..3 {
        let lead_t = (t_est * 0.65).clamp(0.0, 14.0);
        goal_pos = Vec3::new(
            target_pos.x + target_vel.x * lead_t,
            target_pos.y + 0.3 + (target_vel.y * (lead_t * 0.4)).clamp(-1.0, 2.0),
            target_pos.z + target_vel.z * lead_t,
        );
        let (gy, _) = look_angles(eye, goal_pos);
        let mut coarse_p = 0.0f32;
        let mut coarse_d = f32::MAX;
        let mut coarse_t = t_est;
        let mut p = -50.0f32;
        while p <= 25.0 {
            let (d, t) = eval_pitch(gy, p, goal_pos);
            if d < coarse_d {
                coarse_d = d;
                coarse_p = p;
                coarse_t = t;
            }
            p += 2.5;
        }
        t_est = coarse_t;
        let _ = coarse_p;
    }

    let (goal_yaw, _) = look_angles(eye, goal_pos);
    let mut best_p = 0.0f32;
    let mut best_d = f32::MAX;
    let mut coarse = -50.0f32;
    while coarse <= 25.0 {
        let (d, _) = eval_pitch(goal_yaw, coarse, goal_pos);
        if d < best_d {
            best_d = d;
            best_p = coarse;
        }
        coarse += 2.5;
    }

    let lo = (best_p - 2.5).max(-50.0);
    let hi = (best_p + 2.5).min(25.0);
    let mut fine = lo;
    while fine <= hi + 0.01 {
        let (d, _) = eval_pitch(goal_yaw, fine, goal_pos);
        if d < best_d {
            best_d = d;
            best_p = fine;
        }
        fine += 0.5;
    }
    (goal_yaw, best_p.clamp(-50.0, 25.0))
}

/// Computes the closest reachable point on an opponent's velocity-led hitbox AABB (`0.56 x 1.50`).
pub fn closest_point_on_target_aabb(eye: Vec3, tgt_pos: Vec3, tgt_vel: Vec3) -> Vec3 {
    let mut dx = tgt_vel.x * 1.5;
    let mut dz = tgt_vel.z * 1.5;
    let horiz = (dx * dx + dz * dz).sqrt();
    if horiz > 0.75 {
        let s = 0.75 / horiz;
        dx *= s;
        dz *= s;
    }
    let dy = (tgt_vel.y * 0.8).clamp(-0.5, 0.5);
    let pred = Vec3::new(tgt_pos.x + dx, tgt_pos.y + dy, tgt_pos.z + dz);
    Vec3::new(
        eye.x.clamp(pred.x - 0.28, pred.x + 0.28),
        eye.y.clamp(pred.y + 0.15, pred.y + 1.65),
        eye.z.clamp(pred.z - 0.28, pred.z + 0.28),
    )
}

fn probe_single_dir(
    pos: Vec3,
    dir_x: f32,
    dir_z: f32,
    chunks: &ChunkWorld,
    cliff_drop_threshold: f32,
) -> MovementProbe {
    let by = pos.y.floor() as i32;
    let px = (pos.x + dir_x * 1.15).floor() as i32;
    let pz = (pos.z + dir_z * 1.15).floor() as i32;
    let chunk_loaded = chunks.has_chunk(px.div_euclid(16), pz.div_euclid(16));
    if !chunk_loaded {
        return MovementProbe {
            safety_score: 0.75,
            ..Default::default()
        };
    }

    let mut probe = MovementProbe::default();
    for sample_d in [1.1f32, 2.1f32] {
        let sx = (pos.x + dir_x * sample_d).floor() as i32;
        let sz = (pos.z + dir_z * sample_d).floor() as i32;
        let feet = chunks.get_block(sx, by, sz);
        let head = chunks.get_block(sx, by + 1, sz);
        let top = chunks.get_block(sx, by + 2, sz);
        let below = chunks.get_block(sx, by - 1, sz);

        if feet == BlockKind::Cobweb || head == BlockKind::Cobweb {
            probe.has_cobweb = true;
        }
        if feet == BlockKind::Lava || head == BlockKind::Lava || below == BlockKind::Lava {
            probe.has_lava = true;
        }
        if feet == BlockKind::Fire || head == BlockKind::Fire || below == BlockKind::Fire {
            probe.has_fire = true;
        }
        if feet == BlockKind::SweetBerry || head == BlockKind::SweetBerry {
            probe.has_sweet_berry = true;
        }

        if sample_d < 1.5 {
            let ledge = is_block_solid(feet) && !is_block_solid(head) && !is_block_solid(top);
            probe.ledge_jumpable = ledge;
            probe.wall_blocked = is_block_solid(head) || (is_block_solid(feet) && !ledge);

            let mut drop = 0.0f32;
            for dy in 1..=8 {
                let b = chunks.get_block(sx, by - dy, sz);
                if is_block_solid(b) || b == BlockKind::Water {
                    drop = (dy - 1) as f32;
                    break;
                }
                if dy == 8 {
                    drop = 8.0;
                }
            }
            probe.drop_depth = drop;
            probe.cliff_drop = drop > cliff_drop_threshold && !is_block_solid(feet);
        }
    }

    let mut safety = 1.0f32;
    if probe.wall_blocked {
        safety -= 0.45;
    }
    if probe.cliff_drop {
        safety -= 0.70;
    }
    if probe.has_lava {
        safety -= 0.90;
    }
    if probe.has_fire {
        safety -= 0.55;
    }
    if probe.has_cobweb || probe.has_sweet_berry {
        safety -= 0.40;
    }
    probe.safety_score = safety.clamp(0.0, 1.0);
    probe
}

fn probe_directions(
    pos: Vec3,
    ref_yaw_deg: f32,
    chunks: &ChunkWorld,
    cliff_drop_threshold: f32,
) -> DirectionalProbes {
    let rad = ref_yaw_deg.to_radians();
    let fwd = (-rad.sin(), rad.cos());
    let back = (-fwd.0, -fwd.1);
    let left = (fwd.1, -fwd.0);
    let right = (-fwd.1, fwd.0);

    let forward = probe_single_dir(pos, fwd.0, fwd.1, chunks, cliff_drop_threshold);
    let backward = probe_single_dir(pos, back.0, back.1, chunks, cliff_drop_threshold);
    let left_p = probe_single_dir(pos, left.0, left.1, chunks, cliff_drop_threshold);
    let right_p = probe_single_dir(pos, right.0, right.1, chunks, cliff_drop_threshold);

    let blocked = [&forward, &backward, &left_p, &right_p]
        .iter()
        .filter(|p| p.wall_blocked || p.cliff_drop || p.has_lava)
        .count();

    DirectionalProbes {
        forward,
        backward,
        left: left_p,
        right: right_p,
        cornered: blocked >= 2,
    }
}

fn find_nearest_safe_escape(bx: i32, by: i32, bz: i32, chunks: &ChunkWorld) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for dx in -5..=5 {
        for dz in -5..=5 {
            for dy in -1..=2 {
                let tx = bx + dx;
                let ty = by + dy;
                let tz = bz + dz;
                let f = chunks.get_block(tx, ty, tz);
                let h = chunks.get_block(tx, ty + 1, tz);
                let g = chunks.get_block(tx, ty - 1, tz);
                if !is_block_solid(f)
                    && !matches!(
                        f,
                        BlockKind::Lava | BlockKind::Fire | BlockKind::Cobweb | BlockKind::SweetBerry
                    )
                    && !is_block_solid(h)
                    && (is_block_solid(g) || f == BlockKind::Water)
                    && !matches!(g, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
                {
                    let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                    if d2 > 0.5 && best.as_ref().map_or(true, |b| d2 < b.0) {
                        best = Some((
                            d2,
                            Vec3::new(tx as f32 + 0.5, ty as f32, tz as f32 + 0.5),
                        ));
                    }
                }
            }
        }
    }
    best.map(|b| b.1)
}

fn crystal_space_blocked_by_entity(
    wx: i32,
    cy: i32,
    wz: i32,
    entities: &HashMap<i32, SceneEntity>,
    entity_types: &HashMap<i32, i32>,
) -> bool {
    let min_x = wx as f32;
    let max_x = min_x + 1.0;
    let min_y = cy as f32;
    let max_y = min_y + 2.0;
    let min_z = wz as f32;
    let max_z = min_z + 1.0;
    for (&eid, ent) in entities {
        if entity_types.get(&eid).copied() == Some(71) {
            continue; // dropped items don't block except rare edges; focus on living + crystals
        }
        let ex0 = ent.position.x - 0.3;
        let ex1 = ent.position.x + 0.3;
        let ey0 = ent.position.y;
        let ey1 = ent.position.y + 1.8;
        let ez0 = ent.position.z - 0.3;
        let ez1 = ent.position.z + 0.3;
        if ex1 > min_x && ex0 < max_x && ey1 > min_y && ey0 < max_y && ez1 > min_z && ez0 < max_z {
            return true;
        }
    }
    false
}

fn block_intersects_entity(
    wx: i32,
    wy: i32,
    wz: i32,
    player_pos: Vec3,
    entities: &HashMap<i32, SceneEntity>,
) -> bool {
    let overlap = |pos: Vec3| -> bool {
        let ex0 = pos.x - 0.3;
        let ex1 = pos.x + 0.3;
        let ey0 = pos.y;
        let ey1 = pos.y + 1.8;
        let ez0 = pos.z - 0.3;
        let ez1 = pos.z + 0.3;
        ex1 > wx as f32
            && ex0 < (wx + 1) as f32
            && ey1 > wy as f32
            && ey0 < (wy + 1) as f32
            && ez1 > wz as f32
            && ez0 < (wz + 1) as f32
    };
    if overlap(player_pos) {
        return true;
    }
    entities.values().any(|e| {
        matches!(e.kind, EntityKind::Player | EntityKind::Mob) && overlap(e.position)
    })
}

fn find_solid_support(wx: i32, wy: i32, wz: i32, chunks: &ChunkWorld) -> Option<([i32; 3], u8)> {
    // Faces: 0=Down(-Y -> support above), 1=Up(+Y -> support below), 2=North(-Z), 3=South(+Z), 4=West(-X), 5=East(+X)
    let neighbors = [
        ([wx, wy - 1, wz], 1u8),
        ([wx + 1, wy, wz], 4u8),
        ([wx - 1, wy, wz], 5u8),
        ([wx, wy, wz + 1], 2u8),
        ([wx, wy, wz - 1], 3u8),
        ([wx, wy + 1, wz], 0u8),
    ];
    for (sup, face) in neighbors {
        if chunks.is_solid(sup[0], sup[1], sup[2]) {
            return Some((sup, face));
        }
    }
    None
}

fn find_best_feet_cover_block(
    blast_pos: Vec3,
    power: f32,
    player_pos: Vec3,
    chunks: &ChunkWorld,
    armor_pieces: u8,
    entities: &HashMap<i32, SceneEntity>,
    baseline_dmg: f32,
) -> Option<([i32; 3], [i32; 3], u8, f32)> {
    let pbx = player_pos.x.floor() as i32;
    let pby = player_pos.y.floor() as i32;
    let pbz = player_pos.z.floor() as i32;
    let mut best: Option<([i32; 3], [i32; 3], u8, f32)> = None;

    for dx in -2..=2 {
        for dz in -2..=2 {
            for dy in 0..=1 {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let wx = pbx + dx;
                let wy = pby + dy;
                let wz = pbz + dz;
                if chunks.get_block(wx, wy, wz) != BlockKind::Air {
                    continue;
                }
                if block_intersects_entity(wx, wy, wz, player_pos, entities) {
                    continue;
                }
                let Some((sup, face)) = find_solid_support(wx, wy, wz, chunks) else {
                    continue;
                };
                let new_dmg = estimate_blast_damage(
                    blast_pos,
                    power,
                    player_pos,
                    chunks,
                    armor_pieces,
                    Some([wx, wy, wz]),
                );
                if new_dmg < baseline_dmg - 2.0
                    && best.as_ref().map_or(true, |b| new_dmg < b.3)
                {
                    best = Some(([wx, wy, wz], sup, face, new_dmg));
                }
            }
        }
    }
    best
}

// ============================================================================
// Utility-Scoring Decision Engine
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CombatCandidateAction {
    RestockTotem { inventory_slot: u16 },
    SwapOffhandShield { shield_inv_slot: u16 },
    EquipArmorUpgrade { inv_slot: u16, armor_slot: u8, occupied: bool },
    RestockHotbar { inv_slot: u16, target_button: i8, item_label: &'static str },
    FastInventoryRefill { swaps: Vec<(u16, i8)> },
    SwapBackupSword { inv_slot: u16, target_button: i8, want_kb_or_fire: bool },
    FallClutch { hotbar_slot: u8, use_water: bool },
    HazardEscape,
    PearlEscape { pearl_slot: u8 },
    DefensivePearlHang { pearl_slot: u8 },
    CrossPearlIntercept { pearl_slot: u8, landing_pos: [i32; 3] },
    BlastFeetDefense,
    ProjectileDefend { use_shield: bool },
    ReactiveShieldFlick,
    AngleBypassShield { strafe_sign: i8 },
    CritBaitAxeStun { axe_slot: u8 },
    ShieldBlockMelee,
    DetonateCrystal { entity_id: i32 },
    PlaceCrystal { placement: [i32; 3], support: [i32; 3], face: u8 },
    HitCrystalObsidianPlace { placement: [i32; 3], support: [i32; 3], face: u8 },
    AnchorCombo { block_pos: [i32; 3], support: Option<([i32; 3], u8)>, charges: u8 },
    ShieldBreakAxe { axe_slot: u8 },
    CobwebTrap { cobweb_slot: u8, target_feet: [i32; 3] },
    MeleeCritOrHit { want_crit: bool, setup_hit_crystal: bool },
    BowShoot { bow_slot: u8 },
    PearlChase { pearl_slot: u8 },
    SplashBuffCombo {
        strength_slot: Option<u8>,
        speed_slot: Option<u8>,
        fire_res_slot: Option<u8>,
    },
    XpMendArmor { xp_slot: u8 },
    SplashHeal { slot: u8 },
    HealGapple { slot: u8, is_gapple: bool },
    TacticalReposition,
}

impl CombatCandidateAction {
    pub fn label(&self) -> &'static str {
        match self {
            Self::RestockTotem { .. } => "utility_restock_totem",
            Self::SwapOffhandShield { .. } => "utility_swap_offhand_shield",
            Self::EquipArmorUpgrade { .. } => "utility_equip_armor",
            Self::RestockHotbar { .. } => "utility_restock_hotbar",
            Self::FastInventoryRefill { .. } => "utility_fast_refill",
            Self::SwapBackupSword { .. } => "utility_dual_sword_swap",
            Self::FallClutch { .. } => "utility_fall_clutch",
            Self::HazardEscape => "utility_hazard_escape",
            Self::PearlEscape { .. } => "utility_pearl_escape",
            Self::DefensivePearlHang { .. } => "utility_defensive_pearl_hang",
            Self::CrossPearlIntercept { .. } => "utility_cross_pearl_intercept",
            Self::BlastFeetDefense => "utility_blast_feet_defense",
            Self::ProjectileDefend { .. } => "utility_projectile_defend",
            Self::ReactiveShieldFlick => "utility_reactive_shield_flick",
            Self::AngleBypassShield { .. } => "utility_angle_bypass_shield",
            Self::CritBaitAxeStun { .. } => "utility_crit_bait_axe_stun",
            Self::ShieldBlockMelee => "utility_shield_block",
            Self::DetonateCrystal { .. } => "utility_detonate_crystal",
            Self::PlaceCrystal { .. } => "utility_place_crystal",
            Self::HitCrystalObsidianPlace { .. } => "utility_hit_crystal_obsidian",
            Self::AnchorCombo { .. } => "utility_anchor_combo",
            Self::ShieldBreakAxe { .. } => "utility_shield_break_axe",
            Self::CobwebTrap { .. } => "utility_cobweb_trap",
            Self::MeleeCritOrHit { .. } => "utility_melee_combat",
            Self::BowShoot { .. } => "utility_bow_poke",
            Self::PearlChase { .. } => "utility_pearl_chase",
            Self::SplashBuffCombo { .. } => "utility_splash_buff_combo",
            Self::XpMendArmor { .. } => "utility_xp_mend_armor",
            Self::SplashHeal { .. } => "utility_splash_heal",
            Self::HealGapple { .. } => "utility_heal_gapple",
            Self::TacticalReposition => "utility_tactical_reposition",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScoredAction {
    pub action: CombatCandidateAction,
    pub raw_score: f32,
    pub weight: f32,
    pub weighted_score: f32,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct UtilityEvaluation {
    pub chosen: ScoredAction,
    pub all_scores: Vec<ScoredAction>,
}

pub struct CombatUtilityEvaluator {
    pub config: CombatUtilityConfig,
    pub hit_crystal_armed_until_tick: u64,
    pub target_shield_disabled_until_tick: u64,
    pub strength_until_tick: u64,
    pub speed_until_tick: u64,
    pub fire_res_until_tick: u64,
    pub pearl_punish_until_tick: u64,
    pub last_refill_tick: u64,
}

impl Default for CombatUtilityEvaluator {
    fn default() -> Self {
        Self::new(CombatUtilityConfig::default())
    }
}

impl CombatUtilityEvaluator {
    pub fn new(config: CombatUtilityConfig) -> Self {
        Self {
            config,
            hit_crystal_armed_until_tick: 0,
            target_shield_disabled_until_tick: 0,
            strength_until_tick: 0,
            speed_until_tick: 0,
            fire_res_until_tick: 0,
            pearl_punish_until_tick: 0,
            last_refill_tick: 0,
        }
    }

    pub fn arm_hit_crystal(&mut self, current_tick: u64) {
        self.hit_crystal_armed_until_tick = current_tick + self.config.hit_crystal_window_ticks;
    }

    pub fn mark_target_shield_disabled(&mut self, until_tick: u64) {
        self.target_shield_disabled_until_tick = self.target_shield_disabled_until_tick.max(until_tick);
    }

    pub fn mark_buff_splashed(&mut self, current_tick: u64, strength: bool, speed: bool, fire_res: bool) {
        if strength {
            self.strength_until_tick = current_tick + 1700;
        }
        if speed {
            self.speed_until_tick = current_tick + 1700;
        }
        if fire_res {
            self.fire_res_until_tick = current_tick + 4800;
        }
    }

    pub fn mark_pearl_punish(&mut self, until_tick: u64) {
        self.pearl_punish_until_tick = self.pearl_punish_until_tick.max(until_tick);
    }

    pub fn mark_refill_tick(&mut self, current_tick: u64) {
        self.last_refill_tick = current_tick;
    }

    /// Evaluates survival + defense + healing only (used outside active combat).
    pub fn evaluate_survival_only(&self, env: &EnvironmentState) -> Option<UtilityEvaluation> {
        let eval = self.evaluate_internal(env, false);
        if eval.chosen.weighted_score > 0.25
            && !matches!(eval.chosen.action, CombatCandidateAction::TacticalReposition)
        {
            Some(eval)
        } else {
            None
        }
    }

    /// Evaluates every valid action across Survival, Blast Defense, Blast Offense, Melee, Buffs/XP/Refills, Healing, and Positioning.
    pub fn evaluate(&self, env: &EnvironmentState) -> UtilityEvaluation {
        self.evaluate_internal(env, true)
    }

    fn evaluate_internal(&self, env: &EnvironmentState, allow_offense: bool) -> UtilityEvaluation {
        let c = &self.config;
        let mut scores: Vec<ScoredAction> = Vec::with_capacity(20);
        let mut push_score = |action: CombatCandidateAction, raw: f32, weight: f32, reason: String| {
            let raw_clamped = raw.clamp(0.0, 1.0);
            if raw_clamped > 0.01 {
                scores.push(ScoredAction {
                    action,
                    raw_score: raw_clamped,
                    weight,
                    weighted_score: raw_clamped * weight,
                    reason,
                });
            }
        };

        let hp_missing_frac = ((20.0 - env.effective_hp) / 20.0).clamp(0.0, 1.0);
        let lethal_risk = ((env.predicted_lethal_incoming_damage + c.lethal_damage_margin
            - env.effective_hp)
            / 12.0)
            .clamp(0.0, 1.0);
        let target_stunned = env.target_shield_disabled || env.tick < self.target_shield_disabled_until_tick;
        let tgt_opt = env.primary_target.as_ref();

        // 0. Equip unequipped armor upgrade from bag (never preempts lethal crystal/totem survival)
        if env.predicted_lethal_incoming_damage < env.effective_hp {
            if let Some((inv_slot, armor_slot, occupied)) = env.loadout.reserve_armor_upgrade {
                let raw = if tgt_opt.map_or(true, |t| t.dist > 3.2) { 0.82 } else { 0.70 };
                push_score(
                    CombatCandidateAction::EquipArmorUpgrade {
                        inv_slot,
                        armor_slot,
                        occupied,
                    },
                    raw,
                    1.60,
                    format!("Equip better armor piece from slot {inv_slot}"),
                );
            }
        }

        // 1. SURVIVAL, TOTEM <-> SHIELD OFFHAND ECONOMY & CLUTCH (highest multiplier)
        let totem_swap_source = env
            .loadout
            .hotbar_totem_slot
            .map(|hb| 35 + hb as u16)
            .or(env.loadout.reserve_totem_slot);
        let need_emergency_totem = env.effective_hp <= 11.0
            || env.predicted_lethal_incoming_damage >= env.effective_hp
            || env.loadout.min_armor_durability_pct <= 0.18
            || (env.self_telemetry.shield_cooldown_ticks > 0 && env.effective_hp <= 15.0)
            || (env.in_enemy_crit_chain && env.loadout.pearl_slot.is_none());

        let smp_shield_kit = c.sword_only_smp
            || (env.loadout.crystal_slot.is_none()
                && env.loadout.anchor_slot.is_none()
                && env.loadout.sword_slot.is_some()
                && env.loadout.axe_slot.is_some());

        if !env.loadout.has_offhand_totem {
            if let Some(totem_slot) = totem_swap_source {
                if !env.loadout.has_offhand_shield || need_emergency_totem || !smp_shield_kit {
                    let low_hp_urg =
                        ((c.totem_restock_hp - env.effective_hp) / c.totem_restock_hp).clamp(0.0, 1.0);
                    let emergency_boost = if need_emergency_totem { 0.48 } else { 0.0 };
                    let raw = (0.38 + low_hp_urg.powf(1.3) * 0.55 + lethal_risk * 0.65 + emergency_boost)
                        .clamp(0.0, 1.0);
                    push_score(
                        CombatCandidateAction::RestockTotem {
                            inventory_slot: totem_slot,
                        },
                        raw,
                        c.survival_weight,
                        format!(
                            "Offhand totem swap (hp={:.1}, min_dur={:.0}%, sh_cd={})",
                            env.effective_hp,
                            env.loadout.min_armor_durability_pct * 100.0,
                            env.self_telemetry.shield_cooldown_ticks,
                        ),
                    );
                }
            } else if env.loadout.offhand_item_id.is_none() {
                if let Some(sh_slot) = env
                    .loadout
                    .reserve_shield_slot
                    .or_else(|| env.loadout.shield_slot.map(|hb| 35 + hb as u16))
                {
                    push_score(
                        CombatCandidateAction::RestockHotbar {
                            inv_slot: sh_slot,
                            target_button: 40,
                            item_label: "shield",
                        },
                        0.74,
                        1.55,
                        "Put Shield in empty offhand".to_string(),
                    );
                }
            }
        } else if smp_shield_kit
            && env.effective_hp >= 17.5
            && env.loadout.min_armor_durability_pct > 0.30
            && env.self_telemetry.shield_cooldown_ticks == 0
            && !env.in_enemy_crit_chain
        {
            if let Some(sh_slot) = env
                .loadout
                .reserve_shield_slot
                .or_else(|| env.loadout.shield_slot.map(|hb| 35 + hb as u16))
            {
                push_score(
                    CombatCandidateAction::SwapOffhandShield {
                        shield_inv_slot: sh_slot,
                    },
                    0.76,
                    1.55,
                    "Healthy & armor intact -> swap Shield back to offhand".to_string(),
                );
            }
        }

        // Fast batch hotbar refill (Rows 1-3 -> hotbar slots 1..9) + Dual-Sword Swap
        let safe_for_restock = tgt_opt.map_or(true, |t| t.dist >= 3.6);
        if safe_for_restock && env.tick > self.last_refill_tick + 8 {
            let mut swaps: Vec<(u16, i8)> = Vec::new();
            if env.loadout.sword_slot.is_none() {
                if let Some(sw) = env.loadout.reserve_sword_slot {
                    swaps.push((sw, 0));
                }
            }
            if env.loadout.gapple_slot.is_none() || env.loadout.hotbar_gapple_stack <= 2 {
                if let Some(gp) = env.loadout.reserve_gapple_slot {
                    swaps.push((gp, 1));
                }
            }
            if env.loadout.pearl_slot.is_none() || env.loadout.hotbar_pearl_stack <= 2 {
                if let Some(pr) = env.loadout.reserve_pearl_slot {
                    swaps.push((pr, 2));
                }
            }
            if env.loadout.xp_bottle_slot.is_none() {
                if let Some(xp) = env.loadout.reserve_xp_slot {
                    swaps.push((xp, 4));
                }
            }
            if env.loadout.splash_strength_slot.is_none() {
                if let Some(st) = env.loadout.reserve_strength_slot {
                    swaps.push((st, 5));
                }
            }
            if env.loadout.splash_speed_slot.is_none() {
                if let Some(sp) = env.loadout.reserve_speed_slot {
                    swaps.push((sp, 6));
                }
            }
            if env.loadout.splash_fire_res_slot.is_none() {
                if let Some(fr) = env.loadout.reserve_fire_res_slot {
                    swaps.push((fr, 7));
                }
            }
            if env.loadout.hotbar_totem_slot.is_none() {
                if let Some(tt) = env.loadout.reserve_totem_slot.filter(|&s| s < 36) {
                    swaps.push((tt, 8));
                }
            }
            swaps.truncate(4);
            if swaps.len() >= 2 {
                push_score(
                    CombatCandidateAction::FastInventoryRefill { swaps },
                    0.82,
                    1.62,
                    "Batch refill hotbar essentials from rows 1-3".to_string(),
                );
            } else if let Some(&(inv_slot, target_button)) = swaps.first() {
                let label = match target_button {
                    0 => "sword",
                    1 => "gapple",
                    2 => "pearl",
                    4 => "xp",
                    5 => "strength",
                    6 => "speed",
                    7 => "fire_res",
                    _ => "totem",
                };
                push_score(
                    CombatCandidateAction::RestockHotbar {
                        inv_slot,
                        target_button,
                        item_label: label,
                    },
                    0.74,
                    1.52,
                    format!("Refill {label} from slot {inv_slot}"),
                );
            } else if env.loadout.splash_heal_slot.is_none() && env.effective_hp <= c.splash_heal_hp {
                if let Some(sp) = env.loadout.reserve_splash_heal_slot {
                    push_score(
                        CombatCandidateAction::RestockHotbar {
                            inv_slot: sp,
                            target_button: 4,
                            item_label: "splash_heal",
                        },
                        0.76,
                        1.55,
                        "Pull reserve splash heal to hotbar slot 5".to_string(),
                    );
                }
            }
        }

        // Skill 2.4: Dual-Sword Swap (KB/Fire spacing when recovering/mending vs Pure Sharpness V for crit DPS)
        if allow_offense && tgt_opt.map_or(true, |t| t.dist >= 3.2) {
            if let (Some(sw_slot), Some(bk_slot)) = (env.loadout.sword_slot, env.loadout.backup_sword_slot) {
                let need_kb_peel = env.effective_hp <= 13.0 || env.loadout.min_armor_durability_pct <= 0.35;
                if env.loadout.backup_sword_has_kb_or_fire != env.loadout.main_sword_has_kb_or_fire {
                    if need_kb_peel && !env.loadout.main_sword_has_kb_or_fire {
                        push_score(
                            CombatCandidateAction::SwapBackupSword {
                                inv_slot: bk_slot,
                                target_button: (sw_slot - 1) as i8,
                                want_kb_or_fire: true,
                            },
                            0.79,
                            1.50,
                            "Swap to KB/Fire sword for spacing/reset".to_string(),
                        );
                    } else if !need_kb_peel && env.effective_hp >= 15.0 && env.loadout.main_sword_has_kb_or_fire {
                        push_score(
                            CombatCandidateAction::SwapBackupSword {
                                inv_slot: bk_slot,
                                target_button: (sw_slot - 1) as i8,
                                want_kb_or_fire: false,
                            },
                            0.74,
                            1.48,
                            "Swap back to Pure Sharpness V sword for DPS combo".to_string(),
                        );
                    }
                }
            }
        }

        if !env.player.on_ground
            && env.player.velocity.y < -0.50
            && env.player.fall_distance >= 3.5
            && env.fall_distance_below >= 1.2
            && env.fall_distance_below <= 5.0
        {
            if let Some(slot) = env.loadout.water_bucket_slot.or(env.loadout.cobweb_slot) {
                let use_water = env.loadout.water_bucket_slot == Some(slot);
                let urg = (0.72 + (env.player.fall_distance / 20.0).min(0.28)).clamp(0.0, 1.0);
                push_score(
                    CombatCandidateAction::FallClutch {
                        hotbar_slot: slot,
                        use_water,
                    },
                    urg,
                    c.survival_weight,
                    format!(
                        "Fall clutch ({}) at fall={:.1}m",
                        if use_water { "water" } else { "cobweb" },
                        env.player.fall_distance
                    ),
                );
            }
        }

        if env.in_lava || env.in_fire || env.in_cobweb || env.in_sweet_berry {
            let raw = if env.in_lava {
                0.96
            } else if env.in_fire {
                0.80
            } else {
                0.62
            };
            push_score(
                CombatCandidateAction::HazardEscape,
                raw,
                c.survival_weight,
                "Escaping active terrain hazard (lava/fire/cobweb/berry)".to_string(),
            );
        }

        // Skill 3.2: Defensive Pearl-Hang (escape crit chains, disabled shield, or armor break threat)
        if let Some(pearl_slot) = env.loadout.pearl_slot {
            if env.self_telemetry.pearl_cooldown_ticks == 0 {
                let crit_chain_escape = env.in_enemy_crit_chain && env.effective_hp <= 13.5;
                let broken_shield_escape = env.self_telemetry.shield_cooldown_ticks > 0
                    && env.effective_hp <= 12.5
                    && tgt_opt.map_or(false, |t| t.dist <= 4.5);
                let mend_space_escape = env.loadout.min_armor_durability_pct <= 0.28
                    && env.loadout.xp_bottle_slot.is_some()
                    && tgt_opt.map_or(false, |t| t.dist <= 4.5);
                if crit_chain_escape || broken_shield_escape || mend_space_escape {
                    push_score(
                        CombatCandidateAction::DefensivePearlHang { pearl_slot },
                        0.94,
                        c.survival_weight,
                        format!(
                            "Defensive high-arc pearl-hang (crit_chain={}, hp={:.1}, min_dur={:.0}%)",
                            env.in_enemy_crit_chain,
                            env.effective_hp,
                            env.loadout.min_armor_durability_pct * 100.0
                        ),
                    );
                }
            }
        }

        if env.effective_hp <= c.pearl_escape_hp
            && !env.loadout.has_offhand_totem
            && env.predicted_lethal_incoming_damage >= env.effective_hp
            && env.self_telemetry.pearl_cooldown_ticks == 0
        {
            if let Some(pearl_slot) = env.loadout.pearl_slot {
                let raw = (0.65 + (1.0 - env.effective_hp / 8.0).clamp(0.0, 0.35)).clamp(0.0, 1.0);
                push_score(
                    CombatCandidateAction::PearlEscape { pearl_slot },
                    raw,
                    c.survival_weight,
                    format!("Emergency pearl escape at hp={:.1}", env.effective_hp),
                );
            }
        }

        // 2. BLAST DEFENSE / FEET SAFETY & PROJECTILE / REACTIVE SHIELD FLICK
        if env.max_incoming_blast_damage >= c.crystal_danger_threshold {
            let blast_ratio = (env.max_incoming_blast_damage / env.effective_hp.max(1.0)).clamp(0.0, 1.0);
            let raw = (0.48 + blast_ratio * 0.52).clamp(0.0, 1.0);
            push_score(
                CombatCandidateAction::BlastFeetDefense,
                raw,
                c.blast_defense_weight,
                format!(
                    "Feet blast danger {:.1} dmg -> shielding/cover",
                    env.max_incoming_blast_damage
                ),
            );
        }

        if let Some(proj) = env.incoming_projectiles.first() {
            if proj.dist <= 11.0 && proj.eta_ticks <= 22.0 {
                let raw = (0.42 + (1.0 - proj.dist / 12.0) * 0.45).clamp(0.0, 1.0);
                push_score(
                    CombatCandidateAction::ProjectileDefend {
                        use_shield: env.loadout.has_offhand_shield || env.loadout.shield_slot.is_some(),
                    },
                    raw,
                    c.blast_defense_weight,
                    format!("Defending incoming {} at {:.1}m", proj.kind_name, proj.dist),
                );
            }
        }

        // 2b. Zero-Downtime Splash Buffs & Fire Resistance (Skills 4.1 & 4.2) & XP Armor Mending (Skills 5.1 & 5.2)
        if allow_offense && env.effective_hp >= 13.5 && env.predicted_lethal_incoming_damage < env.effective_hp {
            let str_left = env
                .self_telemetry
                .strength_ticks_left
                .max(self.strength_until_tick.saturating_sub(env.tick) as u32);
            let spd_left = env
                .self_telemetry
                .speed_ticks_left
                .max(self.speed_until_tick.saturating_sub(env.tick) as u32);
            let fr_left = env
                .self_telemetry
                .fire_res_ticks_left
                .max(self.fire_res_until_tick.saturating_sub(env.tick) as u32);

            let want_str = env.loadout.splash_strength_slot.filter(|_| str_left <= 100);
            let want_spd = env.loadout.splash_speed_slot.filter(|_| spd_left <= 100);
            let need_fr = env.self_telemetry.fire_aspect_observed
                || env.in_fire
                || tgt_opt.map_or(true, |t| t.dist >= 4.0);
            let want_fr = env.loadout.splash_fire_res_slot.filter(|_| fr_left <= 150 && need_fr);
            if want_str.is_some() || want_spd.is_some() || want_fr.is_some() {
                push_score(
                    CombatCandidateAction::SplashBuffCombo {
                        strength_slot: want_str,
                        speed_slot: want_spd,
                        fire_res_slot: want_fr,
                    },
                    0.92,
                    1.55,
                    format!("Splash buff combo (str={want_str:?}, spd={want_spd:?}, fr={want_fr:?})"),
                );
            }
        }

        if let Some(xp_slot) = env.loadout.xp_bottle_slot {
            let min_dur = env.loadout.min_armor_durability_pct;
            let safe_dist = tgt_opt.map_or(true, |t| t.dist >= 5.5);
            let crit_mend = min_dur <= 0.16 && env.loadout.has_offhand_totem;
            if min_dur <= 0.32 && (safe_dist || crit_mend) {
                let urg = (0.76 + (0.35 - min_dur).max(0.0)).clamp(0.76, 1.0);
                push_score(
                    CombatCandidateAction::XpMendArmor { xp_slot },
                    urg,
                    1.76,
                    format!("XP mending low armor ({:.0}% durability)", min_dur * 100.0),
                );
            }
        }

        // 3. OFFENSE & COMBAT ACTIONS
        if allow_offense {
            let double_pop_active = tgt_opt
                .map_or(false, |t| t.ticks_since_totem_pop <= c.double_pop_window_ticks);
            let hit_crystal_active = env.tick <= self.hit_crystal_armed_until_tick;
            let tgt_exposed_air = tgt_opt.map_or(false, |t| t.airborne || !t.hitbox_los.feet_los);

            if !c.sword_only_smp {
                // 3a. Detonate existing high-value End Crystal
                if let Some(cry) = env.active_crystals.first() {
                    if cry.dist <= c.interact_reach
                        && cry.self_damage <= c.max_acceptable_self_blast_damage
                        && cry.net_advantage >= c.min_net_blast_advantage * 0.5
                    {
                        let adv_norm = ((cry.target_damage - cry.self_damage * c.self_preservation_weight) / 14.0)
                            .clamp(0.0, 1.0);
                        let air_bonus = if tgt_exposed_air { 0.18 } else { 0.0 };
                        let pop_bonus = if double_pop_active { 0.22 } else { 0.0 };
                        let raw = (0.48 + adv_norm * 0.35 + air_bonus + pop_bonus).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::DetonateCrystal {
                                entity_id: cry.entity_id,
                            },
                            raw,
                            c.blast_offense_weight,
                            format!(
                                "Detonate crystal #{}: tgt={:.1} vs self={:.1}",
                                cry.entity_id, cry.target_damage, cry.self_damage
                            ),
                        );
                    }
                }

                // 3b. Place Crystal on valid 1x1x2 obsidian/bedrock spot
                if let (Some(_cry_slot), Some(bp)) = (env.loadout.crystal_slot, &env.best_crystal_placement) {
                    if bp.net_advantage >= c.min_net_blast_advantage {
                        let adv_norm = (bp.net_advantage / 14.0).clamp(0.0, 1.0);
                        let bonus = (if tgt_opt.map_or(false, |t| t.airborne) { 0.20 } else { 0.0 })
                            + (if double_pop_active { 0.22 } else { 0.0 });
                        let raw = (0.42 + adv_norm * 0.38 + bonus).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::PlaceCrystal {
                                placement: bp.place_pos,
                                support: bp.support_pos,
                                face: bp.face,
                            },
                            raw,
                            c.blast_offense_weight,
                            format!(
                                "Place crystal: tgt={:.1}, self={:.1}, adv={:.1}",
                                bp.target_damage, bp.self_damage, bp.net_advantage
                            ),
                        );
                    }
                }

                // 3c. Hit-Crystal Obsidian Placement (when target knocked airborne or window armed)
                if let (Some(_obs_slot), Some(_cry_slot), Some(spot)) = (
                    env.loadout.obsidian_slot,
                    env.loadout.crystal_slot,
                    &env.best_obsidian_crystal_spot,
                ) {
                    if spot.net_advantage >= c.min_net_blast_advantage
                        && (hit_crystal_active || double_pop_active || tgt_opt.map_or(false, |t| t.airborne))
                    {
                        let adv_norm = (spot.net_advantage / 14.0).clamp(0.0, 1.0);
                        let raw = (0.50 + adv_norm * 0.35 + if hit_crystal_active { 0.12 } else { 0.0 }).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::HitCrystalObsidianPlace {
                                placement: spot.place_pos,
                                support: spot.support_pos,
                                face: spot.face,
                            },
                            raw,
                            c.blast_offense_weight,
                            format!("Hit-crystal obsidian place (adv={:.1})", spot.net_advantage),
                        );
                    }
                }

                // 3d. Respawn Anchor Loop (charge or detonate existing anchor, or place new anchor)
                if let Some(anc) = env.nearby_anchors.first() {
                    let can_act = (anc.charges > 0 && anc.self_damage <= c.max_acceptable_self_blast_damage)
                        || (anc.charges == 0 && env.loadout.glowstone_slot.is_some());
                    if can_act && anc.net_advantage >= c.min_net_blast_advantage * 0.6 {
                        let raw = (0.52 + (anc.net_advantage / 15.0).clamp(0.0, 0.42)).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::AnchorCombo {
                                block_pos: anc.block_pos,
                                support: None,
                                charges: anc.charges,
                            },
                            raw,
                            c.blast_offense_weight,
                            format!("Anchor step (charges={}, adv={:.1})", anc.charges, anc.net_advantage),
                        );
                    }
                } else if let (Some(_anc_slot), Some(_glow_slot), Some(abp)) = (
                    env.loadout.anchor_slot,
                    env.loadout.glowstone_slot,
                    &env.best_anchor_placement,
                ) {
                    if abp.net_advantage >= c.min_net_blast_advantage {
                        let raw = (0.38 + (abp.net_advantage / 15.0).clamp(0.0, 0.42)).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::AnchorCombo {
                                block_pos: abp.place_pos,
                                support: Some((abp.support_pos, abp.face)),
                                charges: 0,
                            },
                            raw,
                            c.blast_offense_weight,
                            format!("Place Respawn Anchor (adv={:.1})", abp.net_advantage),
                        );
                    }
                }
            }

            // 4. TIER-1 SMP MELEE, SHIELD/AXE MECHANICS, PEARL INTERCEPT, BOW & CHASE
            if let Some(tgt) = tgt_opt {
                // Skill 1.3: Angle Bypassing around opponent's 180° shield cone
                if tgt.holding_shield
                    && !target_stunned
                    && tgt.dist <= 3.2
                    && tgt.target_facing_us_angle_deg >= 78.0
                    && env.player.swing_cooldown_progress >= 0.70
                {
                    let strafe_sign = if env.probes.left.safety_score >= env.probes.right.safety_score {
                        -1
                    } else {
                        1
                    };
                    push_score(
                        CombatCandidateAction::AngleBypassShield { strafe_sign },
                        0.96,
                        c.melee_weight,
                        format!("Angle bypass around {}'s shield ({:.0}°)", tgt.tag, tgt.target_facing_us_angle_deg),
                    );
                }

                // Skill 1.1: Axe-Stun on raised front shield (5s shield disable -> sword punish)
                if tgt.holding_shield
                    && !target_stunned
                    && tgt.target_facing_us_angle_deg < 78.0
                    && tgt.dist <= 3.5
                {
                    if let Some(axe_slot) = env.loadout.axe_slot {
                        let raw = (0.76 + (3.6 - tgt.dist).clamp(0.0, 1.0) * 0.22).clamp(0.0, 1.0);
                        push_score(
                            CombatCandidateAction::ShieldBreakAxe { axe_slot },
                            raw,
                            c.melee_weight,
                            format!("Axe stun swap vs {}'s shield", tgt.tag),
                        );
                    }
                }

                // Skill 1.2: Reactive Shield Flicking (timed to enemy swing / falling crit / incoming pearl)
                let tgt_swung = tgt.last_swing_tick > 0 && env.tick.saturating_sub(tgt.last_swing_tick) <= 4;
                let enemy_pearl_close = env.enemy_pearls.iter().any(|p| p.eta_ticks <= 6.0 && p.dist_to_self <= 5.0);
                let tgt_falling_hit = tgt.falling && tgt.dist <= 3.3 && !tgt.holding_axe && env.player.hurt_time_ticks == 0;
                if env.loadout.has_offhand_shield
                    && env.self_telemetry.shield_cooldown_ticks == 0
                    && !tgt.holding_axe
                    && tgt.dist <= 4.2
                    && (tgt_swung || enemy_pearl_close || tgt_falling_hit)
                {
                    push_score(
                        CombatCandidateAction::ReactiveShieldFlick,
                        0.95,
                        c.melee_weight,
                        format!("Reactive shield flick (swung={tgt_swung}, pearl={enemy_pearl_close}, fall={tgt_falling_hit})"),
                    );
                } else if env.loadout.has_offhand_shield
                    && env.self_telemetry.shield_cooldown_ticks == 0
                    && !tgt.holding_axe
                    && !tgt.holding_shield
                    && tgt.dist <= 3.8
                    && env.player.swing_cooldown_progress < 0.70
                    && env.player.hurt_time_ticks == 0
                {
                    let hp_need = ((19.0 - env.effective_hp) / 14.0).clamp(0.15, 0.40);
                    push_score(
                        CombatCandidateAction::ShieldBlockMelee,
                        (0.68 + hp_need).clamp(0.0, 0.94),
                        c.melee_weight,
                        format!("Shield block during cooldown ({:.2})", env.player.swing_cooldown_progress),
                    );
                }

                // Skill 1.4: Crit-Baiting (jump fake against offhand shield -> axe swap if raised)
                if tgt.offhand_item == Some(1325)
                    && !tgt.holding_shield
                    && !target_stunned
                    && tgt.dist <= 3.3
                    && tgt.hurt_time_ticks == 0
                    && env.player.on_ground
                    && env.player.swing_cooldown_progress >= 0.85
                {
                    if let Some(axe_slot) = env.loadout.axe_slot {
                        push_score(
                            CombatCandidateAction::CritBaitAxeStun { axe_slot },
                            0.93,
                            c.melee_weight,
                            format!("Crit-bait fake jump vs {}'s offhand shield", tgt.tag),
                        );
                    }
                }

                // Cobweb trap at target's feet when rushing in open terrain
                if let Some(web_slot) = env.loadout.cobweb_slot {
                    if !tgt.in_cobweb
                        && tgt.feet_support_solid
                        && tgt.on_ground
                        && tgt.dist >= 2.2
                        && tgt.dist <= 3.8
                        && env.player.swing_cooldown_progress >= 0.65
                    {
                        let tpos = [
                            tgt.pos.x.floor() as i32,
                            (tgt.pos.y + 0.1).floor() as i32,
                            tgt.pos.z.floor() as i32,
                        ];
                        push_score(
                            CombatCandidateAction::CobwebTrap {
                                cobweb_slot: web_slot,
                                target_feet: tpos,
                            },
                            0.84,
                            c.melee_weight,
                            format!("Cobweb trap under {} at {:.1}m", tgt.tag, tgt.dist),
                        );
                    }
                }

                if tgt.dist <= c.melee_reach + 0.25 && tgt.hitbox_los.any_los {
                    let cd_ready = env.player.swing_cooldown_progress >= c.min_attack_cooldown;
                    let falling_crit = !env.player.on_ground && env.player.velocity.y < -0.05;
                    let setup_jump_crit = env.player.on_ground
                        && !env.in_water
                        && !env.in_cobweb
                        && (!tgt.holding_shield || target_stunned)
                        && env.player.swing_cooldown_progress >= 0.55
                        && (tgt.hurt_time_ticks > 0
                            || tgt.airborne
                            || target_stunned
                            || tgt.dist <= 2.65
                            || tgt.in_cobweb);
                    let want_crit = falling_crit || setup_jump_crit;
                    let range_score = (1.0 - (tgt.dist - 2.6).max(0.0) / 1.5).clamp(0.35, 1.0);
                    let setup_hc = !c.sword_only_smp
                        && env.loadout.obsidian_slot.is_some()
                        && env.loadout.crystal_slot.is_some()
                        && tgt.on_ground;
                    let mut raw = if cd_ready {
                        0.66 + range_score * 0.22 + if falling_crit { 0.12 } else { 0.0 }
                    } else if setup_jump_crit {
                        0.58 + range_score * 0.18
                    } else {
                        0.36 + range_score * 0.18
                    };
                    if target_stunned {
                        raw = (raw + 0.12).min(1.0);
                    }
                    if setup_hc && cd_ready {
                        raw = (raw + 0.06).min(1.0);
                    }
                    push_score(
                        CombatCandidateAction::MeleeCritOrHit {
                            want_crit,
                            setup_hit_crystal: setup_hc,
                        },
                        raw,
                        c.melee_weight,
                        format!(
                            "1.9+ melee (dist={:.1}, cd={:.2}, crit={want_crit}, stun={target_stunned})",
                            tgt.dist, env.player.swing_cooldown_progress
                        ),
                    );
                }

                // Skill 3.3: Cross-Pearl Intercept on fleeing enemy pearl
                if let Some(pearl_slot) = env.loadout.pearl_slot {
                    if env.self_telemetry.pearl_cooldown_ticks == 0
                        && env.loadout.pearl_count >= 2
                        && env.effective_hp >= 13.5
                    {
                        if let Some(ep) = env
                            .enemy_pearls
                            .iter()
                            .find(|p| p.dist_to_self >= 7.0 && p.eta_ticks >= 4.0)
                        {
                            let lp = [
                                ep.predicted_landing.x.floor() as i32,
                                ep.predicted_landing.y.floor() as i32,
                                ep.predicted_landing.z.floor() as i32,
                            ];
                            push_score(
                                CombatCandidateAction::CrossPearlIntercept {
                                    pearl_slot,
                                    landing_pos: lp,
                                },
                                0.86,
                                1.32,
                                format!("Cross-pearl intercept to ({},{},{})", lp[0], lp[1], lp[2]),
                            );
                        }
                    }
                }

                // Mid-range bow poke & Skill 3.1 Aggro Pearl Chase (also punishes enemy XP-mend / gapple)
                if let Some(bow_slot) = env.loadout.bow_slot {
                    if env.loadout.arrow_count > 0
                        && tgt.dist >= 7.0
                        && tgt.dist <= 22.0
                        && tgt.hitbox_los.torso_los
                        && env.effective_hp >= 13.0
                    {
                        push_score(
                            CombatCandidateAction::BowShoot { bow_slot },
                            0.68,
                            1.15,
                            format!("Bow poke on {} at {:.1}m", tgt.tag, tgt.dist),
                        );
                    }
                }
                if let Some(pearl_slot) = env.loadout.pearl_slot {
                    let mend_or_gap_punish = (tgt.is_xp_mending || tgt.is_eating_gapple) && tgt.dist >= 6.5;
                    if env.self_telemetry.pearl_cooldown_ticks == 0
                        && env.loadout.pearl_count >= 2
                        && (tgt.dist >= 10.5 || mend_or_gap_punish)
                        && tgt.dist <= 26.0
                        && env.effective_hp >= 14.5
                        && tgt.hitbox_los.any_los
                    {
                        let raw = if mend_or_gap_punish { 0.88 } else { 0.76 };
                        push_score(
                            CombatCandidateAction::PearlChase { pearl_slot },
                            raw,
                            1.28,
                            format!(
                                "Aggro pearl {} onto {} ({:.1}m)",
                                if mend_or_gap_punish { "punish" } else { "chase" },
                                tgt.tag,
                                tgt.dist
                            ),
                        );
                    }
                }
            }
        }

        // 5. HEALING & ABSORPTION STACKING
        let safe_for_heal = tgt_opt.map_or(true, |t| t.dist >= 4.2 || !t.hitbox_los.torso_los);
        if env.effective_hp <= c.splash_heal_hp {
            if let Some(slot) = env.loadout.splash_heal_slot {
                let urg = ((c.splash_heal_hp - env.effective_hp) / 5.5 + 0.74).clamp(0.74, 1.0);
                push_score(
                    CombatCandidateAction::SplashHeal { slot },
                    urg,
                    1.85,
                    format!("Splash healing at hp={:.1}", env.effective_hp),
                );
            }
        }
        let need_pre_gap = env.player.hp <= 16.5 && env.player.absorption < 0.5 && safe_for_heal;
        if env.player.hp <= c.gapple_hp || env.player.hunger <= c.eat_hunger_threshold || need_pre_gap {
            if let Some(slot) = env.loadout.gapple_slot.or(env.loadout.food_slot) {
                let is_gapple = env.loadout.gapple_slot == Some(slot);
                let urgent_heal = env.player.hp <= c.gapple_hp || env.player.hunger <= c.eat_hunger_threshold;
                let hunger_frac = if env.player.hunger <= c.eat_hunger_threshold { 0.35 } else { 0.0 };
                let cover_bonus = if safe_for_heal { 0.18 } else { 0.0 };
                let raw = if env.player.hp <= 12.5 {
                    (0.76 + hp_missing_frac * 0.24 + hunger_frac + cover_bonus).clamp(0.0, 1.0)
                } else if urgent_heal {
                    (0.60 + hp_missing_frac * 0.40 + hunger_frac + cover_bonus).clamp(0.0, 1.0)
                } else {
                    0.56
                };
                let w = if env.player.hp <= 12.5 { 1.70 } else { c.healing_weight };
                push_score(
                    CombatCandidateAction::HealGapple { slot, is_gapple },
                    raw,
                    w,
                    format!(
                        "Eat {} (hp={:.1}, food={}, safe={safe_for_heal})",
                        if is_gapple { "gapple" } else { "food" },
                        env.player.hp,
                        env.player.hunger,
                    ),
                );
            }
        }

        // 6. POSITIONING FALLBACK / SPACING
        push_score(
            CombatCandidateAction::TacticalReposition,
            0.55,
            c.positioning_weight,
            "Spacing, circle-strafe, and terrain alignment".to_string(),
        );

        scores.sort_by(|a, b| {
            b.weighted_score
                .partial_cmp(&a.weighted_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let chosen = scores.first().cloned().unwrap_or(ScoredAction {
            action: CombatCandidateAction::TacticalReposition,
            raw_score: 0.5,
            weight: c.positioning_weight,
            weighted_score: 0.5 * c.positioning_weight,
            reason: "Default spacing".to_string(),
        });

        UtilityEvaluation {
            chosen,
            all_scores: scores,
        }
    }
}

// ============================================================================
// PvP Action & Movement Executor
// ============================================================================

#[derive(Debug, Clone)]
pub struct PvpExecutionOutput {
    pub intent: MotorIntent,
    pub commands: Vec<McControlCommand>,
    pub tactic_label: String,
    pub rationale: String,
}

pub struct PvpCombatExecutor {
    strafe_left: bool,
    strafe_ticks: u32,
    strafe_flip_interval: u32,
    w_tap_ticks_left: u8,
    s_tap_ticks_left: u8,
    hit_select_delay_ticks: u8,
    hit_select_cooldown_until_tick: u64,
    eat_ticks_left: u16,
    active_eat_slot: Option<u8>,
    shield_ticks_left: u8,
    offhand_shield_active: bool,
    splash_cooldown_ticks: u8,
    crit_jump_active: bool,
    crit_bait_active: bool,
    post_axe_swap_sword: bool,
    totem_delay_ticks: u8,
    armor_swap_sub: u8,
    bow_draw_ticks: u8,
    mlg_pickup_ticks: u8,
    last_action_tick: u64,
    last_web_tick: u64,
    last_pearl_tick: u64,
    last_xp_tick: u64,
    anchor_detonate_ready_tick: u64,
}

impl Default for PvpCombatExecutor {
    fn default() -> Self {
        Self {
            strafe_left: true,
            strafe_ticks: 0,
            strafe_flip_interval: 26,
            w_tap_ticks_left: 0,
            s_tap_ticks_left: 0,
            hit_select_delay_ticks: 0,
            hit_select_cooldown_until_tick: 0,
            eat_ticks_left: 0,
            active_eat_slot: None,
            shield_ticks_left: 0,
            offhand_shield_active: false,
            splash_cooldown_ticks: 0,
            crit_jump_active: false,
            crit_bait_active: false,
            post_axe_swap_sword: false,
            totem_delay_ticks: 0,
            armor_swap_sub: 0,
            bow_draw_ticks: 0,
            mlg_pickup_ticks: 0,
            last_action_tick: 0,
            last_web_tick: 0,
            last_pearl_tick: 0,
            last_xp_tick: 0,
            anchor_detonate_ready_tick: 0,
        }
    }
}

fn ensure_hotbar_slot(
    commands: &mut Vec<McControlCommand>,
    intent: &mut MotorIntent,
    current_slot: u8,
    target_slot: u8,
) {
    let ts = target_slot.clamp(1, 9);
    intent.desired_slot = Some(ts);
    if current_slot != ts {
        commands.push(McControlCommand::SelectSlot { slot: ts });
    }
}

impl PvpCombatExecutor {
    pub fn is_eating(&self) -> bool {
        self.eat_ticks_left > 0
    }

    fn cap_aim_delta(&self, current_yaw: f32, current_pitch: f32, goal_yaw: f32, goal_pitch: f32, dt_s: f32, cfg: &CombatUtilityConfig) -> (f32, f32) {
        let max_step = (cfg.max_turn_speed_deg_s * dt_s.max(0.01)).max(4.0);
        let dy = wrap_angle_deg(goal_yaw - current_yaw).clamp(-max_step, max_step);
        let dp = (goal_pitch - current_pitch).clamp(-max_step, max_step);
        (
            wrap_angle_deg(current_yaw + dy),
            (current_pitch + dp).clamp(-89.5, 89.5),
        )
    }

    pub fn apply_dynamic_strafe(&mut self, env: &EnvironmentState, intent: &mut MotorIntent) {
        self.strafe_ticks += 1;
        if env.probes.left.safety_score < 0.4 && env.probes.right.safety_score > env.probes.left.safety_score {
            self.strafe_left = false;
            self.strafe_ticks = 0;
        } else if env.probes.right.safety_score < 0.4 && env.probes.left.safety_score > env.probes.right.safety_score {
            self.strafe_left = true;
            self.strafe_ticks = 0;
        } else {
            let mut crosshair_dodged = false;
            if let Some(ref tgt) = env.primary_target {
                if tgt.dist <= 5.2 && tgt.target_facing_us_angle_deg < 48.0 {
                    let ref_yaw = look_angles(env.player.eye_position(), tgt.pos).0.to_radians();
                    let fwd = (-ref_yaw.sin(), ref_yaw.cos());
                    let left = (fwd.1, -fwd.0);
                    let to_us = (env.player.position.x - tgt.pos.x, env.player.position.z - tgt.pos.z);
                    let tip = (
                        tgt.eye_look_vec.x * tgt.dist - to_us.0,
                        tgt.eye_look_vec.z * tgt.dist - to_us.1,
                    );
                    let tip_dot_left = tip.0 * left.0 + tip.1 * left.1;
                    if tip_dot_left > 0.12 && env.probes.right.safety_score >= 0.4 {
                        self.strafe_left = false;
                        crosshair_dodged = true;
                    } else if tip_dot_left < -0.12 && env.probes.left.safety_score >= 0.4 {
                        self.strafe_left = true;
                        crosshair_dodged = true;
                    }
                }
            }
            if !crosshair_dodged && self.strafe_ticks >= self.strafe_flip_interval {
                self.strafe_ticks = 0;
                let pseudo = ((env.tick.wrapping_mul(1664525) + 1013904223) >> 16) % 24;
                self.strafe_flip_interval = 18 + pseudo as u32;
                self.strafe_left = !self.strafe_left;
            }
        }
        intent.move_a = self.strafe_left && env.probes.left.safety_score >= 0.3;
        intent.move_d = !self.strafe_left && env.probes.right.safety_score >= 0.3;
    }

    /// Executes the top-scoring `UtilityEvaluation` action with 1.9+ SMP/Crystal/Anchor mechanics and smooth footwork.
    pub fn execute(
        &mut self,
        eval: &UtilityEvaluation,
        env: &EnvironmentState,
        evaluator: &mut CombatUtilityEvaluator,
        dt_ms: u64,
    ) -> PvpExecutionOutput {
        let cfg = &evaluator.config;
        let dt_s = (dt_ms as f32 / 1000.0).max(0.01);
        let eye = env.player.eye_position();
        let mut intent = MotorIntent::default();
        let mut commands = Vec::new();
        let sword_slot = env.loadout.sword_slot.unwrap_or(1);

        if self.splash_cooldown_ticks > 0 {
            self.splash_cooldown_ticks -= 1;
        }
        if self.w_tap_ticks_left > 0 {
            self.w_tap_ticks_left -= 1;
        }
        if self.s_tap_ticks_left > 0 {
            self.s_tap_ticks_left -= 1;
        }
        if self.mlg_pickup_ticks > 0 {
            if self.mlg_pickup_ticks == 1 && env.player.on_ground && env.in_water {
                if let Some(eb) = env.loadout.empty_bucket_slot {
                    ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, eb);
                    intent.target_yaw_deg = Some(env.player.yaw_deg);
                    intent.target_pitch_deg = Some(88.5);
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                }
            }
            self.mlg_pickup_ticks -= 1;
        }

        // Default target tracking aim (predictive closest point on AABB when torso LOS is clear)
        if let Some(ref tgt) = env.primary_target {
            let aim_pt = if tgt.hitbox_los.torso_los {
                closest_point_on_target_aabb(eye, tgt.pos, tgt.vel)
            } else {
                tgt.hitbox_los.best_aim_point
            };
            let (gy, gp) = look_angles(eye, aim_pt);
            let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
            intent.target_yaw_deg = Some(sy);
            intent.target_pitch_deg = Some(sp);
            intent.target_id = Some(format!("mc-ent-{}", tgt.entity_id));
        }

        // Commit to finishing an active gapple/food eat unless a life-threatening emergency requires instant cancel
        let emergency_interrupt = matches!(
            eval.chosen.action,
            CombatCandidateAction::RestockTotem { .. }
                | CombatCandidateAction::FallClutch { .. }
                | CombatCandidateAction::HazardEscape
                | CombatCandidateAction::PearlEscape { .. }
                | CombatCandidateAction::DefensivePearlHang { .. }
        ) || (matches!(eval.chosen.action, CombatCandidateAction::SplashHeal { .. })
            && env.effective_hp <= 7.5);

        if self.eat_ticks_left > 0 {
            if emergency_interrupt {
                self.eat_ticks_left = 0;
                self.active_eat_slot = None;
                commands.push(McControlCommand::StopUsingItem);
            } else {
                self.eat_ticks_left -= 1;
                if let Some(es) = self.active_eat_slot {
                    ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, es);
                }
                if let Some(ref tgt) = env.primary_target {
                    if tgt.dist < 5.2 && env.probes.backward.safety_score >= 0.4 {
                        intent.move_s = true;
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
                if self.eat_ticks_left == 0 {
                    self.active_eat_slot = None;
                    commands.push(McControlCommand::StopUsingItem);
                }
                return PvpExecutionOutput {
                    intent,
                    commands,
                    tactic_label: "utility_heal_gapple".to_string(),
                    rationale: format!("Completing gapple/food eat ({} ticks left)", self.eat_ticks_left),
                };
            }
        }

        // Drop active offhand/mainhand shield or bow draw cleanly when switching to another action
        let is_blocking_action = matches!(
            eval.chosen.action,
            CombatCandidateAction::ProjectileDefend { use_shield: true }
                | CombatCandidateAction::ShieldBlockMelee
                | CombatCandidateAction::ReactiveShieldFlick
        );
        if self.offhand_shield_active && !is_blocking_action {
            self.offhand_shield_active = false;
            self.shield_ticks_left = 0;
            commands.push(McControlCommand::StopUsingItem);
        } else if self.shield_ticks_left > 0 {
            self.shield_ticks_left -= 1;
            if self.shield_ticks_left == 0 {
                self.offhand_shield_active = false;
                commands.push(McControlCommand::StopUsingItem);
            }
        }
        if self.bow_draw_ticks > 0 && !matches!(eval.chosen.action, CombatCandidateAction::BowShoot { .. }) {
            self.bow_draw_ticks = 0;
            commands.push(McControlCommand::StopUsingItem);
        }
        if !matches!(eval.chosen.action, CombatCandidateAction::CritBaitAxeStun { .. }) {
            self.crit_bait_active = false;
        }
        if self.post_axe_swap_sword && !matches!(eval.chosen.action, CombatCandidateAction::ShieldBreakAxe { .. }) {
            self.post_axe_swap_sword = false;
            ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
        }

        match &eval.chosen.action {
            CombatCandidateAction::RestockTotem { inventory_slot } => {
                let immediate = env.effective_hp <= 11.0
                    || env.loadout.min_armor_durability_pct <= 0.18
                    || env.self_telemetry.shield_cooldown_ticks > 0
                    || env.predicted_lethal_incoming_damage >= env.effective_hp;
                if immediate || self.totem_delay_ticks == 1 {
                    self.totem_delay_ticks = 0;
                    commands.push(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: *inventory_slot as i16,
                        button: 40,
                    });
                } else if self.totem_delay_ticks == 0 {
                    self.totem_delay_ticks = 2 + (env.tick % 2) as u8;
                } else {
                    self.totem_delay_ticks -= 1;
                }
                if env.primary_target.is_some() {
                    self.apply_dynamic_strafe(env, &mut intent);
                }
            }

            CombatCandidateAction::SwapOffhandShield { shield_inv_slot } => {
                if env.tick > self.last_action_tick + 1 {
                    self.last_action_tick = env.tick;
                    commands.push(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: *shield_inv_slot as i16,
                        button: 40,
                    });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::EquipArmorUpgrade {
                inv_slot,
                armor_slot,
                occupied,
            } => {
                let dst = 5 + *armor_slot as i16;
                if !occupied {
                    commands.push(McControlCommand::QuickMoveSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: *inv_slot as i16,
                    });
                    self.armor_swap_sub = 0;
                } else {
                    match self.armor_swap_sub {
                        0 => {
                            commands.push(McControlCommand::PickupSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: *inv_slot as i16,
                                button: 0,
                            });
                            self.armor_swap_sub = 1;
                        }
                        1 => {
                            commands.push(McControlCommand::PickupSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: dst,
                                button: 0,
                            });
                            self.armor_swap_sub = 2;
                        }
                        _ => {
                            commands.push(McControlCommand::PickupSlot {
                                container_id: 0,
                                state_id: 0,
                                slot: *inv_slot as i16,
                                button: 0,
                            });
                            self.armor_swap_sub = 0;
                        }
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::RestockHotbar {
                inv_slot,
                target_button,
                ..
            } => {
                if env.tick > self.last_action_tick + 1 {
                    self.last_action_tick = env.tick;
                    commands.push(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: *inv_slot as i16,
                        button: *target_button,
                    });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::FastInventoryRefill { swaps } => {
                evaluator.mark_refill_tick(env.tick);
                for &(inv_slot, target_button) in swaps {
                    commands.push(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: inv_slot as i16,
                        button: target_button,
                    });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::SwapBackupSword {
                inv_slot,
                target_button,
                ..
            } => {
                if env.tick > self.last_action_tick + 1 {
                    self.last_action_tick = env.tick;
                    commands.push(McControlCommand::SwapSlot {
                        container_id: 0,
                        state_id: 0,
                        slot: *inv_slot as i16,
                        button: *target_button,
                    });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::FallClutch { hotbar_slot, use_water } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *hotbar_slot);
                let (_, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, env.player.yaw_deg, 88.5, dt_s, cfg);
                intent.target_yaw_deg = Some(env.player.yaw_deg);
                intent.target_pitch_deg = Some(sp);
                if env.fall_distance_below <= 3.8 && (env.player.pitch_deg >= 55.0 || env.fall_distance_below <= 2.3) {
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                    if *use_water {
                        self.mlg_pickup_ticks = 6;
                    }
                }
            }

            CombatCandidateAction::HazardEscape => {
                if let Some(safe) = env.nearest_safe_escape {
                    let (gy, gp) = look_angles(eye, Vec3::new(safe.x, safe.y + 0.8, safe.z));
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                }
                intent.move_w = true;
                intent.sprint = !env.in_cobweb && !env.in_sweet_berry;
                intent.jump = true;
            }

            CombatCandidateAction::PearlEscape { pearl_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *pearl_slot);
                let away_yaw = env
                    .primary_target
                    .as_ref()
                    .map(|t| wrap_angle_deg(look_angles(eye, t.pos).0 + 180.0))
                    .unwrap_or(env.player.yaw_deg);
                let goal_pitch = -24.0;
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, away_yaw, goal_pitch, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                intent.move_w = true;
                intent.sprint = true;
                let aimed = env.player.active_slot == *pearl_slot
                    && wrap_angle_deg(away_yaw - env.player.yaw_deg).abs() <= 16.0
                    && (goal_pitch - env.player.pitch_deg).abs() <= 14.0;
                if aimed && env.tick > self.last_pearl_tick + 25 {
                    self.last_pearl_tick = env.tick;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                }
            }

            CombatCandidateAction::DefensivePearlHang { pearl_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *pearl_slot);
                let away_yaw = env
                    .primary_target
                    .as_ref()
                    .map(|t| wrap_angle_deg(look_angles(eye, t.pos).0 + 180.0))
                    .unwrap_or(env.player.yaw_deg);
                let goal_pitch = -62.0;
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, away_yaw, goal_pitch, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                intent.move_w = true;
                intent.sprint = true;
                let aimed = env.player.active_slot == *pearl_slot
                    && wrap_angle_deg(away_yaw - env.player.yaw_deg).abs() <= 16.0
                    && (goal_pitch - env.player.pitch_deg).abs() <= 14.0;
                if aimed && env.tick > self.last_pearl_tick + 20 {
                    self.last_pearl_tick = env.tick;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                }
            }

            CombatCandidateAction::CrossPearlIntercept { pearl_slot, landing_pos } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *pearl_slot);
                let land_v = Vec3::new(
                    landing_pos[0] as f32 + 0.5,
                    landing_pos[1] as f32 + 0.5,
                    landing_pos[2] as f32 + 0.5,
                );
                let (gy, gp) = solve_pearl_aim(eye, land_v, Vec3::ZERO);
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                intent.move_w = true;
                intent.sprint = true;
                let aimed = env.player.active_slot == *pearl_slot
                    && wrap_angle_deg(gy - env.player.yaw_deg).abs() <= 16.0
                    && (gp - env.player.pitch_deg).abs() <= 14.0;
                if aimed && env.tick > self.last_pearl_tick + 20 {
                    self.last_pearl_tick = env.tick;
                    evaluator.mark_pearl_punish(env.tick + 25);
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                    let follow_slot = env
                        .primary_target
                        .as_ref()
                        .filter(|t| t.holding_shield)
                        .and_then(|_| env.loadout.axe_slot)
                        .unwrap_or(sword_slot);
                    ensure_hotbar_slot(&mut commands, &mut intent, *pearl_slot, follow_slot);
                }
            }

            CombatCandidateAction::BlastFeetDefense => {
                if let Some((_, sup, face, _)) = env.best_feet_cover_block {
                    if let Some(blk_slot) = env.loadout.obsidian_slot.or(env.loadout.blocks_slot) {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, blk_slot);
                        let face_pos = Vec3::new(sup[0] as f32 + 0.5, sup[1] as f32 + 0.5, sup[2] as f32 + 0.5);
                        let (gy, gp) = look_angles(eye, face_pos);
                        let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                        intent.target_yaw_deg = Some(sy);
                        intent.target_pitch_deg = Some(sp);
                        if env.tick > self.last_action_tick {
                            self.last_action_tick = env.tick;
                            commands.push(McControlCommand::PlaceBlockAt {
                                x: sup[0],
                                y: sup[1],
                                z: sup[2],
                                face,
                            });
                        }
                    }
                }
                intent.sneak = true;
                if env.probes.backward.safety_score >= 0.4 {
                    intent.move_s = true;
                }
            }

            CombatCandidateAction::ProjectileDefend { use_shield } => {
                if *use_shield {
                    if let Some(proj) = env.incoming_projectiles.first() {
                        let (gy, gp) = look_angles(eye, proj.pos);
                        let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                        intent.target_yaw_deg = Some(sy);
                        intent.target_pitch_deg = Some(sp);
                        let hand = if env.loadout.has_offhand_shield {
                            1
                        } else if let Some(sh_slot) = env.loadout.shield_slot {
                            ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sh_slot);
                            0
                        } else {
                            0
                        };
                        if self.shield_ticks_left == 0 {
                            self.shield_ticks_left = 10;
                            self.offhand_shield_active = hand == 1;
                            commands.push(McControlCommand::UseHeldItem { hand });
                        }
                    }
                } else {
                    self.apply_dynamic_strafe(env, &mut intent);
                    intent.sprint = true;
                }
            }

            CombatCandidateAction::ReactiveShieldFlick => {
                self.shield_ticks_left = 4;
                if !self.offhand_shield_active {
                    self.offhand_shield_active = true;
                    commands.push(McControlCommand::UseHeldItem { hand: 1 });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::AngleBypassShield { strafe_sign } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                if *strafe_sign < 0 {
                    intent.move_a = true;
                    intent.move_d = false;
                } else {
                    intent.move_d = true;
                    intent.move_a = false;
                }
                intent.move_w = true;
                intent.sprint = true;
                if let Some(ref tgt) = env.primary_target {
                    if env.player.swing_cooldown_progress >= cfg.min_attack_cooldown
                        && tgt.dist <= cfg.melee_reach
                        && tgt.hitbox_los.any_los
                    {
                        intent.want_lmb = true;
                        self.w_tap_ticks_left = cfg.w_tap_ticks.clamp(1, 2);
                    }
                }
            }

            CombatCandidateAction::CritBaitAxeStun { axe_slot } => {
                if let Some(ref tgt) = env.primary_target {
                    let falling_crit = !env.player.on_ground && env.player.velocity.y < -0.05;
                    if tgt.holding_shield {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *axe_slot);
                        if env.player.active_slot == *axe_slot && tgt.dist <= cfg.melee_reach {
                            intent.want_lmb = true;
                            self.post_axe_swap_sword = true;
                            evaluator.mark_target_shield_disabled(env.tick + 100);
                        }
                    } else if env.player.on_ground {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                        intent.jump = true;
                        intent.sprint = false;
                        self.crit_bait_active = true;
                    } else if falling_crit {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                        intent.sprint = false;
                        if env.player.swing_cooldown_progress >= cfg.min_attack_cooldown
                            && tgt.dist <= cfg.melee_reach
                        {
                            intent.want_lmb = true;
                            self.crit_bait_active = false;
                        }
                    } else {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::ShieldBlockMelee => {
                self.shield_ticks_left = 3;
                if !self.offhand_shield_active {
                    self.offhand_shield_active = true;
                    commands.push(McControlCommand::UseHeldItem { hand: 1 });
                }
                if let Some(ref tgt) = env.primary_target {
                    if tgt.dist < cfg.melee_optimal_min && env.probes.backward.safety_score >= 0.4 {
                        intent.move_s = true;
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::DetonateCrystal { entity_id } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                if let Some(cry) = env.active_crystals.iter().find(|c| c.entity_id == *entity_id) {
                    let (gy, gp) = look_angles(eye, Vec3::new(cry.pos.x, cry.pos.y + 0.5, cry.pos.z));
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                }
                if env.tick > self.last_action_tick {
                    self.last_action_tick = env.tick;
                    commands.push(McControlCommand::AttackEntity {
                        entity_id: *entity_id,
                    });
                }
                if env.probes.backward.safety_score >= 0.45 {
                    intent.move_s = true;
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::PlaceCrystal { support, face, .. } => {
                if let Some(cry_slot) = env.loadout.crystal_slot {
                    ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, cry_slot);
                    let sup_center = Vec3::new(support[0] as f32 + 0.5, support[1] as f32 + 1.0, support[2] as f32 + 0.5);
                    let (gy, gp) = look_angles(eye, sup_center);
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                    if env.tick > self.last_action_tick {
                        self.last_action_tick = env.tick;
                        commands.push(McControlCommand::PlaceBlockAt {
                            x: support[0],
                            y: support[1],
                            z: support[2],
                            face: *face,
                        });
                    }
                }
                if let Some(ref tgt) = env.primary_target {
                    if tgt.dist < cfg.blast_optimal_min && env.probes.backward.safety_score >= 0.4 {
                        intent.move_s = true;
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::HitCrystalObsidianPlace { support, face, .. } => {
                if let Some(obs_slot) = env.loadout.obsidian_slot {
                    ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, obs_slot);
                    let sup_center = Vec3::new(support[0] as f32 + 0.5, support[1] as f32 + 0.5, support[2] as f32 + 0.5);
                    let (gy, gp) = look_angles(eye, sup_center);
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                    if env.tick > self.last_action_tick {
                        self.last_action_tick = env.tick;
                        commands.push(McControlCommand::PlaceBlockAt {
                            x: support[0],
                            y: support[1],
                            z: support[2],
                            face: *face,
                        });
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::AnchorCombo { block_pos, support, charges } => {
                let target_center = Vec3::new(
                    block_pos[0] as f32 + 0.5,
                    block_pos[1] as f32 + 0.5,
                    block_pos[2] as f32 + 0.5,
                );
                let (gy, gp) = look_angles(eye, target_center);
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);

                if let Some((sup, face)) = support {
                    if let Some(anc_slot) = env.loadout.anchor_slot {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, anc_slot);
                        if env.tick > self.last_action_tick {
                            self.last_action_tick = env.tick;
                            commands.push(McControlCommand::PlaceBlockAt {
                                x: sup[0],
                                y: sup[1],
                                z: sup[2],
                                face: *face,
                            });
                        }
                    }
                } else if *charges == 0 {
                    if let Some(glow_slot) = env.loadout.glowstone_slot {
                        ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, glow_slot);
                        if env.tick > self.last_action_tick {
                            self.last_action_tick = env.tick;
                            self.anchor_detonate_ready_tick = env.tick + 1;
                            commands.push(McControlCommand::PlaceBlockAt {
                                x: block_pos[0],
                                y: block_pos[1],
                                z: block_pos[2],
                                face: 1,
                            });
                        }
                    }
                } else {
                    let safe_slot = env.loadout.sword_slot.or(env.loadout.blocks_slot).unwrap_or(1);
                    ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, safe_slot);
                    if env.tick >= self.anchor_detonate_ready_tick && env.tick > self.last_action_tick {
                        self.last_action_tick = env.tick;
                        commands.push(McControlCommand::PlaceBlockAt {
                            x: block_pos[0],
                            y: block_pos[1],
                            z: block_pos[2],
                            face: 1,
                        });
                    }
                }
                if env.probes.backward.safety_score >= 0.45 {
                    intent.move_s = true;
                }
            }

            CombatCandidateAction::ShieldBreakAxe { axe_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *axe_slot);
                intent.move_w = env.probes.forward.safety_score >= 0.3;
                intent.sprint = true;
                intent.target_cps = 1.4;
                if let Some(ref tgt) = env.primary_target {
                    if tgt.dist <= cfg.melee_reach && env.player.active_slot == *axe_slot && env.tick > self.last_action_tick {
                        self.last_action_tick = env.tick;
                        intent.want_lmb = true;
                        self.post_axe_swap_sword = true;
                        evaluator.mark_target_shield_disabled(env.tick + 100);
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::CobwebTrap { cobweb_slot, target_feet } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *cobweb_slot);
                let ground_center = Vec3::new(
                    target_feet[0] as f32 + 0.5,
                    target_feet[1] as f32,
                    target_feet[2] as f32 + 0.5,
                );
                let (gy, gp) = look_angles(eye, ground_center);
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                if env.tick > self.last_web_tick + 25 {
                    self.last_web_tick = env.tick;
                    commands.push(McControlCommand::PlaceBlockAt {
                        x: target_feet[0],
                        y: target_feet[1] - 1,
                        z: target_feet[2],
                        face: 1,
                    });
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::MeleeCritOrHit { want_crit, setup_hit_crystal } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                intent.target_cps = 1.9;
                if let Some(ref tgt) = env.primary_target {
                    let falling_crit = !env.player.on_ground && env.player.velocity.y < -0.05;
                    let rising_for_crit = self.crit_jump_active && !env.player.on_ground && !falling_crit;

                    let hurt_uppercut_sync = env.player.on_ground
                        && !env.in_water
                        && !env.in_cobweb
                        && tgt.hurt_time_ticks >= 3
                        && tgt.hurt_time_ticks <= 6
                        && tgt.dist <= 3.15
                        && (!tgt.holding_shield || env.target_shield_disabled)
                        && env.player.swing_cooldown_progress >= 0.45;

                    if (*want_crit
                        && env.player.on_ground
                        && tgt.dist <= cfg.melee_reach + 0.35
                        && env.player.swing_cooldown_progress >= 0.55)
                        || hurt_uppercut_sync
                    {
                        intent.jump = true;
                        intent.sprint = false;
                        self.crit_jump_active = true;
                    } else if falling_crit {
                        self.crit_jump_active = false;
                    }

                    if tgt.dist < 2.25 && env.probes.backward.safety_score >= 0.4 && self.s_tap_ticks_left == 0 {
                        self.s_tap_ticks_left = 2;
                    }
                    if self.s_tap_ticks_left > 0 {
                        intent.move_s = true;
                    } else if tgt.dist > cfg.melee_optimal_max && env.probes.forward.safety_score >= 0.3 {
                        intent.move_w = self.w_tap_ticks_left == 0;
                    } else if tgt.dist >= cfg.melee_optimal_min - 0.35 {
                        intent.move_w = self.w_tap_ticks_left == 0;
                    }

                    let aiming_crit = *want_crit || falling_crit || rising_for_crit || hurt_uppercut_sync;
                    intent.sprint = intent.move_w && !aiming_crit;

                    let flat_neutral_opener = !aiming_crit
                        && env.player.on_ground
                        && env.player.hurt_time_ticks == 0
                        && tgt.hurt_time_ticks == 0
                        && tgt.dist >= 2.75
                        && tgt.dist <= 3.05;
                    if flat_neutral_opener && self.hit_select_delay_ticks == 0 && env.tick >= self.hit_select_cooldown_until_tick {
                        self.hit_select_delay_ticks = 2;
                        self.hit_select_cooldown_until_tick = env.tick + 18;
                    }
                    let holding_hit_select = if self.hit_select_delay_ticks > 0 && !falling_crit {
                        self.hit_select_delay_ticks -= 1;
                        true
                    } else {
                        false
                    };

                    let ready_crit = falling_crit || !aiming_crit;
                    let swing_ok = ready_crit
                        && !holding_hit_select
                        && tgt.hurt_time_ticks <= 2
                        && env.player.swing_cooldown_progress >= cfg.min_attack_cooldown
                        && tgt.dist <= cfg.melee_reach
                        && tgt.hitbox_los.any_los;
                    if swing_ok {
                        intent.want_lmb = true;
                        self.w_tap_ticks_left = cfg.w_tap_ticks.clamp(1, 2);
                        if !aiming_crit
                            && env.player.on_ground
                            && !env.target_shield_disabled
                            && env.loadout.has_offhand_shield
                            && !tgt.holding_axe
                            && env.self_telemetry.shield_cooldown_ticks == 0
                            && env.tick % 3 == 0
                            && !self.offhand_shield_active
                        {
                            self.shield_ticks_left = 1;
                            self.offhand_shield_active = true;
                            commands.push(McControlCommand::UseHeldItem { hand: 1 });
                        }
                        if *setup_hit_crystal {
                            evaluator.arm_hit_crystal(env.tick);
                        }
                    }
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::BowShoot { bow_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *bow_slot);
                if let Some(ref tgt) = env.primary_target {
                    let torso = Vec3::new(tgt.pos.x, tgt.pos.y + 1.15, tgt.pos.z);
                    let (gy, raw_gp) = look_angles(eye, torso);
                    let drop_comp = (tgt.dist * 0.55).min(14.0);
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, raw_gp - drop_comp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                }
                if self.bow_draw_ticks == 0 {
                    self.bow_draw_ticks = 1;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                } else if self.bow_draw_ticks >= 16 {
                    self.bow_draw_ticks = 0;
                    commands.push(McControlCommand::StopUsingItem);
                } else {
                    self.bow_draw_ticks += 1;
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::PearlChase { pearl_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *pearl_slot);
                intent.move_w = true;
                intent.sprint = true;
                if let Some(ref tgt) = env.primary_target {
                    let (gy, gp) = solve_pearl_aim(eye, tgt.pos, tgt.vel);
                    let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, gy, gp, dt_s, cfg);
                    intent.target_yaw_deg = Some(sy);
                    intent.target_pitch_deg = Some(sp);
                    let aimed = env.player.active_slot == *pearl_slot
                        && wrap_angle_deg(gy - env.player.yaw_deg).abs() <= 16.0
                        && (gp - env.player.pitch_deg).abs() <= 14.0;
                    if aimed && env.tick > self.last_pearl_tick + 30 {
                        self.last_pearl_tick = env.tick;
                        evaluator.mark_pearl_punish(env.tick + 25);
                        commands.push(McControlCommand::UseHeldItem { hand: 0 });
                        let follow_slot = if tgt.holding_shield {
                            env.loadout.axe_slot.unwrap_or(sword_slot)
                        } else {
                            sword_slot
                        };
                        ensure_hotbar_slot(&mut commands, &mut intent, *pearl_slot, follow_slot);
                    }
                }
            }

            CombatCandidateAction::SplashBuffCombo {
                strength_slot,
                speed_slot,
                fire_res_slot,
            } => {
                intent.move_w = true;
                let goal_pitch = if intent.move_w { 82.0 } else { 87.5 };
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, env.player.yaw_deg, goal_pitch, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                if env.player.pitch_deg >= 68.0 {
                    let mut cur_slot = env.player.active_slot;
                    for slot_opt in [*strength_slot, *speed_slot, *fire_res_slot] {
                        if let Some(s) = slot_opt {
                            ensure_hotbar_slot(&mut commands, &mut intent, cur_slot, s);
                            cur_slot = s;
                            commands.push(McControlCommand::UseHeldItem { hand: 0 });
                        }
                    }
                    ensure_hotbar_slot(&mut commands, &mut intent, cur_slot, sword_slot);
                    evaluator.mark_buff_splashed(
                        env.tick,
                        strength_slot.is_some(),
                        speed_slot.is_some(),
                        fire_res_slot.is_some(),
                    );
                }
            }

            CombatCandidateAction::XpMendArmor { xp_slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *xp_slot);
                self.apply_dynamic_strafe(env, &mut intent);
                let goal_pitch = if intent.move_w { 82.0 } else { 87.5 };
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, env.player.yaw_deg, goal_pitch, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                if env.player.pitch_deg >= 68.0 && env.tick > self.last_xp_tick {
                    self.last_xp_tick = env.tick;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                }
            }

            CombatCandidateAction::SplashHeal { slot } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *slot);
                intent.move_w = true;
                let goal_pitch = if intent.move_w { 82.0 } else { 87.5 };
                let (sy, sp) = self.cap_aim_delta(env.player.yaw_deg, env.player.pitch_deg, env.player.yaw_deg, goal_pitch, dt_s, cfg);
                intent.target_yaw_deg = Some(sy);
                intent.target_pitch_deg = Some(sp);
                if env.player.pitch_deg >= 68.0 && self.splash_cooldown_ticks == 0 {
                    self.splash_cooldown_ticks = 14;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                    ensure_hotbar_slot(&mut commands, &mut intent, *slot, sword_slot);
                }
            }

            CombatCandidateAction::HealGapple { slot, .. } => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, *slot);
                self.active_eat_slot = Some(*slot);
                if self.eat_ticks_left == 0 {
                    self.eat_ticks_left = 34;
                    commands.push(McControlCommand::UseHeldItem { hand: 0 });
                }
                if env.probes.backward.safety_score >= 0.4 {
                    intent.move_s = true;
                }
                self.apply_dynamic_strafe(env, &mut intent);
            }

            CombatCandidateAction::TacticalReposition => {
                ensure_hotbar_slot(&mut commands, &mut intent, env.player.active_slot, sword_slot);
                if let Some(ref tgt) = env.primary_target {
                    let blast_ranged = !cfg.sword_only_smp && env.loadout.crystal_slot.is_some();
                    let want_min = if blast_ranged { cfg.blast_optimal_min } else { cfg.melee_optimal_min };
                    let want_max = if blast_ranged { cfg.blast_optimal_max } else { cfg.melee_optimal_max };
                    if tgt.dist > want_max && env.probes.forward.safety_score >= 0.35 {
                        intent.move_w = true;
                        intent.sprint = tgt.dist > want_max + 1.0;
                        if env.probes.forward.ledge_jumpable && env.player.on_ground {
                            intent.jump = true;
                        }
                    } else if tgt.dist < want_min - 0.3 && env.probes.backward.safety_score >= 0.4 {
                        intent.move_s = true;
                    }
                    self.apply_dynamic_strafe(env, &mut intent);
                }
            }
        }

        PvpExecutionOutput {
            intent,
            commands,
            tactic_label: eval.chosen.action.label().to_string(),
            rationale: format!(
                "{} (u={:.2}): {}",
                eval.chosen.action.label(),
                eval.chosen.weighted_score,
                eval.chosen.reason
            ),
        }
    }
}

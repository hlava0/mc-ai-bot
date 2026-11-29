//! Environmental perception, MC 26.2 chunk terrain decoding, entity/item classification,
//! and unified situation awareness for human-like decision making.

use crate::perception::{
    EntityKind, HotbarSlot, ItemKind, OwnPlayerState, SceneEntity, Vec3, VisibleVoxelMap,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockKind {
    Air = 0,
    Solid = 1,
    Water = 2,
    Lava = 3,
    Fire = 4,
    Cobweb = 5,
    Hazard = 6,
    Shulker = 7,
    Obsidian = 8,
    Bedrock = 9,
    AnchorUncharged = 10,
    AnchorCharged1 = 11,
    AnchorCharged2 = 12,
    AnchorCharged3 = 13,
    AnchorCharged4 = 14,
    SweetBerry = 15,
    CraftingTable = 16,
    EnderChest = 17,
    Chest = 18,
}

impl BlockKind {
    pub fn is_crystal_base(self) -> bool {
        matches!(self, BlockKind::Obsidian | BlockKind::Bedrock)
    }

    pub fn anchor_charges(self) -> Option<u8> {
        match self {
            BlockKind::AnchorUncharged => Some(0),
            BlockKind::AnchorCharged1 => Some(1),
            BlockKind::AnchorCharged2 => Some(2),
            BlockKind::AnchorCharged3 => Some(3),
            BlockKind::AnchorCharged4 => Some(4),
            _ => None,
        }
    }

    pub fn is_blast_shield(self) -> bool {
        is_block_solid(self)
    }
}

/// Exact MC 26.2 block-state ID classification (derived from server `--reports` `blocks.json`).
pub fn classify_block_state(state_id: i32) -> BlockKind {
    match state_id {
        0 | 15292 | 15293 | 2248 | 12923..=12924 => BlockKind::Air,
        86..=101 => BlockKind::Water,
        102..=117 => BlockKind::Lava,
        3375..=3887 => BlockKind::Fire,
        2247 => BlockKind::Cobweb,
        20941..=20944 => BlockKind::SweetBerry,
        14845 | 6929..=6944 | 27162 => BlockKind::Hazard,
        5310 => BlockKind::CraftingTable,
        9575..=9582 => BlockKind::EnderChest,
        3987..=4010 | 11207..=11230 | 20742..=20753 => BlockKind::Chest,
        14864..=14965 => BlockKind::Shulker,
        3369 | 21820 => BlockKind::Obsidian,
        85 => BlockKind::Bedrock,
        21821 => BlockKind::AnchorUncharged,
        21822 => BlockKind::AnchorCharged1,
        21823 => BlockKind::AnchorCharged2,
        21824 => BlockKind::AnchorCharged3,
        21825 => BlockKind::AnchorCharged4,
        _ => BlockKind::Solid,
    }
}

pub fn is_block_solid(kind: BlockKind) -> bool {
    matches!(
        kind,
        BlockKind::Solid
            | BlockKind::Shulker
            | BlockKind::Obsidian
            | BlockKind::Bedrock
            | BlockKind::AnchorUncharged
            | BlockKind::AnchorCharged1
            | BlockKind::AnchorCharged2
            | BlockKind::AnchorCharged3
            | BlockKind::AnchorCharged4
            | BlockKind::Hazard
            | BlockKind::CraftingTable
            | BlockKind::EnderChest
            | BlockKind::Chest
    )
}

#[derive(Debug, Clone)]
pub enum ChunkSection {
    Uniform(BlockKind),
    Dense(Box<[BlockKind; 4096]>),
}

impl ChunkSection {
    #[inline]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> BlockKind {
        match self {
            ChunkSection::Uniform(k) => *k,
            ChunkSection::Dense(arr) => arr[((ly & 0xF) << 8) | ((lz & 0xF) << 4) | (lx & 0xF)],
        }
    }

    pub fn set(&mut self, lx: usize, ly: usize, lz: usize, kind: BlockKind) {
        let idx = ((ly & 0xF) << 8) | ((lz & 0xF) << 4) | (lx & 0xF);
        match self {
            ChunkSection::Uniform(k) if *k == kind => {}
            ChunkSection::Uniform(k) => {
                let mut arr = Box::new([*k; 4096]);
                arr[idx] = kind;
                *self = ChunkSection::Dense(arr);
            }
            ChunkSection::Dense(arr) => {
                arr[idx] = kind;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChunkColumn {
    pub min_y: i32,
    pub sections: Vec<ChunkSection>,
}

/// Decoded loaded chunks for ground/water/lava/ledge/cliff physics and situational awareness.
#[derive(Debug, Clone)]
pub struct ChunkWorld {
    columns: HashMap<(i32, i32), ChunkColumn>,
    pub min_y: i32,
}

impl Default for ChunkWorld {
    fn default() -> Self {
        Self {
            columns: HashMap::new(),
            min_y: -64,
        }
    }
}

impl ChunkWorld {
    pub fn insert_column(&mut self, cx: i32, cz: i32, col: ChunkColumn) {
        if self.columns.len() >= 196 && !self.columns.contains_key(&(cx, cz)) {
            if let Some(evict) = self.columns.keys().next().copied() {
                self.columns.remove(&evict);
            }
        }
        self.columns.insert((cx, cz), col);
    }

    pub fn forget_chunk(&mut self, cx: i32, cz: i32) {
        self.columns.remove(&(cx, cz));
    }

    pub fn has_chunk(&self, cx: i32, cz: i32) -> bool {
        self.columns.contains_key(&(cx, cz))
    }

    pub fn get_block(&self, x: i32, y: i32, z: i32) -> BlockKind {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        let Some(col) = self.columns.get(&(cx, cz)) else {
            return BlockKind::Air;
        };
        let sec_idx = (y - col.min_y).div_euclid(16);
        if sec_idx < 0 || (sec_idx as usize) >= col.sections.len() {
            return BlockKind::Air;
        }
        let lx = x.rem_euclid(16) as usize;
        let ly = (y - col.min_y).rem_euclid(16) as usize;
        let lz = z.rem_euclid(16) as usize;
        col.sections[sec_idx as usize].get(lx, ly, lz)
    }

    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        is_block_solid(self.get_block(x, y, z))
    }

    pub fn set_block_state(&mut self, x: i32, y: i32, z: i32, state_id: i32) {
        let cx = x.div_euclid(16);
        let cz = z.div_euclid(16);
        let Some(col) = self.columns.get_mut(&(cx, cz)) else {
            return;
        };
        let sec_idx = (y - col.min_y).div_euclid(16);
        if sec_idx < 0 || (sec_idx as usize) >= col.sections.len() {
            return;
        }
        let lx = x.rem_euclid(16) as usize;
        let ly = (y - col.min_y).rem_euclid(16) as usize;
        let lz = z.rem_euclid(16) as usize;
        col.sections[sec_idx as usize].set(lx, ly, lz, classify_block_state(state_id));
    }

    pub fn to_local_voxels(&self, center: Vec3, radius: i32) -> VisibleVoxelMap {
        let mut map = VisibleVoxelMap::new();
        let cx = center.x.floor() as i32;
        let cy = center.y.floor() as i32;
        let cz = center.z.floor() as i32;
        let r = radius.clamp(1, 20);
        for x in (cx - r)..=(cx + r) {
            for z in (cz - r)..=(cz + r) {
                for y in (cy - 4)..=(cy + 5) {
                    let kind = self.get_block(x, y, z);
                    if is_block_solid(kind) {
                        map.set_solid(x, y, z);
                    }
                    if matches!(kind, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard) {
                        map.set_hazard(x, y, z);
                    }
                }
            }
        }
        map
    }

    pub fn find_nearest_block(&self, center: Vec3, kind: BlockKind, max_radius: i32) -> Option<[i32; 3]> {
        let cx = center.x.floor() as i32;
        let cy = center.y.floor() as i32;
        let cz = center.z.floor() as i32;
        let r = max_radius.clamp(1, 32);
        let mut best: Option<(f32, [i32; 3])> = None;
        for dx in -r..=r {
            for dz in -r..=r {
                let x = cx + dx;
                let z = cz + dz;
                if !self.has_chunk(x.div_euclid(16), z.div_euclid(16)) {
                    continue;
                }
                for dy in -4..=6 {
                    let y = cy + dy;
                    if self.get_block(x, y, z) == kind {
                        let d2 = ((x as f32 + 0.5) - center.x).powi(2)
                            + ((y as f32 + 0.5) - center.y).powi(2)
                            + ((z as f32 + 0.5) - center.z).powi(2);
                        if best.map_or(true, |(bd, _)| d2 < bd) {
                            best = Some((d2, [x, y, z]));
                        }
                    }
                }
            }
        }
        best.map(|(_, pos)| pos)
    }

    pub fn find_adjacent_place_spot(&self, center: Vec3) -> Option<[i32; 3]> {
        let px = center.x.floor() as i32;
        let py = (center.y + 0.1).floor() as i32;
        let pz = center.z.floor() as i32;
        let mut best: Option<(f32, [i32; 3])> = None;
        for dx in -3i32..=3 {
            for dz in -3i32..=3 {
                let x = px + dx;
                let z = pz + dz;
                if x == px && z == pz {
                    continue;
                }
                if !self.has_chunk(x.div_euclid(16), z.div_euclid(16)) {
                    continue;
                }
                for dy in -1i32..=2 {
                    let y = py + dy;
                    if matches!(self.get_block(x, y, z), BlockKind::Air)
                        && self.is_solid(x, y - 1, z)
                        && !self.is_solid(x, y + 1, z)
                    {
                        let dist = (((x as f32 + 0.5) - center.x).powi(2)
                            + ((z as f32 + 0.5) - center.z).powi(2))
                        .sqrt();
                        if (1.3..=3.3).contains(&dist) && best.map_or(true, |(bd, _)| dist < bd) {
                            best = Some((dist, [x, y, z]));
                        }
                    }
                }
            }
        }
        best.map(|(_, pos)| pos)
    }
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8, String> {
    if *pos >= data.len() {
        return Err("EOF u8".into());
    }
    let v = data[*pos];
    *pos += 1;
    Ok(v)
}

fn read_i16(data: &[u8], pos: &mut usize) -> Result<i16, String> {
    if *pos + 2 > data.len() {
        return Err("EOF i16".into());
    }
    let v = i16::from_be_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_i64(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    if *pos + 8 > data.len() {
        return Err("EOF i64".into());
    }
    let v = i64::from_be_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos += 8;
    Ok(v)
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    let mut num = 0i32;
    let mut shift = 0u32;
    loop {
        let b = read_u8(data, pos)?;
        num |= ((b & 0x7f) as i32) << shift;
        if (b & 0x80) == 0 {
            return Ok(num);
        }
        shift += 7;
        if shift >= 35 {
            return Err("varint overflow".into());
        }
    }
}

/// Decodes MC 26.2 `LevelChunkSection[]` from `ClientboundLevelChunkWithLightPacket` section bytes.
pub fn decode_chunk_sections(data: &[u8], min_y: i32) -> Result<ChunkColumn, String> {
    let mut pos = 0usize;
    let mut sections = Vec::with_capacity(24);
    while pos < data.len() && sections.len() < 24 {
        let _non_empty = read_i16(data, &mut pos)?;
        let _fluid_count = read_i16(data, &mut pos)?;

        let bpe = read_u8(data, &mut pos)?;
        let section = if bpe == 0 {
            let single_state = read_varint(data, &mut pos)?;
            ChunkSection::Uniform(classify_block_state(single_state))
        } else if bpe <= 8 {
            let pal_len = read_varint(data, &mut pos)?.clamp(0, 4096) as usize;
            let mut palette = Vec::with_capacity(pal_len);
            for _ in 0..pal_len {
                palette.push(classify_block_state(read_varint(data, &mut pos)?));
            }
            let per_long = (64usize / bpe as usize).max(1);
            let num_longs = (4096 + per_long - 1) / per_long;
            let mask = (1u64 << bpe) - 1;
            let mut blocks = Box::new([BlockKind::Air; 4096]);
            let mut idx = 0usize;
            for _ in 0..num_longs {
                let raw = read_i64(data, &mut pos)? as u64;
                for slot in 0..per_long {
                    if idx >= 4096 {
                        break;
                    }
                    let pal_idx = ((raw >> (slot * bpe as usize)) & mask) as usize;
                    blocks[idx] = palette.get(pal_idx).copied().unwrap_or(BlockKind::Air);
                    idx += 1;
                }
            }
            ChunkSection::Dense(blocks)
        } else {
            let per_long = (64usize / bpe as usize).max(1);
            let num_longs = (4096 + per_long - 1) / per_long;
            let mask = if bpe >= 64 { u64::MAX } else { (1u64 << bpe) - 1 };
            let mut blocks = Box::new([BlockKind::Air; 4096]);
            let mut idx = 0usize;
            for _ in 0..num_longs {
                let raw = read_i64(data, &mut pos)? as u64;
                for slot in 0..per_long {
                    if idx >= 4096 {
                        break;
                    }
                    let state_id = ((raw >> (slot * bpe as usize)) & mask) as i32;
                    blocks[idx] = classify_block_state(state_id);
                    idx += 1;
                }
            }
            ChunkSection::Dense(blocks)
        };
        sections.push(section);

        // Biomes PalettedContainer (4x4x4 = 64 entries)
        let b_bpe = read_u8(data, &mut pos)?;
        if b_bpe == 0 {
            let _ = read_varint(data, &mut pos)?;
        } else if b_bpe <= 3 {
            let b_pal_len = read_varint(data, &mut pos)?.clamp(0, 64) as usize;
            for _ in 0..b_pal_len {
                let _ = read_varint(data, &mut pos)?;
            }
            let per_long = (64usize / b_bpe as usize).max(1);
            let num_longs = (64 + per_long - 1) / per_long;
            let bytes = num_longs * 8;
            if pos + bytes > data.len() {
                return Err("EOF skipping indirect biome longs".into());
            }
            pos += bytes;
        } else {
            let per_long = (64usize / b_bpe as usize).max(1);
            let num_longs = (64 + per_long - 1) / per_long;
            let bytes = num_longs * 8;
            if pos + bytes > data.len() {
                return Err("EOF skipping direct biome longs".into());
            }
            pos += bytes;
        }
    }
    Ok(ChunkColumn { min_y, sections })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityCategory {
    Player,
    Creeper,
    HostileMelee,
    HostileRanged,
    Projectile,
    Explosive,
    PassiveOrItem,
}

/// Exact MC 26.2 `minecraft:entity_type` protocol ID classification.
pub fn classify_mc_entity_type(etype: i32) -> (EntityKind, &'static str, EntityCategory) {
    match etype {
        156 => (EntityKind::Player, "player", EntityCategory::Player),
        32 => (EntityKind::Mob, "creeper", EntityCategory::Creeper),
        151 => (EntityKind::Mob, "zombie", EntityCategory::HostileMelee),
        67 => (EntityKind::Mob, "husk", EntityCategory::HostileMelee),
        38 => (EntityKind::Mob, "drowned", EntityCategory::HostileMelee),
        124 => (EntityKind::Mob, "spider", EntityCategory::HostileMelee),
        22 => (EntityKind::Mob, "cave_spider", EntityCategory::HostileMelee),
        41 => (EntityKind::Mob, "enderman", EntityCategory::HostileMelee),
        141 => (EntityKind::Mob, "vindicator", EntityCategory::HostileMelee),
        109 => (EntityKind::Mob, "ravager", EntityCategory::HostileMelee),
        143 => (EntityKind::Mob, "warden", EntityCategory::HostileMelee),
        117 => (EntityKind::Mob, "slime", EntityCategory::HostileMelee),
        80 => (EntityKind::Mob, "magma_cube", EntityCategory::HostileMelee),
        99 => (EntityKind::Mob, "phantom", EntityCategory::HostileMelee),
        102 => (EntityKind::Mob, "piglin_brute", EntityCategory::HostileMelee),
        64 => (EntityKind::Mob, "hoglin", EntityCategory::HostileMelee),
        115 => (EntityKind::Mob, "skeleton", EntityCategory::HostileRanged),
        128 => (EntityKind::Mob, "stray", EntityCategory::HostileRanged),
        16 => (EntityKind::Mob, "bogged", EntityCategory::HostileRanged),
        147 => (EntityKind::Mob, "wither_skeleton", EntityCategory::HostileRanged),
        14 => (EntityKind::Mob, "blaze", EntityCategory::HostileRanged),
        57 => (EntityKind::Mob, "ghast", EntityCategory::HostileRanged),
        103 => (EntityKind::Mob, "pillager", EntityCategory::HostileRanged),
        145 => (EntityKind::Mob, "witch", EntityCategory::HostileRanged),
        17 => (EntityKind::Mob, "breeze", EntityCategory::HostileRanged),
        6 => (EntityKind::Projectile, "arrow", EntityCategory::Projectile),
        123 => (EntityKind::Projectile, "spectral_arrow", EntityCategory::Projectile),
        136 => (EntityKind::Projectile, "trident", EntityCategory::Projectile),
        52 => (EntityKind::Projectile, "fireball", EntityCategory::Projectile),
        118 => (EntityKind::Projectile, "small_fireball", EntityCategory::Projectile),
        144 => (EntityKind::Projectile, "wind_charge", EntityCategory::Projectile),
        18 => (EntityKind::Projectile, "breeze_wind_charge", EntityCategory::Projectile),
        45 => (EntityKind::EndCrystal, "end_crystal", EntityCategory::Explosive),
        133 => (EntityKind::EndCrystal, "tnt", EntityCategory::Explosive),
        71 => (EntityKind::Mob, "item", EntityCategory::PassiveOrItem),
        _ => (EntityKind::Mob, "mob", EntityCategory::PassiveOrItem),
    }
}

#[derive(Debug, Clone)]
pub struct InventoryLoadout {
    pub sword_slot: Option<u8>,
    pub axe_slot: Option<u8>,
    pub mace_slot: Option<u8>,
    pub bow_slot: Option<u8>,
    pub gapple_slot: Option<u8>,
    pub splash_heal_slot: Option<u8>,
    pub splash_strength_slot: Option<u8>,
    pub splash_speed_slot: Option<u8>,
    pub splash_fire_res_slot: Option<u8>,
    pub drink_potion_slot: Option<u8>,
    pub xp_bottle_slot: Option<u8>,
    pub food_slot: Option<u8>,
    pub pearl_slot: Option<u8>,
    pub water_bucket_slot: Option<u8>,
    pub empty_bucket_slot: Option<u8>,
    pub cobweb_slot: Option<u8>,
    pub blocks_slot: Option<u8>,
    pub shield_slot: Option<u8>,
    pub hotbar_totem_slot: Option<u8>,
    pub crystal_slot: Option<u8>,
    pub obsidian_slot: Option<u8>,
    pub anchor_slot: Option<u8>,
    pub glowstone_slot: Option<u8>,
    pub offhand_item_id: Option<i32>,
    pub has_offhand_totem: bool,
    pub has_offhand_shield: bool,
    pub reserve_totem_slot: Option<u16>,
    pub reserve_gapple_slot: Option<u16>,
    pub reserve_splash_heal_slot: Option<u16>,
    pub reserve_strength_slot: Option<u16>,
    pub reserve_speed_slot: Option<u16>,
    pub reserve_fire_res_slot: Option<u16>,
    pub reserve_xp_slot: Option<u16>,
    pub reserve_pearl_slot: Option<u16>,
    pub reserve_shield_slot: Option<u16>,
    pub reserve_sword_slot: Option<u16>,
    pub reserve_axe_slot: Option<u16>,
    pub backup_sword_slot: Option<u16>,
    pub backup_sword_has_kb_or_fire: bool,
    pub main_sword_has_kb_or_fire: bool,
    pub reserve_armor_upgrade: Option<(u16, u8, bool)>,
    pub armor_pieces: u8,
    pub armor_durability_pct: [f32; 4],
    pub min_armor_durability_pct: f32,
    pub lowest_armor_piece: Option<u8>,
    pub arrow_count: i32,
    pub gapple_count: i32,
    pub splash_heal_count: i32,
    pub pearl_count: i32,
    pub xp_bottle_count: i32,
    pub hotbar_pearl_stack: i32,
    pub hotbar_gapple_stack: i32,
}

impl Default for InventoryLoadout {
    fn default() -> Self {
        Self {
            sword_slot: None,
            axe_slot: None,
            mace_slot: None,
            bow_slot: None,
            gapple_slot: None,
            splash_heal_slot: None,
            splash_strength_slot: None,
            splash_speed_slot: None,
            splash_fire_res_slot: None,
            drink_potion_slot: None,
            xp_bottle_slot: None,
            food_slot: None,
            pearl_slot: None,
            water_bucket_slot: None,
            empty_bucket_slot: None,
            cobweb_slot: None,
            blocks_slot: None,
            shield_slot: None,
            hotbar_totem_slot: None,
            crystal_slot: None,
            obsidian_slot: None,
            anchor_slot: None,
            glowstone_slot: None,
            offhand_item_id: None,
            has_offhand_totem: false,
            has_offhand_shield: false,
            reserve_totem_slot: None,
            reserve_gapple_slot: None,
            reserve_splash_heal_slot: None,
            reserve_strength_slot: None,
            reserve_speed_slot: None,
            reserve_fire_res_slot: None,
            reserve_xp_slot: None,
            reserve_pearl_slot: None,
            reserve_shield_slot: None,
            reserve_sword_slot: None,
            reserve_axe_slot: None,
            backup_sword_slot: None,
            backup_sword_has_kb_or_fire: false,
            main_sword_has_kb_or_fire: false,
            reserve_armor_upgrade: None,
            armor_pieces: 0,
            armor_durability_pct: [1.0; 4],
            min_armor_durability_pct: 1.0,
            lowest_armor_piece: None,
            arrow_count: 0,
            gapple_count: 0,
            splash_heal_count: 0,
            pearl_count: 0,
            xp_bottle_count: 0,
            hotbar_pearl_stack: 0,
            hotbar_gapple_stack: 0,
        }
    }
}

fn mc_item_to_hotbar_kind(item_id: i32) -> ItemKind {
    match item_id {
        939 | 944 | 949 | 954 | 959 | 964 | 969 | 1253 | 1326..=1332 => ItemKind::Sword,
        942 | 947 | 952 | 957 | 962 | 967 | 972 => ItemKind::Axe,
        1082 => ItemKind::FishingRod,
        922 | 1370 => ItemKind::Bow,
        1014 | 1015 => ItemKind::GoldenApple,
        1321 => ItemKind::SplashHeal,
        1144 => ItemKind::EnderPearl,
        1041 => ItemKind::WaterBucket,
        62..=74 | 349 | 387 | 395 | 228 | 1415 => ItemKind::Blocks,
        1325 => ItemKind::Shield,
        1312 => ItemKind::EndCrystal,
        1428 => ItemKind::RespawnAnchor,
        _ => ItemKind::Empty,
    }
}

pub fn analyze_inventory(inv: &HashMap<u16, (i32, i32)>) -> InventoryLoadout {
    analyze_inventory_with_meta(inv, &HashMap::new())
}

pub fn analyze_inventory_with_meta(
    inv: &HashMap<u16, (i32, i32)>,
    slot_meta: &HashMap<u16, crate::mc_client::SlotMeta>,
) -> InventoryLoadout {
    use crate::mc_client::{armor_piece_info, food_nutrition_tier, item_default_max_damage, weapon_tier, PotionKind};

    let mut out = InventoryLoadout::default();
    let mut worn_tiers = [0u8; 4];
    let mut worn_occupied = [false; 4];
    let mut min_dur = 1.0f32;
    let mut lowest_piece: Option<u8> = None;
    for piece_idx in 0u16..4 {
        let armor_slot = 5 + piece_idx;
        if let Some(&(id, cnt)) = inv.get(&armor_slot) {
            if id > 0 && cnt > 0 {
                out.armor_pieces += 1;
                worn_occupied[piece_idx as usize] = true;
                if let Some((sk, tier)) = armor_piece_info(id) {
                    if sk == piece_idx as u8 {
                        worn_tiers[piece_idx as usize] = tier;
                    }
                }
                if let Some(meta) = slot_meta.get(&armor_slot) {
                    if let Some(max_d) = meta.max_damage.or_else(|| item_default_max_damage(id)) {
                        let rem = (max_d - meta.damage).max(0) as f32;
                        let pct = (rem / max_d.max(1) as f32).clamp(0.0, 1.0);
                        out.armor_durability_pct[piece_idx as usize] = pct;
                        if pct < min_dur {
                            min_dur = pct;
                            lowest_piece = Some(piece_idx as u8);
                        }
                    }
                }
            }
        }
    }
    out.min_armor_durability_pct = min_dur;
    out.lowest_armor_piece = lowest_piece;

    if let Some(&(id, cnt)) = inv.get(&45) {
        if cnt > 0 && id > 0 {
            out.offhand_item_id = Some(id);
            out.has_offhand_totem = id == 1333;
            out.has_offhand_shield = id == 1325;
        }
    }

    let mut best_bag_armor_diff = 0u8;
    for slot in 9u16..45 {
        let Some(&(id, cnt)) = inv.get(&slot) else {
            continue;
        };
        if id <= 0 || cnt <= 0 {
            continue;
        }
        let meta_opt = slot_meta.get(&slot);
        match id {
            1333 => {
                if slot < 36 && out.reserve_totem_slot.is_none() {
                    out.reserve_totem_slot = Some(slot);
                } else if out.reserve_totem_slot.is_none() {
                    out.reserve_totem_slot = Some(slot);
                }
            }
            1014 | 1015 => {
                out.gapple_count += cnt;
                if slot < 36 && out.reserve_gapple_slot.is_none() {
                    out.reserve_gapple_slot = Some(slot);
                }
            }
            1321 => {
                let pkind = meta_opt.map(|m| m.potion_kind).unwrap_or(PotionKind::Unknown);
                match pkind {
                    PotionKind::Strength => {
                        if slot < 36 && out.reserve_strength_slot.is_none() {
                            out.reserve_strength_slot = Some(slot);
                        }
                    }
                    PotionKind::Swiftness => {
                        if slot < 36 && out.reserve_speed_slot.is_none() {
                            out.reserve_speed_slot = Some(slot);
                        }
                    }
                    PotionKind::FireResistance => {
                        if slot < 36 && out.reserve_fire_res_slot.is_none() {
                            out.reserve_fire_res_slot = Some(slot);
                        }
                    }
                    PotionKind::Healing | PotionKind::Unknown => {
                        out.splash_heal_count += cnt;
                        if slot < 36 && out.reserve_splash_heal_slot.is_none() {
                            out.reserve_splash_heal_slot = Some(slot);
                        }
                    }
                }
            }
            1247 => {
                out.xp_bottle_count += cnt;
                if slot < 36 && out.reserve_xp_slot.is_none() {
                    out.reserve_xp_slot = Some(slot);
                }
            }
            1144 => {
                out.pearl_count += cnt;
                if slot < 36 {
                    // Prefer row 3 (27..=35) for instant 16-pearl stack refills
                    if out.reserve_pearl_slot.is_none() || slot >= 27 {
                        out.reserve_pearl_slot = Some(slot);
                    }
                }
            }
            1325 => {
                if slot < 36 && out.reserve_shield_slot.is_none() {
                    out.reserve_shield_slot = Some(slot);
                }
            }
            923 | 1322 | 1323 => out.arrow_count += cnt,
            939 | 944 | 949 | 954 | 959 | 964 | 969 => {
                if slot < 36 {
                    let kb_fire = meta_opt.map_or(false, |m| m.has_knockback || m.has_fire_aspect);
                    if out.reserve_sword_slot.is_none() {
                        out.reserve_sword_slot = Some(slot);
                    }
                    if out.backup_sword_slot.is_none() || kb_fire {
                        out.backup_sword_slot = Some(slot);
                        out.backup_sword_has_kb_or_fire = kb_fire;
                    }
                }
            }
            942 | 947 | 952 | 957 | 962 | 967 | 972 => {
                if slot < 36 && out.reserve_axe_slot.is_none() {
                    out.reserve_axe_slot = Some(slot);
                }
            }
            _ => {}
        }
        if let Some((sk, tier)) = armor_piece_info(id) {
            let cur = worn_tiers[sk as usize];
            if tier > cur {
                let diff = tier - cur;
                if diff > best_bag_armor_diff {
                    best_bag_armor_diff = diff;
                    out.reserve_armor_upgrade = Some((slot, sk, worn_occupied[sk as usize]));
                }
            }
        }
    }

    let mut best_sword_tier = 0u8;
    let mut best_fallback_melee_slot: Option<(u8, u8)> = None;
    let mut best_axe_tier = 0u8;
    let mut best_food_tier = 0u8;

    for hotbar_idx in 0u16..9 {
        let slot_num = (hotbar_idx + 1) as u8;
        let slot_u16 = 36 + hotbar_idx;
        let Some(&(id, cnt)) = inv.get(&slot_u16) else {
            continue;
        };
        if cnt <= 0 || id <= 0 {
            continue;
        }
        let meta_opt = slot_meta.get(&slot_u16);
        match id {
            939 | 944 | 949 | 954 | 959 | 964 | 969 => {
                let t = weapon_tier(id).unwrap_or(1);
                if t > best_sword_tier {
                    best_sword_tier = t;
                    out.sword_slot = Some(slot_num);
                    out.main_sword_has_kb_or_fire =
                        meta_opt.map_or(false, |m| m.has_knockback || m.has_fire_aspect);
                }
            }
            1253 => {
                if out.mace_slot.is_none() {
                    out.mace_slot = Some(slot_num);
                }
                let t = weapon_tier(id).unwrap_or(1);
                if best_fallback_melee_slot.map_or(true, |(_, bt)| t > bt) {
                    best_fallback_melee_slot = Some((slot_num, t));
                }
            }
            1326..=1332 => {
                let t = weapon_tier(id).unwrap_or(1);
                if best_fallback_melee_slot.map_or(true, |(_, bt)| t > bt) {
                    best_fallback_melee_slot = Some((slot_num, t));
                }
            }
            942 | 947 | 952 | 957 | 962 | 967 | 972 => {
                let t = weapon_tier(id).unwrap_or(1);
                if t > best_axe_tier {
                    best_axe_tier = t;
                    out.axe_slot = Some(slot_num);
                }
            }
            922 | 1370 => {
                if out.bow_slot.is_none() {
                    out.bow_slot = Some(slot_num);
                }
            }
            1014 | 1015 => {
                out.hotbar_gapple_stack = out.hotbar_gapple_stack.max(cnt);
                if out.gapple_slot.is_none() || id == 1015 {
                    out.gapple_slot = Some(slot_num);
                }
                let ft = food_nutrition_tier(id).unwrap_or(8);
                if ft > best_food_tier {
                    best_food_tier = ft;
                    out.food_slot = Some(slot_num);
                }
            }
            1321 => {
                let pkind = meta_opt.map(|m| m.potion_kind).unwrap_or(PotionKind::Unknown);
                match pkind {
                    PotionKind::Strength => {
                        if out.splash_strength_slot.is_none() {
                            out.splash_strength_slot = Some(slot_num);
                        }
                    }
                    PotionKind::Swiftness => {
                        if out.splash_speed_slot.is_none() {
                            out.splash_speed_slot = Some(slot_num);
                        }
                    }
                    PotionKind::FireResistance => {
                        if out.splash_fire_res_slot.is_none() {
                            out.splash_fire_res_slot = Some(slot_num);
                        }
                    }
                    PotionKind::Healing | PotionKind::Unknown => {
                        if out.splash_heal_slot.is_none() {
                            out.splash_heal_slot = Some(slot_num);
                        }
                    }
                }
            }
            1247 => {
                if out.xp_bottle_slot.is_none() {
                    out.xp_bottle_slot = Some(slot_num);
                }
            }
            1333 => {
                if out.hotbar_totem_slot.is_none() {
                    out.hotbar_totem_slot = Some(slot_num);
                }
            }
            1150 => {
                if out.drink_potion_slot.is_none() {
                    out.drink_potion_slot = Some(slot_num);
                }
            }
            1144 => {
                out.hotbar_pearl_stack = out.hotbar_pearl_stack.max(cnt);
                if out.pearl_slot.is_none() {
                    out.pearl_slot = Some(slot_num);
                }
            }
            1041 => {
                if out.water_bucket_slot.is_none() {
                    out.water_bucket_slot = Some(slot_num);
                }
            }
            1040 => {
                if out.empty_bucket_slot.is_none() {
                    out.empty_bucket_slot = Some(slot_num);
                }
            }
            228 => {
                if out.cobweb_slot.is_none() {
                    out.cobweb_slot = Some(slot_num);
                }
            }
            349 => {
                if out.obsidian_slot.is_none() {
                    out.obsidian_slot = Some(slot_num);
                }
                if out.blocks_slot.is_none() {
                    out.blocks_slot = Some(slot_num);
                }
            }
            1312 => {
                if out.crystal_slot.is_none() {
                    out.crystal_slot = Some(slot_num);
                }
            }
            1428 => {
                if out.anchor_slot.is_none() {
                    out.anchor_slot = Some(slot_num);
                }
            }
            395 => {
                if out.glowstone_slot.is_none() {
                    out.glowstone_slot = Some(slot_num);
                }
            }
            62..=74 | 387 | 1415 => {
                if out.blocks_slot.is_none() {
                    out.blocks_slot = Some(slot_num);
                }
            }
            1325 => {
                if out.shield_slot.is_none() {
                    out.shield_slot = Some(slot_num);
                }
            }
            _ => {
                if let Some(ft) = food_nutrition_tier(id) {
                    if ft > best_food_tier {
                        best_food_tier = ft;
                        out.food_slot = Some(slot_num);
                    }
                }
            }
        }
    }
    if out.sword_slot.is_none() {
        out.sword_slot = best_fallback_melee_slot.map(|(s, _)| s);
    }
    out
}

pub fn sync_hotbar_from_inventory(inv: &HashMap<u16, (i32, i32)>) -> Vec<HotbarSlot> {
    (0u16..9)
        .map(|i| {
            let slot = (i + 1) as u8;
            match inv.get(&(36 + i)) {
                Some(&(id, cnt)) if cnt > 0 => HotbarSlot {
                    slot,
                    item: mc_item_to_hotbar_kind(id),
                    count: cnt.clamp(1, 64) as u8,
                },
                _ => HotbarSlot {
                    slot,
                    item: ItemKind::Empty,
                    count: 0,
                },
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct EnvironmentSense {
    pub in_water: bool,
    pub in_lava: bool,
    pub in_fire: bool,
    pub in_cobweb: bool,
    pub on_hazard: bool,
    pub fall_distance_below: f32,
    pub ceiling_clearance: u8,
    pub enclosed: bool,
    pub ledge_ahead_jumpable: bool,
    pub wall_ahead: bool,
    pub cliff_ahead: bool,
    pub hazard_ahead: bool,
    pub open_left: bool,
    pub open_right: bool,
    pub nearest_safe_escape: Option<Vec3>,
    pub nearest_creeper: Option<(Vec3, f32)>,
    pub nearest_explosive: Option<(Vec3, f32)>,
    pub incoming_projectile: Option<(Vec3, f32)>,
    pub nearest_hostile_mob: Option<(String, Vec3, f32, bool)>,
    pub hostile_near_commander: Option<(String, f32)>,
    pub commander_pos: Option<Vec3>,
    pub commander_dist: Option<f32>,
    pub nearby_hostile_count: usize,
    pub nearby_player_count: usize,
    pub loadout: InventoryLoadout,
    pub threat_level: String,
    pub summary_text: String,
}

fn dir_from_yaw_pitch_xz(yaw_deg: f32) -> (f32, f32) {
    let rad = yaw_deg.to_radians();
    (-rad.sin(), rad.cos())
}

/// Computes unified terrain + entity + inventory environmental awareness from live world state.
pub fn sense_environment(
    player: &OwnPlayerState,
    chunks: &ChunkWorld,
    entities: &HashMap<i32, SceneEntity>,
    entity_types: &HashMap<i32, i32>,
    inv: &HashMap<u16, (i32, i32)>,
    commander_name: &str,
) -> EnvironmentSense {
    let bx = player.position.x.floor() as i32;
    let by = (player.position.y + 0.1).floor() as i32;
    let bz = player.position.z.floor() as i32;

    let feet = chunks.get_block(bx, by, bz);
    let head = chunks.get_block(bx, by + 1, bz);
    let below = chunks.get_block(bx, by - 1, bz);

    let in_water = feet == BlockKind::Water || head == BlockKind::Water;
    let in_lava = feet == BlockKind::Lava || head == BlockKind::Lava;
    let in_fire = feet == BlockKind::Fire || head == BlockKind::Fire;
    let in_cobweb = feet == BlockKind::Cobweb || head == BlockKind::Cobweb;
    let on_hazard = matches!(below, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard);

    let chunk_loaded = chunks.has_chunk(bx.div_euclid(16), bz.div_euclid(16));
    let mut fall_distance_below = 0.0f32;
    if chunk_loaded && !player.on_ground {
        let mut drop = 0;
        for dy in 1..=24 {
            let b = chunks.get_block(bx, by - dy, bz);
            if is_block_solid(b) || b == BlockKind::Water {
                fall_distance_below = (player.position.y - (by - dy + 1) as f32).max(0.0);
                drop = -1;
                break;
            }
            drop = dy;
        }
        if drop > 0 {
            fall_distance_below = drop as f32;
        }
    }

    let mut ceiling_clearance = 6u8;
    if chunk_loaded {
        for dy in 1..=5 {
            if chunks.is_solid(bx, by + 1 + dy, bz) {
                ceiling_clearance = dy as u8;
                break;
            }
        }
    }
    let wall_count = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        .iter()
        .filter(|&&(dx, dz)| chunks.is_solid(bx + dx, by, bz + dz) && chunks.is_solid(bx + dx, by + 1, bz + dz))
        .count();
    let enclosed = ceiling_clearance <= 2 && wall_count >= 2;

    let (fx, fz) = dir_from_yaw_pitch_xz(player.yaw_deg);
    let ax_near = (player.position.x + fx * 0.62).floor() as i32;
    let az_near = (player.position.z + fz * 0.62).floor() as i32;
    let ax = (player.position.x + fx * 1.15).floor() as i32;
    let az = (player.position.z + fz * 1.15).floor() as i32;
    let lx = (player.position.x + fz * 1.15).floor() as i32;
    let lz = (player.position.z - fx * 1.15).floor() as i32;
    let rx = (player.position.x - fz * 1.15).floor() as i32;
    let rz = (player.position.z + fx * 1.15).floor() as i32;

    let front_near_feet = chunks.get_block(ax_near, by, az_near);
    let front_near_head = chunks.get_block(ax_near, by + 1, az_near);
    let front_near_top = chunks.get_block(ax_near, by + 2, az_near);
    let front_feet = chunks.get_block(ax, by, az);
    let front_head = chunks.get_block(ax, by + 1, az);
    let front_top = chunks.get_block(ax, by + 2, az);
    let front_below1 = chunks.get_block(ax, by - 1, az);
    let front_below2 = chunks.get_block(ax, by - 2, az);
    let front_below3 = chunks.get_block(ax, by - 3, az);

    let self_headroom = !chunks.is_solid(bx, by + 2, bz);
    let near_jumpable = is_block_solid(front_near_feet)
        && !is_block_solid(front_near_head)
        && !is_block_solid(front_near_top);
    let mid_jumpable = is_block_solid(front_feet)
        && !is_block_solid(front_head)
        && !is_block_solid(front_top);
    let ledge_ahead_jumpable = chunk_loaded && self_headroom && (near_jumpable || mid_jumpable);
    let wall_ahead = chunk_loaded
        && (is_block_solid(front_head)
            || is_block_solid(front_near_head)
            || ((is_block_solid(front_feet) || is_block_solid(front_near_feet))
                && !ledge_ahead_jumpable));
    let cliff_ahead = chunk_loaded
        && !is_block_solid(front_feet)
        && !is_block_solid(front_below1)
        && !is_block_solid(front_below2)
        && !is_block_solid(front_below3)
        && front_below1 != BlockKind::Water;
    let hazard_ahead = matches!(
        front_feet,
        BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard
    ) || matches!(
        front_below1,
        BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard
    );

    let open_left = !chunks.is_solid(lx, by + 1, lz)
        && !matches!(chunks.get_block(lx, by - 1, lz), BlockKind::Lava | BlockKind::Fire);
    let open_right = !chunks.is_solid(rx, by + 1, rz)
        && !matches!(chunks.get_block(rx, by - 1, rz), BlockKind::Lava | BlockKind::Fire);

    let mut nearest_safe_escape = None;
    if in_lava || in_fire || on_hazard {
        let mut best_d2 = f32::MAX;
        for dx in -5i32..=5 {
            for dz in -5i32..=5 {
                for dy in -1i32..=2 {
                    let tx = bx + dx;
                    let ty = by + dy;
                    let tz = bz + dz;
                    let f = chunks.get_block(tx, ty, tz);
                    let h = chunks.get_block(tx, ty + 1, tz);
                    let g = chunks.get_block(tx, ty - 1, tz);
                    if !is_block_solid(f)
                        && !matches!(f, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
                        && !is_block_solid(h)
                        && !matches!(h, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
                        && (is_block_solid(g) || f == BlockKind::Water)
                        && !matches!(g, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
                    {
                        let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                        if d2 < best_d2 && d2 > 0.5 {
                            best_d2 = d2;
                            nearest_safe_escape =
                                Some(Vec3::new(tx as f32 + 0.5, ty as f32, tz as f32 + 0.5));
                        }
                    }
                }
            }
        }
    }

    let commander_lower = commander_name.to_lowercase();
    let mut commander_pos: Option<Vec3> = None;
    let mut commander_dist: Option<f32> = None;
    for ent in entities.values() {
        if ent.tag.to_lowercase() == commander_lower {
            commander_pos = Some(ent.position);
            commander_dist = Some(player.position.distance(ent.position));
            break;
        }
    }

    let mut nearest_creeper: Option<(Vec3, f32)> = None;
    let mut nearest_explosive: Option<(Vec3, f32)> = None;
    let mut incoming_projectile: Option<(Vec3, f32)> = None;
    let mut nearest_hostile_mob: Option<(String, Vec3, f32, bool)> = None;
    let mut hostile_near_commander: Option<(String, f32)> = None;
    let mut nearby_hostile_count = 0usize;
    let mut nearby_player_count = 0usize;

    for (&eid, ent) in entities {
        let d = player.position.distance(ent.position);
        let cat = if let Some(&et) = entity_types.get(&eid) {
            classify_mc_entity_type(et).2
        } else {
            match ent.kind {
                EntityKind::Player => EntityCategory::Player,
                EntityKind::EndCrystal | EntityKind::RespawnAnchor => EntityCategory::Explosive,
                EntityKind::Projectile => EntityCategory::Projectile,
                EntityKind::Mob => EntityCategory::HostileMelee,
            }
        };

        match cat {
            EntityCategory::Player => {
                if d <= 32.0 {
                    nearby_player_count += 1;
                }
            }
            EntityCategory::Creeper => {
                nearby_hostile_count += 1;
                if nearest_creeper.as_ref().map_or(true, |x| d < x.1) {
                    nearest_creeper = Some((ent.position, d));
                }
                if let Some(cpos) = commander_pos {
                    let cd = cpos.distance(ent.position);
                    if cd <= 5.5 && hostile_near_commander.as_ref().map_or(true, |x| cd < x.1) {
                        hostile_near_commander = Some((ent.tag.clone(), cd));
                    }
                }
            }
            EntityCategory::HostileMelee | EntityCategory::HostileRanged => {
                nearby_hostile_count += 1;
                let is_ranged = cat == EntityCategory::HostileRanged;
                if d <= 16.0
                    && nearest_hostile_mob
                        .as_ref()
                        .map_or(true, |x| d < x.2)
                {
                    nearest_hostile_mob = Some((ent.tag.clone(), ent.position, d, is_ranged));
                }
                if let Some(cpos) = commander_pos {
                    let cd = cpos.distance(ent.position);
                    if cd <= 6.0 && hostile_near_commander.as_ref().map_or(true, |x| cd < x.1) {
                        hostile_near_commander = Some((ent.tag.clone(), cd));
                    }
                }
            }
            EntityCategory::Projectile => {
                if d <= 14.0 {
                    let to_bot = player.eye_position().sub(ent.position).normalize();
                    let spd = ent.velocity.len();
                    if spd > 0.12 && ent.velocity.normalize().dot(to_bot) > 0.25 {
                        if incoming_projectile.as_ref().map_or(true, |x| d < x.1) {
                            incoming_projectile = Some((ent.position, d));
                        }
                    }
                }
            }
            EntityCategory::Explosive => {
                if d <= 12.0 && nearest_explosive.as_ref().map_or(true, |x| d < x.1) {
                    nearest_explosive = Some((ent.position, d));
                }
            }
            EntityCategory::PassiveOrItem => {}
        }
    }

    let loadout = analyze_inventory(inv);
    let threat_level = if in_lava
        || player.hp <= 6.0
        || nearest_explosive.as_ref().map_or(false, |e| e.1 <= 5.0)
        || nearest_creeper.as_ref().map_or(false, |c| c.1 <= 4.0)
    {
        "critical"
    } else if in_fire
        || incoming_projectile.is_some()
        || nearest_hostile_mob.as_ref().map_or(false, |m| m.2 <= 6.0)
        || hostile_near_commander.is_some()
    {
        "danger"
    } else if on_hazard || in_cobweb || nearby_hostile_count > 0 || player.hp < 15.0 {
        "caution"
    } else {
        "calm"
    }
    .to_string();

    let terrain_desc = if in_lava {
        "in lava"
    } else if in_fire {
        "on fire"
    } else if in_water {
        "in water"
    } else if in_cobweb {
        "in cobweb"
    } else if enclosed {
        "tight enclosed space"
    } else if cliff_ahead {
        "open terrain near drop-off"
    } else if !chunk_loaded {
        "loading chunks"
    } else {
        "open terrain"
    };

    let cmd_desc = match commander_dist {
        Some(cd) => format!("{commander_name} {cd:.1}m away"),
        None => format!("{commander_name} not visible"),
    };
    let mut hazards = Vec::new();
    if let Some((_, d)) = nearest_creeper {
        hazards.push(format!("creeper@{d:.1}m"));
    }
    if let Some((_, d)) = nearest_explosive {
        hazards.push(format!("explosive@{d:.1}m"));
    }
    if let Some((ref name, _, d, _)) = nearest_hostile_mob {
        hazards.push(format!("{name}@{d:.1}m"));
    }
    if incoming_projectile.is_some() {
        hazards.push("incoming projectile".into());
    }
    let hazard_str = if hazards.is_empty() {
        "none".to_string()
    } else {
        hazards.join(", ")
    };

    let totem_str = if loadout.has_offhand_totem {
        "offhand"
    } else if loadout.reserve_totem_slot.is_some() {
        "in-bag"
    } else {
        "none"
    };

    let summary_text = format!(
        "{terrain_desc}, hp={:.1}/20, hunger={}, armor={}/4, totem={totem_str}, {cmd_desc}, threats=[{hazard_str}]",
        player.hp, player.hunger, loadout.armor_pieces
    );

    EnvironmentSense {
        in_water,
        in_lava,
        in_fire,
        in_cobweb,
        on_hazard,
        fall_distance_below,
        ceiling_clearance,
        enclosed,
        ledge_ahead_jumpable,
        wall_ahead,
        cliff_ahead,
        hazard_ahead,
        open_left,
        open_right,
        nearest_safe_escape,
        nearest_creeper,
        nearest_explosive,
        incoming_projectile,
        nearest_hostile_mob,
        hostile_near_commander,
        commander_pos,
        commander_dist,
        nearby_hostile_count,
        nearby_player_count,
        loadout,
        threat_level,
        summary_text,
    }
}

/// Finds the nearest walkable air Y coordinate (`feet_y`) around `(x, near_y, z)` where the block
/// below `feet_y` is solid and both `feet_y` and `feet_y + 1` are non-solid/non-hazardous.
pub fn surface_walkable_y(chunks: &ChunkWorld, x: i32, near_y: i32, z: i32) -> Option<i32> {
    let mut best: Option<(i32, i32)> = None;
    for dy in -4..=4 {
        let y = near_y + dy;
        let floor = chunks.get_block(x, y - 1, z);
        let feet = chunks.get_block(x, y, z);
        let head = chunks.get_block(x, y + 1, z);
        let valid_floor = is_block_solid(floor) && floor != BlockKind::Hazard;
        let safe_body = !is_block_solid(feet)
            && !is_block_solid(head)
            && !matches!(feet, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
            && !matches!(head, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard);
        if valid_floor && safe_body {
            let dist = dy.abs();
            if best.map_or(true, |(bd, _)| dist < bd) {
                best = Some((dist, y));
            }
        }
    }
    best.map(|(_, y)| y)
}

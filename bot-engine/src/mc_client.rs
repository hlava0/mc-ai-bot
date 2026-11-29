//! Legitimate Minecraft Java Edition 26.2 (protocol 776) TCP client adapter.
//!
//! Connects to a vanilla offline-mode Minecraft 26.2 server (Handshake -> Login ->
//! Configuration -> Play), responds to KeepAlive/Ping/TeleportConfirm, tracks live
//! own player state + nearby entities, and translates strictly legitimate `MotorEvent`s
//! into standard vanilla client packets (zero cheats, zero packet spoofing).

use crate::legitimacy::MAX_LEGIT_REACH_BLOCKS;
use crate::motor::{KeyCode, MotorEvent, MouseButton};
use crate::perception::{wrap_angle_deg, EntityKind, OwnPlayerState, SceneEntity, Vec3, VisibleVoxelMap};
use crate::world_sense::{
    classify_mc_entity_type, decode_chunk_sections, sense_environment as compute_env_sense,
    sync_hotbar_from_inventory, BlockKind, ChunkColumn, ChunkWorld, EnvironmentSense,
};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use md5::{Digest, Md5};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tracing::{info, warn};

pub const MC_PROTOCOL_26_2: i32 = 776;

// Exact Minecraft 26.2 (protocol 776) packet IDs from Mojang server --reports
mod pkt {
    // Handshake
    pub const SB_HANDSHAKE_INTENTION: i32 = 0;

    // Login
    pub const SB_LOGIN_HELLO: i32 = 0;
    pub const SB_LOGIN_ACK: i32 = 3;
    pub const CB_LOGIN_DISCONNECT: i32 = 0;
    pub const CB_LOGIN_FINISHED: i32 = 2;
    pub const CB_LOGIN_COMPRESSION: i32 = 3;

    // Configuration
    pub const SB_CFG_CLIENT_INFO: i32 = 0;
    pub const SB_CFG_FINISH: i32 = 3;
    pub const SB_CFG_KEEP_ALIVE: i32 = 4;
    pub const SB_CFG_PONG: i32 = 5;
    pub const SB_CFG_KNOWN_PACKS: i32 = 7;

    pub const CB_CFG_DISCONNECT: i32 = 2;
    pub const CB_CFG_FINISH: i32 = 3;
    pub const CB_CFG_KEEP_ALIVE: i32 = 4;
    pub const CB_CFG_PING: i32 = 5;
    pub const CB_CFG_REGISTRY_DATA: i32 = 7;
    pub const CB_CFG_KNOWN_PACKS: i32 = 14;

    // Play (clientbound)
    pub const CB_PLAY_ADD_ENTITY: i32 = 1;
    pub const CB_PLAY_ANIMATE: i32 = 2;
    pub const CB_PLAY_BLOCK_ENTITY_DATA: i32 = 6;
    pub const CB_PLAY_BLOCK_UPDATE: i32 = 8;
    pub const CB_PLAY_CONTAINER_SET_CONTENT: i32 = 18;
    pub const CB_PLAY_CONTAINER_SET_SLOT: i32 = 20;
    pub const CB_PLAY_COOLDOWN: i32 = 22;
    pub const CB_PLAY_DAMAGE_EVENT: i32 = 25;
    pub const CB_PLAY_ENTITY_EVENT: i32 = 34;
    pub const CB_PLAY_ENTITY_POS_SYNC: i32 = 35;
    pub const CB_PLAY_EXPLODE: i32 = 36;
    pub const CB_PLAY_FORGET_LEVEL_CHUNK: i32 = 37;
    pub const CB_PLAY_HURT_ANIMATION: i32 = 42;
    pub const CB_PLAY_KEEP_ALIVE: i32 = 44;
    pub const CB_PLAY_LEVEL_CHUNK_WITH_LIGHT: i32 = 45;
    pub const CB_PLAY_LOGIN: i32 = 49;
    pub const CB_PLAY_MOVE_ENTITY_POS: i32 = 53;
    pub const CB_PLAY_MOVE_ENTITY_POS_ROT: i32 = 54;
    pub const CB_PLAY_MOVE_ENTITY_ROT: i32 = 56;
    pub const CB_PLAY_OPEN_SCREEN: i32 = 59;
    pub const CB_PLAY_PING: i32 = 61;
    pub const CB_PLAY_PLAYER_CHAT: i32 = 65;
    pub const CB_PLAY_PLAYER_INFO_UPDATE: i32 = 70;
    pub const CB_PLAY_PLAYER_POSITION: i32 = 72;
    pub const CB_PLAY_REMOVE_ENTITIES: i32 = 77;
    pub const CB_PLAY_REMOVE_MOB_EFFECT: i32 = 78;
    pub const CB_PLAY_SECTION_BLOCKS_UPDATE: i32 = 84;
    pub const CB_PLAY_SET_ENTITY_MOTION: i32 = 101;
    pub const CB_PLAY_SET_EQUIPMENT: i32 = 102;
    pub const CB_PLAY_SET_HEALTH: i32 = 104;
    pub const CB_PLAY_SET_HELD_SLOT: i32 = 105;
    pub const CB_PLAY_SET_PLAYER_INVENTORY: i32 = 108;
    pub const CB_PLAY_TELEPORT_ENTITY: i32 = 125;
    pub const CB_PLAY_UPDATE_MOB_EFFECT: i32 = 132;

    pub const BLOCK_ENTITY_TYPE_SHULKER_BOX: i32 = 24;
    #[allow(dead_code)]
    pub const BLOCK_ENTITY_TYPE_ENDER_CHEST: i32 = 3;

    // Play (serverbound)
    pub const SB_PLAY_ACCEPT_TELEPORT: i32 = 0;
    pub const SB_PLAY_ATTACK: i32 = 1;
    pub const SB_PLAY_CHAT_COMMAND: i32 = 7;
    pub const SB_PLAY_CHAT: i32 = 9;
    pub const SB_PLAY_CLIENT_COMMAND: i32 = 12;
    pub const SB_PLAY_CONTAINER_CLICK: i32 = 18;
    pub const SB_PLAY_CONTAINER_CLOSE: i32 = 19;
    pub const SB_PLAY_KEEP_ALIVE: i32 = 28;
    pub const SB_PLAY_MOVE_POS_ROT: i32 = 31;
    pub const SB_PLAY_PLAYER_ACTION: i32 = 41;
    pub const SB_PLAY_PLAYER_COMMAND: i32 = 42;
    pub const SB_PLAY_PLAYER_INPUT: i32 = 43;
    pub const SB_PLAY_PLAYER_LOADED: i32 = 44;
    pub const SB_PLAY_PONG: i32 = 45;
    pub const SB_PLAY_SET_CARRIED_ITEM: i32 = 53;
    pub const SB_PLAY_SWING: i32 = 63;
    pub const SB_PLAY_USE_ITEM_ON: i32 = 66;
    pub const SB_PLAY_USE_ITEM: i32 = 67;
}

pub const SHULKER_STATE_MIN: i32 = 14864;
pub const SHULKER_STATE_MAX: i32 = 14965;

pub fn is_shulker_block_state(state_id: i32) -> bool {
    (SHULKER_STATE_MIN..=SHULKER_STATE_MAX).contains(&state_id)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LootCategory {
    Armor(u8, u8),
    Weapon(u8),
    Totem,
    Gapple,
    Pearl,
    CrystalOrAnchor,
    Potion,
    Utility,
    Other,
}

pub fn classify_mc_item(item_id: i32) -> LootCategory {
    match item_id {
        1333 => LootCategory::Totem,
        1014 | 1015 => LootCategory::Gapple,
        1144 => LootCategory::Pearl,
        349 | 395 | 1312 | 1428 => LootCategory::CrystalOrAnchor,
        1321 => LootCategory::Potion,
        1249 | 1041 | 1325 | 1082 => LootCategory::Utility,
        1006 => LootCategory::Armor(0, 3),
        1007 => LootCategory::Armor(1, 3),
        1008 => LootCategory::Armor(2, 3),
        1009 => LootCategory::Armor(3, 3),
        998 => LootCategory::Armor(0, 2),
        999 => LootCategory::Armor(1, 2),
        1000 => LootCategory::Armor(2, 2),
        1001 => LootCategory::Armor(3, 2),
        994 => LootCategory::Armor(0, 1),
        995 => LootCategory::Armor(1, 1),
        996 => LootCategory::Armor(2, 1),
        997 => LootCategory::Armor(3, 1),
        969 | 972 | 1253 | 1332 => LootCategory::Weapon(4),
        964 | 967 | 1331 => LootCategory::Weapon(3),
        959 => LootCategory::Weapon(2),
        _ => LootCategory::Other,
    }
}

/// Exact MC 26.2 armor slot (0=helmet, 1=chestplate, 2=leggings, 3=boots) and material tier (1..=6).
pub fn armor_piece_info(item_id: i32) -> Option<(u8, u8)> {
    match item_id {
        982 => Some((0, 1)), // leather_helmet
        983 => Some((1, 1)), // leather_chestplate
        984 => Some((2, 1)), // leather_leggings
        985 => Some((3, 1)), // leather_boots
        1002 => Some((0, 2)), // golden_helmet
        1003 => Some((1, 2)), // golden_chestplate
        1004 => Some((2, 2)), // golden_leggings
        1005 => Some((3, 2)), // golden_boots
        986 => Some((0, 3)), // copper_helmet
        987 => Some((1, 3)), // copper_chestplate
        988 => Some((2, 3)), // copper_leggings
        989 => Some((3, 3)), // copper_boots
        990 => Some((0, 3)), // chainmail_helmet
        991 => Some((1, 3)), // chainmail_chestplate
        992 => Some((2, 3)), // chainmail_leggings
        993 => Some((3, 3)), // chainmail_boots
        994 => Some((0, 4)), // iron_helmet
        995 => Some((1, 4)), // iron_chestplate
        996 => Some((2, 4)), // iron_leggings
        997 => Some((3, 4)), // iron_boots
        915 => Some((0, 4)), // turtle_helmet
        998 => Some((0, 5)), // diamond_helmet
        999 => Some((1, 5)), // diamond_chestplate
        1000 => Some((2, 5)), // diamond_leggings
        1001 => Some((3, 5)), // diamond_boots
        1006 => Some((0, 6)), // netherite_helmet
        1007 => Some((1, 6)), // netherite_chestplate
        1008 => Some((2, 6)), // netherite_leggings
        1009 => Some((3, 6)), // netherite_boots
        _ => None,
    }
}

pub fn is_elytra(item_id: i32) -> bool {
    item_id == 890
}

pub fn weapon_tier(item_id: i32) -> Option<u8> {
    match item_id {
        939 | 942 | 1326 => Some(1), // wooden sword/axe/spear
        949 | 952 | 1327 => Some(2), // stone
        944 | 947 | 1328 => Some(3), // copper
        954 | 957 | 1330 => Some(3), // golden
        959 | 962 | 1329 => Some(4), // iron
        964 | 967 | 1331 | 1362 => Some(5), // diamond / trident
        969 | 972 | 1332 | 1253 => Some(6), // netherite / mace
        _ => None,
    }
}

/// Vanilla MC 26.2 20 Hz cooldown recovery step per tick for the currently held item.
pub fn weapon_cooldown_step_per_tick(item_id: i32) -> f32 {
    match item_id {
        939 | 944 | 949 | 954 | 959 | 964 | 969 => 0.080, // Swords: 1.6 atk/s (12.5 ticks)
        972 | 967 | 957 => 0.050,                         // Netherite/Diamond/Golden Axe: 1.0 atk/s (20 ticks)
        962 | 947 => 0.045,                               // Iron/Copper Axe: 0.9 atk/s
        952 | 942 => 0.040,                               // Stone/Wooden Axe: 0.8 atk/s
        1253 => 0.030,                                    // Mace: 0.6 atk/s
        1362 | 1326..=1332 => 0.055,                      // Trident / Spears
        _ => 0.200,                                       // Fist / non-weapon tools
    }
}

pub fn food_nutrition_tier(item_id: i32) -> Option<u8> {
    match item_id {
        1015 => Some(10), // enchanted_golden_apple
        1014 => Some(9),  // golden_apple
        1140 | 1012 => Some(8), // cooked_beef / cooked_porkchop
        1262 => Some(7),  // golden_carrot
        1295 | 1091 => Some(6), // cooked_mutton / cooked_salmon
        1142 | 1271 => Some(5), // cooked_chicken / pumpkin_pie
        981 | 1259 | 1090 => Some(4), // bread / baked_potato / cooked_cod
        921 | 1257 | 1135 => Some(3), // apple / carrot / melon_slice
        _ => None,
    }
}

pub fn mc_item_name(item_id: i32) -> &'static str {
    match item_id {
        62 => "cobblestone",
        63..=74 => "planks",
        161..=169 | 175..=183 => "log",
        222 => "glass",
        228 => "cobweb",
        349 => "obsidian",
        350 => "torch",
        359 => "chest",
        360 => "crafting_table",
        395 => "glowstone",
        467 => "ender_chest",
        609..=625 => "shulker_box",
        890 => "elytra",
        915 => "turtle_helmet",
        921 => "apple",
        922 => "bow",
        923 => "arrow",
        924 => "coal",
        926 => "diamond",
        932 => "iron_ingot",
        934 => "copper_ingot",
        936 => "gold_ingot",
        937 => "netherite_ingot",
        938 => "netherite_scrap",
        939 => "wooden_sword",
        940 => "wooden_shovel",
        941 => "wooden_pickaxe",
        942 => "wooden_axe",
        944 => "copper_sword",
        945 => "copper_shovel",
        946 => "copper_pickaxe",
        947 => "copper_axe",
        949 => "stone_sword",
        950 => "stone_shovel",
        951 => "stone_pickaxe",
        952 => "stone_axe",
        954 => "golden_sword",
        955 => "golden_shovel",
        956 => "golden_pickaxe",
        957 => "golden_axe",
        959 => "iron_sword",
        960 => "iron_shovel",
        961 => "iron_pickaxe",
        962 => "iron_axe",
        964 => "diamond_sword",
        965 => "diamond_shovel",
        966 => "diamond_pickaxe",
        967 => "diamond_axe",
        969 => "netherite_sword",
        970 => "netherite_shovel",
        971 => "netherite_pickaxe",
        972 => "netherite_axe",
        974 => "stick",
        976 => "string",
        977 => "feather",
        980 => "wheat",
        981 => "bread",
        982 => "leather_helmet",
        983 => "leather_chestplate",
        984 => "leather_leggings",
        985 => "leather_boots",
        986 => "copper_helmet",
        987 => "copper_chestplate",
        988 => "copper_leggings",
        989 => "copper_boots",
        990 => "chainmail_helmet",
        991 => "chainmail_chestplate",
        992 => "chainmail_leggings",
        993 => "chainmail_boots",
        994 => "iron_helmet",
        995 => "iron_chestplate",
        996 => "iron_leggings",
        997 => "iron_boots",
        998 => "diamond_helmet",
        999 => "diamond_chestplate",
        1000 => "diamond_leggings",
        1001 => "diamond_boots",
        1002 => "golden_helmet",
        1003 => "golden_chestplate",
        1004 => "golden_leggings",
        1005 => "golden_boots",
        1006 => "netherite_helmet",
        1007 => "netherite_chestplate",
        1008 => "netherite_leggings",
        1009 => "netherite_boots",
        1010 => "flint",
        1012 => "cooked_porkchop",
        1014 => "golden_apple",
        1015 => "enchanted_golden_apple",
        1041 => "water_bucket",
        1045 => "leather",
        1082 => "fishing_rod",
        1090 => "cooked_cod",
        1091 => "cooked_salmon",
        1115..=1130 => "bed",
        1135 => "melon_slice",
        1140 => "cooked_beef",
        1142 => "cooked_chicken",
        1144 => "ender_pearl",
        1145 => "blaze_rod",
        1146 => "ghast_tear",
        1147 => "gold_nugget",
        1150 => "potion",
        1153 => "blaze_powder",
        1157 => "ender_eye",
        1247 => "experience_bottle",
        1249 => "wind_charge",
        1252 => "breeze_rod",
        1253 => "mace",
        1257 => "carrot",
        1259 => "baked_potato",
        1262 => "golden_carrot",
        1271 => "pumpkin_pie",
        1272 => "firework_rocket",
        1295 => "cooked_mutton",
        1312 => "end_crystal",
        1321 => "splash_potion",
        1322 => "spectral_arrow",
        1323 => "tipped_arrow",
        1324 => "lingering_potion",
        1325 => "shield",
        1326 => "wooden_spear",
        1327 => "stone_spear",
        1328 => "copper_spear",
        1329 => "iron_spear",
        1330 => "golden_spear",
        1331 => "diamond_spear",
        1332 => "netherite_spear",
        1333 => "totem_of_undying",
        1362 => "trident",
        1370 => "crossbow",
        1385 => "barrel",
        1415 => "crying_obsidian",
        1428 => "respawn_anchor",
        _ => "item",
    }
}

/// Vanilla maximum durability for armor pieces and shields.
pub fn item_default_max_damage(item_id: i32) -> Option<i32> {
    match item_id {
        1006 => Some(407), // netherite_helmet
        1007 => Some(592), // netherite_chestplate
        1008 => Some(555), // netherite_leggings
        1009 => Some(481), // netherite_boots
        998 => Some(363),  // diamond_helmet
        999 => Some(528),  // diamond_chestplate
        1000 => Some(495), // diamond_leggings
        1001 => Some(429), // diamond_boots
        994 => Some(165),  // iron_helmet
        995 => Some(240),  // iron_chestplate
        996 => Some(225),  // iron_leggings
        997 => Some(195),  // iron_boots
        1325 => Some(336), // shield
        _ => None,
    }
}

/// Returns true when an item ID is a solid, safe building block for bridging/pillaring/placing.
pub fn is_placeable_block_item(id: i32) -> bool {
    if id <= 0 {
        return false;
    }
    let name = mc_item_name(id);
    if matches!(
        name,
        "cobblestone"
            | "stone"
            | "deepslate"
            | "dirt"
            | "grass_block"
            | "planks"
            | "log"
            | "wood"
            | "netherrack"
            | "obsidian"
            | "crying_obsidian"
            | "end_stone"
            | "sandstone"
            | "wool"
            | "concrete"
            | "terracotta"
            | "bricks"
            | "glass"
            | "andesite"
            | "diorite"
            | "granite"
            | "basalt"
            | "blackstone"
            | "oak_planks"
            | "glowstone"
    ) {
        return true;
    }
    // Generic low-ID block item fallback excluding utility/hazard containers.
    id < 880
        && !matches!(
            name,
            "shulker_box" | "chest" | "ender_chest" | "crafting_table" | "cobweb" | "torch" | "respawn_anchor" | "barrel" | "bed"
        )
}

pub fn item_matches_query(item_id: i32, query: &str) -> bool {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return false;
    }
    let name = mc_item_name(item_id);
    if q == "all" || q == "everything" || q == "anything" {
        return item_id > 0;
    }
    if q.contains("armor") || q.contains("armour") {
        let slot_ok = armor_piece_info(item_id).is_some() || is_elytra(item_id);
        if !slot_ok {
            return false;
        }
        for mat in ["netherite", "diamond", "iron", "gold", "copper", "chainmail", "leather"] {
            if q.contains(mat) && !name.contains(mat) {
                return false;
            }
        }
        return true;
    }
    for mat in ["netherite", "diamond", "iron", "gold", "copper", "chainmail", "leather", "stone", "wood"] {
        if q.contains(mat) && !name.contains(mat) {
            return false;
        }
    }
    if q.contains("helmet") || q.contains("helm") || q.contains("hat") {
        return armor_piece_info(item_id).is_some_and(|(s, _)| s == 0);
    }
    if q.contains("chestplate") || q.contains("chest piece") {
        return armor_piece_info(item_id).is_some_and(|(s, _)| s == 1);
    }
    if q.contains("legging") || q.contains("legs") || q.contains("pants") {
        return armor_piece_info(item_id).is_some_and(|(s, _)| s == 2);
    }
    if q.contains("boot") || q.contains("shoe") {
        return armor_piece_info(item_id).is_some_and(|(s, _)| s == 3);
    }
    if q.contains("elytra") || q.contains("wings") {
        return is_elytra(item_id);
    }
    if q.contains("gapple") || q.contains("golden apple") {
        return item_id == 1014 || item_id == 1015;
    }
    if q.contains("food") || q.contains("eat") || q.contains("steak") {
        return food_nutrition_tier(item_id).is_some();
    }
    if q.contains("totem") {
        return item_id == 1333;
    }
    if q.contains("pearl") {
        return item_id == 1144;
    }
    if q.contains("crystal") {
        return item_id == 1312;
    }
    if q.contains("anchor") {
        return item_id == 1428;
    }
    if q.contains("obsidian") || q.contains("obby") {
        return item_id == 349 || item_id == 1415;
    }
    if q.contains("glowstone") {
        return item_id == 395;
    }
    if q.contains("water") {
        return item_id == 1041;
    }
    if q.contains("cobweb") || q.contains("web") {
        return item_id == 228;
    }
    if q.contains("sword") {
        return name.ends_with("_sword");
    }
    if q.contains("axe") && !q.contains("pickaxe") {
        return name.ends_with("_axe");
    }
    if q.contains("pickaxe") || q.contains("pick") {
        return name.ends_with("_pickaxe");
    }
    if q.contains("shovel") {
        return name.ends_with("_shovel");
    }
    if q.contains("spear") {
        return name.ends_with("_spear");
    }
    if q.contains("mace") {
        return item_id == 1253;
    }
    if q.contains("shield") {
        return item_id == 1325;
    }
    if q.contains("bow") && !q.contains("crossbow") {
        return item_id == 922;
    }
    if q.contains("crossbow") {
        return item_id == 1370;
    }
    if q.contains("trident") {
        return item_id == 1362;
    }
    if q.contains("rod") {
        return item_id == 1082;
    }
    if q.contains("potion") || q.contains("splash") {
        return matches!(item_id, 1150 | 1321 | 1324);
    }
    if q.contains("echest") || q.contains("ender chest") || q.contains("ender_chest") {
        return item_id == 467;
    }
    if q.contains("crafting table") || q.contains("workbench") {
        return item_id == 360;
    }
    if q.contains("shulker") {
        return (609..=625).contains(&item_id);
    }
    if q.contains("block") {
        return matches!(item_id, 62..=74 | 349 | 395 | 1415);
    }
    if q.contains("wood") || q.contains("log") {
        return name == "log";
    }
    if q.contains("plank") {
        return name == "planks";
    }
    let clean_name = name.replace('_', " ");
    clean_name.contains(&q) || q.contains(&clean_name)
}

#[derive(Debug, Clone)]
pub struct DamageNotice {
    pub victim_eid: i32,
    pub victim_name: Option<String>,
    pub attacker_eid: Option<i32>,
    pub attacker_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OpenContainerState {
    pub container_id: i32,
    pub state_id: i32,
    pub menu_type: i32,
    pub slots: HashMap<u16, (i32, i32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PotionKind {
    #[default]
    Unknown,
    Strength,
    Swiftness,
    FireResistance,
    Healing,
}

#[derive(Debug, Clone, Default)]
pub struct SlotMeta {
    pub damage: i32,
    pub max_damage: Option<i32>,
    pub potion_kind: PotionKind,
    pub has_knockback: bool,
    pub has_fire_aspect: bool,
    pub has_mending: bool,
    pub enchant_count: u8,
}

#[derive(Debug, Clone, Default)]
pub struct EntityTelemetry {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub has_rot_update: bool,
    pub on_ground: bool,
    pub mainhand_item: Option<i32>,
    pub offhand_item: Option<i32>,
    pub totem_pops: u32,
    pub last_totem_pop_tick: u64,
    pub last_swing_tick: u64,
    pub shield_disabled_until_tick: u64,
    pub last_xp_mend_tick: u64,
    pub last_eating_tick: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SelfCombatTelemetry {
    pub strength_ticks_left: u32,
    pub speed_ticks_left: u32,
    pub fire_res_ticks_left: u32,
    pub shield_cooldown_ticks: u32,
    pub pearl_cooldown_ticks: u32,
    pub consecutive_hits_taken: u8,
    pub last_damage_taken_tick: u64,
    pub fire_aspect_observed: bool,
    pub slot_meta: HashMap<u16, SlotMeta>,
}

#[derive(Debug, Clone)]
pub struct LivePvpSnapshot {
    pub player: OwnPlayerState,
    pub entities: HashMap<i32, SceneEntity>,
    pub entity_types: HashMap<i32, i32>,
    pub entity_telemetry: HashMap<i32, EntityTelemetry>,
    pub chunk_world: ChunkWorld,
    pub player_inventory: HashMap<u16, (i32, i32)>,
    pub self_telemetry: SelfCombatTelemetry,
    pub physics_tick: u64,
    pub last_kb_tick: u64,
    pub last_kb_mag: f32,
}

#[derive(Debug, Clone)]
pub enum McControlCommand {
    OpenBlock { x: i32, y: i32, z: i32 },
    PlaceBlockAt { x: i32, y: i32, z: i32, face: u8 },
    StartBreakBlock { x: i32, y: i32, z: i32, face: u8 },
    FinishBreakBlock { x: i32, y: i32, z: i32, face: u8 },
    SwingHand,
    AttackEntity { entity_id: i32 },
    QuickMoveSlot { container_id: i32, state_id: i32, slot: i16 },
    SwapSlot { container_id: i32, state_id: i32, slot: i16, button: i8 },
    PickupSlot { container_id: i32, state_id: i32, slot: i16, button: i8 },
    DropSlot { container_id: i32, state_id: i32, slot: i16, whole_stack: bool },
    DropHeldItem { whole_stack: bool },
    CloseContainer { container_id: i32 },
    UseHeldItem { hand: i32 },
    StopUsingItem,
    SwapOffhand,
    SelectSlot { slot: u8 },
}

/// Shared live world snapshot populated by the Minecraft TCP client task.
#[derive(Debug, Clone)]
pub struct LiveMcWorldState {
    pub connected: bool,
    pub in_play: bool,
    pub own_uuid: [u8; 16],
    pub own_entity_id: Option<i32>,
    pub ground_y: f32,
    pub player: OwnPlayerState,
    pub entities: HashMap<i32, SceneEntity>,
    pub entity_types: HashMap<i32, i32>,
    pub entity_telemetry: HashMap<i32, EntityTelemetry>,
    pub entity_uuids: HashMap<i32, [u8; 16]>,
    pub player_names: HashMap<[u8; 16], String>,
    pub chunk_world: ChunkWorld,
    pub physics_tick: u64,
    pub last_kb_tick: u64,
    pub last_kb_mag: f32,
    pub using_item: bool,
    pub incoming_chat: VecDeque<(String, String)>,
    pub damage_events: VecDeque<DamageNotice>,
    pub detected_shulkers: VecDeque<[i32; 3]>,
    pub known_shulkers: Vec<[i32; 3]>,
    pub open_container: Option<OpenContainerState>,
    pub player_inventory: HashMap<u16, (i32, i32)>,
    pub player_inventory_state_id: i32,
    pub self_telemetry: SelfCombatTelemetry,
    pub enchantment_names: HashMap<i32, String>,
    pub protected_names: Vec<String>,
    pub last_error: Option<String>,
}

impl Default for LiveMcWorldState {
    fn default() -> Self {
        Self {
            connected: false,
            in_play: false,
            own_uuid: [0; 16],
            own_entity_id: None,
            ground_y: -60.0,
            player: OwnPlayerState::default(),
            entities: HashMap::new(),
            entity_types: HashMap::new(),
            entity_telemetry: HashMap::new(),
            entity_uuids: HashMap::new(),
            player_names: HashMap::new(),
            chunk_world: ChunkWorld::default(),
            physics_tick: 0,
            last_kb_tick: 0,
            last_kb_mag: 0.0,
            using_item: false,
            incoming_chat: VecDeque::new(),
            damage_events: VecDeque::new(),
            detected_shulkers: VecDeque::new(),
            known_shulkers: Vec::new(),
            open_container: None,
            player_inventory: HashMap::new(),
            player_inventory_state_id: 0,
            self_telemetry: SelfCombatTelemetry::default(),
            enchantment_names: HashMap::new(),
            protected_names: Vec::new(),
            last_error: None,
        }
    }
}

/// Handle held by `BotEngineRunner` to send discrete `MotorEvent`s and read live world state.
pub struct McClientHandle {
    pub state: Arc<Mutex<LiveMcWorldState>>,
    pub motor_tx: mpsc::UnboundedSender<MotorEvent>,
    pub control_tx: mpsc::UnboundedSender<McControlCommand>,
    task: tokio::task::JoinHandle<()>,
}

impl McClientHandle {
    pub fn connect(host: String, port: u16, username: String) -> Self {
        let mut init_state = LiveMcWorldState::default();
        init_state.own_uuid = offline_uuid_bytes(&username);
        let state = Arc::new(Mutex::new(init_state));
        let (motor_tx, motor_rx) = mpsc::unbounded_channel();
        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let state_clone = state.clone();
        let task = tokio::spawn(async move {
            if let Err(err) = run_mc_client(
                host.clone(),
                port,
                username.clone(),
                state_clone.clone(),
                motor_rx,
                control_rx,
            )
            .await
            {
                warn!(%host, port, %username, error = %err, "Minecraft 26.2 client disconnected");
                if let Ok(mut st) = state_clone.lock() {
                    st.connected = false;
                    st.in_play = false;
                    st.last_error = Some(err);
                }
            }
        });
        Self {
            state,
            motor_tx,
            control_tx,
            task,
        }
    }

    pub fn emit_motor(&self, ev: MotorEvent) {
        let _ = self.motor_tx.send(ev);
    }

    pub fn send_control(&self, cmd: McControlCommand) {
        let _ = self.control_tx.send(cmd);
    }

    pub fn send_chat(&self, text: String) {
        let _ = self.motor_tx.send(MotorEvent::ChatMessage { text });
    }

    pub fn drain_incoming_chat(&self) -> Vec<(String, String)> {
        if let Ok(mut st) = self.state.lock() {
            st.incoming_chat.drain(..).collect()
        } else {
            Vec::new()
        }
    }

    pub fn drain_damage_events(&self) -> Vec<DamageNotice> {
        if let Ok(mut st) = self.state.lock() {
            st.damage_events.drain(..).collect()
        } else {
            Vec::new()
        }
    }

    pub fn drain_detected_shulkers(&self) -> Vec<[i32; 3]> {
        if let Ok(mut st) = self.state.lock() {
            st.detected_shulkers.drain(..).collect()
        } else {
            Vec::new()
        }
    }

    pub fn known_shulkers(&self) -> Vec<[i32; 3]> {
        if let Ok(st) = self.state.lock() {
            st.known_shulkers.clone()
        } else {
            Vec::new()
        }
    }

    pub fn inventory_details(
        &self,
    ) -> (Vec<String>, Option<String>, Vec<(String, i32)>, Vec<String>) {
        let Ok(st) = self.state.lock() else {
            return (Vec::new(), None, Vec::new(), Vec::new());
        };
        let mut worn = Vec::new();
        for slot in 5u16..=8 {
            if let Some(&(id, cnt)) = st.player_inventory.get(&slot) {
                if id > 0 && cnt > 0 {
                    worn.push(mc_item_name(id).replace('_', " "));
                }
            }
        }
        let offhand = st.player_inventory.get(&45).and_then(|&(id, cnt)| {
            if id > 0 && cnt > 0 {
                Some(if cnt > 1 {
                    format!("{}x{}", mc_item_name(id).replace('_', " "), cnt)
                } else {
                    mc_item_name(id).replace('_', " ")
                })
            } else {
                None
            }
        });
        let mut bag_counts: std::collections::BTreeMap<String, i32> = std::collections::BTreeMap::new();
        let mut unequipped_armor = Vec::new();
        for slot in 9u16..45 {
            if let Some(&(id, cnt)) = st.player_inventory.get(&slot) {
                if id > 0 && cnt > 0 {
                    let clean = mc_item_name(id).replace('_', " ");
                    *bag_counts.entry(clean.clone()).or_insert(0) += cnt;
                    if armor_piece_info(id).is_some() || is_elytra(id) {
                        unequipped_armor.push(clean);
                    }
                }
            }
        }
        let bag_items = bag_counts.into_iter().collect();
        (worn, offhand, bag_items, unequipped_armor)
    }

    pub fn held_item_name(&self) -> Option<String> {
        let st = self.state.lock().ok()?;
        let hotbar_slot = 36u16 + (st.player.active_slot.clamp(1, 9) - 1) as u16;
        let &(id, cnt) = st.player_inventory.get(&hotbar_slot)?;
        if id > 0 && cnt > 0 {
            Some(mc_item_name(id).replace('_', " "))
        } else {
            None
        }
    }

    pub fn inventory_summary(&self) -> String {
        let (worn, offhand, bag, _) = self.inventory_details();
        if worn.is_empty() && offhand.is_none() && bag.is_empty() {
            return "empty/unknown".to_string();
        }
        let worn_str = if worn.is_empty() {
            "none".to_string()
        } else {
            worn.join(",")
        };
        let off_str = offhand.unwrap_or_else(|| "none".to_string());
        let bag_str = if bag.is_empty() {
            "empty".to_string()
        } else {
            bag.iter()
                .take(8)
                .map(|(n, c)| if *c > 1 { format!("{c}x {n}") } else { n.clone() })
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!("worn=[{worn_str}], offhand={off_str}, bag=[{bag_str}]")
    }

    pub fn set_protected_names(&self, names: Vec<String>) {
        if let Ok(mut st) = self.state.lock() {
            st.protected_names = names.into_iter().map(|n| n.to_lowercase()).collect();
        }
    }

    pub fn sense_environment(
        &self,
        commander: &str,
    ) -> Option<(EnvironmentSense, VisibleVoxelMap, u64, u64, f32)> {
        let st = self.state.lock().ok()?;
        if !st.in_play {
            return None;
        }
        let env = compute_env_sense(
            &st.player,
            &st.chunk_world,
            &st.entities,
            &st.entity_types,
            &st.player_inventory,
            commander,
        );
        let voxels = st.chunk_world.to_local_voxels(st.player.position, 10);
        Some((
            env,
            voxels,
            st.physics_tick,
            st.last_kb_tick,
            st.last_kb_mag,
        ))
    }

    pub fn snapshot_for_pvp(&self) -> Option<LivePvpSnapshot> {
        let st = self.state.lock().ok()?;
        if !st.in_play {
            return None;
        }
        Some(LivePvpSnapshot {
            player: st.player.clone(),
            entities: st.entities.clone(),
            entity_types: st.entity_types.clone(),
            entity_telemetry: st.entity_telemetry.clone(),
            chunk_world: st.chunk_world.clone(),
            player_inventory: st.player_inventory.clone(),
            self_telemetry: st.self_telemetry.clone(),
            physics_tick: st.physics_tick,
            last_kb_tick: st.last_kb_tick,
            last_kb_mag: st.last_kb_mag,
        })
    }

    pub fn shutdown(self) {
        self.task.abort();
    }
}

impl Drop for McClientHandle {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// ============================================================================
// Wire Encoding / Decoding Helpers
// ============================================================================

fn write_varint(buf: &mut Vec<u8>, mut val: i32) {
    let mut u = val as u32;
    loop {
        if (u & !0x7f) == 0 {
            buf.push(u as u8);
            return;
        }
        buf.push(((u & 0x7f) | 0x80) as u8);
        u >>= 7;
        val = u as i32;
        let _ = val;
    }
}

fn write_string(buf: &mut Vec<u8>, s: &str) {
    write_varint(buf, s.len() as i32);
    buf.extend_from_slice(s.as_bytes());
}

fn read_varint_slice(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    let mut num = 0i32;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("EOF reading varint".into());
        }
        let b = data[*pos];
        *pos += 1;
        num |= ((b & 0x7f) as i32) << shift;
        if (b & 0x80) == 0 {
            return Ok(num);
        }
        shift += 7;
        if shift >= 35 {
            return Err("varint too big".into());
        }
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

fn read_i32(data: &[u8], pos: &mut usize) -> Result<i32, String> {
    if *pos + 4 > data.len() {
        return Err("EOF i32".into());
    }
    let v = i32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_i64(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    if *pos + 8 > data.len() {
        return Err("EOF i64".into());
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&data[*pos..*pos + 8]);
    *pos += 8;
    Ok(i64::from_be_bytes(b))
}

fn read_f32(data: &[u8], pos: &mut usize) -> Result<f32, String> {
    if *pos + 4 > data.len() {
        return Err("EOF f32".into());
    }
    let v = f32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_f64(data: &[u8], pos: &mut usize) -> Result<f64, String> {
    if *pos + 8 > data.len() {
        return Err("EOF f64".into());
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&data[*pos..*pos + 8]);
    *pos += 8;
    Ok(f64::from_be_bytes(b))
}

fn read_string_slice(data: &[u8], pos: &mut usize) -> Result<String, String> {
    let len = read_varint_slice(data, pos)?;
    if len < 0 || *pos + (len as usize) > data.len() {
        return Err("EOF or invalid string length".into());
    }
    let slice = &data[*pos..*pos + (len as usize)];
    *pos += len as usize;
    Ok(String::from_utf8_lossy(slice).into_owned())
}

fn read_uuid_slice(data: &[u8], pos: &mut usize) -> Result<[u8; 16], String> {
    if *pos + 16 > data.len() {
        return Err("EOF uuid".into());
    }
    let mut u = [0u8; 16];
    u.copy_from_slice(&data[*pos..*pos + 16]);
    *pos += 16;
    Ok(u)
}

/// Encodes a Minecraft 26.2 `ServerboundChatPacket` (id 9) with unsigned payload (valid in offline-mode).
pub fn encode_serverbound_chat_packet(text: &str, timestamp_ms: i64) -> Vec<u8> {
    let mut msg = text.replace(['\n', '\r'], " ");
    if msg.chars().count() > 256 {
        msg = msg.chars().take(256).collect();
    }
    let mut b = Vec::with_capacity(msg.len() + 48);
    write_string(&mut b, &msg);
    b.extend_from_slice(&timestamp_ms.to_be_bytes());
    b.extend_from_slice(&0i64.to_be_bytes()); // salt = 0
    b.push(0x00); // signature: absent (nullable)
    write_varint(&mut b, 0); // lastSeenMessages offset = 0
    b.extend_from_slice(&[0u8, 0u8, 0u8]); // 20-bit FixedBitSet (ceil(20/8) = 3 bytes)
    b.push(0x00); // checksum = 0 (skip checksum verification when 0)
    b
}

/// Parses `(sender_uuid, content)` from Minecraft 26.2 `ClientboundPlayerChatPacket` (id 65).
pub fn parse_player_chat_packet(body: &[u8]) -> Result<([u8; 16], String), String> {
    let mut pos = 0;
    let _global_index = read_varint_slice(body, &mut pos)?;
    let sender_uuid = read_uuid_slice(body, &mut pos)?;
    let _index = read_varint_slice(body, &mut pos)?;
    let has_sig = read_u8(body, &mut pos)?;
    if has_sig != 0 {
        if pos + 256 > body.len() {
            return Err("EOF reading message signature".into());
        }
        pos += 256;
    }
    let content = read_string_slice(body, &mut pos)?;
    Ok((sender_uuid, content))
}

pub fn pack_block_pos(x: i32, y: i32, z: i32) -> i64 {
    ((x as i64 & 0x3FFFFFF) << 38) | ((z as i64 & 0x3FFFFFF) << 12) | (y as i64 & 0xFFF)
}

pub fn unpack_block_pos(val: i64) -> (i32, i32, i32) {
    let x = (val >> 38) as i32;
    let z = ((val << 26) >> 38) as i32;
    let y = ((val << 52) >> 52) as i32;
    (x, y, z)
}

pub fn parse_block_update_packet(body: &[u8]) -> Result<((i32, i32, i32), i32), String> {
    let mut pos = 0;
    let packed = read_i64(body, &mut pos)?;
    let state_id = read_varint_slice(body, &mut pos)?;
    Ok((unpack_block_pos(packed), state_id))
}

pub fn parse_damage_event_packet(body: &[u8]) -> Result<(i32, Option<i32>, Option<i32>), String> {
    let mut pos = 0;
    let entity_id = read_varint_slice(body, &mut pos)?;
    let _damage_type = read_varint_slice(body, &mut pos)?;
    let raw_cause = read_varint_slice(body, &mut pos)?;
    let raw_direct = read_varint_slice(body, &mut pos)?;
    let source_cause = if raw_cause <= 0 { None } else { Some(raw_cause - 1) };
    let source_direct = if raw_direct <= 0 { None } else { Some(raw_direct - 1) };
    Ok((entity_id, source_cause, source_direct))
}

pub fn encode_use_item_on_packet(hand: i32, x: i32, y: i32, z: i32, dir: i32, seq: i32) -> Vec<u8> {
    let mut b = Vec::with_capacity(32);
    write_varint(&mut b, hand);
    b.extend_from_slice(&pack_block_pos(x, y, z).to_be_bytes());
    write_varint(&mut b, dir);
    b.extend_from_slice(&0.5f32.to_be_bytes());
    b.extend_from_slice(&0.5f32.to_be_bytes());
    b.extend_from_slice(&0.5f32.to_be_bytes());
    b.push(0); // inside
    b.push(0); // worldBorderHit
    write_varint(&mut b, seq);
    b
}

pub fn encode_use_item_packet(hand: i32, seq: i32, yaw: f32, pitch: f32) -> Vec<u8> {
    let mut b = Vec::with_capacity(16);
    write_varint(&mut b, hand);
    write_varint(&mut b, seq);
    b.extend_from_slice(&yaw.to_be_bytes());
    b.extend_from_slice(&pitch.to_be_bytes());
    b
}

pub fn encode_container_click_packet(
    container_id: i32,
    state_id: i32,
    slot_num: i16,
    button_num: i8,
    mode: i32,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(24);
    write_varint(&mut b, container_id);
    write_varint(&mut b, state_id);
    b.extend_from_slice(&slot_num.to_be_bytes());
    b.push(button_num as u8);
    write_varint(&mut b, mode);
    write_varint(&mut b, 0); // changedSlots map count
    b.push(0); // empty HashedStack
    b
}

pub fn encode_container_close_packet(container_id: i32) -> Vec<u8> {
    let mut b = Vec::with_capacity(5);
    write_varint(&mut b, container_id);
    b
}

pub fn encode_player_action_packet(action: i32, x: i32, y: i32, z: i32, dir: i32, seq: i32) -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    write_varint(&mut b, action);
    b.extend_from_slice(&pack_block_pos(x, y, z).to_be_bytes());
    b.push(dir as u8);
    write_varint(&mut b, seq);
    b
}

fn read_u16_be(data: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > data.len() {
        return Err("EOF u16".into());
    }
    let v = u16::from_be_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_varlong_slice(data: &[u8], pos: &mut usize) -> Result<i64, String> {
    let mut num = 0i64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("EOF varlong".into());
        }
        let b = data[*pos];
        *pos += 1;
        num |= ((b & 0x7f) as i64) << shift;
        if (b & 0x80) == 0 {
            return Ok(num);
        }
        shift += 7;
        if shift >= 70 {
            return Err("varlong overflow".into());
        }
    }
}

fn skip_nbt_payload(tag_type: u8, data: &[u8], pos: &mut usize, depth: u8) -> Result<(), String> {
    if depth > 32 {
        return Err("NBT depth exceeded".into());
    }
    match tag_type {
        0 => Ok(()),
        1 => {
            if *pos + 1 > data.len() { return Err("EOF nbt byte".into()); }
            *pos += 1;
            Ok(())
        }
        2 => {
            if *pos + 2 > data.len() { return Err("EOF nbt short".into()); }
            *pos += 2;
            Ok(())
        }
        3 | 5 => {
            if *pos + 4 > data.len() { return Err("EOF nbt i32/f32".into()); }
            *pos += 4;
            Ok(())
        }
        4 | 6 => {
            if *pos + 8 > data.len() { return Err("EOF nbt i64/f64".into()); }
            *pos += 8;
            Ok(())
        }
        7 => {
            let len = read_i32(data, pos)?.max(0) as usize;
            if *pos + len > data.len() { return Err("EOF nbt byte array".into()); }
            *pos += len;
            Ok(())
        }
        8 => {
            let len = read_u16_be(data, pos)? as usize;
            if *pos + len > data.len() { return Err("EOF nbt string".into()); }
            *pos += len;
            Ok(())
        }
        9 => {
            let elem_type = read_u8(data, pos)?;
            let count = read_i32(data, pos)?.max(0).min(16_384);
            for _ in 0..count {
                skip_nbt_payload(elem_type, data, pos, depth + 1)?;
            }
            Ok(())
        }
        10 => loop {
            let child_type = read_u8(data, pos)?;
            if child_type == 0 {
                return Ok(());
            }
            let name_len = read_u16_be(data, pos)? as usize;
            if *pos + name_len > data.len() { return Err("EOF nbt key".into()); }
            *pos += name_len;
            skip_nbt_payload(child_type, data, pos, depth + 1)?;
        },
        11 => {
            let len = read_i32(data, pos)?.max(0) as usize;
            let bytes = len.saturating_mul(4);
            if *pos + bytes > data.len() { return Err("EOF nbt int array".into()); }
            *pos += bytes;
            Ok(())
        }
        12 => {
            let len = read_i32(data, pos)?.max(0) as usize;
            let bytes = len.saturating_mul(8);
            if *pos + bytes > data.len() { return Err("EOF nbt long array".into()); }
            *pos += bytes;
            Ok(())
        }
        other => Err(format!("unknown NBT tag {other}")),
    }
}

/// Skips a network (nameless-root) NBT value in MC 1.20.2+ / 26.2 packets.
fn skip_nameless_nbt(data: &[u8], pos: &mut usize) -> Result<(), String> {
    let root_type = read_u8(data, pos)?;
    if root_type == 0 {
        return Ok(());
    }
    skip_nbt_payload(root_type, data, pos, 0)
}

fn skip_len_prefixed_bytes(data: &[u8], pos: &mut usize, elem_bytes: usize) -> bool {
    let Ok(len) = read_varint_slice(data, pos) else {
        return false;
    };
    let len = len.max(0) as usize;
    let total = len.saturating_mul(elem_bytes);
    if *pos + total > data.len() {
        return false;
    }
    *pos += total;
    true
}

pub fn potion_id_to_kind(potion_id: i32) -> PotionKind {
    match potion_id {
        34..=36 => PotionKind::Strength,
        13..=15 => PotionKind::Swiftness,
        11..=12 => PotionKind::FireResistance,
        24..=25 => PotionKind::Healing,
        _ => PotionKind::Unknown,
    }
}

/// Parses `added` DataComponent values and `removed` DataComponent IDs on a MC 26.2 network ItemStack.
pub fn parse_slot_components_with_ench(
    body: &[u8],
    pos: &mut usize,
    added: i32,
    removed: i32,
    ench_names: &HashMap<i32, String>,
) -> Option<SlotMeta> {
    let mut meta = SlotMeta::default();
    for _ in 0..added.clamp(0, 64) {
        let comp_id = read_varint_slice(body, pos).ok()?;
        match comp_id {
            // VarInt components: max_stack_size(1), max_damage(2), damage(3), rarity(12), repair_cost(19),
            // enchantable(31), map_id(46), ominous_bottle_amplifier(63)
            1 | 2 | 3 | 12 | 19 | 31 | 46 | 63 => {
                let v = read_varint_slice(body, pos).ok()?;
                if comp_id == 2 && v > 0 {
                    meta.max_damage = Some(v);
                } else if comp_id == 3 && v >= 0 {
                    meta.damage = v;
                }
            }
            // Unit (0 bytes): unbreakable(4), creative_slot_lock(20), intangible_projectile(22)
            4 | 20 | 22 => {}
            // Bool (1 byte): enchantment_glint_override(21)
            21 => {
                let _ = read_u8(body, pos).ok()?;
            }
            // 4-byte scalars: dyed_color(44), map_color(45), potion_duration_scale(52), minimum_attack_charge(7)
            7 | 44 | 45 | 52 => {
                if *pos + 4 > body.len() {
                    return None;
                }
                *pos += 4;
            }
            // NBT component payloads: custom_data(0), custom_name(6), item_name(9)
            0 | 6 | 9 => {
                skip_nameless_nbt(body, pos).ok()?;
            }
            // lore(11): VarInt line count + N nameless TextComponent NBT entries
            11 => {
                let count = read_varint_slice(body, pos).ok()?;
                for _ in 0..count.clamp(0, 64) {
                    skip_nameless_nbt(body, pos).ok()?;
                }
            }
            // enchantments(13), stored_enchantments(42): VarInt count + (VarInt holder_id, VarInt level)*
            13 | 42 => {
                let count = read_varint_slice(body, pos).ok()?;
                for _ in 0..count.clamp(0, 64) {
                    let holder_id = read_varint_slice(body, pos).ok()?;
                    let level = read_varint_slice(body, pos).ok()?;
                    if comp_id == 13 && level > 0 {
                        meta.enchant_count = meta.enchant_count.saturating_add(1);
                        if let Some(name) = ench_names.get(&holder_id) {
                            if name.contains("knockback") {
                                meta.has_knockback = true;
                            } else if name.contains("fire_aspect") {
                                meta.has_fire_aspect = true;
                            } else if name.contains("mending") {
                                meta.has_mending = true;
                            }
                        }
                    }
                }
            }
            // potion_contents(51): Optional<VarInt potion> + Optional<i32 color> + List<MobEffectInstance> + Optional<String custom_name>
            51 => {
                let has_potion = read_u8(body, pos).ok()?;
                if has_potion != 0 {
                    let pid = read_varint_slice(body, pos).ok()?;
                    meta.potion_kind = potion_id_to_kind(pid);
                }
                let has_color = read_u8(body, pos).ok()?;
                if has_color != 0 {
                    if *pos + 4 > body.len() {
                        return None;
                    }
                    *pos += 4;
                }
                let effects_cnt = read_varint_slice(body, pos).ok()?;
                if effects_cnt > 0 {
                    return None;
                }
                let has_name = read_u8(body, pos).ok()?;
                if has_name != 0 && !skip_len_prefixed_bytes(body, pos, 1) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    for _ in 0..removed.clamp(0, 64) {
        let _ = read_varint_slice(body, pos).ok()?;
    }
    Some(meta)
}

pub fn parse_slot_components(body: &[u8], pos: &mut usize, added: i32, removed: i32) -> Option<SlotMeta> {
    parse_slot_components_with_ench(body, pos, added, removed, &HashMap::new())
}

/// Skips `added` DataComponent values and `removed` DataComponent IDs on a MC 26.2 network ItemStack.
/// Returns `true` if all component bytes were cleanly consumed so subsequent slots stay aligned.
pub fn skip_slot_components(body: &[u8], pos: &mut usize, added: i32, removed: i32) -> bool {
    parse_slot_components(body, pos, added, removed).is_some()
}

/// Parses `ClientboundContainerSetContentPacket` (id 18) including item component patches and per-slot metadata.
pub fn parse_container_set_content_with_meta(
    body: &[u8],
    ench_names: &HashMap<i32, String>,
) -> Option<(i32, i32, Vec<(u16, Option<(i32, i32)>, Option<SlotMeta>)>)> {
    let mut pos = 0;
    let container_id = read_varint_slice(body, &mut pos).ok()?;
    let state_id = read_varint_slice(body, &mut pos).ok()?;
    let count = read_varint_slice(body, &mut pos).ok()?;
    let mut parsed_slots = Vec::new();
    for idx in 0..count.clamp(0, 128) {
        let Ok(item_count) = read_varint_slice(body, &mut pos) else {
            break;
        };
        if item_count <= 0 {
            parsed_slots.push((idx as u16, None, None));
        } else {
            let Ok(item_id) = read_varint_slice(body, &mut pos) else {
                break;
            };
            let Ok(added) = read_varint_slice(body, &mut pos) else {
                break;
            };
            let Ok(removed) = read_varint_slice(body, &mut pos) else {
                break;
            };
            let meta = if added != 0 || removed != 0 {
                match parse_slot_components_with_ench(body, &mut pos, added, removed, ench_names) {
                    Some(m) => Some(m),
                    None => {
                        parsed_slots.push((idx as u16, Some((item_id, item_count)), None));
                        break;
                    }
                }
            } else {
                None
            };
            parsed_slots.push((idx as u16, Some((item_id, item_count)), meta));
        }
    }
    Some((container_id, state_id, parsed_slots))
}

/// Parses `ClientboundContainerSetContentPacket` (id 18) including item component patches.
pub fn parse_container_set_content_slots(
    body: &[u8],
) -> Option<(i32, i32, Vec<(u16, Option<(i32, i32)>)>)> {
    let (cid, sid, slots) = parse_container_set_content_with_meta(body, &HashMap::new())?;
    let stripped = slots.into_iter().map(|(s, v, _)| (s, v)).collect();
    Some((cid, sid, stripped))
}

/// Parses `ClientboundBlockEntityDataPacket` (id 6), returning `Some([x, y, z])` if it's a Shulker Box.
pub fn parse_block_entity_data_packet(body: &[u8]) -> Result<Option<[i32; 3]>, String> {
    let mut pos = 0;
    let packed = read_i64(body, &mut pos)?;
    let (x, y, z) = unpack_block_pos(packed);
    let be_type = read_varint_slice(body, &mut pos)?;
    if be_type == pkt::BLOCK_ENTITY_TYPE_SHULKER_BOX {
        Ok(Some([x, y, z]))
    } else {
        Ok(None)
    }
}

/// Parses `ClientboundSectionBlocksUpdatePacket` (id 84), returning `(pos, state_id)` pairs.
pub fn parse_section_blocks_update_packet(body: &[u8]) -> Result<Vec<([i32; 3], i32)>, String> {
    let mut pos = 0;
    let sec_packed = read_i64(body, &mut pos)?;
    let sec_x = (sec_packed >> 42) as i32;
    let sec_y = ((sec_packed << 44) >> 44) as i32;
    let sec_z = ((sec_packed << 22) >> 42) as i32;
    let count = read_varint_slice(body, &mut pos)?.clamp(0, 4096);
    let mut out = Vec::new();
    for _ in 0..count {
        let entry = read_varlong_slice(body, &mut pos)?;
        let state_id = (entry >> 12) as i32;
        let lx = ((entry >> 8) & 0xF) as i32;
        let lz = ((entry >> 4) & 0xF) as i32;
        let ly = (entry & 0xF) as i32;
        let world_pos = [sec_x * 16 + lx, sec_y * 16 + ly, sec_z * 16 + lz];
        out.push((world_pos, state_id));
    }
    Ok(out)
}

/// Extracts `(chunk_x, chunk_z, ChunkColumn, shulker_positions)` from `ClientboundLevelChunkWithLightPacket` (id 45).
pub fn parse_chunk_column_with_shulkers(
    body: &[u8],
    min_y: i32,
) -> Result<(i32, i32, ChunkColumn, Vec<[i32; 3]>), String> {
    let mut pos = 0;
    let chunk_x = read_i32(body, &mut pos)?;
    let chunk_z = read_i32(body, &mut pos)?;

    let hm_count = read_varint_slice(body, &mut pos)?.clamp(0, 32);
    for _ in 0..hm_count {
        let _hm_type = read_varint_slice(body, &mut pos)?;
        let long_count = read_varint_slice(body, &mut pos)?.max(0) as usize;
        let bytes = long_count.saturating_mul(8);
        if pos + bytes > body.len() {
            return Err("EOF skipping chunk heightmaps".into());
        }
        pos += bytes;
    }

    let data_len = read_varint_slice(body, &mut pos)?.max(0) as usize;
    if pos + data_len > body.len() {
        return Err("EOF skipping chunk data".into());
    }
    let section_slice = &body[pos..pos + data_len];
    pos += data_len;

    let be_count = read_varint_slice(body, &mut pos)?.clamp(0, 4096);
    let mut shulkers = Vec::new();
    for _ in 0..be_count {
        let packed_xz = read_u8(body, &mut pos)?;
        let y = read_i16(body, &mut pos)? as i32;
        let be_type = read_varint_slice(body, &mut pos)?;
        skip_nameless_nbt(body, &mut pos)?;
        if be_type == pkt::BLOCK_ENTITY_TYPE_SHULKER_BOX {
            let lx = ((packed_xz >> 4) & 0xF) as i32;
            let lz = (packed_xz & 0xF) as i32;
            shulkers.push([chunk_x * 16 + lx, y, chunk_z * 16 + lz]);
        }
    }

    let col = decode_chunk_sections(section_slice, min_y)?;
    Ok((chunk_x, chunk_z, col, shulkers))
}

fn read_u32_be(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > data.len() {
        return Err("EOF u32".into());
    }
    let v = u32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

/// Decodes Mojang MC 26.2 `LpVec3` quantized movement/knockback vector.
pub fn read_lp_vec3(data: &[u8], pos: &mut usize) -> Result<Vec3, String> {
    let b0 = read_u8(data, pos)?;
    if b0 == 0 {
        return Ok(Vec3::ZERO);
    }
    let b1 = read_u8(data, pos)?;
    let w = read_u32_be(data, pos)?;
    let packed = ((w as u64) << 16) | ((b1 as u64) << 8) | (b0 as u64);
    let mut scale = (b0 & 0x03) as u64;
    if (b0 & 0x04) != 0 {
        let hi = read_varint_slice(data, pos)? as u32 as u64;
        scale |= hi << 2;
    }
    let unpack = |shifted: u64| -> f32 {
        let q = (shifted & 32767).min(32766) as f64;
        let norm = (q * 2.0 / 32766.0) - 1.0;
        (norm * (scale as f64)) as f32
    };
    Ok(Vec3::new(
        unpack(packed >> 3),
        unpack(packed >> 18),
        unpack(packed >> 33),
    ))
}

/// Parses `ClientboundSetEntityMotionPacket` (id 101): `VarInt entity_id + LpVec3 velocity`.
pub fn parse_set_entity_motion_packet(body: &[u8]) -> Result<(i32, Vec3), String> {
    let mut pos = 0;
    let eid = read_varint_slice(body, &mut pos)?;
    let vel = read_lp_vec3(body, &mut pos)?;
    Ok((eid, vel))
}

/// Parses `ClientboundExplodePacket` (id 36): returns `(center, radius, optional_knockback)`.
pub fn parse_explode_packet(body: &[u8]) -> Result<(Vec3, f32, Option<Vec3>), String> {
    let mut pos = 0;
    let cx = read_f64(body, &mut pos)? as f32;
    let cy = read_f64(body, &mut pos)? as f32;
    let cz = read_f64(body, &mut pos)? as f32;
    let radius = read_f32(body, &mut pos)?;
    let _block_count = read_i32(body, &mut pos)?;
    let has_kb = read_u8(body, &mut pos)? != 0;
    let kb = if has_kb {
        let kx = read_f64(body, &mut pos)? as f32;
        let ky = read_f64(body, &mut pos)? as f32;
        let kz = read_f64(body, &mut pos)? as f32;
        Some(Vec3::new(kx, ky, kz))
    } else {
        None
    };
    Ok((Vec3::new(cx, cy, cz), radius, kb))
}

/// Parses `ClientboundSetEquipmentPacket` (id 102): returns `(entity_id, [(slot_ordinal, item_id_opt)])`.
pub fn parse_set_equipment_packet(body: &[u8]) -> Result<(i32, Vec<(u8, Option<i32>)>), String> {
    let mut pos = 0;
    let eid = read_varint_slice(body, &mut pos)?;
    let mut out = Vec::new();
    for _ in 0..8 {
        let raw_slot = read_u8(body, &mut pos)?;
        let has_next = (raw_slot & 0x80) != 0;
        let slot = raw_slot & 0x7F;
        let count = read_varint_slice(body, &mut pos)?;
        let item_id = if count > 0 {
            let id = read_varint_slice(body, &mut pos)?;
            let added = read_varint_slice(body, &mut pos).unwrap_or(1);
            let removed = read_varint_slice(body, &mut pos).unwrap_or(1);
            out.push((slot, Some(id)));
            if added != 0 || removed != 0 {
                break;
            }
            Some(id)
        } else {
            out.push((slot, None));
            None
        };
        let _ = item_id;
        if !has_next {
            break;
        }
    }
    Ok((eid, out))
}

pub fn encode_player_command_packet(entity_id: i32, action: i32, data: i32) -> Vec<u8> {
    let mut b = Vec::new();
    write_varint(&mut b, entity_id);
    write_varint(&mut b, action);
    write_varint(&mut b, data);
    b
}

/// Parses `ClientboundEntityEventPacket` (id 34): `i32 entity_id + u8 status` (35 = Totem pop).
pub fn parse_entity_event_packet(body: &[u8]) -> Result<(i32, u8), String> {
    let mut pos = 0;
    let eid = read_i32(body, &mut pos)?;
    let status = read_u8(body, &mut pos)?;
    Ok((eid, status))
}

/// Encodes `ServerboundPlayerInputPacket` (id 43): `keys` order is `[W, A, S, D, Space, Shift, Ctrl]`.
pub fn encode_player_input_packet(keys: &[bool; 7]) -> Vec<u8> {
    let mut flags: u8 = 0;
    if keys[0] { flags |= 0x01; } // forward (W)
    if keys[2] { flags |= 0x02; } // backward (S)
    if keys[1] { flags |= 0x04; } // left (A)
    if keys[3] { flags |= 0x08; } // right (D)
    if keys[4] { flags |= 0x10; } // jump (Space)
    if keys[5] { flags |= 0x20; } // shift (Sneak)
    if keys[6] { flags |= 0x40; } // sprint (Ctrl)
    vec![flags]
}

fn aabb_collides_world(chunks: &ChunkWorld, x: f32, y: f32, z: f32) -> bool {
    let min_x = (x - 0.3).floor() as i32;
    let max_x = (x + 0.3 - 1e-4).floor() as i32;
    let min_y = y.floor() as i32;
    let max_y = (y + 1.8 - 1e-4).floor() as i32;
    let min_z = (z - 0.3).floor() as i32;
    let max_z = (z + 0.3 - 1e-4).floor() as i32;
    for bx in min_x..=max_x {
        for by in min_y..=max_y {
            for bz in min_z..=max_z {
                if chunks.is_solid(bx, by, bz) {
                    return true;
                }
            }
        }
    }
    false
}

fn highest_solid_y_under(chunks: &ChunkWorld, x: f32, y_top: f32, z: f32) -> Option<f32> {
    let min_x = (x - 0.3).floor() as i32;
    let max_x = (x + 0.3 - 1e-4).floor() as i32;
    let min_z = (z - 0.3).floor() as i32;
    let max_z = (z + 0.3 - 1e-4).floor() as i32;
    let top_by = y_top.floor() as i32;
    let mut best: Option<i32> = None;
    for by in (top_by - 3)..=top_by {
        for bx in min_x..=max_x {
            for bz in min_z..=max_z {
                if chunks.is_solid(bx, by, bz) {
                    best = Some(best.map_or(by, |b| b.max(by)));
                }
            }
        }
    }
    best.map(|by| (by + 1) as f32)
}

fn lowest_solid_y_above(chunks: &ChunkWorld, x: f32, y_head: f32, z: f32) -> Option<f32> {
    let min_x = (x - 0.3).floor() as i32;
    let max_x = (x + 0.3 - 1e-4).floor() as i32;
    let min_z = (z - 0.3).floor() as i32;
    let max_z = (z + 0.3 - 1e-4).floor() as i32;
    let start_by = y_head.floor() as i32;
    for by in start_by..=(start_by + 2) {
        for bx in min_x..=max_x {
            for bz in min_z..=max_z {
                if chunks.is_solid(bx, by, bz) {
                    return Some(by as f32);
                }
            }
        }
    }
    None
}

/// Advances one 20 Hz vanilla MC 26.2 client physics tick, faithfully integrating knockback velocity,
/// water/lava/cobweb drag, jump-sprint boost, terrain AABB collisions, gravity, and fall distance.
pub fn step_vanilla_player_physics(
    player: &mut OwnPlayerState,
    keys: &[bool; 7],
    chunks: &ChunkWorld,
    fallback_ground_y: f32,
    using_item: bool,
) {
    let mut forward = (if keys[0] { 1.0f32 } else { 0.0 }) - (if keys[2] { 1.0 } else { 0.0 });
    let mut strafe = (if keys[1] { 1.0f32 } else { 0.0 }) - (if keys[3] { 1.0 } else { 0.0 });
    let sneaking = keys[5];
    let sprinting = keys[6] && forward > 0.0 && !sneaking && !using_item;
    player.sneaking = sneaking;
    player.sprinting = sprinting;

    if sneaking {
        forward *= 0.3;
        strafe *= 0.3;
    }
    if using_item {
        forward *= 0.2;
        strafe *= 0.2;
    }

    let bx = player.position.x.floor() as i32;
    let by = player.position.y.floor() as i32;
    let bz = player.position.z.floor() as i32;
    let feet_block = chunks.get_block(bx, by, bz);
    let in_water = feet_block == BlockKind::Water;
    let in_lava = feet_block == BlockKind::Lava;
    let in_cobweb = feet_block == BlockKind::Cobweb;

    if keys[4] {
        if in_water || in_lava {
            player.velocity.y += 0.04;
        } else if player.on_ground {
            player.velocity.y = 0.42;
            player.on_ground = false;
            if sprinting {
                let yaw_rad = player.yaw_deg.to_radians();
                player.velocity.x += -yaw_rad.sin() * 0.2;
                player.velocity.z += yaw_rad.cos() * 0.2;
            }
        }
    }

    let len_sq = forward * forward + strafe * strafe;
    if len_sq > 1e-6 {
        let scale = if len_sq > 1.0 { 1.0 / len_sq.sqrt() } else { 1.0 };
        let f_in = forward * scale;
        let s_in = strafe * scale;
        let accel = if in_water || in_lava {
            0.02
        } else if player.on_ground {
            if sprinting { 0.13 } else { 0.10 }
        } else if sprinting {
            0.026
        } else {
            0.020
        };
        let yaw_rad = player.yaw_deg.to_radians();
        let sin_y = yaw_rad.sin();
        let cos_y = yaw_rad.cos();
        player.velocity.x += s_in * cos_y * accel - f_in * sin_y * accel;
        player.velocity.z += f_in * cos_y * accel + s_in * sin_y * accel;
    }

    if in_cobweb {
        player.velocity.x *= 0.25;
        player.velocity.y *= 0.05;
        player.velocity.z *= 0.25;
    }

    let cx = bx.div_euclid(16);
    let cz = bz.div_euclid(16);
    if chunks.has_chunk(cx, cz) {
        // Resolve Y collision FIRST so jumping next to a 1-block hill lifts cleanly over the ledge
        let probe_y = if player.velocity.y <= 0.0 {
            player.position.y + player.velocity.y - 0.01
        } else {
            player.position.y + player.velocity.y
        };
        let desired_y = player.position.y + player.velocity.y;
        if !aabb_collides_world(chunks, player.position.x, probe_y, player.position.z) {
            if player.velocity.y < 0.0 {
                player.fall_distance += -player.velocity.y;
            }
            player.position.y = desired_y;
            player.on_ground = false;
        } else if player.velocity.y <= 0.0 {
            if let Some(surface_y) =
                highest_solid_y_under(chunks, player.position.x, player.position.y - 1e-3, player.position.z)
            {
                player.position.y = surface_y;
            }
            player.velocity.y = 0.0;
            player.on_ground = true;
            player.fall_distance = 0.0;
        } else {
            if let Some(ceil_y) =
                lowest_solid_y_above(chunks, player.position.x, player.position.y + 1.8, player.position.z)
            {
                player.position.y = (ceil_y - 1.8 - 1e-3).max(player.position.y);
            }
            player.velocity.y = 0.0;
        }

        let orig_x = player.position.x;
        let orig_z = player.position.z;

        // Horizontal collision X then Z
        let next_x = player.position.x + player.velocity.x;
        if !aabb_collides_world(chunks, next_x, player.position.y + 0.01, player.position.z) {
            player.position.x = next_x;
        } else {
            player.velocity.x = 0.0;
        }

        let next_z = player.position.z + player.velocity.z;
        if !aabb_collides_world(chunks, player.position.x, player.position.y + 0.01, next_z) {
            player.position.z = next_z;
        } else {
            player.velocity.z = 0.0;
        }

        // Sneak edge guard when grounded (matches vanilla sneak anti-fall behavior)
        if sneaking && player.on_ground {
            let sup_x = player.position.x.floor() as i32;
            let sup_z = player.position.z.floor() as i32;
            let sup_y = (player.position.y - 0.1).floor() as i32;
            if !chunks.is_solid(sup_x, sup_y, sup_z) {
                player.position.x = orig_x;
                player.position.z = orig_z;
                player.velocity.x = 0.0;
                player.velocity.z = 0.0;
            }
        }
    } else {
        // Pre-chunk-decode fallback floor while still honoring full horizontal knockback
        player.position.x += player.velocity.x;
        player.position.z += player.velocity.z;
        if !player.on_ground || player.velocity.y > 0.0 {
            if player.velocity.y < 0.0 {
                player.fall_distance += -player.velocity.y;
            }
            player.position.y += player.velocity.y;
            if player.position.y <= fallback_ground_y {
                player.position.y = fallback_ground_y;
                player.velocity.y = 0.0;
                player.on_ground = true;
                player.fall_distance = 0.0;
            }
        } else if player.position.y > fallback_ground_y + 0.05 {
            player.on_ground = false;
        }
    }

    // Gravity & drag
    if in_water {
        player.velocity.x *= 0.80;
        player.velocity.y = (player.velocity.y - 0.02) * 0.80;
        player.velocity.z *= 0.80;
        player.fall_distance = 0.0;
    } else if in_lava {
        player.velocity.x *= 0.50;
        player.velocity.y = (player.velocity.y - 0.02) * 0.50;
        player.velocity.z *= 0.50;
    } else {
        let h_drag = if player.on_ground { 0.546 } else { 0.91 };
        player.velocity.x *= h_drag;
        player.velocity.z *= h_drag;
        if player.velocity.x.abs() < 0.003 {
            player.velocity.x = 0.0;
        }
        if player.velocity.z.abs() < 0.003 {
            player.velocity.z = 0.0;
        }
        if !player.on_ground {
            player.velocity.y = (player.velocity.y - 0.08) * 0.98;
        }
    }

    if player.hurt_time_ticks > 0 {
        player.hurt_time_ticks -= 1;
    }
    player.swing_cooldown_progress = (player.swing_cooldown_progress + 0.08).min(1.0);
}

/// Extracts all already-placed Shulker Box world coordinates from `ClientboundLevelChunkWithLightPacket` (id 45).
pub fn parse_chunk_shulker_block_entities(body: &[u8]) -> Result<Vec<[i32; 3]>, String> {
    let mut pos = 0;
    let chunk_x = read_i32(body, &mut pos)?;
    let chunk_z = read_i32(body, &mut pos)?;

    // Heightmaps: VarInt count -> (VarInt heightmapTypeId, VarInt longCount, i64[longCount])
    let hm_count = read_varint_slice(body, &mut pos)?.clamp(0, 32);
    for _ in 0..hm_count {
        let _hm_type = read_varint_slice(body, &mut pos)?;
        let long_count = read_varint_slice(body, &mut pos)?.max(0) as usize;
        let bytes = long_count.saturating_mul(8);
        if pos + bytes > body.len() {
            return Err("EOF skipping chunk heightmaps".into());
        }
        pos += bytes;
    }

    // Chunk sections data buffer: VarInt length + bytes
    let data_len = read_varint_slice(body, &mut pos)?.max(0) as usize;
    if pos + data_len > body.len() {
        return Err("EOF skipping chunk data".into());
    }
    pos += data_len;

    // Block entities list: VarInt count -> (u8 packed_xz, i16 y, VarInt type, nameless NBT)
    let be_count = read_varint_slice(body, &mut pos)?.clamp(0, 4096);
    let mut shulkers = Vec::new();
    for _ in 0..be_count {
        let packed_xz = read_u8(body, &mut pos)?;
        let y = read_i16(body, &mut pos)? as i32;
        let be_type = read_varint_slice(body, &mut pos)?;
        skip_nameless_nbt(body, &mut pos)?;
        if be_type == pkt::BLOCK_ENTITY_TYPE_SHULKER_BOX {
            let lx = ((packed_xz >> 4) & 0xF) as i32;
            let lz = (packed_xz & 0xF) as i32;
            shulkers.push([chunk_x * 16 + lx, y, chunk_z * 16 + lz]);
        }
    }
    Ok(shulkers)
}

fn player_inv_slot_to_container0(slot: i32) -> Option<u16> {
    match slot {
        0..=8 => Some((36 + slot) as u16),
        9..=35 => Some(slot as u16),
        36 => Some(8),
        37 => Some(7),
        38 => Some(6),
        39 => Some(5),
        40 => Some(45),
        _ => None,
    }
}

fn parse_player_info_update(body: &[u8]) -> Vec<([u8; 16], String)> {
    let mut out = Vec::new();
    let mut pos = 0;
    let Ok(actions) = read_u8(body, &mut pos) else {
        return out;
    };
    let Ok(count) = read_varint_slice(body, &mut pos) else {
        return out;
    };
    // Only decode cleanly if ADD_PLAYER (0x01) is present; break safely if complex later actions exist
    if (actions & 0x01) == 0 {
        return out;
    }
    for _ in 0..count.clamp(0, 128) {
        let Ok(uuid) = read_uuid_slice(body, &mut pos) else {
            break;
        };
        let Ok(name) = read_string_slice(body, &mut pos) else {
            break;
        };
        out.push((uuid, name));
        // Skip properties list so subsequent entries in the same packet can still parse
        let Ok(prop_count) = read_varint_slice(body, &mut pos) else {
            break;
        };
        let mut ok = true;
        for _ in 0..prop_count.clamp(0, 16) {
            if read_string_slice(body, &mut pos).is_err() || read_string_slice(body, &mut pos).is_err() {
                ok = false;
                break;
            }
            let Ok(has_sig) = read_u8(body, &mut pos) else {
                ok = false;
                break;
            };
            if has_sig != 0 && read_string_slice(body, &mut pos).is_err() {
                ok = false;
                break;
            }
        }
        if !ok || actions != 0x01 {
            // If other action bits are set in the same packet, we already extracted the player if count==1
            break;
        }
    }
    out
}

fn offline_uuid_bytes(username: &str) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(format!("OfflinePlayer:{username}").as_bytes());
    let mut bytes: [u8; 16] = hasher.finalize().into();
    bytes[6] = (bytes[6] & 0x0f) | 0x30;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    bytes
}

struct PacketCodec {
    stream: TcpStream,
    compression_threshold: Option<i32>,
}

impl PacketCodec {
    fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            compression_threshold: None,
        }
    }

    async fn read_varint(&mut self) -> Result<i32, String> {
        let mut num = 0i32;
        let mut shift = 0u32;
        loop {
            let mut b = [0u8; 1];
            self.stream
                .read_exact(&mut b)
                .await
                .map_err(|e| format!("TCP read error: {e}"))?;
            num |= ((b[0] & 0x7f) as i32) << shift;
            if (b[0] & 0x80) == 0 {
                return Ok(num);
            }
            shift += 7;
            if shift >= 35 {
                return Err("varint overflow".into());
            }
        }
    }

    async fn send_packet(&mut self, packet_id: i32, body: &[u8]) -> Result<(), String> {
        let mut inner = Vec::with_capacity(body.len() + 5);
        write_varint(&mut inner, packet_id);
        inner.extend_from_slice(body);

        let payload = if let Some(threshold) = self.compression_threshold {
            if threshold >= 0 && inner.len() >= threshold as usize {
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
                enc.write_all(&inner).map_err(|e| e.to_string())?;
                let compressed = enc.finish().map_err(|e| e.to_string())?;
                let mut out = Vec::with_capacity(compressed.len() + 5);
                write_varint(&mut out, inner.len() as i32);
                out.extend_from_slice(&compressed);
                out
            } else {
                let mut out = Vec::with_capacity(inner.len() + 1);
                write_varint(&mut out, 0);
                out.extend_from_slice(&inner);
                out
            }
        } else {
            inner
        };

        let mut frame = Vec::with_capacity(payload.len() + 5);
        write_varint(&mut frame, payload.len() as i32);
        frame.extend_from_slice(&payload);
        self.stream
            .write_all(&frame)
            .await
            .map_err(|e| format!("TCP write error: {e}"))
    }

    async fn read_packet(&mut self) -> Result<(i32, Vec<u8>), String> {
        let length = self.read_varint().await?;
        if length <= 0 || length > 8 * 1024 * 1024 {
            return Err(format!("invalid packet length {length}"));
        }
        let mut buf = vec![0u8; length as usize];
        self.stream
            .read_exact(&mut buf)
            .await
            .map_err(|e| format!("TCP read body error: {e}"))?;

        let raw = if self.compression_threshold.is_some() {
            let mut pos = 0;
            let data_len = read_varint_slice(&buf, &mut pos)?;
            if data_len == 0 {
                buf[pos..].to_vec()
            } else {
                let mut dec = ZlibDecoder::new(&buf[pos..]);
                let mut out = Vec::with_capacity(data_len as usize);
                dec.read_to_end(&mut out).map_err(|e| format!("zlib error: {e}"))?;
                out
            }
        } else {
            buf
        };

        let mut pos = 0;
        let id = read_varint_slice(&raw, &mut pos)?;
        Ok((id, raw[pos..].to_vec()))
    }
}

// ============================================================================
// Main Minecraft 26.2 Session Loop
// ============================================================================

async fn run_mc_client(
    host: String,
    port: u16,
    username: String,
    shared: Arc<Mutex<LiveMcWorldState>>,
    mut motor_rx: mpsc::UnboundedReceiver<MotorEvent>,
    mut control_rx: mpsc::UnboundedReceiver<McControlCommand>,
) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    info!(%addr, %username, "connecting to Minecraft 26.2 server");
    let stream = TcpStream::connect(&addr)
        .await
        .map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let mut codec = PacketCodec::new(stream);

    // 1. Handshake (Intention = 2 Login)
    let mut hs = Vec::new();
    write_varint(&mut hs, MC_PROTOCOL_26_2);
    write_string(&mut hs, &host);
    hs.extend_from_slice(&port.to_be_bytes());
    write_varint(&mut hs, 2);
    codec.send_packet(pkt::SB_HANDSHAKE_INTENTION, &hs).await?;

    // 2. Login Hello (Start)
    let mut hello = Vec::new();
    write_string(&mut hello, &username);
    hello.extend_from_slice(&offline_uuid_bytes(&username));
    codec.send_packet(pkt::SB_LOGIN_HELLO, &hello).await?;

    // 3. Login Phase
    loop {
        let (id, body) = codec.read_packet().await?;
        match id {
            pkt::CB_LOGIN_COMPRESSION => {
                let mut pos = 0;
                let threshold = read_varint_slice(&body, &mut pos)?;
                codec.compression_threshold = if threshold >= 0 { Some(threshold) } else { None };
            }
            pkt::CB_LOGIN_FINISHED => {
                codec.send_packet(pkt::SB_LOGIN_ACK, &[]).await?;
                break;
            }
            pkt::CB_LOGIN_DISCONNECT => {
                return Err(format!("login disconnected: {}", String::from_utf8_lossy(&body)));
            }
            _ => {}
        }
    }

    // 4. Configuration Phase
    let mut cfg_info = Vec::new();
    write_string(&mut cfg_info, "en_US");
    cfg_info.push(8); // view distance
    write_varint(&mut cfg_info, 0); // chat mode: enabled
    cfg_info.push(1); // chat colors
    cfg_info.push(0x7f); // all skin parts
    write_varint(&mut cfg_info, 1); // main hand: right
    cfg_info.push(0); // text filtering
    cfg_info.push(1); // allow server listings
    write_varint(&mut cfg_info, 0); // particles: all
    codec.send_packet(pkt::SB_CFG_CLIENT_INFO, &cfg_info).await?;

    loop {
        let (id, body) = codec.read_packet().await?;
        match id {
            pkt::CB_CFG_KNOWN_PACKS => {
                let mut reply = Vec::new();
                write_varint(&mut reply, 0);
                codec.send_packet(pkt::SB_CFG_KNOWN_PACKS, &reply).await?;
            }
            pkt::CB_CFG_KEEP_ALIVE => {
                codec.send_packet(pkt::SB_CFG_KEEP_ALIVE, &body).await?;
            }
            pkt::CB_CFG_PING => {
                codec.send_packet(pkt::SB_CFG_PONG, &body).await?;
            }
            pkt::CB_CFG_REGISTRY_DATA => {
                let mut pos = 0;
                if let Ok(reg_id) = read_string_slice(&body, &mut pos) {
                    if reg_id == "minecraft:enchantment" {
                        if let Ok(cnt) = read_varint_slice(&body, &mut pos) {
                            if let Ok(mut st) = shared.lock() {
                                st.enchantment_names.clear();
                                for idx in 0..cnt.clamp(0, 256) {
                                    let Ok(entry_id) = read_string_slice(&body, &mut pos) else {
                                        break;
                                    };
                                    st.enchantment_names.insert(idx, entry_id);
                                    let Ok(has_nbt) = read_u8(&body, &mut pos) else {
                                        break;
                                    };
                                    if has_nbt != 0 && skip_nameless_nbt(&body, &mut pos).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            pkt::CB_CFG_FINISH => {
                codec.send_packet(pkt::SB_CFG_FINISH, &[]).await?;
                break;
            }
            pkt::CB_CFG_DISCONNECT => {
                return Err(format!("config disconnected: {}", String::from_utf8_lossy(&body)));
            }
            _ => {}
        }
    }

    info!(%addr, %username, "entered Play state on Minecraft 26.2 server");
    if let Ok(mut st) = shared.lock() {
        st.connected = true;
        st.in_play = true;
        st.last_error = None;
    }

    // 5. Play Phase (20 Hz vanilla tick movement + inbound packet handling)
    let mut keys = [false; 7];
    let mut prev_input_byte: u8 = 0;
    let mut prev_sprinting: bool = false;
    let mut sent_loaded = false;
    let mut action_seq: i32 = 1;
    let mut move_tick = tokio::time::interval(Duration::from_millis(50));
    move_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            pkt_res = codec.read_packet() => {
                let (id, body) = pkt_res?;
                match id {
                    pkt::CB_PLAY_LOGIN => {
                        let mut pos = 0;
                        if let Ok(eid) = read_i32(&body, &mut pos) {
                            if let Ok(mut st) = shared.lock() {
                                st.own_entity_id = Some(eid);
                            }
                        }
                    }
                    pkt::CB_PLAY_BLOCK_UPDATE => {
                        if let Ok(((x, y, z), state_id)) = parse_block_update_packet(&body) {
                            let coords = [x, y, z];
                            if let Ok(mut st) = shared.lock() {
                                st.chunk_world.set_block_state(x, y, z, state_id);
                                if is_shulker_block_state(state_id) {
                                    if !st.known_shulkers.contains(&coords) {
                                        st.known_shulkers.push(coords);
                                    }
                                    if st.detected_shulkers.len() >= 64 {
                                        st.detected_shulkers.pop_front();
                                    }
                                    st.detected_shulkers.push_back(coords);
                                } else {
                                    st.known_shulkers.retain(|p| *p != coords);
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_BLOCK_ENTITY_DATA => {
                        if let Ok(Some(coords)) = parse_block_entity_data_packet(&body) {
                            if let Ok(mut st) = shared.lock() {
                                if !st.known_shulkers.contains(&coords) {
                                    st.known_shulkers.push(coords);
                                }
                                if st.detected_shulkers.len() >= 64 {
                                    st.detected_shulkers.pop_front();
                                }
                                st.detected_shulkers.push_back(coords);
                            }
                        }
                    }
                    pkt::CB_PLAY_SECTION_BLOCKS_UPDATE => {
                        if let Ok(updates) = parse_section_blocks_update_packet(&body) {
                            if let Ok(mut st) = shared.lock() {
                                for (coords, state_id) in updates {
                                    st.chunk_world.set_block_state(coords[0], coords[1], coords[2], state_id);
                                    if is_shulker_block_state(state_id) {
                                        if !st.known_shulkers.contains(&coords) {
                                            st.known_shulkers.push(coords);
                                        }
                                        if st.detected_shulkers.len() >= 64 {
                                            st.detected_shulkers.pop_front();
                                        }
                                        st.detected_shulkers.push_back(coords);
                                    } else {
                                        st.known_shulkers.retain(|p| *p != coords);
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_LEVEL_CHUNK_WITH_LIGHT => {
                        match parse_chunk_column_with_shulkers(&body, -64) {
                            Ok((cx, cz, col, shulkers)) => {
                                if let Ok(mut st) = shared.lock() {
                                    st.chunk_world.insert_column(cx, cz, col);
                                    for coords in shulkers {
                                        if !st.known_shulkers.contains(&coords) {
                                            st.known_shulkers.push(coords);
                                        }
                                        if st.detected_shulkers.len() >= 64 {
                                            st.detected_shulkers.pop_front();
                                        }
                                        st.detected_shulkers.push_back(coords);
                                    }
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "chunk decode warning (falling back to BE scan)");
                                if let Ok(shulkers) = parse_chunk_shulker_block_entities(&body) {
                                    if !shulkers.is_empty() {
                                        if let Ok(mut st) = shared.lock() {
                                            for coords in shulkers {
                                                if !st.known_shulkers.contains(&coords) {
                                                    st.known_shulkers.push(coords);
                                                }
                                                if st.detected_shulkers.len() >= 64 {
                                                    st.detected_shulkers.pop_front();
                                                }
                                                st.detected_shulkers.push_back(coords);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_FORGET_LEVEL_CHUNK => {
                        let mut pos = 0;
                        if let Ok(packed) = read_i64(&body, &mut pos) {
                            let u = packed as u64;
                            let cx = (u & 0xFFFF_FFFF) as u32 as i32;
                            let cz = ((u >> 32) & 0xFFFF_FFFF) as u32 as i32;
                            if let Ok(mut st) = shared.lock() {
                                st.chunk_world.forget_chunk(cx, cz);
                            }
                        }
                    }
                    pkt::CB_PLAY_SET_ENTITY_MOTION => {
                        if let Ok((eid, vel)) = parse_set_entity_motion_packet(&body) {
                            if let Ok(mut st) = shared.lock() {
                                if Some(eid) == st.own_entity_id {
                                    st.player.velocity = vel;
                                    st.player.hurt_time_ticks = st.player.hurt_time_ticks.max(10);
                                    st.last_kb_tick = st.physics_tick;
                                    st.last_kb_mag = vel.len();
                                    if vel.y > 0.05 {
                                        st.player.on_ground = false;
                                    }
                                } else if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.velocity = vel;
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_EXPLODE => {
                        if let Ok((_center, _radius, Some(kb))) = parse_explode_packet(&body) {
                            if let Ok(mut st) = shared.lock() {
                                st.player.velocity = st.player.velocity.add(kb);
                                st.last_kb_tick = st.physics_tick;
                                st.last_kb_mag = kb.len();
                                if kb.y > 0.05 {
                                    st.player.on_ground = false;
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_DAMAGE_EVENT => {
                        if let Ok((victim_eid, source_cause, source_direct)) = parse_damage_event_packet(&body) {
                            let attacker_eid = source_cause.or(source_direct);
                            if let Ok(mut st) = shared.lock() {
                                if Some(victim_eid) == st.own_entity_id {
                                    let ptick = st.physics_tick;
                                    if ptick.saturating_sub(st.self_telemetry.last_damage_taken_tick) <= 22 {
                                        st.self_telemetry.consecutive_hits_taken =
                                            st.self_telemetry.consecutive_hits_taken.saturating_add(1);
                                    } else {
                                        st.self_telemetry.consecutive_hits_taken = 1;
                                    }
                                    st.self_telemetry.last_damage_taken_tick = ptick;
                                    if source_cause.is_none() && source_direct.is_none() {
                                        st.self_telemetry.fire_aspect_observed = true;
                                    }
                                }
                                let victim_name = if Some(victim_eid) == st.own_entity_id {
                                    st.player.hurt_time_ticks = st.player.hurt_time_ticks.max(10);
                                    None
                                } else {
                                    st.entities.get(&victim_eid).map(|e| e.tag.clone())
                                };
                                let attacker_name = attacker_eid.and_then(|aid| {
                                    if Some(aid) == st.own_entity_id {
                                        None
                                    } else {
                                        st.entities.get(&aid).map(|e| e.tag.clone())
                                    }
                                });
                                if st.damage_events.len() >= 64 {
                                    st.damage_events.pop_front();
                                }
                                st.damage_events.push_back(DamageNotice {
                                    victim_eid,
                                    victim_name,
                                    attacker_eid,
                                    attacker_name,
                                });
                            }
                        }
                    }
                    pkt::CB_PLAY_HURT_ANIMATION => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            if let Ok(mut st) = shared.lock() {
                                if Some(eid) == st.own_entity_id {
                                    st.player.hurt_time_ticks = 10;
                                } else if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.hurt_time_ticks = 10;
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_OPEN_SCREEN => {
                        let mut pos = 0;
                        if let (Ok(container_id), Ok(menu_type)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            if let Ok(mut st) = shared.lock() {
                                st.open_container = Some(OpenContainerState {
                                    container_id,
                                    state_id: 0,
                                    menu_type,
                                    slots: HashMap::new(),
                                });
                            }
                        }
                    }
                    pkt::CB_PLAY_SET_HELD_SLOT => {
                        let mut pos = 0;
                        if let Ok(slot) = read_varint_slice(&body, &mut pos) {
                            if let Ok(mut st) = shared.lock() {
                                st.player.active_slot = (slot.clamp(0, 8) + 1) as u8;
                            }
                        }
                    }
                    pkt::CB_PLAY_CONTAINER_SET_CONTENT => {
                        if let Ok(mut st) = shared.lock() {
                            let ench = st.enchantment_names.clone();
                            if let Some((container_id, state_id, parsed_slots)) =
                                parse_container_set_content_with_meta(&body, &ench)
                            {
                                if container_id == 0 {
                                    st.player_inventory_state_id = state_id;
                                    for (slot_u16, item_opt, meta_opt) in &parsed_slots {
                                        if let Some(val) = item_opt {
                                            st.player_inventory.insert(*slot_u16, *val);
                                            if let Some(meta) = meta_opt {
                                                st.self_telemetry.slot_meta.insert(*slot_u16, meta.clone());
                                            } else {
                                                st.self_telemetry.slot_meta.remove(slot_u16);
                                            }
                                        } else {
                                            st.player_inventory.remove(slot_u16);
                                            st.self_telemetry.slot_meta.remove(slot_u16);
                                        }
                                    }
                                    st.player.hotbar = sync_hotbar_from_inventory(&st.player_inventory);
                                }
                                if let Some(oc) = st.open_container.as_mut() {
                                    if oc.container_id == container_id {
                                        oc.state_id = state_id;
                                        for (slot_u16, item_opt, _) in &parsed_slots {
                                            if let Some(val) = item_opt {
                                                oc.slots.insert(*slot_u16, *val);
                                            } else {
                                                oc.slots.remove(slot_u16);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_CONTAINER_SET_SLOT => {
                        let mut pos = 0;
                        if let (Ok(container_id), Ok(state_id), Ok(slot), Ok(item_count)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                            read_i16(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            let item_opt = if item_count > 0 {
                                read_varint_slice(&body, &mut pos)
                                    .ok()
                                    .map(|id| (id, item_count))
                            } else {
                                None
                            };
                            if let Ok(mut st) = shared.lock() {
                                let meta_opt = if item_opt.is_some() {
                                    if let (Ok(added), Ok(removed)) = (
                                        read_varint_slice(&body, &mut pos),
                                        read_varint_slice(&body, &mut pos),
                                    ) {
                                        if added != 0 || removed != 0 {
                                            parse_slot_components_with_ench(&body, &mut pos, added, removed, &st.enchantment_names)
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if container_id == 0 {
                                    st.player_inventory_state_id = state_id;
                                }
                                if slot >= 0 {
                                    let slot_u16 = slot as u16;
                                    if container_id == 0 {
                                        if let Some(val) = item_opt {
                                            st.player_inventory.insert(slot_u16, val);
                                            if let Some(meta) = meta_opt {
                                                st.self_telemetry.slot_meta.insert(slot_u16, meta);
                                            } else {
                                                st.self_telemetry.slot_meta.remove(&slot_u16);
                                            }
                                        } else {
                                            st.player_inventory.remove(&slot_u16);
                                            st.self_telemetry.slot_meta.remove(&slot_u16);
                                        }
                                        st.player.hotbar = sync_hotbar_from_inventory(&st.player_inventory);
                                    }
                                    if let Some(oc) = st.open_container.as_mut() {
                                        if oc.container_id == container_id {
                                            oc.state_id = state_id;
                                            if let Some(val) = item_opt {
                                                oc.slots.insert(slot_u16, val);
                                            } else {
                                                oc.slots.remove(&slot_u16);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_SET_PLAYER_INVENTORY => {
                        let mut pos = 0;
                        if let (Ok(slot), Ok(item_count)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            if let Some(slot_u16) = player_inv_slot_to_container0(slot) {
                                let item_opt = if item_count > 0 {
                                    read_varint_slice(&body, &mut pos)
                                        .ok()
                                        .map(|id| (id, item_count))
                                } else {
                                    None
                                };
                                if let Ok(mut st) = shared.lock() {
                                    let meta_opt = if item_opt.is_some() {
                                        if let (Ok(added), Ok(removed)) = (
                                            read_varint_slice(&body, &mut pos),
                                            read_varint_slice(&body, &mut pos),
                                        ) {
                                            if added != 0 || removed != 0 {
                                                parse_slot_components_with_ench(&body, &mut pos, added, removed, &st.enchantment_names)
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some(val) = item_opt {
                                        st.player_inventory.insert(slot_u16, val);
                                        if let Some(meta) = meta_opt {
                                            st.self_telemetry.slot_meta.insert(slot_u16, meta);
                                        } else {
                                            st.self_telemetry.slot_meta.remove(&slot_u16);
                                        }
                                    } else {
                                        st.player_inventory.remove(&slot_u16);
                                        st.self_telemetry.slot_meta.remove(&slot_u16);
                                    }
                                    st.player.hotbar = sync_hotbar_from_inventory(&st.player_inventory);
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_ANIMATE => {
                        let mut pos = 0;
                        if let (Ok(eid), Ok(action)) = (
                            read_varint_slice(&body, &mut pos),
                            read_u8(&body, &mut pos),
                        ) {
                            if action == 0 || action == 3 {
                                if let Ok(mut st) = shared.lock() {
                                    let ptick = st.physics_tick;
                                    st.entity_telemetry.entry(eid).or_default().last_swing_tick = ptick;
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_COOLDOWN => {
                        let mut pos = 0;
                        if let (Ok(group), Ok(duration)) = (
                            read_string_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            if let Ok(mut st) = shared.lock() {
                                let d = duration.max(0) as u32;
                                if group.contains("shield") {
                                    st.self_telemetry.shield_cooldown_ticks = d;
                                } else if group.contains("ender_pearl") {
                                    st.self_telemetry.pearl_cooldown_ticks = d;
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_UPDATE_MOB_EFFECT => {
                        let mut pos = 0;
                        if let (Ok(eid), Ok(eff_id), Ok(_amp), Ok(dur)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            if let Ok(mut st) = shared.lock() {
                                if Some(eid) == st.own_entity_id {
                                    let d = dur.max(0) as u32;
                                    match eff_id {
                                        0 => st.self_telemetry.speed_ticks_left = d,
                                        4 => st.self_telemetry.strength_ticks_left = d,
                                        11 => st.self_telemetry.fire_res_ticks_left = d,
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_REMOVE_MOB_EFFECT => {
                        let mut pos = 0;
                        if let (Ok(eid), Ok(eff_id)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            if let Ok(mut st) = shared.lock() {
                                if Some(eid) == st.own_entity_id {
                                    match eff_id {
                                        0 => st.self_telemetry.speed_ticks_left = 0,
                                        4 => st.self_telemetry.strength_ticks_left = 0,
                                        11 => st.self_telemetry.fire_res_ticks_left = 0,
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_KEEP_ALIVE => {
                        codec.send_packet(pkt::SB_PLAY_KEEP_ALIVE, &body).await?;
                    }
                    pkt::CB_PLAY_PING => {
                        codec.send_packet(pkt::SB_PLAY_PONG, &body).await?;
                    }
                    pkt::CB_PLAY_PLAYER_POSITION => {
                        let mut pos = 0;
                        if let Ok(tp_id) = read_varint_slice(&body, &mut pos) {
                            let x = read_f64(&body, &mut pos).unwrap_or(0.0);
                            let y = read_f64(&body, &mut pos).unwrap_or(-60.0);
                            let z = read_f64(&body, &mut pos).unwrap_or(0.0);
                            let vx = read_f64(&body, &mut pos).unwrap_or(0.0);
                            let vy = read_f64(&body, &mut pos).unwrap_or(0.0);
                            let vz = read_f64(&body, &mut pos).unwrap_or(0.0);
                            let yaw = read_f32(&body, &mut pos).unwrap_or(0.0);
                            let pitch = read_f32(&body, &mut pos).unwrap_or(0.0);
                            let flags = read_i32(&body, &mut pos).unwrap_or(0);

                            if let Ok(mut st) = shared.lock() {
                                st.player.position.x = if (flags & 0x01) != 0 { st.player.position.x + x as f32 } else { x as f32 };
                                st.player.position.y = if (flags & 0x02) != 0 { st.player.position.y + y as f32 } else { y as f32 };
                                st.player.position.z = if (flags & 0x04) != 0 { st.player.position.z + z as f32 } else { z as f32 };
                                st.ground_y = st.player.position.y;
                                st.player.velocity = Vec3::new(vx as f32, vy as f32, vz as f32);
                                st.player.yaw_deg = if (flags & 0x08) != 0 { wrap_angle_deg(st.player.yaw_deg + yaw) } else { wrap_angle_deg(yaw) };
                                st.player.pitch_deg = if (flags & 0x10) != 0 { (st.player.pitch_deg + pitch).clamp(-90.0, 90.0) } else { pitch.clamp(-90.0, 90.0) };
                            }

                            let mut ack = Vec::new();
                            write_varint(&mut ack, tp_id);
                            codec.send_packet(pkt::SB_PLAY_ACCEPT_TELEPORT, &ack).await?;
                            if !sent_loaded {
                                sent_loaded = true;
                                codec.send_packet(pkt::SB_PLAY_PLAYER_LOADED, &[]).await?;
                            }
                        }
                    }
                    pkt::CB_PLAY_SET_HEALTH => {
                        let mut pos = 0;
                        if let Ok(hp) = read_f32(&body, &mut pos) {
                            let food = read_varint_slice(&body, &mut pos).unwrap_or(20);
                            if let Ok(mut st) = shared.lock() {
                                st.player.hp = hp.clamp(0.0, 20.0);
                                st.player.hunger = food.clamp(0, 20) as u8;
                            }
                            if hp <= 0.0 {
                                let mut respawn = Vec::new();
                                write_varint(&mut respawn, 0); // Perform Respawn
                                codec.send_packet(pkt::SB_PLAY_CLIENT_COMMAND, &respawn).await?;
                            }
                        }
                    }
                    pkt::CB_PLAY_PLAYER_INFO_UPDATE => {
                        let entries = parse_player_info_update(&body);
                        if !entries.is_empty() {
                            if let Ok(mut st) = shared.lock() {
                                for (uuid, name) in entries {
                                    st.player_names.insert(uuid, name.clone());
                                    let matching_eids: Vec<i32> = st
                                        .entity_uuids
                                        .iter()
                                        .filter_map(|(&eid, &eu)| if eu == uuid { Some(eid) } else { None })
                                        .collect();
                                    for eid in matching_eids {
                                        if let Some(ent) = st.entities.get_mut(&eid) {
                                            ent.tag = name.clone();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_PLAYER_CHAT => {
                        if let Ok((sender_uuid, content)) = parse_player_chat_packet(&body) {
                            if !content.trim().is_empty() {
                                if let Ok(mut st) = shared.lock() {
                                    if sender_uuid != st.own_uuid {
                                        let sender_name = st
                                            .player_names
                                            .get(&sender_uuid)
                                            .cloned()
                                            .unwrap_or_else(|| "Player".to_string());
                                        if st.incoming_chat.len() >= 64 {
                                            st.incoming_chat.pop_front();
                                        }
                                        st.incoming_chat.push_back((sender_name, content));
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_ADD_ENTITY => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            if let Ok(uuid) = read_uuid_slice(&body, &mut pos) {
                                let etype = read_varint_slice(&body, &mut pos).unwrap_or(0);
                                let x = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                let y = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                let z = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                let (kind, type_name, _) = classify_mc_entity_type(etype);
                                if let Ok(mut st) = shared.lock() {
                                    let tag = st
                                        .player_names
                                        .get(&uuid)
                                        .cloned()
                                        .unwrap_or_else(|| format!("{type_name}-{eid}"));
                                    st.entity_uuids.insert(eid, uuid);
                                    st.entity_types.insert(eid, etype);
                                    st.entity_telemetry.insert(eid, EntityTelemetry {
                                        on_ground: true,
                                        ..Default::default()
                                    });
                                    st.entities.insert(eid, SceneEntity {
                                        id: format!("mc-ent-{eid}"),
                                        tag,
                                        kind,
                                        position: Vec3::new(x, y, z),
                                        velocity: Vec3::ZERO,
                                        holding_shield: false,
                                        holding_axe: false,
                                        hurt_time_ticks: 0,
                                        armor_bar_estimate: 0.0,
                                    });
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_ENTITY_EVENT => {
                        if let Ok((eid, status)) = parse_entity_event_packet(&body) {
                            if status == 35 {
                                // Totem of Undying pop
                                if let Ok(mut st) = shared.lock() {
                                    let ptick = st.physics_tick;
                                    let tel = st.entity_telemetry.entry(eid).or_default();
                                    tel.totem_pops += 1;
                                    tel.last_totem_pop_tick = ptick;
                                    if tel.offhand_item == Some(1333) {
                                        tel.offhand_item = None;
                                    }
                                    if Some(eid) == st.own_entity_id {
                                        if st.player_inventory.get(&45).map(|&(id, _)| id) == Some(1333) {
                                            st.player_inventory.remove(&45);
                                        }
                                    }
                                }
                            } else if status == 30 {
                                // Shield disabled (5s = 100 ticks)
                                if let Ok(mut st) = shared.lock() {
                                    let ptick = st.physics_tick;
                                    if Some(eid) == st.own_entity_id {
                                        st.self_telemetry.shield_cooldown_ticks =
                                            st.self_telemetry.shield_cooldown_ticks.max(100);
                                        st.using_item = false;
                                    } else {
                                        st.entity_telemetry
                                            .entry(eid)
                                            .or_default()
                                            .shield_disabled_until_tick = ptick + 100;
                                    }
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_SET_EQUIPMENT => {
                        if let Ok((eid, entries)) = parse_set_equipment_packet(&body) {
                            if let Ok(mut st) = shared.lock() {
                                let (mainhand, offhand) = {
                                    let tel = st.entity_telemetry.entry(eid).or_default();
                                    for (slot, item_opt) in entries {
                                        if slot == 0 {
                                            tel.mainhand_item = item_opt;
                                        } else if slot == 1 {
                                            tel.offhand_item = item_opt;
                                        }
                                    }
                                    (tel.mainhand_item, tel.offhand_item)
                                };
                                if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.holding_axe = mainhand.map_or(false, |id| {
                                        matches!(id, 942 | 952 | 957 | 962 | 967 | 972)
                                    });
                                    ent.holding_shield = mainhand == Some(1325) || offhand == Some(1325);
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_MOVE_ENTITY_POS => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            let dx = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dy = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dz = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let on_ground = read_u8(&body, &mut pos).map_or(true, |b| b != 0);
                            if let Ok(mut st) = shared.lock() {
                                if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.position.x += dx;
                                    ent.position.y += dy;
                                    ent.position.z += dz;
                                    ent.velocity = Vec3::new(dx, dy, dz);
                                }
                                st.entity_telemetry.entry(eid).or_default().on_ground = on_ground;
                            }
                        }
                    }
                    pkt::CB_PLAY_MOVE_ENTITY_POS_ROT => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            let dx = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dy = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dz = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let yaw_b = read_u8(&body, &mut pos).unwrap_or(0);
                            let pitch_b = read_u8(&body, &mut pos).unwrap_or(0);
                            let on_ground = read_u8(&body, &mut pos).map_or(true, |b| b != 0);
                            if let Ok(mut st) = shared.lock() {
                                if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.position.x += dx;
                                    ent.position.y += dy;
                                    ent.position.z += dz;
                                    ent.velocity = Vec3::new(dx, dy, dz);
                                }
                                let tel = st.entity_telemetry.entry(eid).or_default();
                                tel.yaw_deg = (yaw_b as i8 as f32) * (360.0 / 256.0);
                                tel.pitch_deg = (pitch_b as i8 as f32) * (360.0 / 256.0);
                                tel.has_rot_update = true;
                                tel.on_ground = on_ground;
                            }
                        }
                    }
                    pkt::CB_PLAY_MOVE_ENTITY_ROT => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            let yaw_b = read_u8(&body, &mut pos).unwrap_or(0);
                            let pitch_b = read_u8(&body, &mut pos).unwrap_or(0);
                            let on_ground = read_u8(&body, &mut pos).map_or(true, |b| b != 0);
                            if let Ok(mut st) = shared.lock() {
                                let tel = st.entity_telemetry.entry(eid).or_default();
                                tel.yaw_deg = (yaw_b as i8 as f32) * (360.0 / 256.0);
                                tel.pitch_deg = (pitch_b as i8 as f32) * (360.0 / 256.0);
                                tel.has_rot_update = true;
                                tel.on_ground = on_ground;
                            }
                        }
                    }
                    pkt::CB_PLAY_TELEPORT_ENTITY | pkt::CB_PLAY_ENTITY_POS_SYNC => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            let x = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                            let y = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                            let z = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                            if let Ok(mut st) = shared.lock() {
                                if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.position = Vec3::new(x, y, z);
                                }
                            }
                        }
                    }
                    pkt::CB_PLAY_REMOVE_ENTITIES => {
                        let mut pos = 0;
                        if let Ok(count) = read_varint_slice(&body, &mut pos) {
                            if let Ok(mut st) = shared.lock() {
                                for _ in 0..count.clamp(0, 256) {
                                    if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                                        st.entities.remove(&eid);
                                        st.entity_types.remove(&eid);
                                        st.entity_uuids.remove(&eid);
                                        st.entity_telemetry.remove(&eid);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            Some(ev) = motor_rx.recv() => {
                match ev {
                    MotorEvent::KeyState { key, pressed } => {
                        let idx = match key {
                            KeyCode::W => 0,
                            KeyCode::A => 1,
                            KeyCode::S => 2,
                            KeyCode::D => 3,
                            KeyCode::Space => 4,
                            KeyCode::Shift => 5,
                            KeyCode::Ctrl => 6,
                        };
                        keys[idx] = pressed;
                    }
                    MotorEvent::MouseDelta { dyaw_deg, dpitch_deg } => {
                        if let Ok(mut st) = shared.lock() {
                            st.player.yaw_deg = wrap_angle_deg(st.player.yaw_deg + dyaw_deg);
                            st.player.pitch_deg = (st.player.pitch_deg + dpitch_deg).clamp(-90.0, 90.0);
                        }
                    }
                    MotorEvent::HotbarSelect { slot } => {
                        let s = slot.clamp(1, 9);
                        let changed = if let Ok(mut st) = shared.lock() {
                            let c = st.player.active_slot != s;
                            st.player.active_slot = s;
                            if c {
                                st.player.swing_cooldown_progress = 0.0;
                            }
                            c
                        } else {
                            false
                        };
                        if changed {
                            let mut b = Vec::new();
                            b.extend_from_slice(&((s - 1) as i16).to_be_bytes());
                            codec.send_packet(pkt::SB_PLAY_SET_CARRIED_ITEM, &b).await?;
                        }
                    }
                    MotorEvent::MouseClick { button: MouseButton::Left, .. } => {
                        // Swing main hand
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;

                        // Attack closest unprotected living entity strictly within vanilla 3.0-block reach
                        let target_eid = if let Ok(mut st) = shared.lock() {
                            st.player.swing_cooldown_progress = 0.0;
                            let eye = st.player.eye_position();
                            st.entities
                                .iter()
                                .filter_map(|(&eid, ent)| {
                                    if !matches!(ent.kind, EntityKind::Player | EntityKind::Mob) {
                                        return None;
                                    }
                                    let tag_lower = ent.tag.to_lowercase();
                                    if st.protected_names.iter().any(|p| p == &tag_lower) {
                                        return None;
                                    }
                                    let d = eye.distance(Vec3::new(ent.position.x, ent.position.y + 1.0, ent.position.z));
                                    if d <= MAX_LEGIT_REACH_BLOCKS { Some((eid, d)) } else { None }
                                })
                                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                                .map(|(eid, _)| eid)
                        } else {
                            None
                        };
                        if let Some(eid) = target_eid {
                            let mut atk = Vec::new();
                            write_varint(&mut atk, eid);
                            codec.send_packet(pkt::SB_PLAY_ATTACK, &atk).await?;
                        }
                    }
                    MotorEvent::ChatCommand { text } => {
                        let cmd = text.trim_start_matches('/');
                        if !cmd.is_empty() {
                            let mut b = Vec::new();
                            write_string(&mut b, cmd);
                            codec.send_packet(pkt::SB_PLAY_CHAT_COMMAND, &b).await?;
                        }
                    }
                    MotorEvent::ChatMessage { text } => {
                        if !text.trim().is_empty() {
                            let now_ms = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|d| d.as_millis() as i64)
                                .unwrap_or(0);
                            let body = encode_serverbound_chat_packet(&text, now_ms);
                            codec.send_packet(pkt::SB_PLAY_CHAT, &body).await?;
                        }
                    }
                    _ => {}
                }
            }

            Some(cmd) = control_rx.recv() => {
                match cmd {
                    McControlCommand::OpenBlock { x, y, z } => {
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                        let pkt_body = encode_use_item_on_packet(0, x, y, z, 1, action_seq);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_USE_ITEM_ON, &pkt_body).await?;
                    }
                    McControlCommand::PlaceBlockAt { x, y, z, face } => {
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                        let pkt_body = encode_use_item_on_packet(0, x, y, z, face as i32, action_seq);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_USE_ITEM_ON, &pkt_body).await?;
                    }
                    McControlCommand::StartBreakBlock { x, y, z, face } => {
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                        let pkt_body = encode_player_action_packet(0, x, y, z, face as i32, action_seq);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                    McControlCommand::FinishBreakBlock { x, y, z, face } => {
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                        let pkt_body = encode_player_action_packet(2, x, y, z, face as i32, action_seq);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                    McControlCommand::SwingHand => {
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                    }
                    McControlCommand::AttackEntity { entity_id } => {
                        let allowed = if let Ok(mut st) = shared.lock() {
                            let eye = st.player.eye_position();
                            if let Some(ent) = st.entities.get(&entity_id).cloned() {
                                let tag_lower = ent.tag.to_lowercase();
                                let protected = st.protected_names.iter().any(|p| p == &tag_lower);
                                let d = eye.distance(Vec3::new(ent.position.x, ent.position.y + 1.0, ent.position.z));
                                let max_r = if ent.kind == EntityKind::EndCrystal {
                                    4.5
                                } else {
                                    MAX_LEGIT_REACH_BLOCKS
                                };
                                if !protected && d <= max_r {
                                    if ent.kind != EntityKind::EndCrystal {
                                        st.player.swing_cooldown_progress = 0.0;
                                    }
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if allowed {
                            let mut swing = Vec::new();
                            write_varint(&mut swing, 0);
                            codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;
                            let mut atk = Vec::new();
                            write_varint(&mut atk, entity_id);
                            codec.send_packet(pkt::SB_PLAY_ATTACK, &atk).await?;
                        }
                    }
                    McControlCommand::QuickMoveSlot { container_id, state_id, slot } => {
                        let resolved = if container_id == 0 && state_id == 0 {
                            shared.lock().map(|s| s.player_inventory_state_id).unwrap_or(0)
                        } else {
                            state_id
                        };
                        let pkt_body = encode_container_click_packet(container_id, resolved, slot, 0, 1);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::SwapSlot { container_id, state_id, slot, button } => {
                        let resolved = if container_id == 0 && state_id == 0 {
                            shared.lock().map(|s| s.player_inventory_state_id).unwrap_or(0)
                        } else {
                            state_id
                        };
                        let pkt_body = encode_container_click_packet(container_id, resolved, slot, button, 2);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::PickupSlot { container_id, state_id, slot, button } => {
                        let resolved = if container_id == 0 && state_id == 0 {
                            shared.lock().map(|s| s.player_inventory_state_id).unwrap_or(0)
                        } else {
                            state_id
                        };
                        let pkt_body = encode_container_click_packet(container_id, resolved, slot, button, 0);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::DropSlot { container_id, state_id, slot, whole_stack } => {
                        let resolved = if container_id == 0 && state_id == 0 {
                            shared.lock().map(|s| s.player_inventory_state_id).unwrap_or(0)
                        } else {
                            state_id
                        };
                        let button = if whole_stack { 1 } else { 0 };
                        let pkt_body = encode_container_click_packet(container_id, resolved, slot, button, 4);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::DropHeldItem { whole_stack } => {
                        let status = if whole_stack { 3 } else { 4 };
                        let pkt_body = encode_player_action_packet(status, 0, 0, 0, 0, 0);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                    McControlCommand::CloseContainer { container_id } => {
                        let pkt_body = encode_container_close_packet(container_id);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLOSE, &pkt_body).await?;
                        if let Ok(mut st) = shared.lock() {
                            st.open_container = None;
                        }
                    }
                    McControlCommand::UseHeldItem { hand } => {
                        let (yaw, pitch) = if let Ok(mut st) = shared.lock() {
                            let item_id = if hand == 1 {
                                st.player_inventory.get(&45).map(|&(id, _)| id).unwrap_or(0)
                            } else {
                                let hb = 36u16 + (st.player.active_slot.clamp(1, 9) - 1) as u16;
                                st.player_inventory.get(&hb).map(|&(id, _)| id).unwrap_or(0)
                            };
                            let continuous = matches!(
                                item_id,
                                921 | 922 | 981 | 1012 | 1014 | 1015 | 1090 | 1091 | 1135 | 1140
                                    | 1142 | 1150 | 1257 | 1259 | 1262 | 1271 | 1295 | 1325 | 1362 | 1370
                            ) || food_nutrition_tier(item_id).is_some();
                            if continuous {
                                st.using_item = true;
                            }
                            (st.player.yaw_deg, st.player.pitch_deg)
                        } else {
                            (0.0, 0.0)
                        };
                        let pkt_body = encode_use_item_packet(hand, action_seq, yaw, pitch);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_USE_ITEM, &pkt_body).await?;
                    }
                    McControlCommand::StopUsingItem => {
                        if let Ok(mut st) = shared.lock() {
                            st.using_item = false;
                        }
                        let pkt_body = encode_player_action_packet(5, 0, 0, 0, 0, 0);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                    McControlCommand::SwapOffhand => {
                        let pkt_body = encode_player_action_packet(6, 0, 0, 0, 0, 0);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                    McControlCommand::SelectSlot { slot } => {
                        let s = slot.clamp(1, 9);
                        let changed = if let Ok(mut st) = shared.lock() {
                            let c = st.player.active_slot != s;
                            st.player.active_slot = s;
                            if c {
                                st.player.swing_cooldown_progress = 0.0;
                            }
                            c
                        } else {
                            false
                        };
                        if changed {
                            let mut b = Vec::new();
                            b.extend_from_slice(&((s - 1) as i16).to_be_bytes());
                            codec.send_packet(pkt::SB_PLAY_SET_CARRIED_ITEM, &b).await?;
                        }
                    }
                }
            }

            _ = move_tick.tick() => {
                // Send PlayerInputPacket when movement keys change
                let input_pkt = encode_player_input_packet(&keys);
                let input_byte = input_pkt[0];
                if input_byte != prev_input_byte {
                    prev_input_byte = input_byte;
                    codec.send_packet(pkt::SB_PLAY_PLAYER_INPUT, &input_pkt).await?;
                }

                // Authentic 20 Hz vanilla physics step (honors server knockback & chunk terrain)
                let snapshot = if let Ok(mut st) = shared.lock() {
                    let fallback = st.ground_y;
                    let using_item = st.using_item;
                    let chunks = st.chunk_world.clone();
                    let prev_cd = st.player.swing_cooldown_progress;
                    let held_slot = 36u16 + (st.player.active_slot.clamp(1, 9) - 1) as u16;
                    let held_id = st.player_inventory.get(&held_slot).map(|&(id, _)| id).unwrap_or(0);
                    let mut p = st.player.clone();
                    step_vanilla_player_physics(&mut p, &keys, &chunks, fallback, using_item);
                    p.swing_cooldown_progress = (prev_cd + weapon_cooldown_step_per_tick(held_id)).min(1.0);
                    st.player = p;
                    st.physics_tick = st.physics_tick.wrapping_add(1);
                    let ptick = st.physics_tick;
                    st.self_telemetry.strength_ticks_left = st.self_telemetry.strength_ticks_left.saturating_sub(1);
                    st.self_telemetry.speed_ticks_left = st.self_telemetry.speed_ticks_left.saturating_sub(1);
                    st.self_telemetry.fire_res_ticks_left = st.self_telemetry.fire_res_ticks_left.saturating_sub(1);
                    st.self_telemetry.shield_cooldown_ticks = st.self_telemetry.shield_cooldown_ticks.saturating_sub(1);
                    st.self_telemetry.pearl_cooldown_ticks = st.self_telemetry.pearl_cooldown_ticks.saturating_sub(1);
                    if ptick.saturating_sub(st.self_telemetry.last_damage_taken_tick) > 30 {
                        st.self_telemetry.consecutive_hits_taken = 0;
                    }
                    for tel in st.entity_telemetry.values_mut() {
                        let main = tel.mainhand_item.unwrap_or(0);
                        let off = tel.offhand_item.unwrap_or(0);
                        if (main == 1247 || off == 1247) && tel.pitch_deg >= 50.0 {
                            tel.last_xp_mend_tick = ptick;
                        }
                        if matches!(main, 1014 | 1015) || matches!(off, 1014 | 1015) {
                            tel.last_eating_tick = ptick;
                        }
                    }
                    Some((
                        st.player.position.x as f64,
                        st.player.position.y as f64,
                        st.player.position.z as f64,
                        st.player.yaw_deg,
                        st.player.pitch_deg,
                        st.player.on_ground,
                        st.player.sprinting,
                        st.own_entity_id,
                    ))
                } else {
                    None
                };

                if let Some((x, y, z, yaw, pitch, on_ground, sprinting, eid_opt)) = snapshot {
                    if sprinting != prev_sprinting {
                        prev_sprinting = sprinting;
                        if let Some(eid) = eid_opt {
                            let cmd_pkt = encode_player_command_packet(eid, if sprinting { 1 } else { 2 }, 0);
                            codec.send_packet(pkt::SB_PLAY_PLAYER_COMMAND, &cmd_pkt).await?;
                        }
                    }
                    let mut b = Vec::with_capacity(33);
                    b.extend_from_slice(&x.to_be_bytes());
                    b.extend_from_slice(&y.to_be_bytes());
                    b.extend_from_slice(&z.to_be_bytes());
                    b.extend_from_slice(&yaw.to_be_bytes());
                    b.extend_from_slice(&pitch.to_be_bytes());
                    b.push(if on_ground { 0x01 } else { 0x00 });
                    codec.send_packet(pkt::SB_PLAY_MOVE_POS_ROT, &b).await?;
                }
            }
        }
    }
}

#[allow(dead_code)]
fn _keep_helpers_referenced() {
    let _ = read_u8(&[], &mut 0);
    let _ = read_i64(&[], &mut 0);
}

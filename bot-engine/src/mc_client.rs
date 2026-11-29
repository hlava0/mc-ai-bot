//! Legitimate Minecraft Java Edition 26.2 (protocol 776) TCP client adapter.
//!
//! Connects to a vanilla offline-mode Minecraft 26.2 server (Handshake -> Login ->
//! Configuration -> Play), responds to KeepAlive/Ping/TeleportConfirm, tracks live
//! own player state + nearby entities, and translates strictly legitimate `MotorEvent`s
//! into standard vanilla client packets (zero cheats, zero packet spoofing).

use crate::legitimacy::MAX_LEGIT_REACH_BLOCKS;
use crate::motor::{KeyCode, MotorEvent, MouseButton};
use crate::perception::{wrap_angle_deg, EntityKind, OwnPlayerState, SceneEntity, Vec3};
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
    pub const CB_CFG_KNOWN_PACKS: i32 = 14;

    // Play (clientbound)
    pub const CB_PLAY_ADD_ENTITY: i32 = 1;
    pub const CB_PLAY_BLOCK_ENTITY_DATA: i32 = 6;
    pub const CB_PLAY_BLOCK_UPDATE: i32 = 8;
    pub const CB_PLAY_CONTAINER_SET_CONTENT: i32 = 18;
    pub const CB_PLAY_CONTAINER_SET_SLOT: i32 = 20;
    pub const CB_PLAY_DAMAGE_EVENT: i32 = 25;
    pub const CB_PLAY_ENTITY_POS_SYNC: i32 = 35;
    pub const CB_PLAY_HURT_ANIMATION: i32 = 42;
    pub const CB_PLAY_KEEP_ALIVE: i32 = 44;
    pub const CB_PLAY_LEVEL_CHUNK_WITH_LIGHT: i32 = 45;
    pub const CB_PLAY_LOGIN: i32 = 49;
    pub const CB_PLAY_MOVE_ENTITY_POS: i32 = 53;
    pub const CB_PLAY_MOVE_ENTITY_POS_ROT: i32 = 54;
    pub const CB_PLAY_OPEN_SCREEN: i32 = 59;
    pub const CB_PLAY_PING: i32 = 61;
    pub const CB_PLAY_PLAYER_CHAT: i32 = 65;
    pub const CB_PLAY_PLAYER_INFO_UPDATE: i32 = 70;
    pub const CB_PLAY_PLAYER_POSITION: i32 = 72;
    pub const CB_PLAY_REMOVE_ENTITIES: i32 = 77;
    pub const CB_PLAY_SECTION_BLOCKS_UPDATE: i32 = 84;
    pub const CB_PLAY_SET_HEALTH: i32 = 104;
    pub const CB_PLAY_SET_HELD_SLOT: i32 = 105;
    pub const CB_PLAY_SET_PLAYER_INVENTORY: i32 = 108;
    pub const CB_PLAY_TELEPORT_ENTITY: i32 = 125;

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

#[derive(Debug, Clone)]
pub enum McControlCommand {
    OpenBlock { x: i32, y: i32, z: i32 },
    QuickMoveSlot { container_id: i32, state_id: i32, slot: i16 },
    SwapSlot { container_id: i32, state_id: i32, slot: i16, button: i8 },
    CloseContainer { container_id: i32 },
    UseHeldItem { hand: i32 },
    SwapOffhand,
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
    pub entity_uuids: HashMap<i32, [u8; 16]>,
    pub player_names: HashMap<[u8; 16], String>,
    pub incoming_chat: VecDeque<(String, String)>,
    pub damage_events: VecDeque<DamageNotice>,
    pub detected_shulkers: VecDeque<[i32; 3]>,
    pub known_shulkers: Vec<[i32; 3]>,
    pub open_container: Option<OpenContainerState>,
    pub player_inventory: HashMap<u16, (i32, i32)>,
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
            entity_uuids: HashMap::new(),
            player_names: HashMap::new(),
            incoming_chat: VecDeque::new(),
            damage_events: VecDeque::new(),
            detected_shulkers: VecDeque::new(),
            known_shulkers: Vec::new(),
            open_container: None,
            player_inventory: HashMap::new(),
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

    pub fn inventory_summary(&self) -> String {
        if let Ok(st) = self.state.lock() {
            if st.player_inventory.is_empty() {
                return "empty/unknown".to_string();
            }
            let mut totems = 0;
            let mut gapples = 0;
            let mut pearls = 0;
            let mut armor = 0;
            let mut weapons = 0;
            for &(item_id, count) in st.player_inventory.values() {
                match classify_mc_item(item_id) {
                    LootCategory::Totem => totems += count,
                    LootCategory::Gapple => gapples += count,
                    LootCategory::Pearl => pearls += count,
                    LootCategory::Armor(_, _) => armor += 1,
                    LootCategory::Weapon(_) => weapons += 1,
                    _ => {}
                }
            }
            format!("armor={armor},weapons={weapons},totems={totems},gapples={gapples},pearls={pearls}")
        } else {
            String::new()
        }
    }

    pub fn set_protected_names(&self, names: Vec<String>) {
        if let Ok(mut st) = self.state.lock() {
            st.protected_names = names.into_iter().map(|n| n.to_lowercase()).collect();
        }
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

/// Parses `ClientboundSectionBlocksUpdatePacket` (id 84), returning `(pos, is_shulker)` pairs.
pub fn parse_section_blocks_update_packet(body: &[u8]) -> Result<Vec<([i32; 3], bool)>, String> {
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
        out.push((world_pos, is_shulker_block_state(state_id)));
    }
    Ok(out)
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
                                for (coords, is_shulker) in updates {
                                    if is_shulker {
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
                    pkt::CB_PLAY_DAMAGE_EVENT => {
                        if let Ok((victim_eid, source_cause, source_direct)) = parse_damage_event_packet(&body) {
                            let attacker_eid = source_cause.or(source_direct);
                            if let Ok(mut st) = shared.lock() {
                                let victim_name = if Some(victim_eid) == st.own_entity_id {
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
                                if let Some(ent) = st.entities.get_mut(&eid) {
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
                        let mut pos = 0;
                        if let (Ok(container_id), Ok(state_id), Ok(count)) = (
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                            read_varint_slice(&body, &mut pos),
                        ) {
                            let mut parsed_slots: Vec<(u16, Option<(i32, i32)>)> = Vec::new();
                            for idx in 0..count.clamp(0, 128) {
                                let Ok(item_count) = read_varint_slice(&body, &mut pos) else {
                                    break;
                                };
                                if item_count <= 0 {
                                    parsed_slots.push((idx as u16, None));
                                } else {
                                    let Ok(item_id) = read_varint_slice(&body, &mut pos) else {
                                        break;
                                    };
                                    parsed_slots.push((idx as u16, Some((item_id, item_count))));
                                    let Ok(added) = read_varint_slice(&body, &mut pos) else {
                                        break;
                                    };
                                    let Ok(removed) = read_varint_slice(&body, &mut pos) else {
                                        break;
                                    };
                                    if added != 0 || removed != 0 {
                                        break;
                                    }
                                }
                            }
                            if let Ok(mut st) = shared.lock() {
                                if container_id == 0 {
                                    for (slot_u16, item_opt) in &parsed_slots {
                                        if let Some(val) = item_opt {
                                            st.player_inventory.insert(*slot_u16, *val);
                                        } else {
                                            st.player_inventory.remove(slot_u16);
                                        }
                                    }
                                }
                                if let Some(oc) = st.open_container.as_mut() {
                                    if oc.container_id == container_id {
                                        oc.state_id = state_id;
                                        for (slot_u16, item_opt) in &parsed_slots {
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
                            if slot >= 0 {
                                let slot_u16 = slot as u16;
                                if let Ok(mut st) = shared.lock() {
                                    if container_id == 0 {
                                        if let Some(val) = item_opt {
                                            st.player_inventory.insert(slot_u16, val);
                                        } else {
                                            st.player_inventory.remove(&slot_u16);
                                        }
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
                                    if let Some(val) = item_opt {
                                        st.player_inventory.insert(slot_u16, val);
                                    } else {
                                        st.player_inventory.remove(&slot_u16);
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
                                let _etype = read_varint_slice(&body, &mut pos).unwrap_or(0);
                                let x = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                let y = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                let z = read_f64(&body, &mut pos).unwrap_or(0.0) as f32;
                                if let Ok(mut st) = shared.lock() {
                                    let tag = st
                                        .player_names
                                        .get(&uuid)
                                        .cloned()
                                        .unwrap_or_else(|| format!("entity-{eid}"));
                                    st.entity_uuids.insert(eid, uuid);
                                    st.entities.insert(eid, SceneEntity {
                                        id: format!("mc-ent-{eid}"),
                                        tag,
                                        kind: EntityKind::Player,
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
                    pkt::CB_PLAY_MOVE_ENTITY_POS | pkt::CB_PLAY_MOVE_ENTITY_POS_ROT => {
                        let mut pos = 0;
                        if let Ok(eid) = read_varint_slice(&body, &mut pos) {
                            let dx = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dy = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            let dz = read_i16(&body, &mut pos).unwrap_or(0) as f32 / 4096.0;
                            if let Ok(mut st) = shared.lock() {
                                if let Some(ent) = st.entities.get_mut(&eid) {
                                    ent.position.x += dx;
                                    ent.position.y += dy;
                                    ent.position.z += dz;
                                }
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
                        if let Ok(mut st) = shared.lock() {
                            st.player.active_slot = s;
                        }
                        let mut b = Vec::new();
                        b.extend_from_slice(&((s - 1) as i16).to_be_bytes());
                        codec.send_packet(pkt::SB_PLAY_SET_CARRIED_ITEM, &b).await?;
                    }
                    MotorEvent::MouseClick { button: MouseButton::Left, .. } => {
                        // Swing main hand
                        let mut swing = Vec::new();
                        write_varint(&mut swing, 0);
                        codec.send_packet(pkt::SB_PLAY_SWING, &swing).await?;

                        // Attack closest unprotected entity strictly within vanilla 3.0-block reach
                        let target_eid = if let Ok(st) = shared.lock() {
                            let eye = st.player.eye_position();
                            st.entities
                                .iter()
                                .filter_map(|(&eid, ent)| {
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
                    McControlCommand::QuickMoveSlot { container_id, state_id, slot } => {
                        let pkt_body = encode_container_click_packet(container_id, state_id, slot, 0, 1);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::SwapSlot { container_id, state_id, slot, button } => {
                        let pkt_body = encode_container_click_packet(container_id, state_id, slot, button, 2);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLICK, &pkt_body).await?;
                    }
                    McControlCommand::CloseContainer { container_id } => {
                        let pkt_body = encode_container_close_packet(container_id);
                        codec.send_packet(pkt::SB_PLAY_CONTAINER_CLOSE, &pkt_body).await?;
                        if let Ok(mut st) = shared.lock() {
                            st.open_container = None;
                        }
                    }
                    McControlCommand::UseHeldItem { hand } => {
                        let (yaw, pitch) = if let Ok(st) = shared.lock() {
                            (st.player.yaw_deg, st.player.pitch_deg)
                        } else {
                            (0.0, 0.0)
                        };
                        let pkt_body = encode_use_item_packet(hand, action_seq, yaw, pitch);
                        action_seq = action_seq.wrapping_add(1).max(1);
                        codec.send_packet(pkt::SB_PLAY_USE_ITEM, &pkt_body).await?;
                    }
                    McControlCommand::SwapOffhand => {
                        let pkt_body = encode_player_action_packet(6, 0, 0, 0, 0, 0);
                        codec.send_packet(pkt::SB_PLAY_PLAYER_ACTION, &pkt_body).await?;
                    }
                }
            }

            _ = move_tick.tick() => {
                // Standard 20 Hz client position/rotation update using normal walking speeds
                let snapshot = if let Ok(mut st) = shared.lock() {
                    let forward = (if keys[0] { 1.0f32 } else { 0.0 }) - (if keys[2] { 1.0 } else { 0.0 });
                    let strafe = (if keys[1] { 1.0f32 } else { 0.0 }) - (if keys[3] { 1.0 } else { 0.0 });
                    let speed = if keys[5] { 0.065 } else if keys[6] && forward > 0.0 { 0.28 } else { 0.215 };
                    let yaw_rad = st.player.yaw_deg.to_radians();
                    let fwd_x = -yaw_rad.sin();
                    let fwd_z = yaw_rad.cos();
                    let left_x = yaw_rad.cos();
                    let left_z = yaw_rad.sin();
                    let mut mx = fwd_x * forward + left_x * strafe;
                    let mut mz = fwd_z * forward + left_z * strafe;
                    let mlen = (mx * mx + mz * mz).sqrt();
                    if mlen > 1e-4 {
                        mx = (mx / mlen) * speed;
                        mz = (mz / mlen) * speed;
                    }
                    st.player.position.x += mx;
                    st.player.position.z += mz;
                    st.player.sneaking = keys[5];
                    st.player.sprinting = keys[6] && forward > 0.0 && !keys[5];
                    if keys[4] && st.player.on_ground {
                        st.player.velocity.y = 0.42;
                        st.player.on_ground = false;
                    }
                    if !st.player.on_ground || st.player.velocity.y > 0.0 {
                        st.player.position.y += st.player.velocity.y;
                        st.player.velocity.y = (st.player.velocity.y - 0.08) * 0.98;
                        if st.player.position.y <= st.ground_y {
                            st.player.position.y = st.ground_y;
                            st.player.velocity.y = 0.0;
                            st.player.on_ground = true;
                        }
                    }
                    st.player.swing_cooldown_progress = (st.player.swing_cooldown_progress + 0.08).min(1.0);
                    Some((
                        st.player.position.x as f64,
                        st.player.position.y as f64,
                        st.player.position.z as f64,
                        st.player.yaw_deg,
                        st.player.pitch_deg,
                        st.player.on_ground,
                    ))
                } else {
                    None
                };

                if let Some((x, y, z, yaw, pitch, on_ground)) = snapshot {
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

//! Survival navigation & server joining:
//! - Local A* & incremental D* Lite pathfinding strictly on visible terrain voxels
//! - Legitimate speed-bridging with authentic crouch (`Shift`) timing at block edges
//! - Legitimate MLG water-bucket clutch detection & placement timing
//! - Automated server connection, lobby navigation, and duel/queue macro scheduler

use crate::motor::MotorIntent;
use crate::perception::{look_angles, ItemKind, OwnPlayerState, Vec3, VisibleVoxelMap};
use mc_bot_protocol::BotLifecycleState;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GridPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl GridPos {
    pub fn from_vec3(v: Vec3) -> Self {
        Self {
            x: v.x.floor() as i32,
            y: v.y.floor() as i32,
            z: v.z.floor() as i32,
        }
    }

    pub fn to_center_vec3(self) -> Vec3 {
        Vec3::new(self.x as f32 + 0.5, self.y as f32, self.z as f32 + 0.5)
    }

    pub fn manhattan(self, other: Self) -> i32 {
        (self.x - other.x).abs() + (self.y - other.y).abs() + (self.z - other.z).abs()
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapNode {
    pos: GridPos,
    f_cost: i32,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost == other.f_cost && self.pos == other.pos
    }
}
impl Eq for HeapNode {}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f_cost.cmp(&self.f_cost)
    }
}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Checks if a Minecraft player (2 blocks tall) can legitimately stand at `p`.
pub fn is_walkable(voxels: &VisibleVoxelMap, p: GridPos) -> bool {
    voxels.is_solid(p.x, p.y - 1, p.z)
        && !voxels.is_solid(p.x, p.y, p.z)
        && !voxels.is_solid(p.x, p.y + 1, p.z)
        && !voxels.is_hazard(p.x, p.y - 1, p.z)
        && !voxels.is_hazard(p.x, p.y, p.z)
}

/// Local A* pathfinder operating strictly on visible terrain within `max_expansions`.
pub fn astar_visible_path(
    voxels: &VisibleVoxelMap,
    start: GridPos,
    goal: GridPos,
    max_expansions: usize,
) -> Option<Vec<GridPos>> {
    let mut open = BinaryHeap::new();
    let mut came_from: HashMap<GridPos, GridPos> = HashMap::new();
    let mut g_score: HashMap<GridPos, i32> = HashMap::new();

    g_score.insert(start, 0);
    open.push(HeapNode {
        pos: start,
        f_cost: start.manhattan(goal) * 10,
    });

    let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut expanded = 0;

    while let Some(cur) = open.pop() {
        if cur.pos == goal {
            let mut path = vec![goal];
            let mut p = goal;
            while let Some(&prev) = came_from.get(&p) {
                path.push(prev);
                p = prev;
            }
            path.reverse();
            return Some(path);
        }
        expanded += 1;
        if expanded > max_expansions {
            break;
        }
        let cur_g = *g_score.get(&cur.pos).unwrap_or(&i32::MAX);

        for (dx, dz) in dirs {
            // Flat move, 1-block jump up, or safe 1-block step down
            for dy in [0, 1, -1] {
                let next = GridPos {
                    x: cur.pos.x + dx,
                    y: cur.pos.y + dy,
                    z: cur.pos.z + dz,
                };
                if !is_walkable(voxels, next) {
                    continue;
                }
                let step_cost = if dy == 0 { 10 } else { 14 };
                let tentative_g = cur_g + step_cost;
                if tentative_g < *g_score.get(&next).unwrap_or(&i32::MAX) {
                    came_from.insert(next, cur.pos);
                    g_score.insert(next, tentative_g);
                    open.push(HeapNode {
                        pos: next,
                        f_cost: tentative_g + next.manhattan(goal) * 10,
                    });
                }
            }
        }
    }
    None
}

/// Incremental D* Lite-style replanner that caches the active visible path and replans locally
/// whenever a block along the upcoming path changes (e.g., obstacle placed or hole dug).
#[derive(Debug, Default)]
pub struct LocalDStarPlanner {
    goal: Option<GridPos>,
    cached_path: VecDeque<GridPos>,
}

impl LocalDStarPlanner {
    pub fn set_goal(&mut self, goal: GridPos) {
        if self.goal != Some(goal) {
            self.goal = Some(goal);
            self.cached_path.clear();
        }
    }

    pub fn next_waypoint(&mut self, voxels: &VisibleVoxelMap, current: GridPos) -> Option<GridPos> {
        let goal = self.goal?;
        while let Some(&front) = self.cached_path.front() {
            if front == current {
                self.cached_path.pop_front();
            } else {
                break;
            }
        }

        let path_invalid = self.cached_path.is_empty()
            || self
                .cached_path
                .iter()
                .take(4)
                .any(|&p| !is_walkable(voxels, p));

        if path_invalid {
            if let Some(new_path) = astar_visible_path(voxels, current, goal, 512) {
                self.cached_path = new_path.into_iter().skip(1).collect();
            } else {
                return None;
            }
        }

        self.cached_path.front().copied()
    }
}

/// Speed-bridging (Ninja/Eagle bridging) controller using genuine crouch timing & RMB placement.
#[derive(Debug, Default)]
pub struct SpeedBridgeController {
    crouch_ticks_remaining: u8,
}

impl SpeedBridgeController {
    pub fn compute_intent(
        &mut self,
        player: &OwnPlayerState,
        voxels: &VisibleVoxelMap,
        bridge_yaw_deg: f32,
    ) -> Option<(MotorIntent, String)> {
        let block_slot = player.find_item_slot(ItemKind::Blocks)?;
        let near_edge = voxels.near_drop_edge(player.position);
        if near_edge {
            self.crouch_ticks_remaining = 4; // ~80ms real human crouch pulse at edge
        } else if self.crouch_ticks_remaining > 0 {
            self.crouch_ticks_remaining -= 1;
        }
        let sneaking = self.crouch_ticks_remaining > 0;
        let intent = MotorIntent {
            move_s: true, // Walk backwards toward bridge edge like legitimate ninja-bridging
            move_a: true, // Diagonal 45-deg ninja bridge angle
            sneak: sneaking,
            desired_slot: Some(block_slot),
            target_yaw_deg: Some(bridge_yaw_deg),
            target_pitch_deg: Some(77.5), // Legitimate downward block-edge aim
            want_rmb: sneaking,
            ..Default::default()
        };
        let note = if sneaking {
            "Speed-bridge: crouched at block edge and placing support block via RMB".into()
        } else {
            "Speed-bridge: uncrouched stride between block placements".into()
        };
        Some((intent, note))
    }
}

/// Legitimate MLG water-bucket clutch controller.
#[derive(Debug, Default)]
pub struct MlgWaterController {
    placed_water_ticks_ago: Option<u8>,
}

impl MlgWaterController {
    /// Returns an overriding clutch intent if the player is falling from lethal/damaging height.
    pub fn check_clutch(
        &mut self,
        player: &OwnPlayerState,
        voxels: &VisibleVoxelMap,
    ) -> Option<(MotorIntent, String, bool)> {
        if let Some(ticks) = self.placed_water_ticks_ago {
            if ticks >= 4 {
                self.placed_water_ticks_ago = None;
                return None;
            }
            self.placed_water_ticks_ago = Some(ticks + 1);
            // Pick water back up once safely landed
            if player.on_ground {
                let slot = player.find_item_slot(ItemKind::WaterBucket)?;
                return Some((
                    MotorIntent {
                        desired_slot: Some(slot),
                        target_yaw_deg: Some(player.yaw_deg),
                        target_pitch_deg: Some(88.0),
                        want_rmb: true,
                        ..Default::default()
                    },
                    "MLG water clutch landed: scooping water back into bucket".into(),
                    true,
                ));
            }
        }

        if player.on_ground || player.fall_distance < 3.5 || player.velocity.y >= -0.35 {
            return None;
        }
        let water_slot = player.find_item_slot(ItemKind::WaterBucket)?;

        // Measure distance to visible solid ground directly below
        let bx = player.position.x.floor() as i32;
        let bz = player.position.z.floor() as i32;
        let py = player.position.y.floor() as i32;
        let mut ground_dist = 10.0f32;
        for dy in 1..=8 {
            if voxels.is_solid(bx, py - dy, bz) {
                ground_dist = player.position.y - (py - dy + 1) as f32;
                break;
            }
        }

        let trigger_place = ground_dist <= 2.4;
        if trigger_place {
            self.placed_water_ticks_ago = Some(0);
        }
        let intent = MotorIntent {
            desired_slot: Some(water_slot),
            target_yaw_deg: Some(player.yaw_deg),
            target_pitch_deg: Some(88.5),
            want_rmb: trigger_place,
            ..Default::default()
        };
        let rationale = format!(
            "MLG water clutch: fall={:.1}m, ground_dist={:.1}m, rmb={}",
            player.fall_distance, ground_dist, trigger_place
        );
        Some((intent, rationale, trigger_place))
    }
}

/// Automated server join, lobby navigation, and duel/queue macro state machine.
#[derive(Debug, Clone)]
pub struct ServerJoinSession {
    pub state: BotLifecycleState,
    pub target_server: Option<String>,
    pub mc_version: String,
    pub auth_username: String,
    pending_macros: VecDeque<String>,
    ticks_in_state: u64,
    macro_delay_ticks: u64,
    last_macro_tick: u64,
}

impl Default for ServerJoinSession {
    fn default() -> Self {
        Self {
            state: BotLifecycleState::Idle,
            target_server: None,
            mc_version: "1.21.4".into(),
            auth_username: "LegitBot".into(),
            pending_macros: VecDeque::new(),
            ticks_in_state: 0,
            macro_delay_ticks: 15,
            last_macro_tick: 0,
        }
    }
}

impl ServerJoinSession {
    pub fn begin_join(
        &mut self,
        host: &str,
        port: u16,
        mc_version: &str,
        auth_username: &str,
        lobby_macros: Vec<String>,
    ) {
        self.target_server = Some(format!("{host}:{port}"));
        self.mc_version = mc_version.to_string();
        self.auth_username = auth_username.to_string();
        self.state = BotLifecycleState::Connecting;
        self.ticks_in_state = 0;
        self.pending_macros = lobby_macros.into();
    }

    pub fn queue_macro(&mut self, commands: Vec<String>, delay_ms: u64) {
        self.macro_delay_ticks = (delay_ms / 20).max(5);
        for cmd in commands {
            self.pending_macros.push_back(cmd);
        }
    }

    /// Advances handshake -> lobby -> queue -> playing transitions, returning any chat command to emit.
    pub fn step(&mut self, simulation_mode: bool) -> (Option<BotLifecycleState>, Option<String>) {
        self.ticks_in_state += 1;
        let mut emitted_cmd = None;

        if !self.pending_macros.is_empty()
            && matches!(
                self.state,
                BotLifecycleState::InLobby | BotLifecycleState::InQueue | BotLifecycleState::Playing
            )
            && self.ticks_in_state.saturating_sub(self.last_macro_tick) >= self.macro_delay_ticks
        {
            emitted_cmd = self.pending_macros.pop_front();
            self.last_macro_tick = self.ticks_in_state;
        }

        let new_state = match self.state {
            BotLifecycleState::Connecting if self.ticks_in_state >= if simulation_mode { 5 } else { 25 } => {
                Some(BotLifecycleState::InLobby)
            }
            BotLifecycleState::InLobby if self.ticks_in_state >= if simulation_mode { 8 } else { 40 } => {
                Some(BotLifecycleState::InQueue)
            }
            BotLifecycleState::InQueue if self.ticks_in_state >= if simulation_mode { 10 } else { 50 } => {
                Some(BotLifecycleState::Playing)
            }
            _ => None,
        };

        if let Some(st) = new_state {
            self.state = st;
            self.ticks_in_state = 0;
            self.last_macro_tick = 0;
        }

        (new_state, emitted_cmd)
    }

    pub fn navigate_to_waypoint(player: &OwnPlayerState, waypoint: GridPos) -> MotorIntent {
        let target = waypoint.to_center_vec3();
        let (yaw, pitch) = look_angles(player.eye_position(), Vec3::new(target.x, target.y + 1.2, target.z));
        let need_jump = target.y > player.position.y + 0.4;
        MotorIntent {
            move_w: true,
            sprint: !need_jump,
            jump: need_jump,
            target_yaw_deg: Some(yaw),
            target_pitch_deg: Some(pitch),
            ..Default::default()
        }
    }
}

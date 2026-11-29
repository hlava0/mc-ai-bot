//! Survival navigation & server joining:
//! - Local A* & incremental D* Lite pathfinding strictly on visible terrain voxels
//! - Legitimate speed-bridging with authentic crouch (`Shift`) timing at block edges
//! - Legitimate MLG water-bucket clutch detection & placement timing
//! - Automated server connection, lobby navigation, and duel/queue macro scheduler

use crate::motor::MotorIntent;
use crate::perception::{look_angles, ItemKind, OwnPlayerState, Vec3, VisibleVoxelMap};
use crate::world_sense::{
    is_block_solid, surface_walkable_y, BlockKind, ChunkWorld, EnvironmentSense,
};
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
    pub fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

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

/// Checks if `pos` is a safe walkable standing coordinate in loaded chunk terrain.
pub fn is_chunk_walkable(chunks: &ChunkWorld, pos: GridPos) -> bool {
    let cx = pos.x.div_euclid(16);
    let cz = pos.z.div_euclid(16);
    if !chunks.has_chunk(cx, cz) {
        return false;
    }
    let below = chunks.get_block(pos.x, pos.y - 1, pos.z);
    let feet = chunks.get_block(pos.x, pos.y, pos.z);
    let head = chunks.get_block(pos.x, pos.y + 1, pos.z);
    let valid_floor = is_block_solid(below) && below != BlockKind::Hazard;
    let body_clear = !is_block_solid(feet)
        && !is_block_solid(head)
        && !matches!(feet, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard)
        && !matches!(head, BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard);
    valid_floor && body_clear
}

fn octile_3d_heuristic(a: GridPos, b: GridPos) -> f32 {
    let dx = (a.x - b.x).abs() as f32;
    let dz = (a.z - b.z).abs() as f32;
    let dy = (a.y - b.y).abs() as f32;
    let diag = dx.min(dz);
    let straight = (dx - dz).abs();
    diag * 1.414 + straight + dy * 1.35
}

/// 3D A* pathfinder operating directly on loaded MC `ChunkWorld` voxels.
/// Supports flat walks, 1-block hill climbs, 1..=3 block drops, corner-safe diagonals,
/// 1-block parkour gap jumps, and returns best partial progress if `goal` exceeds `max_expansions`.
pub fn astar_chunk_path(
    chunks: &ChunkWorld,
    start: GridPos,
    goal: GridPos,
    max_expansions: usize,
) -> Vec<GridPos> {
    let start_pos = if is_chunk_walkable(chunks, start) {
        start
    } else if let Some(y) = surface_walkable_y(chunks, start.x, start.y, start.z) {
        GridPos::new(start.x, y, start.z)
    } else {
        start
    };
    let goal_pos = if is_chunk_walkable(chunks, goal) {
        goal
    } else if let Some(y) = surface_walkable_y(chunks, goal.x, goal.y, goal.z) {
        GridPos::new(goal.x, y, goal.z)
    } else {
        goal
    };

    if start_pos == goal_pos {
        return vec![goal_pos];
    }

    let mut open = BinaryHeap::new();
    let mut came_from: HashMap<GridPos, GridPos> = HashMap::new();
    let mut g_score: HashMap<GridPos, f32> = HashMap::new();
    g_score.insert(start_pos, 0.0);
    open.push(HeapNode {
        pos: start_pos,
        f_cost: (octile_3d_heuristic(start_pos, goal_pos) * 100.0) as i32,
    });

    let mut best_node = start_pos;
    let mut best_h = octile_3d_heuristic(start_pos, goal_pos);
    let mut expansions = 0usize;

    while let Some(HeapNode { pos: cur, .. }) = open.pop() {
        if cur == goal_pos {
            best_node = cur;
            break;
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }

        let cur_h = octile_3d_heuristic(cur, goal_pos);
        if cur_h < best_h {
            best_h = cur_h;
            best_node = cur;
        }

        let cur_g = *g_score.get(&cur).unwrap_or(&f32::MAX);
        let can_jump_headroom = !chunks.is_solid(cur.x, cur.y + 2, cur.z);

        // Cardinal moves (flat, 1-up climb, 1..=3 drop, 1-block gap jump)
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = cur.x + dx;
            let nz = cur.z + dz;
            let mut moved = false;

            // 1. Flat
            let flat = GridPos::new(nx, cur.y, nz);
            if is_chunk_walkable(chunks, flat) {
                let ng = cur_g + 1.0;
                if ng < *g_score.get(&flat).unwrap_or(&f32::MAX) {
                    came_from.insert(flat, cur);
                    g_score.insert(flat, ng);
                    open.push(HeapNode {
                        pos: flat,
                        f_cost: ((ng + octile_3d_heuristic(flat, goal_pos)) * 100.0) as i32,
                    });
                }
                moved = true;
            }

            // 2. Step up +1
            if can_jump_headroom {
                let up = GridPos::new(nx, cur.y + 1, nz);
                if is_chunk_walkable(chunks, up) {
                    let ng = cur_g + 1.45;
                    if ng < *g_score.get(&up).unwrap_or(&f32::MAX) {
                        came_from.insert(up, cur);
                        g_score.insert(up, ng);
                        open.push(HeapNode {
                            pos: up,
                            f_cost: ((ng + octile_3d_heuristic(up, goal_pos)) * 100.0) as i32,
                        });
                    }
                    moved = true;
                }
            }

            // 3. Drop down -1..=-3
            if !moved {
                let pass_col = !chunks.is_solid(nx, cur.y, nz)
                    && !chunks.is_solid(nx, cur.y + 1, nz)
                    && !matches!(
                        chunks.get_block(nx, cur.y, nz),
                        BlockKind::Lava | BlockKind::Fire | BlockKind::Hazard
                    );
                if pass_col {
                    for dy in [-1, -2, -3] {
                        let down = GridPos::new(nx, cur.y + dy, nz);
                        if is_chunk_walkable(chunks, down) {
                            let ng = cur_g + 1.0 + 0.25 * (-dy as f32);
                            if ng < *g_score.get(&down).unwrap_or(&f32::MAX) {
                                came_from.insert(down, cur);
                                g_score.insert(down, ng);
                                open.push(HeapNode {
                                    pos: down,
                                    f_cost: ((ng + octile_3d_heuristic(down, goal_pos)) * 100.0)
                                        as i32,
                                });
                            }
                            break;
                        }
                    }

                    // 4. 1-block parkour gap jump across (nx, nz) onto (cur.x + 2*dx, cur.y, cur.z + 2*dz)
                    let mid_below = chunks.get_block(nx, cur.y - 1, nz);
                    if can_jump_headroom
                        && !is_block_solid(mid_below)
                        && !chunks.is_solid(nx, cur.y + 2, nz)
                    {
                        let jump_land = GridPos::new(cur.x + dx * 2, cur.y, cur.z + dz * 2);
                        if is_chunk_walkable(chunks, jump_land)
                            && !chunks.is_solid(jump_land.x, cur.y + 2, jump_land.z)
                        {
                            let ng = cur_g + 2.6;
                            if ng < *g_score.get(&jump_land).unwrap_or(&f32::MAX) {
                                came_from.insert(jump_land, cur);
                                g_score.insert(jump_land, ng);
                                open.push(HeapNode {
                                    pos: jump_land,
                                    f_cost: ((ng + octile_3d_heuristic(jump_land, goal_pos))
                                        * 100.0) as i32,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Diagonals on same Y (strictly requiring both cardinal shoulders open)
        for (dx, dz) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let diag = GridPos::new(cur.x + dx, cur.y, cur.z + dz);
            if !is_chunk_walkable(chunks, diag) {
                continue;
            }
            let s1_clear = !chunks.is_solid(cur.x + dx, cur.y, cur.z)
                && !chunks.is_solid(cur.x + dx, cur.y + 1, cur.z);
            let s2_clear = !chunks.is_solid(cur.x, cur.y, cur.z + dz)
                && !chunks.is_solid(cur.x, cur.y + 1, cur.z + dz);
            if !(s1_clear && s2_clear) {
                continue;
            }
            let ng = cur_g + 1.414;
            if ng < *g_score.get(&diag).unwrap_or(&f32::MAX) {
                came_from.insert(diag, cur);
                g_score.insert(diag, ng);
                open.push(HeapNode {
                    pos: diag,
                    f_cost: ((ng + octile_3d_heuristic(diag, goal_pos)) * 100.0) as i32,
                });
            }
        }
    }

    let mut path = Vec::new();
    let mut cur = best_node;
    while cur != start_pos {
        path.push(cur);
        match came_from.get(&cur) {
            Some(&prev) => cur = prev,
            None => break,
        }
    }
    path.reverse();
    path
}

/// Stateful per-bot chunk A* waypoint follower with jump lookahead and stuck recovery.
#[derive(Debug, Clone, Default)]
pub struct ChunkAStarNavigator {
    pub waypoints: Vec<GridPos>,
    pub waypoint_idx: usize,
    pub last_goal: Option<GridPos>,
    replan_cooldown: u8,
    pub stuck_ticks: u16,
    last_progress_pos: Option<Vec3>,
}

impl ChunkAStarNavigator {
    pub fn reset(&mut self) {
        self.waypoints.clear();
        self.waypoint_idx = 0;
        self.last_goal = None;
        self.replan_cooldown = 0;
        self.stuck_ticks = 0;
        self.last_progress_pos = None;
    }

    pub fn step_toward(
        &mut self,
        player: &OwnPlayerState,
        chunks: &ChunkWorld,
        env: Option<&EnvironmentSense>,
        target: Vec3,
        sprint_ok: bool,
    ) -> MotorIntent {
        if self.replan_cooldown > 0 {
            self.replan_cooldown -= 1;
        }

        if let Some(prev) = self.last_progress_pos {
            let moved = ((player.position.x - prev.x).powi(2)
                + (player.position.z - prev.z).powi(2))
            .sqrt();
            if moved > 0.16 {
                self.stuck_ticks = 0;
                self.last_progress_pos = Some(player.position);
            } else {
                self.stuck_ticks = self.stuck_ticks.saturating_add(1);
            }
        } else {
            self.last_progress_pos = Some(player.position);
        }

        let start = GridPos::from_vec3(Vec3::new(
            player.position.x,
            player.position.y + 0.1,
            player.position.z,
        ));
        let raw_goal = GridPos::from_vec3(Vec3::new(target.x, target.y + 0.1, target.z));

        let goal_shifted = self.last_goal.map_or(true, |g| {
            (g.x - raw_goal.x).abs() + (g.z - raw_goal.z).abs() >= 2
                || (g.y - raw_goal.y).abs() >= 1
        });
        let need_replan = self.waypoints.is_empty()
            || self.waypoint_idx >= self.waypoints.len()
            || (goal_shifted && self.replan_cooldown == 0)
            || (self.stuck_ticks >= 16 && self.replan_cooldown == 0);

        if need_replan && chunks.has_chunk(start.x.div_euclid(16), start.z.div_euclid(16)) {
            self.waypoints = astar_chunk_path(chunks, start, raw_goal, 550);
            self.waypoint_idx = 0;
            self.last_goal = Some(raw_goal);
            self.replan_cooldown = 10;
        }

        while self.waypoint_idx < self.waypoints.len() {
            let wp = self.waypoints[self.waypoint_idx];
            let wp_c = wp.to_center_vec3();
            let xz_dist = ((player.position.x - wp_c.x).powi(2)
                + (player.position.z - wp_c.z).powi(2))
            .sqrt();
            if xz_dist < 0.72 && (player.position.y - wp.y as f32).abs() <= 1.25 {
                self.waypoint_idx += 1;
            } else {
                break;
            }
        }

        let (steer, step_up_jump, gap_jump) = if self.waypoint_idx < self.waypoints.len() {
            let wp = self.waypoints[self.waypoint_idx];
            let wp_c = wp.to_center_vec3();
            let next_up = self
                .waypoints
                .get(self.waypoint_idx + 1)
                .is_some_and(|nwp| {
                    let nd = ((player.position.x - (nwp.x as f32 + 0.5)).powi(2)
                        + (player.position.z - (nwp.z as f32 + 0.5)).powi(2))
                    .sqrt();
                    nwp.y > start.y && nd <= 1.75
                });
            let prev_pos = if self.waypoint_idx == 0 {
                start
            } else {
                self.waypoints[self.waypoint_idx - 1]
            };
            let is_gap = (wp.x - prev_pos.x).abs() >= 2 || (wp.z - prev_pos.z).abs() >= 2;
            (wp_c, wp.y > start.y || next_up, is_gap)
        } else {
            (target, target.y > player.position.y + 0.45, false)
        };

        let (yaw, _) = look_angles(
            player.eye_position(),
            Vec3::new(steer.x, steer.y + 1.45, steer.z),
        );
        let dx = steer.x - player.position.x;
        let dz = steer.z - player.position.z;
        let xz_len = (dx * dx + dz * dz).sqrt().max(1e-4);
        let (ux, uz) = (dx / xz_len, dz / xz_len);

        // Near-step solid probe along desired movement vector
        let step_probe_x = (player.position.x + ux * 0.80).floor() as i32;
        let step_probe_z = (player.position.z + uz * 0.80).floor() as i32;
        let by = (player.position.y + 0.1).floor() as i32;
        let near_step_jumpable = chunks.is_solid(step_probe_x, by, step_probe_z)
            && !chunks.is_solid(step_probe_x, by + 1, step_probe_z)
            && !chunks.is_solid(step_probe_x, by + 2, step_probe_z)
            && !chunks.is_solid(start.x, by + 2, start.z);

        let ledge_hint = env.is_some_and(|e| e.ledge_ahead_jumpable);
        let in_water = env.is_some_and(|e| e.in_water);
        let jump = (step_up_jump || gap_jump || near_step_jumpable || ledge_hint || in_water)
            && (player.on_ground || in_water);

        let stuck_recover = self.stuck_ticks >= 20;
        let (strafe_a, strafe_d) = if stuck_recover {
            if (self.stuck_ticks / 10) % 2 == 0 {
                (true, false)
            } else {
                (false, true)
            }
        } else {
            (false, false)
        };

        MotorIntent {
            move_w: true,
            move_a: strafe_a,
            move_d: strafe_d,
            jump: jump || (stuck_recover && player.on_ground),
            sprint: sprint_ok && !stuck_recover,
            target_yaw_deg: Some(yaw),
            target_pitch_deg: Some(0.0),
            ..Default::default()
        }
    }
}

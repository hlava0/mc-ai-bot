//! Human-grade motor controller emitting exclusively discrete keyboard & mouse events.
//!
//! Features:
//! - Minimum-jerk 5th-order polynomial aim trajectories with Fitts's-law duration scaling
//! - Natural overshoot & corrective micro-saccades + Ornstein-Uhlenbeck micro-jitter
//! - 140–220 ms human reaction-latency queue for new stimuli / target switches
//! - Natural log-normal CPS click variance (never robotic metronome intervals)

use crate::legitimacy::{LegitimacyGuard, MAX_HUMAN_CPS, MAX_REACTION_LATENCY_MS, MIN_REACTION_LATENCY_MS};
use crate::perception::wrap_angle_deg;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, LogNormal, Normal};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum KeyCode {
    W,
    A,
    S,
    D,
    Space,
    Shift,
    Ctrl,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
}

/// The ONLY output surface of the motor controller — 100% legitimate OS/client input events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MotorEvent {
    KeyState { key: KeyCode, pressed: bool },
    MouseClick { button: MouseButton, hold_ms: u32 },
    HotbarSelect { slot: u8 }, // 1..=9
    MouseDelta { dyaw_deg: f32, dpitch_deg: f32 },
    ChatCommand { text: String },
    ChatMessage { text: String },
}

/// High-level desired movement & aim intent issued by the tactical policy before humanization.
#[derive(Debug, Clone, Default)]
pub struct MotorIntent {
    pub move_w: bool,
    pub move_a: bool,
    pub move_s: bool,
    pub move_d: bool,
    pub jump: bool,
    pub sneak: bool,
    pub sprint: bool,
    pub desired_slot: Option<u8>,
    pub target_yaw_deg: Option<f32>,
    pub target_pitch_deg: Option<f32>,
    pub target_id: Option<String>,
    pub want_lmb: bool,
    pub want_rmb: bool,
    pub target_cps: f32, // e.g., 9.5 for 1.8 spam, 1.6-2.5 for 1.9+ cooldown-synced
}

#[derive(Debug, Clone)]
struct AimTrajectory {
    start_yaw: f32,
    start_pitch: f32,
    goal_yaw: f32,
    goal_pitch: f32,
    overshoot_yaw: f32,
    overshoot_pitch: f32,
    elapsed_s: f32,
    duration_s: f32,
}

#[derive(Debug, Clone)]
struct DelayedIntent {
    execute_at_ms: u64,
    intent: MotorIntent,
}

pub struct HumanMotorController {
    rng: StdRng,
    sim_time_ms: u64,
    key_states: [bool; 7],
    active_slot: u8,
    last_target_id: Option<String>,
    reaction_queue: VecDeque<DelayedIntent>,
    active_intent: MotorIntent,
    trajectory: Option<AimTrajectory>,
    jitter_yaw: f32,
    jitter_pitch: f32,
    next_lmb_ms: u64,
    next_rmb_ms: u64,
    last_lmb_ms: Option<u64>,
    recent_clicks_ms: VecDeque<u64>,
    recent_ang_vel: VecDeque<f32>,
    last_reaction_ms: f32,
}

impl HumanMotorController {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            sim_time_ms: 0,
            key_states: [false; 7],
            active_slot: 1,
            last_target_id: None,
            reaction_queue: VecDeque::new(),
            active_intent: MotorIntent::default(),
            trajectory: None,
            jitter_yaw: 0.0,
            jitter_pitch: 0.0,
            next_lmb_ms: 0,
            next_rmb_ms: 0,
            last_lmb_ms: None,
            recent_clicks_ms: VecDeque::with_capacity(64),
            recent_ang_vel: VecDeque::with_capacity(64),
            last_reaction_ms: 175.0,
        }
    }

    /// Samples a realistic human reaction time strictly inside [140, 220] ms.
    fn sample_reaction_ms(&mut self, guard: &mut LegitimacyGuard) -> u64 {
        let normal = Normal::new(178.0f32, 18.0).unwrap();
        let raw = normal.sample(&mut self.rng);
        let clamped = guard.clamp_reaction_ms(raw);
        self.last_reaction_ms = clamped;
        clamped.round() as u64
    }

    /// Minimum-jerk basis function: s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5.
    pub fn min_jerk(tau: f32) -> f32 {
        let t = tau.clamp(0.0, 1.0);
        let t3 = t * t * t;
        t3 * (10.0 + t * (-15.0 + 6.0 * t))
    }

    /// Fitts's-law movement duration in seconds for angular distance `dist_deg` and target width `w_deg`.
    pub fn fitts_duration_s(dist_deg: f32, width_deg: f32) -> f32 {
        let a = 0.065; // baseline human initiation
        let b = 0.075; // slope (s/bit)
        let id = (1.0 + dist_deg.abs() / width_deg.max(2.0)).log2();
        (a + b * id).clamp(0.08, 0.55)
    }

    /// Enqueues a tactical intent, applying 140-220 ms reaction latency on target acquisition / switches.
    pub fn submit_intent(&mut self, intent: MotorIntent, guard: &mut LegitimacyGuard) {
        let target_changed = intent.target_id != self.last_target_id;
        let delay_ms = if target_changed {
            self.last_target_id = intent.target_id.clone();
            self.sample_reaction_ms(guard)
        } else {
            // Even ongoing adjustments carry small neuromuscular latency (sub-reaction micro-pipeline)
            self.rng.gen_range(20..=45)
        };
        let execute_at_ms = self.sim_time_ms + delay_ms;
        // Keep queue fresh without stalling
        while self.reaction_queue.len() > 8 {
            self.reaction_queue.pop_front();
        }
        self.reaction_queue.push_back(DelayedIntent {
            execute_at_ms,
            intent,
        });
    }

    /// Advances the motor controller by `dt_ms` and returns strictly legitimate discrete `MotorEvent`s.
    pub fn step(
        &mut self,
        dt_ms: u64,
        current_yaw_deg: f32,
        current_pitch_deg: f32,
        guard: &mut LegitimacyGuard,
    ) -> Vec<MotorEvent> {
        self.sim_time_ms += dt_ms;
        let dt_s = (dt_ms as f32 / 1000.0).max(0.001);

        while let Some(front) = self.reaction_queue.front() {
            if front.execute_at_ms <= self.sim_time_ms {
                self.active_intent = self.reaction_queue.pop_front().unwrap().intent;
            } else {
                break;
            }
        }

        let mut events = Vec::new();

        // 1. Discrete movement keys (W/A/S/D/Space/Shift/Ctrl)
        let desired_keys = [
            (KeyCode::W, 0, self.active_intent.move_w),
            (KeyCode::A, 1, self.active_intent.move_a),
            (KeyCode::S, 2, self.active_intent.move_s),
            (KeyCode::D, 3, self.active_intent.move_d),
            (KeyCode::Space, 4, self.active_intent.jump),
            (KeyCode::Shift, 5, self.active_intent.sneak),
            (KeyCode::Ctrl, 6, self.active_intent.sprint),
        ];
        for (key, idx, want) in desired_keys {
            if self.key_states[idx] != want {
                self.key_states[idx] = want;
                events.push(MotorEvent::KeyState { key, pressed: want });
            }
        }

        // 2. Discrete hotbar slot selection (1..=9)
        if let Some(slot) = self.active_intent.desired_slot {
            let s = slot.clamp(1, 9);
            if s != self.active_slot {
                self.active_slot = s;
                events.push(MotorEvent::HotbarSelect { slot: s });
            }
        }

        // 3. Minimum-jerk + Fitts's-law camera trajectory with overshoot & OU micro-jitter
        if let (Some(goal_yaw), Some(goal_pitch)) = (
            self.active_intent.target_yaw_deg,
            self.active_intent.target_pitch_deg,
        ) {
            let need_new_traj = match &self.trajectory {
                None => true,
                Some(tr) => {
                    let dy = wrap_angle_deg(goal_yaw - tr.goal_yaw).abs();
                    let dp = (goal_pitch - tr.goal_pitch).abs();
                    dy > 4.0 || dp > 4.0 || tr.elapsed_s >= tr.duration_s
                }
            };
            if need_new_traj {
                let dy = wrap_angle_deg(goal_yaw - current_yaw_deg);
                let dp = goal_pitch - current_pitch_deg;
                let ang_dist = (dy * dy + dp * dp).sqrt();
                let duration_s = Self::fitts_duration_s(ang_dist, 6.0);
                // Natural 3-7% overshoot on medium/fast flicks, zero on tiny adjustments
                let overshoot_frac = if ang_dist > 10.0 {
                    self.rng.gen_range(0.03..=0.07)
                } else {
                    0.0
                };
                self.trajectory = Some(AimTrajectory {
                    start_yaw: current_yaw_deg,
                    start_pitch: current_pitch_deg,
                    goal_yaw,
                    goal_pitch: goal_pitch.clamp(-89.5, 89.5),
                    overshoot_yaw: dy * overshoot_frac,
                    overshoot_pitch: dp * overshoot_frac,
                    elapsed_s: 0.0,
                    duration_s,
                });
            }

            if let Some(tr) = &mut self.trajectory {
                tr.elapsed_s = (tr.elapsed_s + dt_s).min(tr.duration_s);
                let tau = (tr.elapsed_s / tr.duration_s).clamp(0.0, 1.0);
                let s = Self::min_jerk(tau);
                // Smooth overshoot bell peaking around tau=0.68 and settling to 0 at tau=1.0
                let overshoot_env = (std::f32::consts::PI * tau).sin().powi(2) * (1.0 - tau) * 2.2;
                let dy_total = wrap_angle_deg(tr.goal_yaw - tr.start_yaw);
                let dp_total = tr.goal_pitch - tr.start_pitch;
                let desired_yaw = wrap_angle_deg(tr.start_yaw + dy_total * s + tr.overshoot_yaw * overshoot_env);
                let desired_pitch = (tr.start_pitch + dp_total * s + tr.overshoot_pitch * overshoot_env)
                    .clamp(-89.5, 89.5);

                // Ornstein-Uhlenbeck correlated micro-jitter (simulating human hand tremor)
                let noise_y: f32 = self.rng.gen_range(-0.18..=0.18);
                let noise_p: f32 = self.rng.gen_range(-0.12..=0.12);
                self.jitter_yaw = 0.72 * self.jitter_yaw + 0.28 * noise_y;
                self.jitter_pitch = 0.72 * self.jitter_pitch + 0.28 * noise_p;

                let raw_dyaw = wrap_angle_deg(desired_yaw - current_yaw_deg) + self.jitter_yaw;
                let raw_dpitch = (desired_pitch - current_pitch_deg) + self.jitter_pitch;

                let (dyaw, dpitch) = guard.sanitize_camera_delta(raw_dyaw, raw_dpitch, dt_s);
                let ang_vel = (dyaw * dyaw + dpitch * dpitch).sqrt() / dt_s;
                if self.recent_ang_vel.len() >= 50 {
                    self.recent_ang_vel.pop_front();
                }
                self.recent_ang_vel.push_back(ang_vel);

                if dyaw.abs() > 1e-4 || dpitch.abs() > 1e-4 {
                    events.push(MotorEvent::MouseDelta {
                        dyaw_deg: dyaw,
                        dpitch_deg: dpitch,
                    });
                }
            }
        }

        // 4. Natural CPS-varied LMB / RMB clicks
        if self.active_intent.want_lmb && self.sim_time_ms >= self.next_lmb_ms {
            let capped_cps = self.active_intent.target_cps.clamp(1.0, MAX_HUMAN_CPS - 1.0);
            let mean_interval_ms = 1000.0 / capped_cps;
            // Log-normal jitter around mean interval for authentic human CPS distribution
            let ln = LogNormal::new(mean_interval_ms.ln(), 0.16).unwrap();
            let interval_ms = ln.sample(&mut self.rng).clamp(74.0, 900.0);
            let hold_ms = self.rng.gen_range(28..=62);

            if let Some(prev) = self.last_lmb_ms {
                let actual_gap = self.sim_time_ms.saturating_sub(prev) as f32;
                if actual_gap > 1.0 {
                    guard.record_click_interval(actual_gap);
                }
            }
            self.last_lmb_ms = Some(self.sim_time_ms);
            self.next_lmb_ms = self.sim_time_ms + interval_ms.round() as u64;
            self.recent_clicks_ms.push_back(self.sim_time_ms);
            events.push(MotorEvent::MouseClick {
                button: MouseButton::Left,
                hold_ms,
            });
        }

        if self.active_intent.want_rmb && self.sim_time_ms >= self.next_rmb_ms {
            let interval_ms = self.rng.gen_range(120..=260);
            let hold_ms = self.rng.gen_range(40..=95);
            self.next_rmb_ms = self.sim_time_ms + interval_ms;
            events.push(MotorEvent::MouseClick {
                button: MouseButton::Right,
                hold_ms,
            });
        }

        // Prune clicks older than 1000 ms for rolling CPS
        while let Some(&t) = self.recent_clicks_ms.front() {
            if self.sim_time_ms.saturating_sub(t) > 1000 {
                self.recent_clicks_ms.pop_front();
            } else {
                break;
            }
        }

        events
    }

    pub fn current_cps(&self) -> f32 {
        self.recent_clicks_ms.len() as f32
    }

    pub fn mean_angular_velocity_deg_s(&self) -> f32 {
        if self.recent_ang_vel.is_empty() {
            return 0.0;
        }
        self.recent_ang_vel.iter().sum::<f32>() / self.recent_ang_vel.len() as f32
    }

    pub fn last_reaction_ms(&self) -> f32 {
        self.last_reaction_ms.clamp(MIN_REACTION_LATENCY_MS as f32, MAX_REACTION_LATENCY_MS as f32)
    }

    pub fn release_all_keys(&mut self) -> Vec<MotorEvent> {
        let keys = [
            KeyCode::W,
            KeyCode::A,
            KeyCode::S,
            KeyCode::D,
            KeyCode::Space,
            KeyCode::Shift,
            KeyCode::Ctrl,
        ];
        let mut out = Vec::new();
        for (idx, key) in keys.into_iter().enumerate() {
            if self.key_states[idx] {
                self.key_states[idx] = false;
                out.push(MotorEvent::KeyState { key, pressed: false });
            }
        }
        out
    }
}

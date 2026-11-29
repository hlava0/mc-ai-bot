//! Legitimate discrete OS/client input backends.
//!
//! `HumanMotorController` emits exclusively `MotorEvent`s (keyboard states, mouse clicks,
//! relative mouse deltas, hotbar slot selection, and standard chat commands).
//! Both `HeadlessInputSink` and `OsInputAdapter` strictly enforce this boundary:
//! zero memory injection, zero packet spoofing, and zero synthetic server packets.

use crate::motor::{KeyCode, MotorEvent, MouseButton};
use std::collections::{HashMap, HashSet, VecDeque};

/// Common sink interface for all discrete motor events emitted by `HumanMotorController`.
pub trait InputBackend: Send {
    fn emit(&mut self, event: &MotorEvent);
}

/// Deterministic in-memory input sink used by tests and `HeadlessArenaSim`.
#[derive(Debug, Clone)]
pub struct HeadlessInputSink {
    events: Vec<MotorEvent>,
    key_states: HashMap<KeyCode, bool>,
    active_slot: u8,
    left_clicks: u64,
    right_clicks: u64,
    mouse_delta_events: u64,
    chat_commands: Vec<String>,
}

impl Default for HeadlessInputSink {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadlessInputSink {
    pub fn new() -> Self {
        Self {
            events: Vec::new(),
            key_states: HashMap::new(),
            active_slot: 1,
            left_clicks: 0,
            right_clicks: 0,
            mouse_delta_events: 0,
            chat_commands: Vec::new(),
        }
    }

    pub fn events(&self) -> &[MotorEvent] {
        &self.events
    }

    pub fn take_events(&mut self) -> Vec<MotorEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn is_key_pressed(&self, key: KeyCode) -> bool {
        self.key_states.get(&key).copied().unwrap_or(false)
    }

    pub fn active_slot(&self) -> u8 {
        self.active_slot
    }

    pub fn left_clicks(&self) -> u64 {
        self.left_clicks
    }

    pub fn right_clicks(&self) -> u64 {
        self.right_clicks
    }

    pub fn total_clicks(&self) -> u64 {
        self.left_clicks + self.right_clicks
    }

    pub fn mouse_delta_events(&self) -> u64 {
        self.mouse_delta_events
    }

    pub fn chat_commands(&self) -> &[String] {
        &self.chat_commands
    }
}

impl InputBackend for HeadlessInputSink {
    fn emit(&mut self, event: &MotorEvent) {
        match event {
            MotorEvent::KeyState { key, pressed } => {
                self.key_states.insert(*key, *pressed);
            }
            MotorEvent::MouseClick { button, .. } => match button {
                MouseButton::Left => self.left_clicks += 1,
                MouseButton::Right => self.right_clicks += 1,
            },
            MotorEvent::HotbarSelect { slot } => {
                self.active_slot = (*slot).clamp(1, 9);
            }
            MotorEvent::MouseDelta { .. } => {
                self.mouse_delta_events += 1;
            }
            MotorEvent::ChatCommand { text } => {
                self.chat_commands.push(text.clone());
            }
            MotorEvent::ChatMessage { text } => {
                self.chat_commands.push(text.clone());
            }
        }
        self.events.push(event.clone());
    }
}

/// Standard OS/client-level virtual HID action produced from a legitimate `MotorEvent`.
#[derive(Debug, Clone, PartialEq)]
pub enum OsInputAction {
    KeyDown(KeyCode),
    KeyUp(KeyCode),
    RelativeMouseMove { dx_counts: i32, dy_counts: i32 },
    MouseButtonPulse { button: MouseButton, hold_ms: u32 },
    NumberKeyTap { slot: u8 },
    ChatKeySequence { text: String },
}

/// Legitimate virtual OS/client input wrapper interface.
///
/// Strictly translates `MotorEvent`s into standard discrete keyboard/mouse HID actions
/// (using Minecraft's standard sensitivity-to-raw-count curve) with zero memory injection
/// and zero protocol packet spoofing.
#[derive(Debug)]
pub struct OsInputAdapter {
    deg_per_count: f32,
    pressed_keys: HashSet<KeyCode>,
    active_slot: u8,
    residual_yaw_deg: f32,
    residual_pitch_deg: f32,
    recent_actions: VecDeque<OsInputAction>,
    total_actions_emitted: u64,
    total_clicks: u64,
}

impl Default for OsInputAdapter {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl OsInputAdapter {
    /// Creates an OS input adapter calibrated for Minecraft's standard sensitivity `[0.0..=1.0]`.
    pub fn new(mc_sensitivity: f32) -> Self {
        let s = mc_sensitivity.clamp(0.05, 1.0);
        let f = s * 0.6 + 0.2;
        // Vanilla Minecraft mouse sensitivity equation: degrees = counts * 0.15 * 8 * f^3
        let deg_per_count = (0.15 * 8.0 * f * f * f).max(0.01);
        Self {
            deg_per_count,
            pressed_keys: HashSet::new(),
            active_slot: 1,
            residual_yaw_deg: 0.0,
            residual_pitch_deg: 0.0,
            recent_actions: VecDeque::with_capacity(256),
            total_actions_emitted: 0,
            total_clicks: 0,
        }
    }

    pub const fn memory_injection_supported() -> bool {
        false
    }

    pub const fn packet_spoofing_supported() -> bool {
        false
    }

    pub fn deg_per_count(&self) -> f32 {
        self.deg_per_count
    }

    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.pressed_keys.contains(&key)
    }

    pub fn active_slot(&self) -> u8 {
        self.active_slot
    }

    pub fn total_actions_emitted(&self) -> u64 {
        self.total_actions_emitted
    }

    pub fn total_clicks(&self) -> u64 {
        self.total_clicks
    }

    pub fn drain_actions(&mut self) -> Vec<OsInputAction> {
        self.recent_actions.drain(..).collect()
    }

    fn push_action(&mut self, action: OsInputAction) {
        if self.recent_actions.len() >= 1024 {
            self.recent_actions.pop_front();
        }
        self.recent_actions.push_back(action);
        self.total_actions_emitted += 1;
    }
}

impl InputBackend for OsInputAdapter {
    fn emit(&mut self, event: &MotorEvent) {
        match event {
            MotorEvent::KeyState { key, pressed } => {
                if *pressed {
                    self.pressed_keys.insert(*key);
                    self.push_action(OsInputAction::KeyDown(*key));
                } else {
                    self.pressed_keys.remove(key);
                    self.push_action(OsInputAction::KeyUp(*key));
                }
            }
            MotorEvent::MouseClick { button, hold_ms } => {
                self.total_clicks += 1;
                self.push_action(OsInputAction::MouseButtonPulse {
                    button: *button,
                    hold_ms: *hold_ms,
                });
            }
            MotorEvent::HotbarSelect { slot } => {
                let s = (*slot).clamp(1, 9);
                self.active_slot = s;
                self.push_action(OsInputAction::NumberKeyTap { slot: s });
            }
            MotorEvent::MouseDelta {
                dyaw_deg,
                dpitch_deg,
            } => {
                // Accumulate sub-count fractional degrees so slow micro-aim remains accurate.
                let total_yaw = self.residual_yaw_deg + *dyaw_deg;
                let total_pitch = self.residual_pitch_deg + *dpitch_deg;
                let dx_counts = (total_yaw / self.deg_per_count).round() as i32;
                let dy_counts = (total_pitch / self.deg_per_count).round() as i32;
                self.residual_yaw_deg = total_yaw - (dx_counts as f32) * self.deg_per_count;
                self.residual_pitch_deg = total_pitch - (dy_counts as f32) * self.deg_per_count;
                if dx_counts != 0 || dy_counts != 0 {
                    self.push_action(OsInputAction::RelativeMouseMove {
                        dx_counts,
                        dy_counts,
                    });
                }
            }
            MotorEvent::ChatCommand { text } => {
                self.push_action(OsInputAction::ChatKeySequence { text: text.clone() });
            }
            MotorEvent::ChatMessage { text } => {
                self.push_action(OsInputAction::ChatKeySequence { text: text.clone() });
            }
        }
    }
}

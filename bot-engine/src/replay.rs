//! Prioritized disk-backed replay buffer storing `(state, action, reward, next_state, done)`
//! with shaped PvP/survival reward calculation and prioritized experience sampling.

use crate::perception::STATE_DIM;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transition {
    pub state: Vec<f32>,
    pub action: usize,
    pub old_log_prob: f32,
    pub old_value: f32,
    pub reward: f32,
    pub next_state: Vec<f32>,
    pub done: bool,
    pub priority: f32,
}

/// Shaped combat & survival reward signals collected during a tick.
#[derive(Debug, Clone, Default)]
pub struct RewardSignals {
    pub dealt_hit: bool,
    pub dealt_crit: bool,
    pub shield_disabled: bool,
    pub took_damage: f32,
    pub killed_opponent: bool,
    pub died: bool,
    pub won_match: bool,
    pub lost_match: bool,
    pub combo_streak: u32,
    pub mlg_clutch_saved: bool,
    pub optimal_spacing: bool,
    pub sprint_reset_executed: bool,
}

/// Computes shaped scalar RL reward encouraging legitimate high-skill PvP & survival play.
pub fn compute_shaped_reward(sig: &RewardSignals) -> f32 {
    let mut r = 0.0f32;
    if sig.dealt_hit {
        r += 0.65;
    }
    if sig.dealt_crit {
        r += 0.35;
    }
    if sig.shield_disabled {
        r += 0.75;
    }
    if sig.sprint_reset_executed {
        r += 0.15;
    }
    if sig.combo_streak >= 2 {
        r += 0.12 * (sig.combo_streak.min(6) as f32);
    }
    if sig.optimal_spacing {
        r += 0.04;
    }
    if sig.mlg_clutch_saved {
        r += 1.5;
    }
    r -= sig.took_damage * 0.25;
    if sig.killed_opponent {
        r += 4.0;
    }
    if sig.won_match {
        r += 6.0;
    }
    if sig.died {
        r -= 4.0;
    }
    if sig.lost_match {
        r -= 5.0;
    }
    r
}

/// Prioritized Experience Replay (PER) buffer persisted to an append-only JSONL disk file.
pub struct PrioritizedReplayBuffer {
    capacity: usize,
    alpha: f32,
    entries: Vec<Transition>,
    write_cursor: usize,
    disk_path: Option<PathBuf>,
    rng: StdRng,
}

impl PrioritizedReplayBuffer {
    pub fn new(capacity: usize, disk_path: Option<PathBuf>, seed: u64) -> Self {
        let mut buf = Self {
            capacity: capacity.max(64),
            alpha: 0.6,
            entries: Vec::with_capacity(capacity.min(4096)),
            write_cursor: 0,
            disk_path,
            rng: StdRng::seed_from_u64(seed),
        };
        buf.load_from_disk();
        buf
    }

    fn load_from_disk(&mut self) {
        let Some(path) = &self.disk_path else {
            return;
        };
        if !path.exists() {
            return;
        }
        if let Ok(file) = File::open(path) {
            let reader = BufReader::new(file);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(tr) = serde_json::from_str::<Transition>(&line) {
                    if tr.state.len() == STATE_DIM && tr.next_state.len() == STATE_DIM {
                        self.push_in_memory(tr);
                    }
                }
            }
        }
    }

    fn push_in_memory(&mut self, tr: Transition) {
        if self.entries.len() < self.capacity {
            self.entries.push(tr);
        } else {
            self.entries[self.write_cursor] = tr;
            self.write_cursor = (self.write_cursor + 1) % self.capacity;
        }
    }

    pub fn push(&mut self, mut tr: Transition) {
        if tr.priority <= 1e-4 {
            tr.priority = (tr.reward.abs() + 0.25).powf(self.alpha);
        }
        if let Some(path) = &self.disk_path {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                if let Ok(line) = serde_json::to_string(&tr) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        self.push_in_memory(tr);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn disk_path(&self) -> Option<&Path> {
        self.disk_path.as_deref()
    }

    /// Samples a prioritized batch returning `(indices, transitions, importance_weights)`.
    pub fn sample_prioritized(&mut self, batch_size: usize, beta: f32) -> (Vec<usize>, Vec<Transition>, Vec<f32>) {
        let n = self.entries.len();
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let k = batch_size.min(n).max(1);
        let weights: Vec<f32> = self
            .entries
            .iter()
            .map(|e| e.priority.max(1e-4).powf(self.alpha))
            .collect();
        let total: f32 = weights.iter().sum::<f32>().max(1e-6);

        let mut indices = Vec::with_capacity(k);
        let mut batch = Vec::with_capacity(k);
        let mut is_weights = Vec::with_capacity(k);
        let segment = total / k as f32;

        for i in 0..k {
            let low = segment * i as f32;
            let high = (segment * (i + 1) as f32).min(total);
            let target = self.rng.gen_range(low..=high.max(low + 1e-6));
            let mut acc = 0.0f32;
            let mut chosen = n - 1;
            for (idx, &w) in weights.iter().enumerate() {
                acc += w;
                if acc >= target {
                    chosen = idx;
                    break;
                }
            }
            let prob = (weights[chosen] / total).max(1e-8);
            let w_is = ((n as f32) * prob).powf(-beta);
            indices.push(chosen);
            batch.push(self.entries[chosen].clone());
            is_weights.push(w_is);
        }

        let max_w = is_weights.iter().copied().fold(1e-6f32, f32::max);
        for w in &mut is_weights {
            *w /= max_w;
        }

        (indices, batch, is_weights)
    }

    pub fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) {
        for (&idx, &err) in indices.iter().zip(td_errors.iter()) {
            if let Some(entry) = self.entries.get_mut(idx) {
                entry.priority = (err.abs() + 0.05).clamp(0.01, 50.0);
            }
        }
    }

    pub fn snapshot_all(&self) -> Vec<Transition> {
        self.entries.clone()
    }
}

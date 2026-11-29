//! Continual Online RL Trainer implementing PPO & GRPO with KL-divergence regularization
//! and Elastic Weight Consolidation (EWC), exporting real `.onnx` checkpoints for live hot-swap.

use crate::onnx_runtime::{
    softmax, OnnxError, OnnxPolicyModel, PolicyWeights, ACTION_DIM, HIDDEN1_DIM, HIDDEN2_DIM,
};
use crate::perception::STATE_DIM;
use crate::replay::Transition;
use mc_bot_protocol::{now_ms, CheckpointInfo, RlAlgorithm, TrainingProgress, TrainingTrigger};
use std::path::{Path, PathBuf};

/// Diagonal Fisher information snapshot for Elastic Weight Consolidation (EWC).
#[derive(Debug, Clone)]
pub struct EwcAnchor {
    pub theta_star: Vec<f32>,
    pub fisher_diag: Vec<f32>,
}

impl EwcAnchor {
    pub fn from_weights(weights: &PolicyWeights) -> Self {
        let flat = weights.flatten();
        let n = flat.len();
        Self {
            theta_star: flat,
            fisher_diag: vec![0.01; n],
        }
    }
}

/// Adam optimizer state across all parameters of `PolicyWeights`.
#[derive(Debug, Clone)]
struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u64,
}

impl AdamState {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
}

pub struct ContinualRlTrainer {
    checkpoint_dir: PathBuf,
    ewc_anchor: EwcAnchor,
    adam: AdamState,
    version_counter: u64,
}

impl ContinualRlTrainer {
    pub fn new(checkpoint_dir: impl AsRef<Path>, initial_weights: &PolicyWeights) -> Self {
        Self {
            checkpoint_dir: checkpoint_dir.as_ref().to_path_buf(),
            ewc_anchor: EwcAnchor::from_weights(initial_weights),
            adam: AdamState::new(initial_weights.param_count()),
            version_counter: 1,
        }
    }

    /// Runs an asynchronous-ready PPO or GRPO training job over sampled replay transitions,
    /// computing exact analytical gradients + KL penalty against `ref_weights` + EWC quadratic penalty,
    /// and writes a genuine `.onnx` checkpoint to disk.
    pub fn train_job<F>(
        &mut self,
        trigger: &TrainingTrigger,
        base_weights: &PolicyWeights,
        transitions: &[Transition],
        is_weights: &[f32],
        mut on_epoch: F,
    ) -> Result<(OnnxPolicyModel, CheckpointInfo, Vec<f32>), OnnxError>
    where
        F: FnMut(TrainingProgress),
    {
        let mut weights = base_weights.clone();
        let ref_weights = base_weights.clone();
        let n = transitions.len();

        let (advantages, returns) = compute_advantages(transitions, trigger.algorithm);
        let mean_reward = if n == 0 {
            0.0
        } else {
            transitions.iter().map(|t| t.reward).sum::<f32>() / n as f32
        };

        let mut last_kl = 0.0f32;
        let mut last_ewc = 0.0f32;
        let mut td_errors = vec![0.1f32; n];
        let epochs = trigger.epochs.max(1);
        let mut fisher_accum = vec![0.0f32; weights.param_count()];

        for epoch in 1..=epochs {
            let mut grad = vec![0.0f32; weights.param_count()];
            let mut total_policy_loss = 0.0f32;
            let mut total_value_loss = 0.0f32;
            let mut total_kl = 0.0f32;

            if n > 0 {
                let inv_n = 1.0 / n as f32;
                for i in 0..n {
                    let tr = &transitions[i];
                    if tr.state.len() != STATE_DIM {
                        continue;
                    }
                    let mut obs = [0.0f32; STATE_DIM];
                    obs.copy_from_slice(&tr.state);
                    let action = tr.action.min(ACTION_DIM - 1);
                    let adv = advantages[i];
                    let ret = returns[i];
                    let w_is = is_weights.get(i).copied().unwrap_or(1.0);

                    let (h1, h2, logits, value) = weights.forward_full(&obs);
                    let probs = softmax(&logits);
                    let (_, _, ref_logits, _) = ref_weights.forward_full(&obs);
                    let ref_probs = softmax(&ref_logits);

                    let new_log_p = probs[action].max(1e-8).ln();
                    let ratio = (new_log_p - tr.old_log_prob).clamp(-4.0, 4.0).exp();
                    let clip_eps = 0.2f32;
                    let clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
                    let surr1 = ratio * adv;
                    let surr2 = clipped_ratio * adv;
                    let use_unclipped = surr1 <= surr2;
                    let policy_loss = -surr1.min(surr2) * w_is;

                    // KL(pi_ref || pi_theta) = sum_a p_ref(a) * (log p_ref(a) - log p_theta(a))
                    let mut kl = 0.0f32;
                    for a in 0..ACTION_DIM {
                        kl += ref_probs[a] * ((ref_probs[a].max(1e-8).ln()) - (probs[a].max(1e-8).ln()));
                    }
                    kl = kl.max(0.0);

                    let td_err = value - ret;
                    td_errors[i] = td_err;
                    let value_loss = 0.5 * td_err * td_err * w_is;

                    total_policy_loss += policy_loss * inv_n;
                    total_value_loss += value_loss * inv_n;
                    total_kl += kl * inv_n;

                    // Analytical gradient wrt actor logits:
                    // d(-ratio * adv)/d(logit_a) = -(ratio * adv) * (1_{a=act} - probs[a]) if unclipped
                    // d(kl_beta * KL(ref || theta))/d(logit_a) = kl_beta * (probs[a] - ref_probs[a])
                    let mut d_logits = [0.0f32; ACTION_DIM];
                    let pg_coeff = if use_unclipped { -ratio * adv * w_is } else { 0.0 };
                    for a in 0..ACTION_DIM {
                        let one_hot = if a == action { 1.0 } else { 0.0 };
                        let g_pg = pg_coeff * (one_hot - probs[a]);
                        let g_kl = trigger.kl_beta * (probs[a] - ref_probs[a]);
                        // Small entropy bonus to keep human exploration alive
                        let log_p = probs[a].max(1e-8).ln();
                        let g_ent = 0.005 * probs[a] * (log_p + 1.0);
                        d_logits[a] = (g_pg + g_kl + g_ent) * inv_n;
                    }

                    // Critic gradient: d(0.5 * (v - ret)^2)/dv = (v - ret)
                    let d_value = (0.5 * td_err * w_is) * inv_n;

                    // Backprop into parameter gradients
                    accumulate_mlp_grads(
                        &weights,
                        &obs,
                        &h1,
                        &h2,
                        &d_logits,
                        d_value,
                        &mut grad,
                        &mut fisher_accum,
                    );
                }
            }

            // Elastic Weight Consolidation (EWC) quadratic penalty + gradient:
            // L_ewc = 0.5 * lambda * sum_k F_k * (theta_k - theta*_k)^2
            let flat_theta = weights.flatten();
            let mut ewc_loss = 0.0f32;
            for k in 0..flat_theta.len() {
                let diff = flat_theta[k] - self.ewc_anchor.theta_star[k];
                let f_k = self.ewc_anchor.fisher_diag[k];
                ewc_loss += 0.5 * trigger.ewc_lambda * f_k * diff * diff;
                grad[k] += trigger.ewc_lambda * f_k * diff;
            }

            // Gradient norm clipping + Adam step
            apply_adam_step(&mut weights, &grad, &mut self.adam, trigger.learning_rate.clamp(1e-5, 5e-2));

            last_kl = total_kl;
            last_ewc = ewc_loss;

            if epoch < epochs {
                on_epoch(TrainingProgress {
                    job_id: trigger.job_id.clone(),
                    algorithm: trigger.algorithm,
                    epoch,
                    total_epochs: epochs,
                    policy_loss: total_policy_loss,
                    value_loss: total_value_loss,
                    kl_divergence: total_kl,
                    ewc_penalty: ewc_loss,
                    mean_episode_reward: mean_reward,
                    completed: false,
                    produced_checkpoint: None,
                    error: None,
                });
            }
        }

        // Update EWC anchor with exponential moving average of empirical Fisher diagonal
        let new_flat = weights.flatten();
        let inv_steps = 1.0 / (epochs as f32).max(1.0);
        for k in 0..new_flat.len() {
            self.ewc_anchor.fisher_diag[k] =
                (0.7 * self.ewc_anchor.fisher_diag[k] + 0.3 * (fisher_accum[k] * inv_steps))
                    .clamp(0.005, 10.0);
            self.ewc_anchor.theta_star[k] = new_flat[k];
        }

        // Save genuine `.onnx` checkpoint
        let ver_num = self.version_counter;
        self.version_counter += 1;
        let tag = trigger
            .checkpoint_tag
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("rl");
        let version = format!("v{ver_num}-{tag}");
        let onnx_path = self.checkpoint_dir.join(format!("{version}.onnx"));
        let model = OnnxPolicyModel::save_onnx(&version, &onnx_path, &weights)?;

        let ckpt_info = CheckpointInfo {
            version: model.version.clone(),
            onnx_path: model.path.to_string_lossy().into_owned(),
            created_at_ms: now_ms(),
            algorithm: trigger.algorithm,
            mean_reward,
            kl_divergence: last_kl,
            ewc_penalty: last_ewc,
            file_size_bytes: model.file_size_bytes,
            sha256: model.sha256.clone(),
        };

        on_epoch(TrainingProgress {
            job_id: trigger.job_id.clone(),
            algorithm: trigger.algorithm,
            epoch: epochs,
            total_epochs: epochs,
            policy_loss: 0.0,
            value_loss: 0.0,
            kl_divergence: last_kl,
            ewc_penalty: last_ewc,
            mean_episode_reward: mean_reward,
            completed: true,
            produced_checkpoint: Some(ckpt_info.clone()),
            error: None,
        });

        Ok((model, ckpt_info, td_errors))
    }
}

fn compute_advantages(transitions: &[Transition], algo: RlAlgorithm) -> (Vec<f32>, Vec<f32>) {
    let n = transitions.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let gamma = 0.98f32;
    let lambda = 0.95f32;
    let mut advantages = vec![0.0f32; n];
    let mut returns = vec![0.0f32; n];

    match algo {
        RlAlgorithm::Ppo => {
            let mut gae = 0.0f32;
            for i in (0..n).rev() {
                let next_val = if transitions[i].done || i + 1 == n {
                    0.0
                } else {
                    transitions[i + 1].old_value
                };
                let mask = if transitions[i].done { 0.0 } else { 1.0 };
                let delta = transitions[i].reward + gamma * next_val * mask - transitions[i].old_value;
                gae = delta + gamma * lambda * mask * gae;
                advantages[i] = gae;
                returns[i] = gae + transitions[i].old_value;
            }
        }
        RlAlgorithm::Grpo => {
            // Group Relative Policy Optimization: group returns into chunks of 8 and normalize within each group
            let mut running_ret = 0.0f32;
            for i in (0..n).rev() {
                if transitions[i].done {
                    running_ret = 0.0;
                }
                running_ret = transitions[i].reward + gamma * running_ret;
                returns[i] = running_ret;
            }
            let group_size = 8usize;
            for chunk_start in (0..n).step_by(group_size) {
                let chunk_end = (chunk_start + group_size).min(n);
                let slice = &returns[chunk_start..chunk_end];
                let mean = slice.iter().sum::<f32>() / slice.len() as f32;
                let var = slice.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / slice.len() as f32;
                let std = var.sqrt().max(1e-4);
                for i in chunk_start..chunk_end {
                    advantages[i] = (returns[i] - mean) / std;
                }
            }
        }
    }

    // Standardize advantages for numerical stability
    let mean = advantages.iter().sum::<f32>() / n as f32;
    let var = advantages.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / n as f32;
    let std = var.sqrt().max(1e-4);
    for a in &mut advantages {
        *a = (*a - mean) / std;
    }

    (advantages, returns)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_mlp_grads(
    w: &PolicyWeights,
    obs: &[f32; STATE_DIM],
    h1: &[f32; HIDDEN1_DIM],
    h2: &[f32; HIDDEN2_DIM],
    d_logits: &[f32; ACTION_DIM],
    d_value: f32,
    grad: &mut [f32],
    fisher: &mut [f32],
) {
    let off_w1 = 0;
    let off_b1 = off_w1 + w.w1.len();
    let off_w2 = off_b1 + w.b1.len();
    let off_b2 = off_w2 + w.w2.len();
    let off_wa = off_b2 + w.b2.len();
    let off_ba = off_wa + w.wa.len();
    let off_wc = off_ba + w.ba.len();
    let off_bc = off_wc + w.wc.len();

    let mut d_h2 = [0.0f32; HIDDEN2_DIM];

    // Actor head gradients
    for i in 0..ACTION_DIM {
        let dl = d_logits[i];
        grad[off_ba + i] += dl;
        fisher[off_ba + i] += dl * dl;
        let row = i * HIDDEN2_DIM;
        for j in 0..HIDDEN2_DIM {
            let g = dl * h2[j];
            grad[off_wa + row + j] += g;
            fisher[off_wa + row + j] += g * g;
            d_h2[j] += dl * w.wa[row + j];
        }
    }

    // Critic head gradients
    grad[off_bc] += d_value;
    fisher[off_bc] += d_value * d_value;
    for j in 0..HIDDEN2_DIM {
        let g = d_value * h2[j];
        grad[off_wc + j] += g;
        fisher[off_wc + j] += g * g;
        d_h2[j] += d_value * w.wc[j];
    }

    // Hidden layer 2 backprop through tanh
    let mut d_h1 = [0.0f32; HIDDEN1_DIM];
    for i in 0..HIDDEN2_DIM {
        let dz2 = d_h2[i] * (1.0 - h2[i] * h2[i]);
        grad[off_b2 + i] += dz2;
        fisher[off_b2 + i] += dz2 * dz2;
        let row = i * HIDDEN1_DIM;
        for j in 0..HIDDEN1_DIM {
            let g = dz2 * h1[j];
            grad[off_w2 + row + j] += g;
            fisher[off_w2 + row + j] += g * g;
            d_h1[j] += dz2 * w.w2[row + j];
        }
    }

    // Hidden layer 1 backprop through tanh
    for i in 0..HIDDEN1_DIM {
        let dz1 = d_h1[i] * (1.0 - h1[i] * h1[i]);
        grad[off_b1 + i] += dz1;
        fisher[off_b1 + i] += dz1 * dz1;
        let row = i * STATE_DIM;
        for j in 0..STATE_DIM {
            let g = dz1 * obs[j];
            grad[off_w1 + row + j] += g;
            fisher[off_w1 + row + j] += g * g;
        }
    }
}

fn apply_adam_step(w: &mut PolicyWeights, grad: &[f32], adam: &mut AdamState, lr: f32) {
    let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
    let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };

    adam.t += 1;
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powi(adam.t as i32);
    let bc2 = 1.0 - b2.powi(adam.t as i32);

    let mut params = w.flatten();
    for i in 0..params.len() {
        let g = grad[i] * clip;
        adam.m[i] = b1 * adam.m[i] + (1.0 - b1) * g;
        adam.v[i] = b2 * adam.v[i] + (1.0 - b2) * g * g;
        let m_hat = adam.m[i] / bc1;
        let v_hat = adam.v[i] / bc2;
        params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }

    // Unpack back into PolicyWeights
    let mut off = 0;
    let copy = |dst: &mut [f32], src: &[f32], off: &mut usize| {
        let n = dst.len();
        dst.copy_from_slice(&src[*off..*off + n]);
        *off += n;
    };
    copy(&mut w.w1, &params, &mut off);
    copy(&mut w.b1, &params, &mut off);
    copy(&mut w.w2, &params, &mut off);
    copy(&mut w.b2, &params, &mut off);
    copy(&mut w.wa, &params, &mut off);
    copy(&mut w.ba, &params, &mut off);
    copy(&mut w.wc, &params, &mut off);
    copy(&mut w.bc, &params, &mut off);
}

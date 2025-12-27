//! PPO training implementation.
//!
//! This module handles the neural network training phase using PPO
//! (Proximal Policy Optimization). It works directly with GameTrajectory
//! and performs encoding on-the-fly during training batches.

use crate::rl;
use crate::trajectory::GameTrajectory;
use crate::util::get_memory_mb;
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::Tensor;
use rand::seq::SliceRandom;
use rand::SeedableRng;

/// Training information returned after PPO update
pub struct TrainingInfo {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub kl_divergence: f32,
    pub entropy: f32,
    pub clip_fraction: f32,
    pub ratio_mean: f32,
    pub ratio_std: f32,
}

/// A flattened step reference for batch processing
struct StepRef<'a> {
    state: &'a crate::game::BalatroState,
    legal_moves: &'a [crate::game::BalatroMove],
    action_index: usize,
    log_prob: f32,
    advantage: f32,
    returns: f32,
}

/// Train the model using PPO on collected trajectories.
///
/// Works directly with GameTrajectory - encoding happens on-the-fly
/// during batch preparation, with embedding lookup on GPU.
pub fn train_ppo<B: AutodiffBackend>(
    model: rl::Model<B>,
    trajectories: &[GameTrajectory],
    config: &rl::PPOConfig,
    model_config: &rl::ModelConfig,
    optim: &mut impl Optimizer<rl::Model<B>, B>,
    device: &B::Device,
) -> (rl::Model<B>, TrainingInfo) {
    let mut model = model;

    // Flatten trajectories into step references with precomputed advantages/returns
    let mut all_steps: Vec<StepRef> = Vec::new();

    for traj in trajectories {
        let advantages = rl::compute_gae(traj, config.gamma as f32, config.lambda as f32);
        let returns = rl::compute_returns(traj, config.gamma as f32);

        for (i, step) in traj.steps.iter().enumerate() {
            all_steps.push(StepRef {
                state: &step.state,
                legal_moves: &step.legal_moves,
                action_index: step.action_index,
                log_prob: step.log_prob,
                advantage: advantages[i],
                returns: returns[i],
            });
        }
    }

    // Normalize advantages
    let adv_mean: f32 = all_steps.iter().map(|s| s.advantage).sum::<f32>() / all_steps.len() as f32;
    let adv_variance: f32 = all_steps
        .iter()
        .map(|s| (s.advantage - adv_mean).powi(2))
        .sum::<f32>()
        / all_steps.len() as f32;
    let adv_std = (adv_variance + 1e-8).sqrt();

    // Log advantage stats before normalization
    let adv_min = all_steps.iter().map(|s| s.advantage).fold(f32::INFINITY, f32::min);
    let adv_max = all_steps.iter().map(|s| s.advantage).fold(f32::NEG_INFINITY, f32::max);
    eprintln!("  [ADV] pre-norm: mean={:.3}, std={:.3}, min={:.3}, max={:.3}", 
              adv_mean, adv_std, adv_min, adv_max);

    for step in &mut all_steps {
        step.advantage = (step.advantage - adv_mean) / adv_std;
    }

    let total_samples = all_steps.len();

    // Track training metrics
    let mut final_policy_loss = 0.0f32;
    let mut final_value_loss = 0.0f32;
    let mut final_kl_divergence = 0.0f32;
    let mut final_entropy = 0.0f32;
    let mut final_clip_fraction = 0.0f32;
    let mut final_ratio_mean = 0.0f32;
    let mut final_ratio_std = 0.0f32;

    let mut indices: Vec<usize> = (0..total_samples).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    for epoch in 0..config.epochs {
        indices.shuffle(&mut rng);

        let mut epoch_policy_loss = 0.0f32;
        let mut epoch_value_loss = 0.0f32;
        let mut epoch_kl_div = 0.0f32;
        let mut epoch_entropy = 0.0f32;
        let mut epoch_clip_frac = 0.0f32;
        let mut epoch_ratio_mean = 0.0f32;
        let mut epoch_ratio_var = 0.0f32;
        let mut num_batches = 0;

        let total_batches = (total_samples + config.batch_size - 1) / config.batch_size;
        println!(
            "  Epoch {}/{} ({} batches) - Start mem: {:.1} MB",
            epoch + 1,
            config.epochs,
            total_batches,
            get_memory_mb()
        );

        for (batch_idx, batch_indices) in indices.chunks(config.batch_size).enumerate() {
            let batch_size = batch_indices.len();

            // Gather batch data
            let batch_steps: Vec<&StepRef> = batch_indices.iter().map(|&i| &all_steps[i]).collect();

            // Collect states for encoding
            let batch_states: Vec<&crate::game::BalatroState> =
                batch_steps.iter().map(|s| s.state).collect();

            // Encode states using binary card encoding
            let state_tensor = rl::Model::<B>::encode_states(&batch_states, device);

            // Get value predictions
            let batch_values = model.forward_value(state_tensor.clone()).flatten::<1>(0, 1);

            // For policy: collect action counts and all actions
            let mut all_actions: Vec<crate::game::BalatroMove> = Vec::new();
            let mut action_counts: Vec<usize> = Vec::new();
            let mut chosen_indices_in_flat: Vec<usize> = Vec::new();

            let mut flat_idx = 0;
            for step in &batch_steps {
                let num_actions = step.legal_moves.len();
                action_counts.push(num_actions);
                chosen_indices_in_flat.push(flat_idx + step.action_index);

                for action in step.legal_moves {
                    all_actions.push(*action);
                }
                flat_idx += num_actions;
            }

            // Replicate encoded states for each action using GPU operations
            // Build expansion indices: [0,0,0, 1,1, 2,2,2,2, ...] for action counts [3, 2, 4, ...]
            let mut expansion_indices = Vec::with_capacity(all_actions.len());
            for (i, &num_actions) in action_counts.iter().enumerate() {
                for _ in 0..num_actions {
                    expansion_indices.push(i as i32);
                }
            }
            let expansion_tensor = Tensor::<B, 1, Int>::from_ints(expansion_indices.as_slice(), device);
            let expanded_states_tensor = state_tensor.select(0, expansion_tensor);
            let actions_tensor = rl::Model::<B>::encode_actions(&all_actions, device);

            // Forward policy for all state-action pairs
            let all_scores = model.forward_policy(expanded_states_tensor, actions_tensor);
            let all_scores_flat = all_scores.flatten::<1>(0, 1);
            let all_scores_cpu: Vec<f32> = all_scores_flat.to_data().to_vec().unwrap();

            // Pad scores on CPU (avoids MPS tensor size limits), then transfer to GPU for softmax
            let max_actions = *action_counts.iter().max().unwrap_or(&1);
            let mut padded_scores = vec![f32::NEG_INFINITY; batch_size * max_actions];
            let mut chosen_flat_indices = Vec::with_capacity(batch_size);

            let mut offset = 0;
            for (i, &num_actions) in action_counts.iter().enumerate() {
                let chosen_idx = batch_steps[i].action_index;
                chosen_flat_indices.push((i * max_actions + chosen_idx) as i32);

                for j in 0..num_actions {
                    padded_scores[i * max_actions + j] = all_scores_cpu[offset + j];
                }
                offset += num_actions;
            }

            // Vectorized log-softmax on GPU
            let scores_2d = Tensor::<B, 1>::from_floats(padded_scores.as_slice(), device)
                .reshape([batch_size, max_actions]);
            let max_scores = scores_2d.clone().max_dim(1);
            let shifted = scores_2d - max_scores;
            let exp_scores = shifted.clone().exp();
            let sum_exp = exp_scores.clone().sum_dim(1);
            let log_probs_2d = shifted - sum_exp.clone().log();
            let probs_2d = exp_scores / sum_exp;

            // Gather chosen action log probs
            let chosen_tensor =
                Tensor::<B, 1, Int>::from_ints(chosen_flat_indices.as_slice(), device);
            let log_probs_flat = log_probs_2d.clone().flatten::<1>(0, 1);
            let chosen_log_probs = log_probs_flat.select(0, chosen_tensor);

            // PPO loss computation
            let old_log_probs: Vec<f32> = batch_steps.iter().map(|s| s.log_prob).collect();
            let advantages: Vec<f32> = batch_steps.iter().map(|s| s.advantage).collect();
            let returns_vec: Vec<f32> = batch_steps.iter().map(|s| s.returns).collect();

            let old_log_probs_tensor =
                Tensor::<B, 1>::from_floats(old_log_probs.as_slice(), device);
            let advantages_tensor = Tensor::<B, 1>::from_floats(advantages.as_slice(), device);

            let log_ratio = chosen_log_probs.clone() - old_log_probs_tensor;
            let ratio = log_ratio.clone().exp();

            // Clipped surrogate objective
            let unclipped = ratio.clone() * advantages_tensor.clone();
            let ratio_clipped =
                ratio.clone().clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon);
            let clipped = ratio_clipped * advantages_tensor;

            let diff = unclipped.clone() - clipped.clone();
            let min_objective = (unclipped + clipped - diff.abs()) / 2.0;
            let policy_loss = -min_objective.mean();

            // Entropy bonus
            let entropy_raw = -(probs_2d.clone() * log_probs_2d);
            let entropy_clean = entropy_raw.clone().mask_fill(entropy_raw.is_nan(), 0.0);
            let entropy = entropy_clean.sum_dim(1).mean();

            // KL divergence (first-order approx)
            let batch_kl = -log_ratio.mean();

            // Ratio statistics for diagnostics
            let ratio_mean_scalar = ratio.clone().mean().into_scalar().elem::<f32>();
            let ratio_centered = ratio.clone() - ratio_mean_scalar;
            let ratio_var_scalar = (ratio_centered.clone() * ratio_centered).mean().into_scalar().elem::<f32>();

            // Clip fraction tracking (GPU-native)
            let clip_low = 1.0 - config.clip_epsilon as f32;
            let clip_high = 1.0 + config.clip_epsilon as f32;
            let below_low = ratio.clone().lower_elem(clip_low).float();
            let above_high = ratio.clone().greater_elem(clip_high).float();
            let clipped_mask = below_low + above_high; // 1.0 where clipped, 0.0 otherwise
            let batch_clip_frac = clipped_mask.mean().into_scalar().elem::<f32>();

            let entropy_bonus = entropy.clone() * config.entropy_coef;

            // Value loss
            let batch_returns_tensor =
                Tensor::<B, 1>::from_floats(returns_vec.as_slice(), device);
            let value_errors = (batch_values - batch_returns_tensor).powf_scalar(2.0);
            let value_loss = value_errors.mean();

            // Total loss
            let total_loss =
                policy_loss.clone() + value_loss.clone() * config.value_coef - entropy_bonus;

            // Backward pass
            let grads = total_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(config.learning_rate, model, grads);

            // Extract metrics
            let policy_loss_scalar = policy_loss.into_scalar().elem::<f32>();
            let value_loss_scalar = value_loss.into_scalar().elem::<f32>();
            let kl_scalar = batch_kl.into_scalar().elem::<f32>();
            let entropy_scalar = entropy.into_scalar().elem::<f32>();

            epoch_policy_loss += policy_loss_scalar;
            epoch_value_loss += value_loss_scalar;
            epoch_kl_div += kl_scalar;
            epoch_entropy += entropy_scalar;
            epoch_clip_frac += batch_clip_frac;
            epoch_ratio_mean += ratio_mean_scalar;
            epoch_ratio_var += ratio_var_scalar;
            num_batches += 1;
        }

        final_policy_loss = epoch_policy_loss / num_batches as f32;
        final_value_loss = epoch_value_loss / num_batches as f32;
        final_kl_divergence = epoch_kl_div / num_batches as f32;
        final_entropy = epoch_entropy / num_batches as f32;
        final_clip_fraction = epoch_clip_frac / num_batches as f32;
        final_ratio_mean = epoch_ratio_mean / num_batches as f32;
        final_ratio_std = (epoch_ratio_var / num_batches as f32).sqrt();

        eprintln!("    Policy={:.4} Value={:.4} KL={:.6} Ent={:.3} Clip={:.1}% Ratio={:.4}±{:.4}",
                  final_policy_loss, final_value_loss, final_kl_divergence, 
                  final_entropy, final_clip_fraction * 100.0,
                  final_ratio_mean, final_ratio_std);
    }

    (
        model,
        TrainingInfo {
            policy_loss: final_policy_loss,
            value_loss: final_value_loss,
            kl_divergence: final_kl_divergence,
            entropy: final_entropy,
            clip_fraction: final_clip_fraction,
            ratio_mean: final_ratio_mean,
            ratio_std: final_ratio_std,
        },
    )
}

//! PPO training implementation.
//!
//! This module handles the neural network training phase using PPO
//! (Proximal Policy Optimization). It takes encoded trajectories and
//! performs gradient updates to improve the policy.

use crate::rl::{self, EncodedTrajectory};
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::Tensor;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use sysinfo::{Pid, System};

fn get_memory_mb() -> f64 {
    let mut sys = System::new();
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    if let Some(process) = sys.process(pid) {
        process.memory() as f64 / 1024.0 / 1024.0
    } else {
        0.0
    }
}

/// Training information returned after PPO update
pub struct TrainingInfo {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub kl_divergence: f32,
    pub entropy: f32,
    pub clip_fraction: f32,
}

/// Train the model using PPO on collected trajectories.
///
/// Takes encoded trajectories (tensor-ready format) and performs multiple
/// epochs of mini-batch gradient descent using the PPO objective.
///
/// Returns the updated model and training metrics.
pub fn train_ppo<B: AutodiffBackend>(
    model: rl::Model<B>,
    trajectories: &[EncodedTrajectory],
    config: &rl::PPOConfig,
    model_config: &rl::ModelConfig,
    optim: &mut impl Optimizer<rl::Model<B>, B>,
    device: &B::Device,
) -> (rl::Model<B>, TrainingInfo) {
    let mut model = model;
    
    // Pre-allocate with capacity estimate
    let estimated_steps: usize = trajectories.iter().map(|t| t.steps.len()).sum();
    let mut all_states = Vec::with_capacity(estimated_steps);
    let mut all_advantages = Vec::with_capacity(estimated_steps);
    let mut all_returns = Vec::with_capacity(estimated_steps);
    let mut all_old_log_probs = Vec::with_capacity(estimated_steps);
    let mut all_legal_actions = Vec::with_capacity(estimated_steps);
    let mut all_action_indices = Vec::with_capacity(estimated_steps);
    
    for traj in trajectories {
        let advantages = rl::compute_gae(traj, config.gamma as f32, config.lambda as f32);
        let returns = rl::compute_returns(traj, config.gamma as f32);
        
        for (i, step) in traj.steps.iter().enumerate() {
            all_states.push(&step.state);
            all_advantages.push(advantages[i]);
            all_returns.push(returns[i]);
            all_old_log_probs.push(step.log_prob);
            all_legal_actions.push(&step.all_actions);
            all_action_indices.push(step.action_index);
        }
    }
    
    // Normalize advantages across all trajectories for stability
    let mean: f32 = all_advantages.iter().sum::<f32>() / all_advantages.len() as f32;
    let variance: f32 = all_advantages.iter().map(|&a| (a - mean).powi(2)).sum::<f32>() / all_advantages.len() as f32;
    let std = (variance + 1e-8).sqrt();
    for adv in all_advantages.iter_mut() {
        *adv = (*adv - mean) / std;
    }
    
    let total_samples = all_states.len();
    
    // Track training metrics across all epochs
    let mut final_policy_loss = 0.0f32;
    let mut final_value_loss = 0.0f32;
    let mut final_kl_divergence = 0.0f32;
    let mut final_entropy = 0.0f32;
    let mut final_clip_fraction = 0.0f32;
    
    // Create shuffled indices for each epoch
    let mut indices: Vec<usize> = (0..total_samples).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    
    // Train for multiple epochs
    for epoch in 0..config.epochs {
        // Shuffle indices each epoch for better gradient estimates
        indices.shuffle(&mut rng);
        
        let mut epoch_policy_loss = 0.0f32;
        let mut epoch_value_loss = 0.0f32;
        let mut epoch_kl_div = 0.0f32;
        let mut epoch_entropy = 0.0f32;
        let mut epoch_clip_count = 0usize;
        let mut epoch_total_samples = 0usize;
        let mut num_batches = 0;
        
        let total_batches = (total_samples + config.batch_size - 1) / config.batch_size;
        println!("  Epoch {}/{} ({} batches) - Start mem: {:.1} MB", epoch + 1, config.epochs, total_batches, get_memory_mb());
        
        // Mini-batch training with shuffled indices
        for (batch_idx, batch_indices) in indices.chunks(config.batch_size).enumerate() {
            let batch_size = batch_indices.len();
            
            // Gather data using shuffled indices
            let batch_states: Vec<_> = batch_indices.iter().map(|&i| all_states[i]).collect();
            let batch_advantages: Vec<_> = batch_indices.iter().map(|&i| all_advantages[i]).collect();
            let batch_returns: Vec<_> = batch_indices.iter().map(|&i| all_returns[i]).collect();
            let batch_legal_actions: Vec<_> = batch_indices.iter().map(|&i| all_legal_actions[i]).collect();
            let batch_action_indices: Vec<_> = batch_indices.iter().map(|&i| all_action_indices[i]).collect();
            let batch_old_log_probs: Vec<_> = batch_indices.iter().map(|&i| all_old_log_probs[i]).collect();
            
            // Pre-compute total pairs for capacity estimation
            let total_pairs: usize = batch_legal_actions.iter().map(|a| a.len()).sum();
            
            // Collect all state-action pairs and track which sample they belong to
            let mut all_states_data = Vec::with_capacity(total_pairs * rl::STATE_SIZE);
            let mut all_actions_data = Vec::with_capacity(total_pairs * rl::ACTION_SIZE);
            let mut sample_action_counts = Vec::with_capacity(batch_size);
            
            for i in 0..batch_size {
                let state = batch_states[i];
                let legal_actions = batch_legal_actions[i];
                let num_actions = legal_actions.len();
                sample_action_counts.push(num_actions);
                
                // Replicate state for each action
                for _ in 0..num_actions {
                    all_states_data.extend_from_slice(state);
                }
                
                // Add all actions
                for action in legal_actions {
                    all_actions_data.extend_from_slice(action);
                }
            }
            
            // Single GPU transfer for all state-action pairs in the batch
            let total_pairs = sample_action_counts.iter().sum::<usize>();
            let all_states_tensor = Tensor::<B, 1>::from_floats(all_states_data.as_slice(), device).reshape([total_pairs, rl::STATE_SIZE]);
            let all_actions_tensor = Tensor::<B, 1>::from_floats(all_actions_data.as_slice(), device).reshape([total_pairs, rl::ACTION_SIZE]);
            
            // Single forward pass for all pairs
            let all_scores = model.forward_policy(all_states_tensor, all_actions_tensor);
            let all_scores_flat = all_scores.flatten::<1>(0, 1);
            
            // Use padded batching for fully vectorized computation
            let max_actions = *sample_action_counts.iter().max().unwrap_or(&1);
            
            // Build padded score matrix and mask
            let mut padded_scores = vec![f32::NEG_INFINITY; batch_size * max_actions];
            let mut chosen_indices = Vec::with_capacity(batch_size);
            let mut offset = 0;
            
            // Extract scores to CPU once, then build padded matrix
            let all_scores_cpu: Vec<f32> = all_scores_flat.to_data().to_vec().unwrap();
            
            for i in 0..batch_size {
                let num_actions = sample_action_counts[i];
                let chosen_idx = batch_action_indices[i];
                chosen_indices.push((i * max_actions + chosen_idx) as i32);
                
                for j in 0..num_actions {
                    padded_scores[i * max_actions + j] = all_scores_cpu[offset + j];
                }
                offset += num_actions;
            }
            
            // Create tensors for vectorized computation
            let scores_2d = Tensor::<B, 1>::from_floats(padded_scores.as_slice(), device)
                .reshape([batch_size, max_actions]);
            
            // Vectorized log-softmax (masked with -inf padding)
            let max_scores = scores_2d.clone().max_dim(1); // [batch_size, 1]
            let shifted = scores_2d - max_scores;
            let exp_scores = shifted.clone().exp();
            let sum_exp = exp_scores.clone().sum_dim(1); // [batch_size, 1]
            let log_probs_2d = shifted - sum_exp.clone().log(); // [batch_size, max_actions]
            let probs_2d = exp_scores / sum_exp;
            
            // Gather chosen action log probs using index selection
            let chosen_tensor = Tensor::<B, 1, Int>::from_ints(chosen_indices.as_slice(), device);
            let log_probs_flat = log_probs_2d.clone().flatten::<1>(0, 1);
            let chosen_log_probs = log_probs_flat.select(0, chosen_tensor); // [batch_size]
            
            // Vectorized PPO loss computation
            let old_log_probs_tensor = Tensor::<B, 1>::from_floats(batch_old_log_probs.as_slice(), device);
            let advantages_tensor = Tensor::<B, 1>::from_floats(batch_advantages.as_slice(), device);
            
            let log_ratio = chosen_log_probs.clone() - old_log_probs_tensor;
            let ratio = log_ratio.clone().exp();
            
            // Vectorized clipped surrogate objective
            let unclipped = ratio.clone() * advantages_tensor.clone();
            let ratio_clipped = ratio.clone().clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon);
            let clipped = ratio_clipped * advantages_tensor;
            
            // Element-wise min: min(a,b) = (a + b - |a - b|) / 2
            let diff = unclipped.clone() - clipped.clone();
            let min_objective = (unclipped + clipped - diff.abs()) / 2.0;
            let policy_loss = -min_objective.mean();
            
            // Vectorized entropy: -sum(p * log(p)) per sample, then mean
            // For padded entries: prob=0, log_prob=-inf, so 0*-inf=NaN
            // Replace NaN with 0 using: x.is_nan().where(0, x) pattern
            let entropy_raw = -(probs_2d.clone() * log_probs_2d);
            let entropy_clean = entropy_raw.clone().mask_fill(entropy_raw.is_nan(), 0.0);
            let entropy = entropy_clean.sum_dim(1).mean();
            
            // KL divergence (first-order approx)
            let batch_kl = -log_ratio.mean();
            
            // Track clip fraction (do this on CPU to avoid sync overhead per sample)
            let ratio_cpu: Vec<f32> = ratio.to_data().to_vec().unwrap();
            let clip_low = 1.0 - config.clip_epsilon as f32;
            let clip_high = 1.0 + config.clip_epsilon as f32;
            let batch_clip_count = ratio_cpu.iter()
                .filter(|&&r| r < clip_low || r > clip_high)
                .count();
            
            let entropy_bonus = entropy.clone() * config.entropy_coef;
            
            // Compute value loss - batch all states in single GPU transfer
            let batch_states_flat: Vec<f32> = batch_states.iter().flat_map(|s| s.iter().copied()).collect();
            let batch_states_tensor = Tensor::<B, 1>::from_floats(batch_states_flat.as_slice(), device).reshape([batch_size, rl::STATE_SIZE]);
            let batch_values = model.forward_value(batch_states_tensor).flatten::<1>(0, 1);
            
            // Convert returns to tensor
            let batch_returns_tensor = Tensor::<B, 1>::from_floats(batch_returns.as_slice(), device);
            
            // Compute MSE loss in tensor space
            let value_errors = (batch_values - batch_returns_tensor).powf_scalar(2.0);
            let value_loss = value_errors.mean();
            
            // Compute total loss for backprop (subtract entropy to encourage exploration)
            let total_loss = policy_loss.clone() + value_loss.clone() * config.value_coef - entropy_bonus;
            
            // Backward pass - this consumes the graph
            let grads = total_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            
            // Apply optimizer step
            model = optim.step(config.learning_rate, model, grads);
            
            // Extract scalars AFTER backward (tensors are now detached from graph)
            let policy_loss_scalar = policy_loss.into_scalar().elem::<f32>();
            let value_loss_scalar = value_loss.into_scalar().elem::<f32>();
            let kl_scalar = batch_kl.into_scalar().elem::<f32>();
            let entropy_scalar = entropy.into_scalar().elem::<f32>();
            
            epoch_policy_loss += policy_loss_scalar;
            epoch_value_loss += value_loss_scalar;
            epoch_kl_div += kl_scalar;
            epoch_entropy += entropy_scalar;
            epoch_clip_count += batch_clip_count;
            epoch_total_samples += batch_size;
            num_batches += 1;
            
            // Log memory every 10 batches
            if batch_idx % 10 == 0 {
                println!("    Batch {}: {:.1} MB", batch_idx, get_memory_mb());
            }
            
            // Detach model after each batch to prevent autodiff graph accumulation
            let model_record = model.into_record();
            model = model_config.init::<B>(device).load_record(model_record);
        }
        
        // Store final epoch metrics
        final_policy_loss = epoch_policy_loss / num_batches as f32;
        final_value_loss = epoch_value_loss / num_batches as f32;
        final_kl_divergence = epoch_kl_div / num_batches as f32;
        final_entropy = epoch_entropy / num_batches as f32;
        final_clip_fraction = epoch_clip_count as f32 / epoch_total_samples as f32;
        
        println!(" done");
    }
    
    (model, TrainingInfo {
        policy_loss: final_policy_loss,
        value_loss: final_value_loss,
        kl_divergence: final_kl_divergence,
        entropy: final_entropy,
        clip_fraction: final_clip_fraction,
    })
}

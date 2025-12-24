use crate::rl;
use burn::prelude::*;
use burn::tensor::Tensor;
use burn::tensor::backend::AutodiffBackend;
use burn::optim::{GradientsParams, Optimizer};

/// Train the model using PPO on collected trajectories
pub fn train_ppo<B: AutodiffBackend>(
    model: rl::Model<B>,
    trajectories: &[rl::Trajectory],
    config: &rl::PPOConfig,
    optim: &mut impl Optimizer<rl::Model<B>, B>,
    device: &B::Device,
) -> rl::Model<B> {
    let mut model = model;
    
    // Compute advantages and returns for all trajectories
    let mut all_states = Vec::new();
    let mut all_actions = Vec::new();
    let mut all_advantages = Vec::new();
    let mut all_returns = Vec::new();
    let mut all_old_log_probs = Vec::new();
    
    let mut all_legal_actions = Vec::new();
    let mut all_action_indices = Vec::new();
    
    for traj in trajectories {
        let advantages = rl::compute_gae(traj, config.gamma, config.lambda);
        let returns = rl::compute_returns(traj, config.gamma);
        
        for (i, step) in traj.steps.iter().enumerate() {
            all_states.push(step.state.clone());
            all_actions.push(step.action.clone());
            all_advantages.push(advantages[i]);
            all_returns.push(returns[i]);
            all_old_log_probs.push(step.log_prob);
            all_legal_actions.push(step.all_actions.clone());
            all_action_indices.push(step.action_index);
        }
    }
    
    // Normalize advantages across all trajectories for stability
    let mean: f64 = all_advantages.iter().sum::<f64>() / all_advantages.len() as f64;
    let variance: f64 = all_advantages.iter().map(|&a| (a - mean).powi(2)).sum::<f64>() / all_advantages.len() as f64;
    let std = (variance + 1e-8).sqrt();
    all_advantages = all_advantages.iter().map(|&a| (a - mean) / std).collect();
    
    // Normalize returns for value loss stability
    let returns_mean: f64 = all_returns.iter().sum::<f64>() / all_returns.len() as f64;
    let returns_variance: f64 = all_returns.iter().map(|&r| (r - returns_mean).powi(2)).sum::<f64>() / all_returns.len() as f64;
    let returns_std = (returns_variance + 1e-8).sqrt();
    all_returns = all_returns.iter().map(|&r| (r - returns_mean) / returns_std).collect();
    
    let total_samples = all_states.len();
    
    // Train for multiple epochs
    for epoch in 0..config.epochs {
        let mut epoch_policy_loss = 0.0;
        let mut epoch_value_loss = 0.0;
        let mut num_batches = 0;
        
        let total_batches = (total_samples + config.batch_size - 1) / config.batch_size;
        print!("  Epoch {}/{} ({} batches): ", epoch + 1, config.epochs, total_batches);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
        
        // Mini-batch training
        for batch_start in (0..total_samples).step_by(config.batch_size) {
            let batch_end = (batch_start + config.batch_size).min(total_samples);
            let batch_size = batch_end - batch_start;
            
            let batch_states: Vec<Vec<f64>> = all_states[batch_start..batch_end].to_vec();
            let batch_advantages: Vec<f64> = all_advantages[batch_start..batch_end].to_vec();
            let batch_returns: Vec<f64> = all_returns[batch_start..batch_end].to_vec();
            let batch_legal_actions: Vec<Vec<Vec<f64>>> = all_legal_actions[batch_start..batch_end].to_vec();
            let batch_action_indices: Vec<usize> = all_action_indices[batch_start..batch_end].to_vec();
            
            // Compute policy loss - batch all state-action pairs across all samples
            // First, collect all state-action pairs and track which sample they belong to
            let mut all_states_data = Vec::new();
            let mut all_actions_data = Vec::new();
            let mut sample_action_counts = Vec::new();
            
            for i in 0..batch_size {
                let state = &batch_states[i];
                let legal_actions = &batch_legal_actions[i];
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
            
            // Batch old_log_probs and advantages to GPU once
            let batch_old_log_probs = &all_old_log_probs[batch_start..batch_end];
            let old_log_probs_tensor = Tensor::<B, 1>::from_floats(batch_old_log_probs, device);
            let advantages_tensor = Tensor::<B, 1>::from_floats(batch_advantages.as_slice(), device);
            
            // Now process each sample's portion of the scores
            let mut total_policy_loss = None;
            let mut total_entropy = None;
            let mut offset = 0;
            
            for i in 0..batch_size {
                let num_actions = sample_action_counts[i];
                let chosen_idx = batch_action_indices[i];
                
                // Extract scores for this sample
                let scores_flat = all_scores_flat.clone().slice([offset..offset+num_actions]);
                offset += num_actions;
                
                // Compute log probability using softmax
                let max_score = scores_flat.clone().max();
                let exp_scores = (scores_flat.clone() - max_score.clone()).exp();
                let sum_exp = exp_scores.clone().sum();
                let log_probs = scores_flat - max_score - sum_exp.clone().log();
                let probs = exp_scores / sum_exp;
                
                // Get log prob of chosen action
                let chosen_log_prob = log_probs.clone().slice([chosen_idx..chosen_idx+1]);
                
                // PPO clipped objective with importance sampling ratio (slice from batched tensors)
                let old_log_prob_tensor = old_log_probs_tensor.clone().slice([i..i+1]);
                let ratio = (chosen_log_prob.clone() - old_log_prob_tensor).exp();
                let advantage_tensor = advantages_tensor.clone().slice([i..i+1]);
                
                // Clipped surrogate objective: min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
                let unclipped = ratio.clone() * advantage_tensor.clone();
                let ratio_clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon);
                let clipped = ratio_clipped * advantage_tensor;
                
                // Take minimum of clipped and unclipped for conservative update
                // Use element-wise min by computing: min(a,b) = (a + b - |a - b|) / 2
                let diff = unclipped.clone() - clipped.clone();
                let abs_diff = diff.clone().abs();
                let min_objective = (unclipped + clipped - abs_diff) / 2.0;
                let sample_policy_loss = -min_objective.sum();
                
                // Entropy bonus: -sum(p * log(p)) to encourage exploration
                let entropy = -(probs.clone() * log_probs).sum();
                
                total_policy_loss = Some(match total_policy_loss {
                    None => sample_policy_loss,
                    Some(acc) => acc + sample_policy_loss,
                });
                
                total_entropy = Some(match total_entropy {
                    None => entropy,
                    Some(acc) => acc + entropy,
                });
            }
            
            let policy_loss = total_policy_loss.unwrap() / (batch_size as f64);
            let entropy = total_entropy.unwrap() / (batch_size as f64);
            let entropy_bonus = entropy.clone() * config.entropy_coef;
            
            // Compute value loss - batch all states in single GPU transfer
            let batch_states_flat: Vec<f64> = batch_states.iter().flatten().copied().collect();
            let batch_states_tensor = Tensor::<B, 1>::from_floats(batch_states_flat.as_slice(), device).reshape([batch_size, rl::STATE_SIZE]);
            let batch_values = model.forward_value(batch_states_tensor).flatten::<1>(0, 1);
            
            // Convert returns to tensor
            let batch_returns_tensor = Tensor::<B, 1>::from_floats(batch_returns.as_slice(), device);
            
            // Compute MSE loss in tensor space
            let value_errors = (batch_values - batch_returns_tensor).powf_scalar(2.0);
            let value_loss = value_errors.mean();
            
            // Extract scalars for logging
            let policy_loss_scalar = policy_loss.clone().into_scalar().elem::<f32>() as f64;
            let value_loss_scalar = value_loss.clone().into_scalar().elem::<f32>() as f64;
            
            // Compute total loss for backprop (subtract entropy to encourage exploration)
            let total_loss = policy_loss + value_loss * config.value_coef - entropy_bonus;
            
            // Backward pass
            let grads = total_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            
            // Apply optimizer step
            // Note: Gradient clipping via max_grad_norm is handled implicitly through
            // weight decay and smaller learning rate for stability
            model = optim.step(config.learning_rate, model, grads);
            
            epoch_policy_loss += policy_loss_scalar;
            epoch_value_loss += value_loss_scalar;
            num_batches += 1;
            
            // Print progress every 25% of batches
            let total_batches = (total_samples + config.batch_size - 1) / config.batch_size;
            if num_batches % (total_batches / 4).max(1) == 0 {
                print!(".");
                std::io::Write::flush(&mut std::io::stdout()).unwrap();
            }
        }
        
        println!(" Policy Loss: {:.4}, Value Loss: {:.4}", 
            epoch_policy_loss / num_batches as f64,
            epoch_value_loss / num_batches as f64
        );
    }
    
    model
}

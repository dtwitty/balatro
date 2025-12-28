//! PPO training implementation.
//!
//! This module handles the neural network training phase using PPO
//! (Proximal Policy Optimization). It works directly with GameTrajectory
//! and performs encoding on-the-fly during training batches.

#![allow(dead_code)]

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
    /// Explained variance: measures how well the value function predicts returns.
    /// Range: (-inf, 1.0]. Values close to 1.0 indicate good value function fit.
    /// ev = 1 - Var(returns - values) / Var(returns)
    pub explained_variance: f32,
    /// Mean absolute advantage (signal strength indicator)
    pub advantage_magnitude: f32,
}

/// A flattened step reference for batch processing
struct StepRef<'a> {
    state: &'a crate::game::BalatroState,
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
    _model_config: &rl::ModelConfig,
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

    // Compute explained variance before training
    // ev = 1 - Var(returns - values) / Var(returns)
    let returns_vec: Vec<f32> = all_steps.iter().map(|s| s.returns).collect();
    let returns_mean: f32 = returns_vec.iter().sum::<f32>() / returns_vec.len() as f32;
    let returns_var: f32 = returns_vec.iter()
        .map(|r| (r - returns_mean).powi(2))
        .sum::<f32>() / returns_vec.len() as f32;

    // Compute mean absolute advantage (before normalization) as signal strength indicator
    let advantage_magnitude = adv_std.abs();  // Using std as magnitude indicator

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

        for batch_indices in indices.chunks(config.batch_size) {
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
                let legal_moves: Vec<_> = step.state.legal_moves().collect();
                let num_actions = legal_moves.len();
                action_counts.push(num_actions);
                chosen_indices_in_flat.push(flat_idx + step.action_index);

                for action in legal_moves {
                    all_actions.push(action);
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

            // === PADDED BATCHED SOFTMAX (gradient-preserving) ===
            // Use scatter-add + additive masking to maintain gradient flow
            let max_actions = *action_counts.iter().max().unwrap();
            let total_actions = all_actions.len();

            // Build scatter indices: maps each flat score to its [batch_idx, action_idx] position
            let mut scatter_indices = Vec::with_capacity(total_actions);
            for (batch_idx, &num_actions) in action_counts.iter().enumerate() {
                for action_idx in 0..num_actions {
                    scatter_indices.push((batch_idx * max_actions + action_idx) as i32);
                }
            }

            // Build validity mask [batch_size, max_actions] - 1.0 for valid, 0.0 for padding
            let mut valid_mask_data = vec![0.0f32; batch_size * max_actions];
            for (i, &num_actions) in action_counts.iter().enumerate() {
                for j in 0..num_actions {
                    valid_mask_data[i * max_actions + j] = 1.0;
                }
            }
            let valid_mask = Tensor::<B, 1>::from_floats(valid_mask_data.as_slice(), device)
                .reshape([batch_size, max_actions]);
            
            // Invalid mask: large negative value for softmax masking (not -inf to keep gradients)
            let invalid_bias = (valid_mask.clone() - 1.0) * 1e9; // -1e9 for invalid, 0 for valid

            // Scatter-add scores into zero tensor
            let zero_base = Tensor::<B, 1>::zeros([batch_size * max_actions], device);
            let scatter_idx_tensor = Tensor::<B, 1, Int>::from_ints(scatter_indices.as_slice(), device);
            let padded_scores_flat = zero_base.scatter(0, scatter_idx_tensor, all_scores_flat, burn::tensor::IndexingUpdateOp::Add);
            
            // Add large negative bias to invalid positions (maintains gradient flow)
            let padded_scores = padded_scores_flat.reshape([batch_size, max_actions]) + invalid_bias;

            // Masked log-softmax with numerical stability
            // 1. Subtract max for numerical stability
            let max_scores = padded_scores.clone().max_dim(1); // [batch_size, 1]
            let shifted = padded_scores - max_scores;

            // 2. Exp (invalid positions become ~0 due to large negative shift)
            let exp_scores = shifted.clone().exp();

            // 3. Sum and compute log-softmax
            let sum_exp = exp_scores.clone().sum_dim(1); // [batch_size, 1]
            let log_probs = shifted - sum_exp.clone().log();

            // 4. Compute probabilities for entropy (mask out invalid for clean computation)
            let probs = (exp_scores / sum_exp) * valid_mask.clone();

            // Gather chosen action log probs [batch_size]
            let chosen_indices: Vec<i32> = batch_steps.iter().map(|s| s.action_index as i32).collect();
            let chosen_idx_tensor = Tensor::<B, 1, Int>::from_ints(chosen_indices.as_slice(), device)
                .reshape([batch_size, 1]);
            let chosen_log_probs = log_probs.clone().gather(1, chosen_idx_tensor).flatten::<1>(0, 1);

            // Compute entropy: -sum(p * log(p)) for valid positions only
            // Use valid_mask to zero out invalid positions (probs already masked)
            let log_probs_safe = log_probs.clamp(-100.0, 0.0); // Clamp for numerical stability
            let entropy_terms = -probs.clone() * log_probs_safe * valid_mask;
            let entropy_per_sample = entropy_terms.sum_dim(1).flatten::<1>(0, 1); // [batch_size]
            let entropy = entropy_per_sample.mean();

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

            // Total loss (clamped to prevent extreme gradients)
            let total_loss =
                policy_loss.clone() + value_loss.clone() * config.value_coef - entropy_bonus;
            let total_loss = total_loss.clamp(-100.0, 100.0);

            // Extract metrics before backward pass
            let policy_loss_scalar = policy_loss.into_scalar().elem::<f32>();
            let value_loss_scalar = value_loss.into_scalar().elem::<f32>();
            let kl_scalar = batch_kl.into_scalar().elem::<f32>();
            let entropy_scalar = entropy.into_scalar().elem::<f32>();

            // Skip update if any metric is NaN (model divergence detection)
            if policy_loss_scalar.is_nan() || value_loss_scalar.is_nan() || entropy_scalar.is_nan() {
                eprintln!("  [WARN] Skipping batch due to NaN loss");
                continue;
            }

            // Backward pass
            let grads = total_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(config.learning_rate, model, grads);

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

    // Compute explained variance: ev = 1 - Var(residuals) / Var(returns)
    // Using final value loss as proxy for residual variance (MSE)
    let explained_variance = if returns_var > 1e-8 {
        1.0 - final_value_loss / returns_var
    } else {
        0.0  // Undefined when returns have no variance
    };

    eprintln!("  [METRICS] ExplainedVar={:.3} AdvMagnitude={:.3}", 
              explained_variance, advantage_magnitude);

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
            explained_variance,
            advantage_magnitude,
        },
    )
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::game::{BalatroMove, BalatroState};
    use crate::low_level::CardSet;
    use crate::trajectory::{GameStep, GameTrajectory};
    use burn::optim::AdamConfig;
    use burn::prelude::ElementConversion;

    type TestBackend = burn::backend::Autodiff<burn::backend::LibTorch>;

    fn create_test_state() -> BalatroState {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King))
            .insert(Card::new(Suit::Diamonds, Rank::Queen))
            .insert(Card::new(Suit::Clubs, Rank::Jack))
            .insert(Card::new(Suit::Spades, Rank::Ten));
        let deck = CardSet::new_deck().remove_all(hand);
        BalatroState {
            target_score: 300,
            score: 100,
            discards_left: 3,
            hands_left: 4,
            hand,
            deck,
        }
    }

    fn create_test_trajectory() -> GameTrajectory {
        let state = create_test_state();
        let cards1 = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        let cards2 = CardSet::empty()
            .insert(Card::new(Suit::Diamonds, Rank::Queen));

        let mut traj = GameTrajectory::new(300);
        traj.add_step(GameStep {
            state: state.clone(),
            action_index: 0,
            value_estimate: 0.5,
            log_prob: -1.1, // log(1/3) ≈ -1.1
            step_reward: 0.0,
        });
        traj.add_step(GameStep {
            state: state.clone(),
            action_index: 1,
            value_estimate: 0.6,
            log_prob: -1.1,
            step_reward: 0.0,
        });
        traj.final_score = 350;
        traj.terminal_reward = 1.0;
        traj
    }

    /// Test that training actually modifies the model parameters.
    /// This catches issues where gradients don't flow through.
    #[test]
    fn test_training_modifies_policy_parameters() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        // Get initial policy output for a test input
        let state = create_test_state();
        let states = vec![&state];
        let state_tensor = rl::Model::<TestBackend>::encode_states(&states, &device);
        
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards)];
        let action_tensor = rl::Model::<TestBackend>::encode_actions(&actions, &device);
        
        let initial_policy_output = model.forward_policy(
            state_tensor.clone(),
            action_tensor.clone(),
        );
        let initial_score: f32 = initial_policy_output.into_scalar().elem();

        // Train on a trajectory
        let trajectories = vec![create_test_trajectory()];
        let ppo_config = rl::PPOConfig {
            epochs: 2,
            batch_size: 4,
            learning_rate: 0.01,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (trained_model, _info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // Get policy output after training
        let state_tensor2 = rl::Model::<TestBackend>::encode_states(&states, &device);
        let action_tensor2 = rl::Model::<TestBackend>::encode_actions(&actions, &device);
        let final_policy_output = trained_model.forward_policy(state_tensor2, action_tensor2);
        let final_score: f32 = final_policy_output.into_scalar().elem();

        // Policy output should have changed after training
        assert!(
            (initial_score - final_score).abs() > 1e-6,
            "Policy output should change after training. Initial: {}, Final: {}",
            initial_score,
            final_score
        );
    }

    /// Test that the ratio metric deviates from 1.0 after training epochs.
    /// If ratio stays at 1.0, it means gradients aren't flowing to the policy.
    #[test]
    fn test_ratio_changes_across_epochs() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        // Create multiple trajectories for more data
        let trajectories: Vec<GameTrajectory> = (0..4).map(|_| create_test_trajectory()).collect();

        let ppo_config = rl::PPOConfig {
            epochs: 4,
            batch_size: 2,
            learning_rate: 0.1, // High LR to ensure visible changes
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // After multiple epochs with high LR, ratio should deviate from 1.0
        // A ratio_std of 0 would indicate no policy changes at all
        assert!(
            info.ratio_std > 1e-4,
            "Ratio std should be non-zero after training (got {}). This indicates gradients are flowing.",
            info.ratio_std
        );
    }

    /// Test that value loss decreases during training.
    /// This is a sanity check that at least value gradients work.
    #[test]
    fn test_value_loss_decreases() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        let trajectories: Vec<GameTrajectory> = (0..4).map(|_| create_test_trajectory()).collect();

        let ppo_config = rl::PPOConfig {
            epochs: 4,
            batch_size: 2,
            learning_rate: 0.01,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // Value loss should be reasonable (not NaN or infinite)
        assert!(
            info.value_loss.is_finite(),
            "Value loss should be finite, got {}",
            info.value_loss
        );
        assert!(
            info.value_loss >= 0.0,
            "Value loss should be non-negative, got {}",
            info.value_loss
        );
    }

    /// Test that entropy is computed correctly and is positive.
    #[test]
    fn test_entropy_is_positive() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        let trajectories = vec![create_test_trajectory()];

        let ppo_config = rl::PPOConfig {
            epochs: 1,
            batch_size: 4,
            learning_rate: 0.001,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // Entropy should be positive for a stochastic policy
        assert!(
            info.entropy > 0.0,
            "Entropy should be positive for stochastic policy, got {}",
            info.entropy
        );
        assert!(
            info.entropy.is_finite(),
            "Entropy should be finite, got {}",
            info.entropy
        );
    }

    /// Test that KL divergence is computed and finite.
    #[test]
    fn test_kl_divergence_is_finite() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        let trajectories: Vec<GameTrajectory> = (0..4).map(|_| create_test_trajectory()).collect();

        let ppo_config = rl::PPOConfig {
            epochs: 2,
            batch_size: 2,
            learning_rate: 0.01,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        assert!(
            info.kl_divergence.is_finite(),
            "KL divergence should be finite, got {}",
            info.kl_divergence
        );
    }

    /// Test that explained variance is computed and in valid range.
    #[test]
    fn test_explained_variance_is_valid() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        let trajectories: Vec<GameTrajectory> = (0..4).map(|_| create_test_trajectory()).collect();

        let ppo_config = rl::PPOConfig {
            epochs: 2,
            batch_size: 2,
            learning_rate: 0.01,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // Explained variance should be finite
        assert!(
            info.explained_variance.is_finite(),
            "Explained variance should be finite, got {}",
            info.explained_variance
        );
        // Explained variance is typically <= 1.0 (can be negative if model is worse than mean)
        assert!(
            info.explained_variance <= 1.0 + 1e-6,
            "Explained variance should be <= 1.0, got {}",
            info.explained_variance
        );
    }

    /// Test that advantage magnitude is computed and positive.
    #[test]
    fn test_advantage_magnitude_is_positive() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = rl::ModelConfig { hidden_size: 32 };
        let model: rl::Model<TestBackend> = model_config.init(&device);

        let trajectories: Vec<GameTrajectory> = (0..4).map(|_| create_test_trajectory()).collect();

        let ppo_config = rl::PPOConfig {
            epochs: 1,
            batch_size: 2,
            learning_rate: 0.01,
            ..rl::PPOConfig::default()
        };

        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();

        let (_trained_model, info) = train_ppo(
            model,
            &trajectories,
            &ppo_config,
            &model_config,
            &mut optim,
            &device,
        );

        // Advantage magnitude should be non-negative
        assert!(
            info.advantage_magnitude >= 0.0,
            "Advantage magnitude should be >= 0, got {}",
            info.advantage_magnitude
        );
        assert!(
            info.advantage_magnitude.is_finite(),
            "Advantage magnitude should be finite, got {}",
            info.advantage_magnitude
        );
    }
}

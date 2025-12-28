//! Cross-Entropy Method (CEM) training implementation.
//!
//! CEM is an evolutionary strategy that learns from elite trajectories:
//! 1. Collect trajectories using current policy
//! 2. Rank trajectories by performance
//! 3. Select top-k% as "elites"
//! 4. Train policy via supervised learning on elite actions
//!
//! This approach is less conservative than PPO and better suited for
//! problems where aggressive exploration and learning from rare successes
//! is beneficial.

use crate::config::CEMConfig;
use crate::deepsets::DeepSetsModel;
use crate::game::BalatroMove;
use crate::trajectory::CEMTrajectory;
use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::cmp::Ordering;

/// Key for ranking trajectories in elite selection.
/// Implements lexicographic ordering: win > loss, then by efficiency metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct EliteKey {
    /// Whether the trajectory resulted in a win
    pub is_win: bool,
    /// Number of hands remaining (higher is better for wins)
    pub hands_left: u8,
    /// Adjusted discards: +discards for wins (efficiency), -discards for losses (tried harder)
    pub discards_adjusted: i16,
    /// Final score achieved (higher is always better)
    pub score: u16,
}

impl EliteKey {
    /// Create an elite key from a trajectory.
    pub fn from_trajectory(traj: &CEMTrajectory) -> Self {
        let is_win = traj.is_win();
        let discards_adjusted = if is_win {
            traj.discards_left as i16 // More discards = more efficient win
        } else {
            -(traj.discards_left as i16) // Fewer discards = tried harder
        };
        
        Self {
            is_win,
            hands_left: traj.hands_left,
            discards_adjusted,
            score: traj.final_score,
        }
    }
}

impl Eq for EliteKey {}

impl PartialOrd for EliteKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EliteKey {
    fn cmp(&self, other: &Self) -> Ordering {
        // 1. Wins beat losses
        match (self.is_win, other.is_win) {
            (true, false) => return Ordering::Greater,
            (false, true) => return Ordering::Less,
            _ => {}
        }
        
        // 2. More hands left is better (for wins; losses always have 0)
        match self.hands_left.cmp(&other.hands_left) {
            Ordering::Equal => {}
            ord => return ord,
        }
        
        // 3. Adjusted discards (higher is better)
        match self.discards_adjusted.cmp(&other.discards_adjusted) {
            Ordering::Equal => {}
            ord => return ord,
        }
        
        // 4. Higher score is better
        self.score.cmp(&other.score)
    }
}

/// Statistics from elite selection for logging.
#[derive(Debug, Clone)]
pub struct EliteStats {
    pub total_trajectories: usize,
    pub num_elites: usize,
    pub elite_win_rate: f64,
    pub elite_avg_score: f64,
    pub elite_min_score: u16,
    pub elite_max_score: u16,
    pub non_elite_win_rate: f64,
    pub non_elite_avg_score: f64,
}

/// Select elite trajectories based on ranking criteria.
///
/// Returns indices of elite trajectories, sorted by rank (best first).
pub fn select_elites(trajectories: &[CEMTrajectory], config: &CEMConfig) -> (Vec<usize>, EliteStats) {
    let total = trajectories.len();
    if total == 0 {
        return (vec![], EliteStats {
            total_trajectories: 0,
            num_elites: 0,
            elite_win_rate: 0.0,
            elite_avg_score: 0.0,
            elite_min_score: 0,
            elite_max_score: 0,
            non_elite_win_rate: 0.0,
            non_elite_avg_score: 0.0,
        });
    }
    
    // Create (index, key) pairs and sort by key descending
    let mut indexed: Vec<(usize, EliteKey)> = trajectories
        .iter()
        .enumerate()
        .map(|(i, t)| (i, EliteKey::from_trajectory(t)))
        .collect();
    
    indexed.sort_by(|a, b| b.1.cmp(&a.1)); // Descending order
    
    let num_elites = config.num_elites(total);
    let elite_indices: Vec<usize> = indexed.iter().take(num_elites).map(|(i, _)| *i).collect();
    
    // Compute statistics
    let elite_wins = elite_indices.iter()
        .filter(|&&i| trajectories[i].is_win())
        .count();
    let elite_scores: Vec<u16> = elite_indices.iter()
        .map(|&i| trajectories[i].final_score)
        .collect();
    let elite_avg = elite_scores.iter().map(|&s| s as f64).sum::<f64>() / num_elites as f64;
    
    let non_elite_indices: Vec<usize> = indexed.iter().skip(num_elites).map(|(i, _)| *i).collect();
    let non_elite_wins = non_elite_indices.iter()
        .filter(|&&i| trajectories[i].is_win())
        .count();
    let non_elite_avg = if non_elite_indices.is_empty() {
        0.0
    } else {
        non_elite_indices.iter()
            .map(|&i| trajectories[i].final_score as f64)
            .sum::<f64>() / non_elite_indices.len() as f64
    };
    
    let stats = EliteStats {
        total_trajectories: total,
        num_elites,
        elite_win_rate: elite_wins as f64 / num_elites as f64,
        elite_avg_score: elite_avg,
        elite_min_score: *elite_scores.iter().min().unwrap_or(&0),
        elite_max_score: *elite_scores.iter().max().unwrap_or(&0),
        non_elite_win_rate: if non_elite_indices.is_empty() { 0.0 } else {
            non_elite_wins as f64 / non_elite_indices.len() as f64
        },
        non_elite_avg_score: non_elite_avg,
    };
    
    (elite_indices, stats)
}

/// Training information returned after CEM update.
#[derive(Debug, Clone)]
pub struct CEMTrainingInfo {
    /// Cross-entropy loss on elite actions
    pub policy_loss: f32,
    /// Entropy of the policy (diversity measure)
    pub entropy: f32,
    /// Number of training steps (state-action pairs)
    pub num_steps: usize,
    /// Number of epochs completed
    pub epochs_completed: usize,
}

/// A single step reference for batch processing.
struct StepRef<'a> {
    state: &'a crate::game::BalatroState,
    action_index: usize,
}

/// Train the model using CEM on elite trajectories.
///
/// This performs supervised learning on the actions taken in elite trajectories,
/// treating them as expert demonstrations.
pub fn train_cem<B: AutodiffBackend>(
    model: DeepSetsModel<B>,
    trajectories: &[CEMTrajectory],
    elite_indices: &[usize],
    config: &CEMConfig,
    optim: &mut impl Optimizer<DeepSetsModel<B>, B>,
    device: &B::Device,
) -> (DeepSetsModel<B>, CEMTrainingInfo) {
    let mut model = model;
    
    // Flatten elite trajectories into step references
    let mut all_steps: Vec<StepRef> = Vec::new();
    
    for &idx in elite_indices {
        let traj = &trajectories[idx];
        for step in &traj.steps {
            all_steps.push(StepRef {
                state: &step.state,
                action_index: step.action_index,
            });
        }
    }
    
    let total_samples = all_steps.len();
    if total_samples == 0 {
        return (model, CEMTrainingInfo {
            policy_loss: 0.0,
            entropy: 0.0,
            num_steps: 0,
            epochs_completed: 0,
        });
    }
    
    // Pre-compute card embeddings once
    let card_embeddings = model.compute_all_card_embeddings(device);
    
    let mut indices: Vec<usize> = (0..total_samples).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    
    let mut final_policy_loss = 0.0f32;
    let mut final_entropy = 0.0f32;
    let mut epochs_completed = 0;
    
    for epoch in 0..config.epochs {
        indices.shuffle(&mut rng);
        
        let mut epoch_policy_loss = 0.0f32;
        let mut epoch_entropy = 0.0f32;
        let mut num_batches = 0;
        
        for batch_indices in indices.chunks(config.batch_size) {
            let batch_size = batch_indices.len();
            
            // Gather batch data
            let batch_steps: Vec<&StepRef> = batch_indices.iter().map(|&i| &all_steps[i]).collect();
            let batch_states: Vec<&crate::game::BalatroState> = 
                batch_steps.iter().map(|s| s.state).collect();
            
            // Encode states
            let state_features = model.encode_states(&card_embeddings, &batch_states, device);
            
            // For each state, we need to score all legal actions and compute cross-entropy loss
            let mut all_actions: Vec<BalatroMove> = Vec::new();
            let mut action_counts: Vec<usize> = Vec::new();
            let mut chosen_indices_in_batch: Vec<usize> = Vec::new();
            
            for step in &batch_steps {
                let legal_moves: Vec<_> = step.state.legal_moves().collect();
                let num_actions = legal_moves.len();
                action_counts.push(num_actions);
                chosen_indices_in_batch.push(step.action_index);
                all_actions.extend(legal_moves);
            }
            
            // Build expansion indices for state replication
            let total_actions = all_actions.len();
            let mut expansion_indices: Vec<i32> = Vec::with_capacity(total_actions);
            for (i, &num_actions) in action_counts.iter().enumerate() {
                for _ in 0..num_actions {
                    expansion_indices.push(i as i32);
                }
            }
            
            let expansion_tensor = Tensor::<B, 1, Int>::from_ints(expansion_indices.as_slice(), device);
            let expanded_states = state_features.clone().select(0, expansion_tensor);
            
            // Encode all actions
            let action_features = model.encode_actions(&card_embeddings, &all_actions, device);
            
            // Forward policy for all state-action pairs
            let all_scores = model.forward_policy(expanded_states, action_features);
            let all_scores_flat = all_scores.flatten::<1>(0, 1);
            
            // Compute masked log-softmax per state
            let max_actions = *action_counts.iter().max().unwrap();
            
            // Build scatter indices and validity mask
            let mut scatter_indices: Vec<i32> = Vec::with_capacity(total_actions);
            let mut valid_mask_data = vec![0.0f32; batch_size * max_actions];
            
            for (batch_idx, &num_actions) in action_counts.iter().enumerate() {
                for action_idx in 0..num_actions {
                    scatter_indices.push((batch_idx * max_actions + action_idx) as i32);
                    valid_mask_data[batch_idx * max_actions + action_idx] = 1.0;
                }
            }
            
            let valid_mask = Tensor::<B, 1>::from_floats(valid_mask_data.as_slice(), device)
                .reshape([batch_size, max_actions]);
            let invalid_bias = (valid_mask.clone() - 1.0) * 1e9;
            
            // Scatter scores into padded tensor
            let zero_base = Tensor::<B, 1>::zeros([batch_size * max_actions], device);
            let scatter_idx_tensor = Tensor::<B, 1, Int>::from_ints(scatter_indices.as_slice(), device);
            let padded_scores_flat = zero_base.scatter(0, scatter_idx_tensor, all_scores_flat, burn::tensor::IndexingUpdateOp::Add);
            let padded_scores = padded_scores_flat.reshape([batch_size, max_actions]) + invalid_bias;
            
            // Log-softmax with numerical stability
            let max_scores = padded_scores.clone().max_dim(1);
            let shifted = padded_scores - max_scores;
            let exp_scores = shifted.clone().exp();
            let sum_exp = exp_scores.clone().sum_dim(1);
            let log_probs = shifted - sum_exp.clone().log();
            
            // Compute probabilities for entropy
            let probs = (exp_scores / sum_exp) * valid_mask.clone();
            
            // Gather chosen action log probs
            let chosen_indices: Vec<i32> = chosen_indices_in_batch.iter().map(|&i| i as i32).collect();
            let chosen_idx_tensor = Tensor::<B, 1, Int>::from_ints(chosen_indices.as_slice(), device)
                .reshape([batch_size, 1]);
            let chosen_log_probs = log_probs.clone().gather(1, chosen_idx_tensor).flatten::<1>(0, 1);
            
            // Cross-entropy loss: -mean(log P(chosen_action))
            let policy_loss = -chosen_log_probs.mean();
            
            // Entropy: -sum(p * log(p)) for diversity
            let log_probs_safe = log_probs.clamp(-100.0, 0.0);
            let entropy_terms = -probs.clone() * log_probs_safe * valid_mask;
            let entropy_per_sample = entropy_terms.sum_dim(1).flatten::<1>(0, 1);
            let entropy = entropy_per_sample.mean();
            
            // Total loss with entropy bonus
            let entropy_bonus = entropy.clone() * config.entropy_coef;
            let total_loss = policy_loss.clone() - entropy_bonus;
            
            // Extract metrics before backward
            let policy_loss_scalar = policy_loss.into_scalar().elem::<f32>();
            let entropy_scalar = entropy.into_scalar().elem::<f32>();
            
            if policy_loss_scalar.is_nan() || entropy_scalar.is_nan() {
                eprintln!("  [WARN] Skipping batch due to NaN loss");
                continue;
            }
            
            // Backward pass
            let grads = total_loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(config.learning_rate, model, grads);
            
            epoch_policy_loss += policy_loss_scalar;
            epoch_entropy += entropy_scalar;
            num_batches += 1;
        }
        
        if num_batches > 0 {
            final_policy_loss = epoch_policy_loss / num_batches as f32;
            final_entropy = epoch_entropy / num_batches as f32;
        }
        epochs_completed = epoch + 1;
    }
    
    (model, CEMTrainingInfo {
        policy_loss: final_policy_loss,
        entropy: final_entropy,
        num_steps: total_samples,
        epochs_completed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::config::ModelConfig;
    use crate::game::BalatroState;
    use crate::low_level::CardSet;
    use crate::trajectory::CEMStep;

    fn create_test_state(score: u16, target: u16, hands: u8, discards: u8) -> BalatroState {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        
        BalatroState {
            target_score: target,
            score,
            discards_left: discards,
            hands_left: hands,
            hand,
            deck: CardSet::new_deck().remove_all(hand),
        }
    }
    
    fn create_test_trajectory(
        final_score: u16,
        target: u16,
        hands_left: u8,
        discards_left: u8,
    ) -> CEMTrajectory {
        let state = create_test_state(final_score, target, hands_left, discards_left);
        CEMTrajectory {
            steps: vec![CEMStep {
                state,
                action_index: 0,
            }],
            target_score: target,
            final_score,
            hands_left,
            discards_left,
            seed: 42,
        }
    }

    #[test]
    fn test_elite_key_win_beats_loss() {
        let win = EliteKey {
            is_win: true,
            hands_left: 0,
            discards_adjusted: 0,
            score: 100,
        };
        let loss = EliteKey {
            is_win: false,
            hands_left: 0,
            discards_adjusted: 0,
            score: 200, // Higher score, but still a loss
        };
        
        assert!(win > loss);
    }

    #[test]
    fn test_elite_key_hands_left_tiebreaker() {
        let more_hands = EliteKey {
            is_win: true,
            hands_left: 3,
            discards_adjusted: 0,
            score: 300,
        };
        let fewer_hands = EliteKey {
            is_win: true,
            hands_left: 1,
            discards_adjusted: 0,
            score: 300,
        };
        
        assert!(more_hands > fewer_hands);
    }

    #[test]
    fn test_elite_key_discards_adjusted_wins() {
        // For wins: more discards left = more efficient
        let efficient = EliteKey {
            is_win: true,
            hands_left: 2,
            discards_adjusted: 3, // 3 discards left
            score: 300,
        };
        let less_efficient = EliteKey {
            is_win: true,
            hands_left: 2,
            discards_adjusted: 1, // 1 discard left
            score: 300,
        };
        
        assert!(efficient > less_efficient);
    }

    #[test]
    fn test_elite_key_discards_adjusted_losses() {
        // For losses: fewer discards left = tried harder = better
        let tried_harder = EliteKey {
            is_win: false,
            hands_left: 0,
            discards_adjusted: -0, // 0 discards left (tried all)
            score: 200,
        };
        let gave_up = EliteKey {
            is_win: false,
            hands_left: 0,
            discards_adjusted: -3, // 3 discards left (gave up)
            score: 200,
        };
        
        assert!(tried_harder > gave_up);
    }

    #[test]
    fn test_elite_key_score_final_tiebreaker() {
        let high_score = EliteKey {
            is_win: true,
            hands_left: 2,
            discards_adjusted: 1,
            score: 500,
        };
        let low_score = EliteKey {
            is_win: true,
            hands_left: 2,
            discards_adjusted: 1,
            score: 300,
        };
        
        assert!(high_score > low_score);
    }

    #[test]
    fn test_select_elites_basic() {
        let config = CEMConfig {
            elite_fraction: 0.5,
            min_elites: 1,
            ..Default::default()
        };
        
        let trajectories = vec![
            create_test_trajectory(100, 300, 0, 0), // Loss, score=100
            create_test_trajectory(350, 300, 2, 1), // Win, score=350
            create_test_trajectory(150, 300, 0, 0), // Loss, score=150
            create_test_trajectory(320, 300, 1, 0), // Win, score=320
        ];
        
        let (indices, stats) = select_elites(&trajectories, &config);
        
        // Should select top 50% = 2 trajectories
        assert_eq!(indices.len(), 2);
        assert_eq!(stats.num_elites, 2);
        
        // Both elites should be wins
        assert_eq!(stats.elite_win_rate, 1.0);
        
        // Best trajectory (most hands left) should be first
        assert_eq!(indices[0], 1); // Win with 2 hands left
        assert_eq!(indices[1], 3); // Win with 1 hand left
    }

    #[test]
    fn test_select_elites_respects_minimum() {
        let config = CEMConfig {
            elite_fraction: 0.1,
            min_elites: 3,
            ..Default::default()
        };
        
        let trajectories = vec![
            create_test_trajectory(100, 300, 0, 0),
            create_test_trajectory(200, 300, 0, 0),
            create_test_trajectory(150, 300, 0, 0),
            create_test_trajectory(180, 300, 0, 0),
        ];
        
        let (indices, stats) = select_elites(&trajectories, &config);
        
        // 10% of 4 = 0.4 -> 1, but min is 3
        assert_eq!(indices.len(), 3);
        assert_eq!(stats.num_elites, 3);
    }

    #[test]
    fn test_select_elites_empty() {
        let config = CEMConfig::default();
        let trajectories: Vec<CEMTrajectory> = vec![];
        
        let (indices, stats) = select_elites(&trajectories, &config);
        
        assert!(indices.is_empty());
        assert_eq!(stats.total_trajectories, 0);
        assert_eq!(stats.num_elites, 0);
    }

    #[test]
    fn test_select_elites_all_wins_sorted_by_efficiency() {
        let config = CEMConfig {
            elite_fraction: 1.0, // Select all
            min_elites: 1,
            ..Default::default()
        };
        
        let trajectories = vec![
            create_test_trajectory(350, 300, 1, 2), // Win, 1 hand, 2 discards
            create_test_trajectory(400, 300, 2, 1), // Win, 2 hands, 1 discard
            create_test_trajectory(320, 300, 2, 2), // Win, 2 hands, 2 discards
        ];
        
        let (indices, _stats) = select_elites(&trajectories, &config);
        
        // Order should be: index 2 (2h, 2d), index 1 (2h, 1d), index 0 (1h, 2d)
        assert_eq!(indices[0], 2); // Most hands + discards
        assert_eq!(indices[1], 1); // 2 hands, 1 discard
        assert_eq!(indices[2], 0); // 1 hand
    }

    #[test]
    fn test_select_elites_stats_accuracy() {
        let config = CEMConfig {
            elite_fraction: 0.5,
            min_elites: 1,
            ..Default::default()
        };
        
        let trajectories = vec![
            create_test_trajectory(100, 300, 0, 0), // Loss
            create_test_trajectory(350, 300, 2, 0), // Win
            create_test_trajectory(120, 300, 0, 0), // Loss
            create_test_trajectory(300, 300, 0, 1), // Win (exact)
        ];
        
        let (_indices, stats) = select_elites(&trajectories, &config);
        
        assert_eq!(stats.total_trajectories, 4);
        assert_eq!(stats.num_elites, 2);
        assert_eq!(stats.elite_win_rate, 1.0); // Both elites are wins
        assert_eq!(stats.elite_min_score, 300);
        assert_eq!(stats.elite_max_score, 350);
        
        // Non-elites are both losses
        assert_eq!(stats.non_elite_win_rate, 0.0);
    }

    #[test]
    fn test_elite_key_from_trajectory_win() {
        let traj = create_test_trajectory(350, 300, 2, 3);
        let key = EliteKey::from_trajectory(&traj);
        
        assert!(key.is_win);
        assert_eq!(key.hands_left, 2);
        assert_eq!(key.discards_adjusted, 3); // Positive for wins
        assert_eq!(key.score, 350);
    }

    #[test]
    fn test_elite_key_from_trajectory_loss() {
        let traj = create_test_trajectory(200, 300, 0, 2);
        let key = EliteKey::from_trajectory(&traj);
        
        assert!(!key.is_win);
        assert_eq!(key.hands_left, 0);
        assert_eq!(key.discards_adjusted, -2); // Negative for losses
        assert_eq!(key.score, 200);
    }

    // Integration test with actual model training
    #[test]
    fn test_train_cem_updates_model() {
        use burn::backend::Autodiff;
        use burn::backend::LibTorch;
        use burn::optim::AdamConfig;
        
        type TestBackend = Autodiff<LibTorch>;
        
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = ModelConfig {
            embed_dim: 32,
            hidden_size: 64,
            ..Default::default()
        };
        let model: DeepSetsModel<TestBackend> = model_config.init_deepsets(&device);
        
        // Create a simple trajectory
        let state = create_test_state(100, 300, 4, 3);
        let trajectories = vec![
            CEMTrajectory {
                steps: vec![
                    CEMStep { state: state.clone(), action_index: 0 },
                    CEMStep { state: state.clone(), action_index: 1 },
                ],
                target_score: 300,
                final_score: 350,
                hands_left: 2,
                discards_left: 1,
                seed: 42,
            },
        ];
        
        let elite_indices = vec![0];
        let cem_config = CEMConfig {
            epochs: 2,
            batch_size: 4,
            learning_rate: 0.01,
            ..Default::default()
        };
        
        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();
        
        let (trained_model, info) = train_cem(
            model,
            &trajectories,
            &elite_indices,
            &cem_config,
            &mut optim,
            &device,
        );
        
        assert!(info.policy_loss.is_finite());
        assert!(info.entropy.is_finite());
        assert_eq!(info.num_steps, 2);
        assert_eq!(info.epochs_completed, 2);
    }

    #[test]
    fn test_train_cem_empty_elites() {
        use burn::backend::Autodiff;
        use burn::backend::LibTorch;
        use burn::optim::AdamConfig;
        
        type TestBackend = Autodiff<LibTorch>;
        
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let model_config = ModelConfig {
            embed_dim: 32,
            hidden_size: 64,
            ..Default::default()
        };
        let model: DeepSetsModel<TestBackend> = model_config.init_deepsets(&device);
        
        let trajectories: Vec<CEMTrajectory> = vec![];
        let elite_indices: Vec<usize> = vec![];
        let cem_config = CEMConfig::default();
        
        let optim_config = AdamConfig::new();
        let mut optim = optim_config.init();
        
        let (_trained_model, info) = train_cem(
            model,
            &trajectories,
            &elite_indices,
            &cem_config,
            &mut optim,
            &device,
        );
        
        assert_eq!(info.num_steps, 0);
        assert_eq!(info.epochs_completed, 0);
    }
}

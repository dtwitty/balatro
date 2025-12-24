use crate::game::{BalatroMove, BalatroState, Outcome};
use crate::low_level::{CardSet, SuitPermutation};
use burn::prelude::*;
use burn::tensor::Tensor;
use burn::tensor::backend::AutodiffBackend;
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use clap::Parser;
use rand::RngCore;
use wyrand::WyRand;

mod card;
mod game;
pub mod hand_lut;
mod low_level;
mod played_hand;
mod rl;

#[derive(Parser, Debug)]
#[command(name = "balatro")]
#[command(about = "PPO Training for Balatro", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 300, help = "Target score to win")]
    target_score: u16,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    #[arg(long, default_value_t = 100, help = "Starting target score for curriculum")]
    curriculum_start: u16,
    
    #[arg(long, default_value_t = 1200, help = "Final target score for curriculum")]
    curriculum_end: u16,
    
    #[arg(long, default_value_t = 100, help = "Score increment for curriculum")]
    curriculum_step: u16,
    
    #[arg(long, default_value_t = 0.7, help = "Win rate threshold to advance curriculum (0.0-1.0)")]
    curriculum_threshold: f64,
    
    #[arg(long, default_value_t = 5, help = "Number of iterations to evaluate before advancing curriculum")]
    curriculum_eval_iters: usize,

    #[arg(long, default_value_t = 1000, help = "Number of training iterations")]
    iterations: usize,

    #[arg(long, default_value_t = 64, help = "Number of games to collect per training iteration")]
    games_per_iteration: usize,

    // Model & Training Hyperparameters
    #[arg(long, default_value_t = 256, help = "Model hidden layer size")]
    hidden_size: usize,
    
    #[arg(long, default_value_t = 1e-3, help = "Learning rate for optimizer")]
    learning_rate: f64,
    
    #[arg(long, default_value_t = 3, help = "Number of training epochs per iteration")]
    epochs: usize,
    
    #[arg(long, default_value_t = 32, help = "Training batch size")]
    batch_size: usize,
}

type MyBackend = burn::backend::Autodiff<burn::backend::LibTorch<f32>>;

fn main() {
    let args = Args::parse();

    let seed = rand::rng().next_u64();
    println!("Using seed: {}", seed);
    
    // Print configuration
    println!("\n=== Configuration ===");
    println!("Model: hidden_size={}", args.hidden_size);
    println!("Training: lr={}, epochs={}, batch_size={}", args.learning_rate, args.epochs, args.batch_size);
    println!("Data: games_per_iteration={} ({}x augmented)", args.games_per_iteration, args.games_per_iteration * 24);
    println!("Curriculum: {} -> {} (step: {}, threshold: {:.1}%)", 
        args.curriculum_start, args.curriculum_end, args.curriculum_step, args.curriculum_threshold * 100.0);
    println!("====================\n");

    let model_config = rl::ModelConfig { hidden_size: args.hidden_size };
    
    // Use CPU for faster iteration with small models
    let device = burn::backend::libtorch::LibTorchDevice::Cpu;
    println!("Using device: {:?}", device);
    
    let mut model = model_config.init::<MyBackend>(&device);
    
    let ppo_config = rl::PPOConfig {
        learning_rate: args.learning_rate,
        epochs: args.epochs,
        batch_size: args.batch_size,
        ..rl::PPOConfig::default()
    };
    let mut optim = AdamConfig::new()
        .with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(ppo_config.weight_decay as f32)))
        .init();
    
    println!("Starting PPO training with curriculum learning...");
    
    // Curriculum state
    let mut current_target = args.curriculum_start;
    let mut recent_win_rates = Vec::new();
    
    for iteration in 0..args.iterations {
        let mut rng = WyRand::new(seed + iteration as u64);
        
        println!("\n========== ITERATION {} ==========", iteration);
        println!("Current Target: {} (Curriculum: {} -> {})", current_target, args.curriculum_start, args.curriculum_end);
        println!("Collecting {} games...", args.games_per_iteration);
        
        // Collect trajectories (batched forward passes make this fast enough)
        let mut trajectories = Vec::new();
        let mut total_reward = 0.0;
        let mut total_score = 0;
        let mut wins = 0;
        let mut total_steps = 0;
        
        for game_idx in 0..args.games_per_iteration {
            let initial_state = create_initial_state_with_target(&args, current_target, &mut rng);
            let trajectory = collect_trajectory(initial_state, &model, &device, &mut rng);
            
            let won = trajectory.terminal_reward >= 1.0;
            let final_score = trajectory.final_score;
            
            total_reward += trajectory.terminal_reward;
            total_score += final_score as u64;
            total_steps += trajectory.steps.len();
            if won {
                wins += 1;
            }
            
            if (game_idx + 1) % 32 == 0 || game_idx == args.games_per_iteration - 1 {
                println!("  Game {}/{}: Score={}, Steps={}, {}",
                    game_idx + 1, args.games_per_iteration,
                    final_score, trajectory.steps.len(),
                    if won { "WIN" } else { "LOSS" }
                );
            }
            
            trajectories.push(trajectory);
        }
        
        let avg_reward = total_reward / args.games_per_iteration as f64;
        let avg_score = total_score as f64 / args.games_per_iteration as f64;
        let avg_steps = total_steps as f64 / args.games_per_iteration as f64;
        let win_rate = wins as f64 / args.games_per_iteration as f64;
        
        println!("\n--- Collection Summary ---");
        println!("  Win Rate: {}/{} ({:.1}%)", wins, args.games_per_iteration, win_rate * 100.0);
        println!("  Avg Reward: {:.4}", avg_reward);
        println!("  Avg Score: {:.1}/{}", avg_score, current_target);
        println!("  Avg Steps: {:.1}", avg_steps);
        
        // Track win rate for curriculum advancement
        recent_win_rates.push(win_rate);
        if recent_win_rates.len() > args.curriculum_eval_iters {
            recent_win_rates.remove(0);
        }
        
        // Check if we should advance curriculum
        if recent_win_rates.len() == args.curriculum_eval_iters {
            let avg_win_rate = recent_win_rates.iter().sum::<f64>() / recent_win_rates.len() as f64;
            if avg_win_rate >= args.curriculum_threshold && current_target < args.curriculum_end {
                // Adaptive step size: use smaller increments at higher difficulty levels
                // This helps prevent large jumps that cause training instability
                let step_size = if current_target >= 500 {
                    args.curriculum_step / 2  // 50 points at high difficulty
                } else {
                    args.curriculum_step  // 100 points at low difficulty
                };
                let new_target = (current_target + step_size).min(args.curriculum_end);
                println!("\n🎓 CURRICULUM ADVANCEMENT! Win rate {:.1}% >= {:.1}% threshold", 
                    avg_win_rate * 100.0, args.curriculum_threshold * 100.0);
                println!("   Advancing from target {} -> {} (step: {})", current_target, new_target, step_size);
                current_target = new_target;
                recent_win_rates.clear();
            }
        }
        
        // Augment trajectories with all 24 suit permutations
        println!("\nAugmenting {} trajectories with suit permutations...", trajectories.len());
        let augmented_trajectories = augment_trajectories(&trajectories);
        let augmented_steps: usize = augmented_trajectories.iter().map(|t| t.steps.len()).sum();
        println!("Generated {} augmented trajectories ({} total steps)", 
            augmented_trajectories.len(), augmented_steps);
        
        // Train on augmented trajectories
        println!("Training on augmented data...");
        model = train_ppo(model, &augmented_trajectories, &ppo_config, &mut optim, &device);
        println!("Training complete for iteration {}", iteration);
    }
    
    println!("Training complete!");
}

fn create_initial_state_with_target(args: &Args, target_score: u16, rng: &mut WyRand) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, rng)
        .unwrap();

    BalatroState {
        target_score,
        score: 0,
        discards_left: args.initial_discards,
        hands_left: args.initial_hands,
        hand,
        deck,
    }
}

fn collect_trajectory<B: Backend>(
    mut state: BalatroState,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
) -> rl::Trajectory {
    let mut trajectory = rl::Trajectory::new();
    
    loop {
        if state.outcome() != Outcome::Undecided {
            trajectory.terminal_reward = state.terminal_reward();
            trajectory.final_score = state.score;
            break;
        }

        let state_encoding = state.encode();
        let legal_moves: Vec<BalatroMove> = state.legal_moves().collect();

        if legal_moves.is_empty() {
            trajectory.terminal_reward = state.terminal_reward();
            trajectory.final_score = state.score;
            break;
        }

        // Evaluate all legal actions in batch
        let action_encodings: Vec<Vec<f64>> = legal_moves.iter().map(|m| m.encode()).collect();
        let num_actions = legal_moves.len();
        
        // Batch all state and action encodings
        let states_data: Vec<f64> = state_encoding.iter().copied().cycle().take(num_actions * rl::STATE_SIZE).collect();
        let actions_data: Vec<f64> = action_encodings.iter().flatten().copied().collect();
        
        let states_tensor = Tensor::<B, 1>::from_floats(states_data.as_slice(), device).reshape([num_actions, rl::STATE_SIZE]);
        let actions_tensor = Tensor::<B, 1>::from_floats(actions_data.as_slice(), device).reshape([num_actions, rl::ACTION_SIZE]);
        
        let scores = model.forward_policy(states_tensor, actions_tensor);
        let scores_flat = scores.flatten::<1>(0, 1);
        let action_scores: Vec<f64> = scores_flat.into_data().to_vec::<f32>().unwrap().iter().map(|&x| x as f64).collect();
        
        // Get value estimate for current state
        let state_tensor = Tensor::<B, 1>::from_floats(state_encoding.as_slice(), device).reshape([1, rl::STATE_SIZE]);
        let value = model.forward_value(state_tensor);
        let value_estimate = value.into_scalar().elem::<f32>() as f64;
        
        // Use softmax to get proper probabilities
        let max_score = action_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_scores: Vec<f64> = action_scores.iter().map(|&s| (s - max_score).exp()).collect();
        let sum_exp: f64 = exp_scores.iter().sum();
        let probs: Vec<f64> = exp_scores.iter().map(|&e| e / sum_exp).collect();
        
        // Sample from distribution
        let action_idx = sample_from_distribution(&probs, rng);
        let chosen_action = legal_moves[action_idx];
        
        // Store log probability for training
        let log_prob = probs[action_idx].ln();
        
        // Record step
        trajectory.add_step(rl::Step {
            state: state_encoding,
            action: action_encodings[action_idx].clone(),
            value: value_estimate,
            log_prob,
            all_actions: action_encodings,
            action_index: action_idx,
        });
        
        // Apply action
        state = state.apply_move(chosen_action, rng);
    }
    
    trajectory
}

/// Augment trajectories by applying all 24 suit permutations to the raw game states/moves
/// Returns 24x the original trajectories
fn augment_trajectories(trajectories: &[rl::Trajectory]) -> Vec<rl::Trajectory> {
    let mut augmented = Vec::with_capacity(trajectories.len() * 24);
    let permutations = SuitPermutation::all_permutations();
    
    for traj in trajectories {
        for perm in &permutations {
            // For each step, we need to reconstruct the state and actions from encodings
            // by applying the permutation and re-encoding
            let mut new_traj = rl::Trajectory::new();
            new_traj.terminal_reward = traj.terminal_reward;
            new_traj.final_score = traj.final_score;
            
            for step in &traj.steps {
                // Decode state, permute, re-encode
                // For simplicity and correctness, we store the permuted encodings directly
                // since the encoding is deterministic and suit-preserving
                
                // The key insight: we need to permute the card bits in the encoding
                // State encoding: [score_ratio, hands_left, discards_left, 52 deck bits, 52 hand bits]
                // Action encoding: [move_type, 52 card bits]
                
                let permuted_state = permute_state_encoding(&step.state, perm);
                let permuted_action = permute_action_encoding(&step.action, perm);
                let permuted_all_actions: Vec<Vec<f64>> = step.all_actions
                    .iter()
                    .map(|a| permute_action_encoding(a, perm))
                    .collect();
                
                new_traj.add_step(rl::Step {
                    state: permuted_state,
                    action: permuted_action,
                    value: step.value,  // Value doesn't change - same game state
                    log_prob: step.log_prob,  // Log prob stays the same
                    all_actions: permuted_all_actions,
                    action_index: step.action_index,  // Same action choice
                });
            }
            
            augmented.push(new_traj);
        }
    }
    
    augmented
}

/// Permute the card bits in a state encoding
/// State: [score_ratio, hands_left, discards_left, 52 deck bits, 52 hand bits]
fn permute_state_encoding(state: &[f64], perm: &SuitPermutation) -> Vec<f64> {
    let mut permuted = state.to_vec();
    
    // Permute deck bits (indices 3..55)
    let deck_bits = permute_card_bits(&state[3..55], perm);
    permuted[3..55].copy_from_slice(&deck_bits);
    
    // Permute hand bits (indices 55..107)
    let hand_bits = permute_card_bits(&state[55..107], perm);
    permuted[55..107].copy_from_slice(&hand_bits);
    
    permuted
}

/// Permute the card bits in an action encoding
/// Action: [move_type, hand_score, 52 card bits]
fn permute_action_encoding(action: &[f64], perm: &SuitPermutation) -> Vec<f64> {
    let mut permuted = action.to_vec();
    
    // Permute card bits (indices 2..54, hand score at index 1 stays unchanged)
    let card_bits = permute_card_bits(&action[2..54], perm);
    permuted[2..54].copy_from_slice(&card_bits);
    
    permuted
}

/// Permute 52 card indicator bits according to suit permutation
/// Card index order: Spades(0-12), Clubs(13-25), Hearts(26-38), Diamonds(39-51)
fn permute_card_bits(bits: &[f64], perm: &SuitPermutation) -> Vec<f64> {
    use crate::low_level::index_to_card;
    
    let mut permuted = vec![0.0; 52];
    
    for i in 0..52 {
        if bits[i] > 0.5 {  // Card is present
            let card = index_to_card(i as u32);
            let permuted_card = card.permute_suit(perm);
            let new_index = crate::low_level::card_to_index(permuted_card) as usize;
            permuted[new_index] = 1.0;
        }
    }
    
    permuted
}

fn sample_from_distribution(probs: &[f64], rng: &mut WyRand) -> usize {
    let mut cumsum = 0.0;
    let r = (rng.next_u64() as f64) / (u64::MAX as f64);
    
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i;
        }
    }
    
    probs.len() - 1
}

fn train_ppo<B: AutodiffBackend>(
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

use crate::game::{BalatroMove, BalatroState, Outcome};
use crate::rl;
use crate::encoding_fast;
use burn::prelude::*;
use burn::tensor::Tensor;
use rand::RngCore;
use wyrand::WyRand;

/// Collect a single game trajectory using the model's policy
/// Returns both the encoded trajectory and the raw game data for augmentation
pub fn collect_trajectory<B: Backend>(
    mut state: BalatroState,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
    temperature: f64,
) -> (rl::Trajectory, crate::augmentation::TrajectoryWithGameData) {
    let mut trajectory = rl::Trajectory::new();
    let mut game_data = crate::augmentation::TrajectoryWithGameData {
        states: Vec::new(),
        actions: Vec::new(),
        all_actions_per_step: Vec::new(),
        values: Vec::new(),
        log_probs: Vec::new(),
        action_indices: Vec::new(),
        terminal_reward: 0.0,
        final_score: 0,
        target_score: state.target_score,
    };
    
    trajectory.target_score = state.target_score;
    
    loop {
        if state.outcome() != Outcome::Undecided {
            trajectory.terminal_reward = state.terminal_reward();
            trajectory.final_score = state.score;
            break;
        }

        let legal_moves: Vec<BalatroMove> = state.legal_moves().collect();

        if legal_moves.is_empty() {
            trajectory.terminal_reward = state.terminal_reward();
            trajectory.final_score = state.score;
            break;
        }

        let num_actions = legal_moves.len();
        
        // FAST PATH: Encode state and actions as tensors (no Vec conversions)
        let state_tensor = encoding_fast::encode_state_tensor(&state, &model.card_encoder, device);
        let actions_tensor = encoding_fast::encode_actions_tensor(&legal_moves, &model.card_encoder, device);
        
        // Get value estimate for current state
        let value = model.forward_value(state_tensor.clone());
        let value_estimate = value.into_scalar().elem::<f32>() as f64;
        
        // Batch policy forward pass (replicate state for all actions)
        let states_batch = encoding_fast::replicate_state_for_batch(state_tensor.clone(), num_actions);
        let scores = model.forward_policy(states_batch, actions_tensor.clone());
        let scores_flat = scores.flatten::<1>(0, 1);
        let action_scores: Vec<f64> = scores_flat.to_data().to_vec::<f32>().unwrap().iter().map(|&x| x as f64).collect();
        
        // Convert to Vec only once at the end for trajectory storage
        let state_encoding: Vec<f64> = state_tensor.to_data().to_vec::<f32>().unwrap().iter().map(|&x| x as f64).collect();
        let action_encodings: Vec<Vec<f64>> = {
            let actions_data = actions_tensor.to_data().to_vec::<f32>().unwrap();
            (0..num_actions)
                .map(|i| {
                    let start = i * rl::ACTION_SIZE;
                    let end = start + rl::ACTION_SIZE;
                    actions_data[start..end].iter().map(|&x| x as f64).collect()
                })
                .collect()
        };
        
        // Apply temperature to control exploration (higher temp = more exploration)
        let scaled_scores: Vec<f64> = action_scores.iter().map(|&s| s / temperature).collect();
        
        // Use softmax to get proper probabilities
        let max_score = scaled_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_scores: Vec<f64> = scaled_scores.iter().map(|&s| (s - max_score).exp()).collect();
        let sum_exp: f64 = exp_scores.iter().sum();
        let probs: Vec<f64> = exp_scores.iter().map(|&e| e / sum_exp).collect();
        
        // Check for expert heuristics that override exploration
        // 1. Winning hand: if any play wins, take the highest-scoring one
        let winning_play_idx = legal_moves.iter().enumerate()
            .filter_map(|(idx, mv)| {
                if let BalatroMove::Play(cards) = mv {
                    let score = crate::hand_lut::lookup_score(*cards);
                    if state.score + score >= state.target_score {
                        return Some((idx, score));
                    }
                }
                None
            })
            .max_by_key(|(_, score)| *score)
            .map(|(idx, _)| idx);
        
        // 2. Terminal state: if 1 hand + 0 discards, play highest-scoring hand
        let terminal_play_idx = if state.hands_left == 1 && state.discards_left == 0 {
            let mut best_idx = 0;
            let mut best_score = 0u16;
            
            for (idx, mv) in legal_moves.iter().enumerate() {
                if let BalatroMove::Play(cards) = mv {
                    let score = crate::hand_lut::lookup_score(*cards);
                    if score > best_score {
                        best_score = score;
                        best_idx = idx;
                    }
                }
            }
            Some(best_idx)
        } else {
            None
        };
        
        // Use heuristic if available, otherwise explore with policy
        let (action_idx, log_prob) = if let Some(idx) = winning_play_idx {
            // Use winning hand, but record the policy's probability for it (for training)
            (idx, probs[idx].ln())
        } else if let Some(idx) = terminal_play_idx {
            // Use terminal optimization, record policy's probability
            (idx, probs[idx].ln())
        } else {
            // Normal exploration: sample from policy
            let action_idx = sample_from_distribution(&probs, rng);
            (action_idx, probs[action_idx].ln())
        };
        
        let chosen_action = legal_moves[action_idx];
        
        // Store game data before applying action (clone state since we need it again)
        game_data.states.push(state.clone());
        game_data.actions.push(chosen_action);
        game_data.all_actions_per_step.push(legal_moves.clone());
        game_data.values.push(value_estimate);
        game_data.log_probs.push(log_prob);
        game_data.action_indices.push(action_idx);
        
        // Record step in trajectory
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
    
    // Set final trajectory values
    game_data.terminal_reward = trajectory.terminal_reward;
    game_data.final_score = trajectory.final_score;
    
    (trajectory, game_data)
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

//! Trajectory collection: playing games with the policy to gather experience.
//!
//! This module handles the game-playing phase of PPO, collecting GameTrajectory
//! objects that represent complete game episodes. These trajectories contain
//! game-level objects (BalatroState, BalatroMove) and are used directly for training.

#![allow(dead_code)]

use crate::game::{best_hand_score, BalatroMove, BalatroState, Outcome};
use crate::rl;
use crate::trajectory::{GameStep, GameTrajectory};
use burn::prelude::*;
use rand::RngCore;
use wyrand::WyRand;

/// Scaling factor for discard improvement reward.
/// Normalized by a typical high hand score (~1000) to keep rewards in reasonable range.
const DISCARD_IMPROVEMENT_SCALE: f32 = 0.5 / 1000.0;

/// Collect a single game trajectory using the model's policy.
///
/// Plays a complete game using the neural network policy and records all
/// decision points as GameSteps. The model handles encoding internally.
pub fn collect_trajectory<B: Backend>(
    mut state: BalatroState,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut WyRand,
    temperature: f64,
) -> GameTrajectory {
    let mut trajectory = GameTrajectory::new(state.target_score);
    
    loop {
        // Check for terminal state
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

        // Encode state and actions using binary card encoding
        let state_tensor = rl::Model::<B>::encode_states(&[&state], device);
        let actions_tensor = rl::Model::<B>::encode_actions(&legal_moves, device);

        // Get value estimate for current state
        let value = model.forward_value(state_tensor.clone());
        let value_estimate = value.into_scalar().elem::<f32>();

        // Batch policy forward pass (replicate state for all actions)
        let states_batch = rl::Model::<B>::replicate_state(state_tensor, num_actions);
        let scores = model.forward_policy(states_batch, actions_tensor);
        let scores_flat = scores.flatten::<1>(0, 1);

        let action_scores = scores_flat.to_data().to_vec::<f32>().unwrap();

        // Apply temperature-scaled softmax for action probabilities
        let probs = compute_softmax_probs(&action_scores, temperature as f32);

        // Apply expert heuristics that override exploration
        let action_idx = select_action(&state, &legal_moves, &probs, rng);
        let log_prob = probs[action_idx].ln();

        // Apply the chosen action
        let chosen_action = legal_moves[action_idx];
        let old_best_score = best_hand_score(state.hand);
        let next_state = state.apply_move(chosen_action, rng);

        // Compute step reward for discards that improve the best available hand
        let step_reward = match chosen_action {
            BalatroMove::Discard(_) => {
                let new_best_score = best_hand_score(next_state.hand);
                let improvement = new_best_score.saturating_sub(old_best_score) as f32;
                improvement * DISCARD_IMPROVEMENT_SCALE
            }
            BalatroMove::Play(_) => 0.0,
        };

        // Record this decision point
        trajectory.add_step(GameStep {
            state: state.clone(),
            action_index: action_idx,
            value_estimate,
            log_prob,
            step_reward,
        });

        state = next_state;
    }

    trajectory
}

/// Compute softmax probabilities with temperature scaling.
fn compute_softmax_probs(scores: &[f32], temperature: f32) -> Vec<f32> {
    let scaled: Vec<f32> = scores.iter().map(|&s| s / temperature).collect();
    let max_score = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp_scores: Vec<f32> = scaled.iter().map(|&s| (s - max_score).exp()).collect();
    let sum_exp: f32 = exp_scores.iter().sum();
    exp_scores.iter().map(|&e| e / sum_exp).collect()
}

/// Select an action using policy probabilities with expert heuristic overrides.
///
/// Heuristics:
/// 1. If any play wins the game, take the highest-scoring winning play
/// 2. If at terminal state (1 hand, 0 discards), play the highest-scoring hand
/// 3. Otherwise, sample from the policy distribution
fn select_action(
    state: &BalatroState,
    legal_moves: &[BalatroMove],
    probs: &[f32],
    rng: &mut WyRand,
) -> usize {
    // Heuristic 1: Winning hand - take highest-scoring winning play
    let winning_play_idx = legal_moves
        .iter()
        .enumerate()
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

    if let Some(idx) = winning_play_idx {
        return idx;
    }

    // Heuristic 2: Terminal state - play highest-scoring hand
    if state.hands_left == 1 && state.discards_left == 0 {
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
        return best_idx;
    }

    // Default: sample from policy
    sample_from_distribution(probs, rng)
}

/// Sample an action index from a probability distribution.
fn sample_from_distribution(probs: &[f32], rng: &mut WyRand) -> usize {
    let mut cumsum = 0.0;
    let r = (rng.next_u64() as f32) / (u64::MAX as f32);

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i;
        }
    }

    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_softmax_probs_uniform() {
        let scores = vec![1.0, 1.0, 1.0];
        let probs = compute_softmax_probs(&scores, 1.0);
        
        // All equal scores should give uniform distribution
        for &p in &probs {
            assert!((p - 1.0/3.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_compute_softmax_probs_temperature() {
        let scores = vec![2.0, 1.0];
        
        // Low temperature -> more peaked distribution
        let low_temp = compute_softmax_probs(&scores, 0.1);
        // High temperature -> more uniform distribution
        let high_temp = compute_softmax_probs(&scores, 10.0);
        
        // Low temp should be more peaked (higher max prob)
        assert!(low_temp[0] > high_temp[0]);
    }

    #[test]
    fn test_compute_softmax_probs_sums_to_one() {
        let scores = vec![0.5, 1.5, -0.3, 2.1];
        let probs = compute_softmax_probs(&scores, 1.0);
        
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}

//! Game-level trajectory types for reinforcement learning.
//!
//! This module defines trajectories using game concepts (BalatroState, BalatroMove)
//! rather than neural network encodings. This separation allows:
//! - Clear semantics: trajectories represent game histories, not tensor data
//! - Efficient augmentation: suit permutations work on game objects directly
//! - Late encoding: convert to tensors only when needed for training
//!
//! # Architecture
//! ```text
//! Game Play → GameTrajectory → (augmentation) → EncodedTrajectory → Training
//! ```

#![allow(dead_code)]

use crate::game::{BalatroMove, BalatroState};
use serde::{Deserialize, Serialize};

/// A single step in a game trajectory.
///
/// Contains all information needed to reconstruct the decision point:
/// - The game state when the decision was made
/// - All legal actions available
/// - The action that was chosen
/// - Value estimate and log probability from the policy (for PPO)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameStep {
    /// The game state at this decision point
    pub state: BalatroState,
    /// Index of the chosen action in the legal moves (computed from state)
    pub action_index: usize,
    /// Value estimate from the critic network
    pub value_estimate: f32,
    /// Log probability of the chosen action under the policy
    pub log_prob: f32,
    /// Shaping reward for this step (e.g., discard improvement bonus)
    pub step_reward: f32,
}

impl GameStep {
    /// Get the legal moves for this step (computed from state)
    pub fn legal_moves(&self) -> Vec<BalatroMove> {
        self.state.legal_moves().collect()
    }

    /// Get the chosen action
    pub fn chosen_action(&self) -> BalatroMove {
        self.state.legal_moves().nth(self.action_index).unwrap()
    }
}

/// A complete game trajectory from start to terminal state.
///
/// Represents one full game episode with all decision points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameTrajectory {
    /// All steps in the trajectory (in chronological order)
    pub steps: Vec<GameStep>,
    /// The target score for this game
    pub target_score: u16,
    /// The final score achieved
    pub final_score: u16,
    /// Terminal reward received at end of game
    pub terminal_reward: f32,
}

impl GameTrajectory {
    /// Create a new empty trajectory
    pub fn new(target_score: u16) -> Self {
        Self {
            steps: Vec::new(),
            target_score,
            final_score: 0,
            terminal_reward: 0.0,
        }
    }

    /// Add a step to the trajectory
    pub fn add_step(&mut self, step: GameStep) {
        self.steps.push(step);
    }

    /// Check if the game was won
    pub fn is_win(&self) -> bool {
        self.final_score >= self.target_score
    }

    /// Number of steps in the trajectory
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Check if trajectory is empty
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// Create a hindsight trajectory by pretending the goal was the achieved score.
///
/// This implements Hindsight Experience Replay (HER) - treating failed games
/// as successful games for a lower target. This provides positive learning
/// signal from failures.
///
/// Returns `None` if:
/// - The trajectory was already a win (no need for hindsight)
/// - The final score was 0 (no useful learning signal)
pub fn create_hindsight_trajectory(trajectory: &GameTrajectory) -> Option<GameTrajectory> {
    // Only create hindsight for failures
    if trajectory.is_win() {
        return None;
    }

    // Don't create hindsight if we scored 0
    if trajectory.final_score == 0 {
        return None;
    }

    // Clone and adjust target to match achieved score
    let mut hindsight = trajectory.clone();
    hindsight.target_score = trajectory.final_score;

    // Update states to reflect new target
    for step in &mut hindsight.steps {
        let mut adjusted_state = step.state.clone();
        adjusted_state.target_score = trajectory.final_score;
        step.state = adjusted_state;
    }

    // Recompute terminal reward as if we won
    // Resource efficiency bonus for leftover hands/discards
    let resource_efficiency = if let Some(last_step) = hindsight.steps.last() {
        let hands_left = last_step.state.hands_left as f32;
        let discards_left = last_step.state.discards_left as f32;
        (hands_left + discards_left) / 13.0 // MAX_HANDS + MAX_DISCARDS
    } else {
        0.0
    };
    hindsight.terminal_reward = 1.0 + resource_efficiency * 0.5;

    Some(hindsight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::low_level::CardSet;

    fn create_test_state(score: u16, target: u16, hands: u8, discards: u8) -> BalatroState {
        let mut hand = CardSet::empty();
        hand = hand.insert(Card::new(Suit::Spades, Rank::Ace));
        hand = hand.insert(Card::new(Suit::Hearts, Rank::King));

        BalatroState {
            target_score: target,
            score,
            discards_left: discards,
            hands_left: hands,
            hand,
            deck: CardSet::empty(),
        }
    }

    fn create_test_trajectory(
        scores: &[u16],
        target: u16,
        final_score: u16,
        terminal_reward: f32,
    ) -> GameTrajectory {
        let mut traj = GameTrajectory::new(target);
        for &score in scores {
            let state = create_test_state(score, target, 4, 3);
            let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));
            traj.add_step(GameStep {
                state,
                action_index: 0,
                value_estimate: 0.5,
                log_prob: -1.0,
                step_reward: 0.0,
            });
        }
        traj.final_score = final_score;
        traj.terminal_reward = terminal_reward;
        traj
    }

    #[test]
    fn test_trajectory_new() {
        let traj = GameTrajectory::new(300);
        assert_eq!(traj.target_score, 300);
        assert_eq!(traj.final_score, 0);
        assert!(traj.is_empty());
    }

    #[test]
    fn test_trajectory_add_step() {
        let mut traj = GameTrajectory::new(300);
        let state = create_test_state(100, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty());
        traj.add_step(GameStep {
            state,
            action_index: 0,
            value_estimate: 0.5,
            log_prob: -1.0,
            step_reward: 0.0,
        });
        assert_eq!(traj.len(), 1);
    }

    #[test]
    fn test_trajectory_is_win() {
        let mut traj = GameTrajectory::new(300);
        traj.final_score = 350;
        assert!(traj.is_win());

        traj.final_score = 200;
        assert!(!traj.is_win());
    }

    #[test]
    fn test_trajectory_exact_win() {
        let mut traj = GameTrajectory::new(300);
        traj.final_score = 300;
        assert!(traj.is_win());
    }

    #[test]
    fn test_chosen_action() {
        let state = create_test_state(100, 300, 4, 3);
        let legal_moves: Vec<_> = state.legal_moves().collect();
        let step = GameStep {
            state,
            action_index: 1,
            value_estimate: 0.5,
            log_prob: -1.0,
            step_reward: 0.0,
        };
        assert_eq!(step.chosen_action(), legal_moves[1]);
    }

    #[test]
    fn test_chosen_action_first() {
        let state = create_test_state(100, 300, 4, 3);
        let legal_moves: Vec<_> = state.legal_moves().collect();
        let step = GameStep {
            state,
            action_index: 0,
            value_estimate: 0.5,
            log_prob: -1.0,
            step_reward: 0.0,
        };
        assert_eq!(step.chosen_action(), legal_moves[0]);
    }

    #[test]
    fn test_hindsight_winning_trajectory_returns_none() {
        let traj = create_test_trajectory(&[100, 200, 300], 300, 300, 1.0);
        assert!(create_hindsight_trajectory(&traj).is_none());
    }

    #[test]
    fn test_hindsight_zero_score_returns_none() {
        let traj = create_test_trajectory(&[0], 300, 0, 0.0);
        assert!(create_hindsight_trajectory(&traj).is_none());
    }

    #[test]
    fn test_hindsight_adjusts_target() {
        let traj = create_test_trajectory(&[50, 100, 150], 300, 150, 0.3);
        let hindsight = create_hindsight_trajectory(&traj).unwrap();

        assert_eq!(hindsight.target_score, 150);
        assert_eq!(hindsight.final_score, 150);

        // All states should have updated target
        for step in &hindsight.steps {
            assert_eq!(step.state.target_score, 150);
        }
    }

    #[test]
    fn test_hindsight_positive_reward() {
        let traj = create_test_trajectory(&[50, 100, 150], 300, 150, 0.3);
        let hindsight = create_hindsight_trajectory(&traj).unwrap();

        // Hindsight reward should be positive (we "won" at 150)
        assert!(hindsight.terminal_reward >= 1.0);
    }

    #[test]
    fn test_hindsight_preserves_step_count() {
        let traj = create_test_trajectory(&[50, 100, 150, 200], 500, 200, 0.3);
        let hindsight = create_hindsight_trajectory(&traj).unwrap();

        assert_eq!(hindsight.steps.len(), traj.steps.len());
    }

    #[test]
    fn test_hindsight_preserves_action_indices() {
        let state = create_test_state(100, 300, 4, 3);
        let action1 = BalatroMove::Play(CardSet::empty());
        let action2 = BalatroMove::Discard(CardSet::empty());

        let mut traj = GameTrajectory::new(300);
        traj.add_step(GameStep {
            state: state.clone(),
            action_index: 1, // Chose discard
            value_estimate: 0.5,
            log_prob: -1.0,
            step_reward: 0.0,
        });
        traj.final_score = 150;
        traj.terminal_reward = 0.3;

        let hindsight = create_hindsight_trajectory(&traj).unwrap();
        assert_eq!(hindsight.steps[0].action_index, 1);
    }

    #[test]
    fn test_trajectory_multiple_steps() {
        let mut traj = GameTrajectory::new(300);
        
        for i in 0..5 {
            let state = create_test_state(i * 50, 300, 4 - (i as u8 / 2), 3);
            let action = BalatroMove::Play(CardSet::empty());
            traj.add_step(GameStep {
                state,
                action_index: 0,
                value_estimate: 0.5 + i as f32 * 0.1,
                log_prob: -1.0 - i as f32 * 0.1,
                step_reward: 0.0,
            });
        }
        
        assert_eq!(traj.len(), 5);
        assert!(!traj.is_empty());
        
        // Check value estimates are preserved
        assert!((traj.steps[0].value_estimate - 0.5).abs() < 1e-6);
        assert!((traj.steps[4].value_estimate - 0.9).abs() < 1e-6);
    }

    #[test]
    fn test_hindsight_with_resources_remaining() {
        // Create trajectory with resources remaining (hands_left, discards_left)
        let mut traj = GameTrajectory::new(300);
        let state = create_test_state(100, 300, 2, 1); // 2 hands, 1 discard left
        let action = BalatroMove::Play(CardSet::empty());
        traj.add_step(GameStep {
            state,
            action_index: 0,
            value_estimate: 0.5,
            log_prob: -1.0,
            step_reward: 0.0,
        });
        traj.final_score = 100;
        traj.terminal_reward = 0.3;

        let hindsight = create_hindsight_trajectory(&traj).unwrap();
        
        // With 2 hands + 1 discard = 3 resources, efficiency = 3/13 ≈ 0.23
        // Reward = 1.0 + 0.23 * 0.5 ≈ 1.115
        assert!(hindsight.terminal_reward > 1.0);
        assert!(hindsight.terminal_reward < 1.5);
    }
}

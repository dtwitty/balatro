//! Game-level trajectory types for reinforcement learning.
//!
//! This module defines trajectories using game concepts (BalatroState, BalatroMove)
//! rather than neural network encodings. This separation allows:
//! - Clear semantics: trajectories represent game histories, not tensor data
//! - Late encoding: convert to tensors only when needed for training

use crate::game::{BalatroMove, BalatroState};
use serde::{Deserialize, Serialize};

/// A single step in a trajectory.
///
/// Only stores state and chosen action index - CEM learns from elite filtering
/// so no value estimates or log probabilities are needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CEMStep {
    /// The game state at this decision point
    pub state: BalatroState,
    /// Index of the chosen action in the legal moves
    pub action_index: usize,
}

impl CEMStep {
    /// Get the legal moves for this step (computed from state)
    pub fn legal_moves(&self) -> Vec<BalatroMove> {
        self.state.legal_moves().collect()
    }

    /// Get the chosen action
    pub fn chosen_action(&self) -> BalatroMove {
        self.state.legal_moves().nth(self.action_index).unwrap()
    }
}

/// A complete game trajectory for CEM training.
///
/// Includes metadata needed for elite selection: hands/discards remaining,
/// and the seed used for deck shuffling (to normalize luck across trajectories).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CEMTrajectory {
    /// All steps in the trajectory (in chronological order)
    pub steps: Vec<CEMStep>,
    /// The target score for this game
    pub target_score: u16,
    /// The final score achieved
    pub final_score: u16,
    /// Number of hands remaining at game end
    pub hands_left: u8,
    /// Number of discards remaining at game end
    pub discards_left: u8,
    /// The random seed used for this game's deck shuffle
    pub seed: u64,
}

impl CEMTrajectory {
    /// Create a new empty CEM trajectory
    pub fn new(target_score: u16, seed: u64) -> Self {
        Self {
            steps: Vec::new(),
            target_score,
            final_score: 0,
            hands_left: 0,
            discards_left: 0,
            seed,
        }
    }

    /// Add a step to the trajectory
    pub fn add_step(&mut self, step: CEMStep) {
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

    /// Finalize trajectory with end-game state
    pub fn finalize(&mut self, final_score: u16, hands_left: u8, discards_left: u8) {
        self.final_score = final_score;
        self.hands_left = hands_left;
        self.discards_left = discards_left;
    }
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

    #[test]
    fn test_trajectory_new() {
        let traj = CEMTrajectory::new(300, 42);
        assert_eq!(traj.target_score, 300);
        assert_eq!(traj.seed, 42);
        assert_eq!(traj.final_score, 0);
        assert!(traj.is_empty());
    }

    #[test]
    fn test_cem_trajectory_add_step() {
        let mut traj = CEMTrajectory::new(300, 42);
        let state = create_test_state(100, 300, 4, 3);
        traj.add_step(CEMStep {
            state,
            action_index: 0,
        });
        assert_eq!(traj.len(), 1);
    }

    #[test]
    fn test_cem_trajectory_is_win() {
        let mut traj = CEMTrajectory::new(300, 42);
        traj.final_score = 350;
        assert!(traj.is_win());

        traj.final_score = 200;
        assert!(!traj.is_win());
    }

    #[test]
    fn test_cem_trajectory_finalize() {
        let mut traj = CEMTrajectory::new(300, 42);
        let state = create_test_state(100, 300, 4, 3);
        traj.add_step(CEMStep { state, action_index: 0 });
        
        traj.finalize(350, 2, 1);
        
        assert_eq!(traj.final_score, 350);
        assert_eq!(traj.hands_left, 2);
        assert_eq!(traj.discards_left, 1);
        assert!(traj.is_win());
    }

    #[test]
    fn test_cem_step_chosen_action() {
        let state = create_test_state(100, 300, 4, 3);
        let legal_moves: Vec<_> = state.legal_moves().collect();
        let step = CEMStep {
            state,
            action_index: 1,
        };
        assert_eq!(step.chosen_action(), legal_moves[1]);
    }

    #[test]
    fn test_cem_trajectory_serialization() {
        let mut traj = CEMTrajectory::new(300, 12345);
        let state = create_test_state(100, 300, 4, 3);
        traj.add_step(CEMStep { state, action_index: 0 });
        traj.finalize(350, 2, 1);

        // Serialize
        let serialized = bincode::serialize(&traj).expect("Failed to serialize");
        
        // Deserialize
        let restored: CEMTrajectory = bincode::deserialize(&serialized).expect("Failed to deserialize");
        
        assert_eq!(restored.target_score, traj.target_score);
        assert_eq!(restored.final_score, traj.final_score);
        assert_eq!(restored.seed, traj.seed);
        assert_eq!(restored.hands_left, traj.hands_left);
        assert_eq!(restored.discards_left, traj.discards_left);
        assert_eq!(restored.len(), traj.len());
    }
}

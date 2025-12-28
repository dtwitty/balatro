//! Data augmentation for trajectory data.
//!
//! This module provides:
//! - Suit permutation augmentation to increase training data diversity
//! - Hindsight experience replay generation
//!
//! Since poker hand rankings are mostly suit-agnostic, we can permute suits
//! to create equivalent training examples (6x data with reduced permutations).

#![allow(dead_code)]

use crate::low_level::SuitPermutation;
use crate::trajectory::{create_hindsight_trajectory, GameStep, GameTrajectory};

// ============================================================================
// Hindsight Experience Replay
// ============================================================================

/// Generate hindsight trajectories from failed games.
///
/// For each failed trajectory (final_score < target_score), creates a new
/// trajectory where the target is set to the achieved score, turning the
/// failure into a "success" for learning purposes.
pub fn generate_hindsight_trajectories(trajectories: &[GameTrajectory]) -> Vec<GameTrajectory> {
    trajectories
        .iter()
        .filter_map(create_hindsight_trajectory)
        .collect()
}

// ============================================================================
// Suit Permutation Augmentation
// ============================================================================

/// Augment trajectories using suit permutations.
///
/// Uses 6 representative permutations (instead of all 24) for a good
/// speed/diversity tradeoff. This exploits the fact that hand rankings
/// are mostly suit-agnostic.
pub fn augment_trajectories(trajectories: &[GameTrajectory]) -> Vec<GameTrajectory> {
    let permutations = SuitPermutation::reduced_permutations();
    let mut augmented = Vec::with_capacity(trajectories.len() * permutations.len());

    for traj in trajectories {
        for perm in &permutations {
            augmented.push(permute_game_trajectory(traj, perm));
        }
    }

    augmented
}

/// Apply a suit permutation to a game trajectory.
fn permute_game_trajectory(traj: &GameTrajectory, perm: &SuitPermutation) -> GameTrajectory {
    let mut permuted = GameTrajectory::new(traj.target_score);
    permuted.final_score = traj.final_score;
    permuted.terminal_reward = traj.terminal_reward;

    for step in &traj.steps {
        permuted.add_step(GameStep {
            state: step.state.permute_suits(perm),
            legal_moves: step
                .legal_moves
                .iter()
                .map(|m| m.permute_suits(perm))
                .collect(),
            action_index: step.action_index,
            value_estimate: step.value_estimate,
            log_prob: step.log_prob,
        });
    }

    permuted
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

    fn create_test_state(score: u16, target: u16, hands: u8, discards: u8) -> BalatroState {
        let mut hand = CardSet::empty();
        hand = hand.insert(Card::new(Suit::Spades, Rank::Ace));
        hand = hand.insert(Card::new(Suit::Hearts, Rank::King));
        hand = hand.insert(Card::new(Suit::Diamonds, Rank::Queen));

        let mut deck = CardSet::empty();
        deck = deck.insert(Card::new(Suit::Clubs, Rank::Two));
        deck = deck.insert(Card::new(Suit::Spades, Rank::Three));

        BalatroState {
            target_score: target,
            score,
            discards_left: discards,
            hands_left: hands,
            hand,
            deck,
        }
    }

    fn create_test_trajectory(score: u16, target: u16, terminal_reward: f32) -> GameTrajectory {
        let state = create_test_state(score, target, 4, 3);
        let action =
            BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));

        let mut traj = GameTrajectory::new(target);
        traj.add_step(GameStep {
            state,
            legal_moves: vec![action],
            action_index: 0,
            value_estimate: 0.5,
            log_prob: -1.0,
        });
        traj.final_score = score;
        traj.terminal_reward = terminal_reward;
        traj
    }

    #[test]
    fn test_augment_trajectories_count() {
        let traj = create_test_trajectory(300, 300, 1.0);
        let augmented = augment_trajectories(&[traj]);

        // 6 reduced permutations
        assert_eq!(augmented.len(), 6);
    }

    #[test]
    fn test_augment_multiple_trajectories() {
        let traj1 = create_test_trajectory(300, 300, 1.0);
        let traj2 = create_test_trajectory(300, 300, 1.0);

        let augmented = augment_trajectories(&[traj1, traj2]);

        // 2 * 6 = 12
        assert_eq!(augmented.len(), 12);
    }

    #[test]
    fn test_augmentation_preserves_rewards() {
        let traj = create_test_trajectory(350, 300, 1.5);
        let augmented = augment_trajectories(&[traj]);

        for aug in augmented {
            assert_eq!(aug.terminal_reward, 1.5);
            assert_eq!(aug.final_score, 350);
            assert_eq!(aug.target_score, 300);
        }
    }

    #[test]
    fn test_augmentation_preserves_step_data() {
        let state = create_test_state(100, 300, 4, 3);
        let action =
            BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));

        let mut traj = GameTrajectory::new(300);
        traj.add_step(GameStep {
            state,
            legal_moves: vec![action],
            action_index: 0,
            value_estimate: 0.7,
            log_prob: -1.2,
        });
        traj.final_score = 100;
        traj.terminal_reward = 0.5;

        let augmented = augment_trajectories(&[traj]);

        for aug in augmented {
            assert_eq!(aug.steps.len(), 1);
            assert_eq!(aug.steps[0].value_estimate, 0.7);
            assert_eq!(aug.steps[0].log_prob, -1.2);
            assert_eq!(aug.steps[0].action_index, 0);
        }
    }

    #[test]
    fn test_hindsight_generation() {
        // Winning trajectory should not generate hindsight
        let win = create_test_trajectory(300, 300, 1.0);
        let hindsight = generate_hindsight_trajectories(&[win]);
        assert!(hindsight.is_empty());

        // Losing trajectory should generate hindsight
        let loss = create_test_trajectory(150, 300, 0.5);
        let hindsight = generate_hindsight_trajectories(&[loss]);
        assert_eq!(hindsight.len(), 1);
        assert_eq!(hindsight[0].target_score, 150);
    }

    #[test]
    fn test_suit_permutation_count() {
        let perms = SuitPermutation::all_permutations();
        assert_eq!(perms.len(), 24);
    }

    #[test]
    fn test_suit_permutation_includes_identity() {
        let perms = SuitPermutation::all_permutations();
        let identity = SuitPermutation::identity();
        assert!(perms.contains(&identity));
    }
}

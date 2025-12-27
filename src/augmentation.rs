//! Data augmentation for trajectory data.
//!
//! This module provides suit permutation augmentation to increase the effective
//! training dataset size. Since poker hand rankings are suit-agnostic (except for
//! flushes), we can permute suits to create equivalent training examples.
//!
//! # Pipeline
//! ```text
//! GameTrajectory → augment_trajectories() → Vec<GameTrajectory> → encode_trajectories() → Vec<EncodedTrajectory>
//! ```

use crate::game::{BalatroMove, BalatroState};
use crate::low_level::SuitPermutation;
use crate::rl::{EncodedStep, EncodedTrajectory};
use crate::trajectory::{create_hindsight_trajectory, GameTrajectory};
use burn::prelude::*;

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
///
/// Returns game-level trajectories that must be encoded before training.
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
fn permute_game_trajectory(
    traj: &GameTrajectory,
    perm: &SuitPermutation,
) -> GameTrajectory {
    let mut permuted = GameTrajectory::new(traj.target_score);
    permuted.final_score = traj.final_score;
    permuted.terminal_reward = traj.terminal_reward;

    for step in &traj.steps {
        permuted.add_step(crate::trajectory::GameStep {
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
// Trajectory Encoding
// ============================================================================

/// Encode game trajectories into tensor-ready format for training.
///
/// This is the bridge between game-level and NN-level representations.
/// Processes in chunks to avoid excessive memory usage.
pub fn encode_trajectories<B: Backend>(
    trajectories: &[GameTrajectory],
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> Vec<EncodedTrajectory> {
    if trajectories.is_empty() {
        return Vec::new();
    }

    const CHUNK_SIZE: usize = 128;
    let mut all_encoded = Vec::with_capacity(trajectories.len());

    for chunk in trajectories.chunks(CHUNK_SIZE) {
        let encoded_chunk = encode_trajectories_chunk(chunk, card_encoder, device);
        all_encoded.extend(encoded_chunk);
    }

    all_encoded
}

/// Encode a chunk of trajectories efficiently using batch operations.
fn encode_trajectories_chunk<B: Backend>(
    trajectories: &[GameTrajectory],
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> Vec<EncodedTrajectory> {
    if trajectories.is_empty() {
        return Vec::new();
    }

    // Collect all states and actions for batch encoding
    let mut all_states: Vec<&BalatroState> = Vec::new();
    let mut all_chosen_actions: Vec<BalatroMove> = Vec::new();
    let mut all_legal_actions: Vec<&BalatroMove> = Vec::new();
    let mut legal_actions_offsets = vec![0usize];
    let mut step_map: Vec<(usize, usize)> = Vec::new(); // (traj_idx, step_idx)

    for (traj_idx, traj) in trajectories.iter().enumerate() {
        for (step_idx, step) in traj.steps.iter().enumerate() {
            all_states.push(&step.state);
            all_chosen_actions.push(step.chosen_action());
            all_legal_actions.extend(step.legal_moves.iter());
            legal_actions_offsets.push(all_legal_actions.len());
            step_map.push((traj_idx, step_idx));
        }
    }

    // Batch encode all states
    let states_tensor =
        crate::encoding::encode_states_batch(&all_states, card_encoder, device);
    let states_data = states_tensor.to_data().to_vec::<f32>().unwrap();

    // Batch encode chosen actions
    let chosen_actions_tensor =
        crate::encoding::encode_actions_tensor(&all_chosen_actions, card_encoder, device);
    let chosen_actions_data = chosen_actions_tensor.to_data().to_vec::<f32>().unwrap();

    // Batch encode all legal actions (in sub-batches if large)
    let legal_actions_vec: Vec<BalatroMove> =
        all_legal_actions.iter().map(|&m| *m).collect();
    let legal_actions_data = encode_actions_chunked(&legal_actions_vec, card_encoder, device);

    // Reconstruct encoded trajectories
    let mut encoded: Vec<EncodedTrajectory> = trajectories
        .iter()
        .map(|t| {
            let mut e = EncodedTrajectory::new();
            e.terminal_reward = t.terminal_reward;
            e.final_score = t.final_score;
            e.target_score = t.target_score;
            e
        })
        .collect();

    for (flat_idx, &(traj_idx, step_idx)) in step_map.iter().enumerate() {
        let step = &trajectories[traj_idx].steps[step_idx];

        // Extract state encoding
        let state_start = flat_idx * crate::rl::STATE_SIZE;
        let state_vec =
            states_data[state_start..state_start + crate::rl::STATE_SIZE].to_vec();

        // Extract chosen action encoding
        let action_start = flat_idx * crate::rl::ACTION_SIZE;
        let action_vec =
            chosen_actions_data[action_start..action_start + crate::rl::ACTION_SIZE].to_vec();

        // Extract all legal action encodings
        let legal_start = legal_actions_offsets[flat_idx];
        let legal_end = legal_actions_offsets[flat_idx + 1];
        let all_actions: Vec<Vec<f32>> = (legal_start..legal_end)
            .map(|i| {
                let start = i * crate::rl::ACTION_SIZE;
                legal_actions_data[start..start + crate::rl::ACTION_SIZE].to_vec()
            })
            .collect();

        encoded[traj_idx].add_step(EncodedStep {
            state: state_vec,
            action: action_vec,
            value: step.value_estimate,
            log_prob: step.log_prob,
            all_actions,
            action_index: step.action_index,
        });
    }

    encoded
}

/// Encode actions in chunks to avoid memory issues with large batches.
fn encode_actions_chunked<B: Backend>(
    actions: &[BalatroMove],
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> Vec<f32> {
    const SUB_BATCH_SIZE: usize = 5000;

    if actions.len() <= SUB_BATCH_SIZE {
        let tensor = crate::encoding::encode_actions_tensor(actions, card_encoder, device);
        return tensor.to_data().to_vec::<f32>().unwrap();
    }

    let mut result = Vec::with_capacity(actions.len() * crate::rl::ACTION_SIZE);
    for chunk in actions.chunks(SUB_BATCH_SIZE) {
        let tensor = crate::encoding::encode_actions_tensor(chunk, card_encoder, device);
        result.extend(tensor.to_data().to_vec::<f32>().unwrap());
    }
    result
}


// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::embedding::CardEncoderConfig;
    use crate::low_level::CardSet;
    use crate::trajectory::GameStep;

    type TestBackend = burn::backend::NdArray;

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

    fn create_test_game_trajectory(
        score: u16,
        target: u16,
        terminal_reward: f32,
    ) -> GameTrajectory {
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
        let traj = create_test_game_trajectory(300, 300, 1.0);
        let augmented = augment_trajectories(&[traj]);

        // 6 reduced permutations
        assert_eq!(augmented.len(), 6);
    }

    #[test]
    fn test_augment_multiple_trajectories() {
        let traj1 = create_test_game_trajectory(300, 300, 1.0);
        let traj2 = create_test_game_trajectory(300, 300, 1.0);

        let augmented = augment_trajectories(&[traj1, traj2]);

        // 2 * 6 = 12
        assert_eq!(augmented.len(), 12);
    }

    #[test]
    fn test_augmentation_preserves_rewards() {
        let traj = create_test_game_trajectory(350, 300, 1.5);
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
        let win = create_test_game_trajectory(300, 300, 1.0);
        let hindsight = generate_hindsight_trajectories(&[win]);
        assert!(hindsight.is_empty());

        // Losing trajectory should generate hindsight
        let loss = create_test_game_trajectory(150, 300, 0.5);
        let hindsight = generate_hindsight_trajectories(&[loss]);
        assert_eq!(hindsight.len(), 1);
        assert_eq!(hindsight[0].target_score, 150);
    }

    #[test]
    fn test_encode_trajectories() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);

        let traj = create_test_game_trajectory(100, 300, 1.0);
        let encoded = encode_trajectories(&[traj], &encoder, &device);

        assert_eq!(encoded.len(), 1);
        assert_eq!(encoded[0].steps.len(), 1);
        assert_eq!(encoded[0].terminal_reward, 1.0);
        assert_eq!(encoded[0].final_score, 100);
        assert_eq!(encoded[0].target_score, 300);
        assert_eq!(encoded[0].steps[0].value, 0.5);
        assert_eq!(encoded[0].steps[0].log_prob, -1.0);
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

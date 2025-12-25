use crate::low_level::SuitPermutation;
use crate::rl;
use crate::game::{BalatroState, BalatroMove};
use burn::prelude::*;

/// Storage for game state and action data needed for augmentation
/// Since we use embeddings now, we need to store the actual game objects
/// and re-encode them after permutation
#[derive(Clone)]
pub struct TrajectoryWithGameData {
    pub states: Vec<BalatroState>,
    pub actions: Vec<BalatroMove>,
    pub all_actions_per_step: Vec<Vec<BalatroMove>>,
    pub values: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub action_indices: Vec<usize>,
    pub terminal_reward: f32,
    pub final_score: u16,
    pub target_score: u16,
}

impl TrajectoryWithGameData {
    /// Create a hindsight version where we pretend the goal was the achieved score
    /// Only useful for failed trajectories - treats them as successes for a lower goal
    pub fn create_hindsight(&self) -> Option<Self> {
        // Only create hindsight for failures
        if self.final_score >= self.target_score {
            return None;
        }
        
        // Don't create hindsight if we scored 0
        if self.final_score == 0 {
            return None;
        }
        
        // Create hindsight with adjusted target score
        let mut hindsight = self.clone();
        hindsight.target_score = self.final_score;
        
        // Update states to reflect new target (adjust score_ratio in each state)
        for state in &mut hindsight.states {
            // Create new state with adjusted target_score
            let mut adjusted_state = state.clone();
            adjusted_state.target_score = self.final_score;
            *state = adjusted_state;
        }
        
        // Recompute terminal reward as if we won
        let hands_left = if let Some(last_state) = hindsight.states.last() {
            last_state.hands_left
        } else {
            0
        };
        let discards_left = if let Some(last_state) = hindsight.states.last() {
            last_state.discards_left
        } else {
            0
        };
        
        let resource_efficiency = (hands_left as f32 + discards_left as f32) / 13.0;
        hindsight.terminal_reward = 1.0 + resource_efficiency * 0.5;
        
        Some(hindsight)
    }
}

/// Augment trajectories using suit permutations to improve sample efficiency
/// Uses 6 representative permutations instead of all 24 for better speed/diversity tradeoff
/// 
/// This function returns TrajectoryWithGameData which must be re-encoded by the caller
/// using their CardEncoder instance
pub fn augment_trajectories_with_game_data(
    trajectories: &[TrajectoryWithGameData]
) -> Vec<TrajectoryWithGameData> {
    let permutations = SuitPermutation::reduced_permutations();
    let mut augmented = Vec::with_capacity(trajectories.len() * permutations.len());
    
    for traj in trajectories {
        for perm in &permutations {
            augmented.push(permute_trajectory(traj, perm));
        }
    }
    
    augmented
}

/// Apply a suit permutation to an entire trajectory
fn permute_trajectory(traj: &TrajectoryWithGameData, perm: &SuitPermutation) -> TrajectoryWithGameData {
    TrajectoryWithGameData {
        states: traj.states.iter().map(|s| s.permute_suits(perm)).collect(),
        actions: traj.actions.iter().map(|a| a.permute_suits(perm)).collect(),
        all_actions_per_step: traj.all_actions_per_step.iter()
            .map(|actions| actions.iter().map(|a| a.permute_suits(perm)).collect())
            .collect(),
        values: traj.values.clone(),
        log_probs: traj.log_probs.clone(),
        action_indices: traj.action_indices.clone(),
        terminal_reward: traj.terminal_reward,
        final_score: traj.final_score,
        target_score: traj.target_score,
    }
}

/// Convert TrajectoryWithGameData to rl::Trajectory by encoding with CardEncoder
/// Batched encoding with chunking to avoid excessive memory usage
/// Processes trajectories in chunks of ~100-200 for optimal throughput
pub fn encode_trajectories_batch<B: Backend>(
    traj_data_list: &[TrajectoryWithGameData],
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> Vec<rl::Trajectory> {
    if traj_data_list.is_empty() {
        return Vec::new();
    }
    
    // Process in chunks to avoid excessive memory usage
    const CHUNK_SIZE: usize = 128;
    let total = traj_data_list.len();
    let mut all_trajectories = Vec::with_capacity(total);
    
    for chunk in traj_data_list.chunks(CHUNK_SIZE) {
        let chunk_result = encode_trajectories_batch_inner(chunk, card_encoder, device);
        all_trajectories.extend(chunk_result);
    }
    
    all_trajectories
}

/// Inner batch encoding function - processes a single chunk
fn encode_trajectories_batch_inner<B: Backend>(
    traj_data_list: &[TrajectoryWithGameData],
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> Vec<rl::Trajectory> {
    if traj_data_list.is_empty() {
        return Vec::new();
    }
    
    // Collect all states and actions across all trajectories
    let mut all_states = Vec::new();
    let mut all_chosen_actions = Vec::new();
    let mut all_legal_actions_lists = Vec::new();
    let mut state_trajectory_map = Vec::new(); // (traj_idx, step_idx)
    
    for (traj_idx, traj_data) in traj_data_list.iter().enumerate() {
        for step_idx in 0..traj_data.states.len() {
            all_states.push(&traj_data.states[step_idx]);
            all_chosen_actions.push(traj_data.actions[step_idx]);
            all_legal_actions_lists.push(&traj_data.all_actions_per_step[step_idx]);
            state_trajectory_map.push((traj_idx, step_idx));
        }
    }
    
    // Batch encode all states at once
    let all_states_tensor = crate::encoding_fast::encode_states_batch(
        &all_states,
        card_encoder,
        device,
    );
    let all_states_data = all_states_tensor.to_data().to_vec::<f32>().unwrap();
    
    // Batch encode all chosen actions at once
    let all_chosen_actions_tensor = crate::encoding_fast::encode_actions_tensor(
        &all_chosen_actions,
        card_encoder,
        device,
    );
    let all_chosen_actions_data = all_chosen_actions_tensor.to_data().to_vec::<f32>().unwrap();
    
    // Batch encode all legal actions
    let mut all_legal_actions_flat = Vec::new();
    let mut legal_actions_offsets = vec![0];
    for legal_actions in &all_legal_actions_lists {
        all_legal_actions_flat.extend(legal_actions.iter());
        legal_actions_offsets.push(all_legal_actions_flat.len());
    }
    
    // For large action sets, encode in sub-batches to avoid MPS memory issues
    let all_legal_actions_data = if all_legal_actions_flat.len() > 5000 {
        let mut result = Vec::new();
        for sub_chunk in all_legal_actions_flat.chunks(5000) {
            let tensor = crate::encoding_fast::encode_actions_tensor(sub_chunk, card_encoder, device);
            result.extend(tensor.to_data().to_vec::<f32>().unwrap());
        }
        result
    } else {
        let tensor = crate::encoding_fast::encode_actions_tensor(&all_legal_actions_flat, card_encoder, device);
        tensor.to_data().to_vec::<f32>().unwrap()
    };
    
    // Now reconstruct individual trajectories from the batched data
    let mut trajectories: Vec<rl::Trajectory> = traj_data_list.iter()
        .map(|td| {
            let mut traj = rl::Trajectory::new();
            traj.terminal_reward = td.terminal_reward;
            traj.final_score = td.final_score;
            traj.target_score = td.target_score;
            traj
        })
        .collect();
    
    for (flat_idx, &(traj_idx, step_idx)) in state_trajectory_map.iter().enumerate() {
        let traj_data = &traj_data_list[traj_idx];
        
        // Extract state encoding (keep as f32)
        let state_start = flat_idx * crate::rl::STATE_SIZE;
        let state_encoding: Vec<f32> = all_states_data[state_start..state_start + crate::rl::STATE_SIZE].to_vec();
        
        // Extract chosen action encoding (keep as f32)
        let action_start = flat_idx * crate::rl::ACTION_SIZE;
        let action_encoding: Vec<f32> = all_chosen_actions_data[action_start..action_start + crate::rl::ACTION_SIZE].to_vec();
        
        // Extract all legal actions for this step (keep as f32)
        let legal_start_idx = legal_actions_offsets[flat_idx];
        let legal_end_idx = legal_actions_offsets[flat_idx + 1];
        let num_legal_actions = legal_end_idx - legal_start_idx;
        
        let all_actions_encoded: Vec<Vec<f32>> = (0..num_legal_actions)
            .map(|i| {
                let global_action_idx = legal_start_idx + i;
                let data_start = global_action_idx * crate::rl::ACTION_SIZE;
                all_legal_actions_data[data_start..data_start + crate::rl::ACTION_SIZE].to_vec()
            })
            .collect();
        
        trajectories[traj_idx].add_step(rl::Step {
            state: state_encoding,
            action: action_encoding,
            value: traj_data.values[step_idx],
            log_prob: traj_data.log_probs[step_idx],
            all_actions: all_actions_encoded,
            action_index: traj_data.action_indices[step_idx],
        });
    }
    
    trajectories
}

/// Single trajectory encoding (legacy, kept for compatibility)
/// Uses fast tensor-based encoding for performance
pub fn encode_trajectory_with_game_data<B: Backend>(
    traj_data: &TrajectoryWithGameData,
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> rl::Trajectory {
    encode_trajectories_batch(&[traj_data.clone()], card_encoder, device).into_iter().next().unwrap()
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    use crate::low_level::CardSet;
    use crate::embedding::CardEncoderConfig;
    type TestBackend = burn::backend::NdArray<f32>;
    
    fn create_test_state(score: u16, target: u16, hands: u8, discards: u8) -> BalatroState {
        use crate::card::{Rank, Suit};
        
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

    #[test]
    fn test_augment_trajectories_count() {
        let state = create_test_state(300, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Spades, Ace)));
        
        let traj = TrajectoryWithGameData {
            states: vec![state],
            actions: vec![action],
            all_actions_per_step: vec![vec![action]],
            values: vec![0.5],
            log_probs: vec![-1.0],
            action_indices: vec![0],
            terminal_reward: 1.0,
            final_score: 300,
            target_score: 300,
        };
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories_with_game_data(&trajectories);
        
        // 6 reduced permutations per trajectory
        assert_eq!(augmented.len(), 6);
    }

    #[test]
    fn test_augment_multiple_trajectories() {
        let state = create_test_state(300, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Spades, Ace)));
        
        let traj1 = TrajectoryWithGameData {
            states: vec![state],
            actions: vec![action],
            all_actions_per_step: vec![vec![action]],
            values: vec![0.5],
            log_probs: vec![-1.0],
            action_indices: vec![0],
            terminal_reward: 1.0,
            final_score: 300,
            target_score: 300,
        };
        
        let traj2 = traj1.clone();
        
        let trajectories = vec![traj1, traj2];
        let augmented = augment_trajectories_with_game_data(&trajectories);
        
        // 2 trajectories * 6 permutations = 12
        assert_eq!(augmented.len(), 12);
    }

    #[test]
    fn test_augmentation_preserves_terminal_reward() {
        let state = create_test_state(350, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Spades, Ace)));
        
        let traj = TrajectoryWithGameData {
            states: vec![state],
            actions: vec![action],
            all_actions_per_step: vec![vec![action]],
            values: vec![0.5],
            log_probs: vec![-1.0],
            action_indices: vec![0],
            terminal_reward: 1.5,
            final_score: 350,
            target_score: 300,
        };
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories_with_game_data(&trajectories);
        
        for aug_traj in augmented {
            assert_eq!(aug_traj.terminal_reward, 1.5);
            assert_eq!(aug_traj.final_score, 350);
            assert_eq!(aug_traj.target_score, 300);
        }
    }

    #[test]
    fn test_augmentation_preserves_step_values() {
        let state = create_test_state(100, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Spades, Ace)));
        
        let traj = TrajectoryWithGameData {
            states: vec![state],
            actions: vec![action],
            all_actions_per_step: vec![vec![action]],
            values: vec![0.7],
            log_probs: vec![-1.2],
            action_indices: vec![0],
            terminal_reward: 1.0,
            final_score: 100,
            target_score: 300,
        };
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories_with_game_data(&trajectories);
        
        for aug_traj in augmented {
            assert_eq!(aug_traj.states.len(), 1);
            assert_eq!(aug_traj.values[0], 0.7);
            assert_eq!(aug_traj.log_probs[0], -1.2);
            assert_eq!(aug_traj.action_indices[0], 0);
        }
    }


    #[test]
    fn test_suit_permutation_all_24_exist() {
        let perms = SuitPermutation::all_permutations();
        assert_eq!(perms.len(), 24);
    }

    #[test]
    fn test_suit_permutation_includes_identity() {
        let perms = SuitPermutation::all_permutations();
        let identity = SuitPermutation::identity();
        
        assert!(perms.contains(&identity));
    }

    #[test]
    fn test_encode_trajectory_with_game_data() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let state = create_test_state(100, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Spades, Ace)));
        
        let traj_data = TrajectoryWithGameData {
            states: vec![state],
            actions: vec![action],
            all_actions_per_step: vec![vec![action]],
            values: vec![0.5],
            log_probs: vec![-1.0],
            action_indices: vec![0],
            terminal_reward: 1.0,
            final_score: 100,
            target_score: 300,
        };
        
        let encoded = encode_trajectory_with_game_data(&traj_data, &encoder, &device);
        
        assert_eq!(encoded.steps.len(), 1);
        assert_eq!(encoded.terminal_reward, 1.0);
        assert_eq!(encoded.final_score, 100);
        assert_eq!(encoded.target_score, 300);
        assert_eq!(encoded.steps[0].value, 0.5);
        assert_eq!(encoded.steps[0].log_prob, -1.0);
    }
}

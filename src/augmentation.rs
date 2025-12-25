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
    pub values: Vec<f64>,
    pub log_probs: Vec<f64>,
    pub action_indices: Vec<usize>,
    pub terminal_reward: f64,
    pub final_score: u16,
    pub target_score: u16,
}

/// Augment trajectories by applying all 24 suit permutations
/// With the new embedding-based encoding, we need to permute at the game state level
/// and then re-encode using the CardEncoder
/// 
/// This function returns TrajectoryWithGameData which must be re-encoded by the caller
/// using their CardEncoder instance
pub fn augment_trajectories_with_game_data(
    trajectories: &[TrajectoryWithGameData]
) -> Vec<TrajectoryWithGameData> {
    let mut augmented = Vec::with_capacity(trajectories.len() * 24);
    let permutations = SuitPermutation::all_permutations();
    
    for traj in trajectories {
        for perm in &permutations {
            let mut new_traj = TrajectoryWithGameData {
                states: Vec::with_capacity(traj.states.len()),
                actions: Vec::with_capacity(traj.actions.len()),
                all_actions_per_step: Vec::with_capacity(traj.all_actions_per_step.len()),
                values: traj.values.clone(),
                log_probs: traj.log_probs.clone(),
                action_indices: traj.action_indices.clone(),
                terminal_reward: traj.terminal_reward,
                final_score: traj.final_score,
                target_score: traj.target_score,
            };
            
            // Permute all game states
            for state in &traj.states {
                new_traj.states.push(state.permute_suits(perm));
            }
            
            // Permute all actions
            for action in &traj.actions {
                new_traj.actions.push(action.permute_suits(perm));
            }
            
            // Permute all action sets
            for action_set in &traj.all_actions_per_step {
                let permuted_set: Vec<BalatroMove> = action_set
                    .iter()
                    .map(|a| a.permute_suits(perm))
                    .collect();
                new_traj.all_actions_per_step.push(permuted_set);
            }
            
            augmented.push(new_traj);
        }
    }
    
    augmented
}

/// Convert TrajectoryWithGameData to rl::Trajectory by encoding with CardEncoder
/// Uses fast tensor-based encoding for performance
pub fn encode_trajectory_with_game_data<B: Backend>(
    traj_data: &TrajectoryWithGameData,
    card_encoder: &crate::embedding::CardEncoder<B>,
    device: &B::Device,
) -> rl::Trajectory {
    let mut trajectory = rl::Trajectory::new();
    trajectory.terminal_reward = traj_data.terminal_reward;
    trajectory.final_score = traj_data.final_score;
    trajectory.target_score = traj_data.target_score;
    
    for i in 0..traj_data.states.len() {
        // Use fast tensor-based encoding (same as collection.rs)
        let state_tensor = crate::encoding_fast::encode_state_tensor(&traj_data.states[i], card_encoder, device);
        let state_encoding: Vec<f64> = state_tensor.to_data().to_vec::<f32>().unwrap()
            .iter().map(|&x| x as f64).collect();
        
        let action_tensor = crate::encoding_fast::encode_actions_tensor(&[traj_data.actions[i]], card_encoder, device);
        let action_data = action_tensor.to_data().to_vec::<f32>().unwrap();
        let action_encoding: Vec<f64> = action_data[..crate::rl::ACTION_SIZE].iter().map(|&x| x as f64).collect();
        
        // Batch encode all actions for this step
        let all_actions_tensor = crate::encoding_fast::encode_actions_tensor(&traj_data.all_actions_per_step[i], card_encoder, device);
        let all_actions_data = all_actions_tensor.to_data().to_vec::<f32>().unwrap();
        let num_actions = traj_data.all_actions_per_step[i].len();
        let all_actions_encoded: Vec<Vec<f64>> = (0..num_actions)
            .map(|j| {
                let start = j * crate::rl::ACTION_SIZE;
                all_actions_data[start..start + crate::rl::ACTION_SIZE].iter().map(|&x| x as f64).collect()
            })
            .collect();
        
        trajectory.add_step(rl::Step {
            state: state_encoding,
            action: action_encoding,
            value: traj_data.values[i],
            log_prob: traj_data.log_probs[i],
            all_actions: all_actions_encoded,
            action_index: traj_data.action_indices[i],
        });
    }
    
    trajectory
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    use crate::low_level::CardSet;
    use crate::embedding::CardEncoderConfig;
    use burn::backend::LibTorch;
    
    type TestBackend = LibTorch;
    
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
        
        assert_eq!(augmented.len(), 24);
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
        
        assert_eq!(augmented.len(), 48);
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

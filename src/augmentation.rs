use crate::low_level::SuitPermutation;
use crate::rl;

/// Augment trajectories by applying all 24 suit permutations to the raw game states/moves
/// Returns 24x the original trajectories
pub fn augment_trajectories(trajectories: &[rl::Trajectory]) -> Vec<rl::Trajectory> {
    let mut augmented = Vec::with_capacity(trajectories.len() * 24);
    let permutations = SuitPermutation::all_permutations();
    
    for traj in trajectories {
        for perm in &permutations {
            // For each step, we need to reconstruct the state and actions from encodings
            // by applying the permutation and re-encoding
            let mut new_traj = rl::Trajectory::new();
            new_traj.terminal_reward = traj.terminal_reward;
            new_traj.final_score = traj.final_score;
            new_traj.target_score = traj.target_score;
            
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::game::{BalatroState, BalatroMove};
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

    #[test]
    fn test_augment_trajectories_count() {
        let mut traj = rl::Trajectory::new();
        traj.terminal_reward = 1.0;
        traj.final_score = 300;
        traj.target_score = 300;
        
        let state = create_test_state(300, 300, 4, 3);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));
        
        traj.add_step(rl::Step {
            state: state.encode(),
            action: action.encode(),
            value: 0.5,
            log_prob: -1.0,
            all_actions: vec![action.encode()],
            action_index: 0,
        });
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories(&trajectories);
        
        assert_eq!(augmented.len(), 24);
    }

    #[test]
    fn test_augment_multiple_trajectories() {
        let mut traj1 = rl::Trajectory::new();
        traj1.terminal_reward = 1.0;
        
        let mut traj2 = rl::Trajectory::new();
        traj2.terminal_reward = 0.5;
        
        let trajectories = vec![traj1, traj2];
        let augmented = augment_trajectories(&trajectories);
        
        assert_eq!(augmented.len(), 48);
    }

    #[test]
    fn test_augmentation_preserves_terminal_reward() {
        let mut traj = rl::Trajectory::new();
        traj.terminal_reward = 1.5;
        traj.final_score = 350;
        traj.target_score = 300;
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories(&trajectories);
        
        for aug_traj in augmented {
            assert_eq!(aug_traj.terminal_reward, 1.5);
            assert_eq!(aug_traj.final_score, 350);
            assert_eq!(aug_traj.target_score, 300);
        }
    }

    #[test]
    fn test_augmentation_preserves_step_values() {
        let mut traj = rl::Trajectory::new();
        traj.terminal_reward = 1.0;
        
        let state = create_test_state(100, 300, 4, 3);
        traj.add_step(rl::Step {
            state: state.encode(),
            action: vec![0.5; rl::ACTION_SIZE],
            value: 0.7,
            log_prob: -1.2,
            all_actions: vec![vec![0.5; rl::ACTION_SIZE]],
            action_index: 0,
        });
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories(&trajectories);
        
        for aug_traj in augmented {
            assert_eq!(aug_traj.steps.len(), 1);
            assert_eq!(aug_traj.steps[0].value, 0.7);
            assert_eq!(aug_traj.steps[0].log_prob, -1.2);
            assert_eq!(aug_traj.steps[0].action_index, 0);
        }
    }

    #[test]
    fn test_permute_state_encoding_preserves_non_card_features() {
        let state = create_test_state(150, 300, 4, 2);
        let encoding = state.encode();
        
        let perm = SuitPermutation::identity();
        let permuted = permute_state_encoding(&encoding, &perm);
        
        assert_eq!(permuted[0], encoding[0]);
        assert_eq!(permuted[1], encoding[1]);
        assert_eq!(permuted[2], encoding[2]);
    }

    #[test]
    fn test_permute_action_encoding_preserves_move_type_and_score() {
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));
        let encoding = action.encode();
        
        let perm = SuitPermutation::identity();
        let permuted = permute_action_encoding(&encoding, &perm);
        
        assert_eq!(permuted[0], encoding[0]);
        assert_eq!(permuted[1], encoding[1]);
    }

    #[test]
    fn test_permute_card_bits_identity() {
        let mut bits = vec![0.0; 52];
        bits[0] = 1.0;
        bits[13] = 1.0;
        
        let perm = SuitPermutation::identity();
        let permuted = permute_card_bits(&bits, &perm);
        
        assert_eq!(bits, permuted);
    }

    #[test]
    fn test_permute_card_bits_swaps_suits() {
        let perm = SuitPermutation::new(Suit::Hearts, Suit::Clubs, Suit::Spades, Suit::Diamonds);
        
        let mut bits = vec![0.0; 52];
        bits[12 * 4 + 0] = 1.0;
        
        let permuted = permute_card_bits(&bits, &perm);
        
        assert_eq!(permuted[12 * 4 + 2], 1.0);
        assert_eq!(permuted[12 * 4 + 0], 0.0);
    }

    #[test]
    fn test_permute_card_bits_preserves_count() {
        let mut bits = vec![0.0; 52];
        bits[0] = 1.0;
        bits[5] = 1.0;
        bits[10] = 1.0;
        
        let perm = SuitPermutation::new(Suit::Diamonds, Suit::Hearts, Suit::Clubs, Suit::Spades);
        let permuted = permute_card_bits(&bits, &perm);
        
        let original_count: usize = bits.iter().filter(|&&x| x > 0.5).count();
        let permuted_count: usize = permuted.iter().filter(|&&x| x > 0.5).count();
        
        assert_eq!(original_count, permuted_count);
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
    fn test_augmentation_with_multiple_steps() {
        let mut traj = rl::Trajectory::new();
        traj.terminal_reward = 1.0;
        
        let state1 = create_test_state(50, 300, 4, 3);
        let state2 = create_test_state(100, 300, 3, 3);
        let state3 = create_test_state(150, 300, 2, 2);
        
        traj.add_step(rl::Step {
            state: state1.encode(),
            action: vec![0.0; rl::ACTION_SIZE],
            value: 0.3,
            log_prob: -1.0,
            all_actions: vec![vec![0.0; rl::ACTION_SIZE]],
            action_index: 0,
        });
        
        traj.add_step(rl::Step {
            state: state2.encode(),
            action: vec![0.0; rl::ACTION_SIZE],
            value: 0.5,
            log_prob: -1.1,
            all_actions: vec![vec![0.0; rl::ACTION_SIZE]],
            action_index: 0,
        });
        
        traj.add_step(rl::Step {
            state: state3.encode(),
            action: vec![0.0; rl::ACTION_SIZE],
            value: 0.7,
            log_prob: -1.2,
            all_actions: vec![vec![0.0; rl::ACTION_SIZE]],
            action_index: 0,
        });
        
        let trajectories = vec![traj];
        let augmented = augment_trajectories(&trajectories);
        
        assert_eq!(augmented.len(), 24);
        
        for aug_traj in augmented {
            assert_eq!(aug_traj.steps.len(), 3);
            
            for step in &aug_traj.steps {
                assert!(step.state[1] > 0.0);
                assert!(step.state[2] > 0.0);
            }
        }
    }
}

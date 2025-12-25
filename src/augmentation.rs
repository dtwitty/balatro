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

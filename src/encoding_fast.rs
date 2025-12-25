use burn::prelude::*;
use burn::tensor::Tensor;
use crate::game::{BalatroState, BalatroMove};
use crate::embedding::CardEncoder;

/// Fast state encoding that returns tensors directly (no Vec conversion)
/// Returns tensor of shape [1, STATE_SIZE]
pub fn encode_state_tensor<B: Backend>(
    state: &BalatroState,
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    // Get scalar features [3]
    let scalars = state.encode_scalars();
    let scalar_tensor = Tensor::<B, 1>::from_floats(scalars.as_slice(), device);
    
    // Use batch encoding even for single cardsets (much faster than per-card loops)
    let hand_tensor = encoder.encode_cardset_batch(&[state.hand().clone()], device);
    let deck_tensor = encoder.encode_cardset_batch(&[state.deck().clone()], device);
    
    // Concatenate: [scalars(3), hand(4), deck(4)] = [1, 11]
    Tensor::cat(vec![
        scalar_tensor.unsqueeze(),
        hand_tensor,
        deck_tensor,
    ], 1)
}

/// Batch encode multiple states efficiently
/// Returns tensor of shape [batch_size, STATE_SIZE]
pub fn encode_states_batch<B: Backend>(
    states: &[&BalatroState],
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let batch_size = states.len();
    
    // Collect all scalar features
    let mut all_scalars = Vec::with_capacity(batch_size * 3);
    for state in states {
        all_scalars.extend(state.encode_scalars());
    }
    let scalar_tensor = Tensor::<B, 1>::from_floats(all_scalars.as_slice(), device)
        .reshape([batch_size, 3]);
    
    // Batch encode all hands
    let hands: Vec<crate::low_level::CardSet> = states.iter()
        .map(|s| s.hand().clone())
        .collect();
    let hand_tensor = encoder.encode_cardset_batch(&hands, device);
    
    // Batch encode all decks
    let decks: Vec<crate::low_level::CardSet> = states.iter()
        .map(|s| s.deck().clone())
        .collect();
    let deck_tensor = encoder.encode_cardset_batch(&decks, device);
    
    // Concatenate: [scalars(3), hand(4), deck(4)] = [batch_size, 11]
    Tensor::cat(vec![scalar_tensor, hand_tensor, deck_tensor], 1)
}

/// Fast batch action encoding that returns tensors directly
/// Returns tensor of shape [batch_size, ACTION_SIZE]
pub fn encode_actions_tensor<B: Backend>(
    actions: &[BalatroMove],
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let batch_size = actions.len();
    
    // Extract move types
    let move_types: Vec<f64> = actions.iter()
        .map(|m| m.move_type_encoding())
        .collect();
    let move_type_tensor = Tensor::<B, 1>::from_floats(move_types.as_slice(), device)
        .reshape([batch_size, 1]);
    
    // Batch encode all card sets [batch_size, 4]
    let cardsets: Vec<crate::low_level::CardSet> = actions.iter()
        .map(|m| m.cardset())
        .collect();
    let cardset_tensor = encoder.encode_cardset_batch(&cardsets, device);
    
    // Concatenate: [move_type(1), cardset(4)] = [batch_size, 5]
    Tensor::cat(vec![move_type_tensor, cardset_tensor], 1)
}

/// Replicate state tensor for batch processing with multiple actions
pub fn replicate_state_for_batch<B: Backend>(
    state_tensor: Tensor<B, 2>,  // [1, STATE_SIZE]
    batch_size: usize,
) -> Tensor<B, 2> {
    // Repeat the state tensor batch_size times
    state_tensor.repeat_dim(0, batch_size)
}

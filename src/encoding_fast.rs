use burn::prelude::*;
use burn::tensor::Tensor;
use crate::game::{BalatroState, BalatroMove};
use crate::embedding::CardEncoder;
use crate::rl;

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
    
    // Encode hand [1, 24]
    let hand_tensor = encoder.encode_cardset(state.hand(), device);
    
    // Encode deck [1, 24]
    let deck_tensor = encoder.encode_cardset(state.deck(), device);
    
    // Concatenate: [scalars(3), hand(24), deck(24)] = [1, 51]
    Tensor::cat(vec![
        scalar_tensor.unsqueeze(),
        hand_tensor,
        deck_tensor,
    ], 1)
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
    
    // Batch encode all card sets [batch_size, 24]
    let cardsets: Vec<crate::low_level::CardSet> = actions.iter()
        .map(|m| m.cardset())
        .collect();
    let cardset_tensor = encoder.encode_cardset_batch(&cardsets, device);
    
    // Concatenate: [move_type(1), cardset(24)] = [batch_size, 25]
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

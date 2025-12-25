use burn::prelude::*;
use burn::tensor::Tensor;
use crate::game::{BalatroState, BalatroMove};
use crate::embedding::CardEncoder;
use crate::rl;

/// Encode a BalatroState into a full state vector using CardEncoder
/// Returns: [score_ratio, hands_left, discards_left, hand_embedding(32), deck_embedding(32)]
#[allow(dead_code)]
pub fn encode_state<B: Backend>(
    state: &BalatroState,
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Vec<f64> {
    let mut encoding = state.encode_scalars();
    
    // Encode hand using DeepSets
    let hand_tensor = encoder.encode_cardset(state.hand(), device);
    let hand_data = hand_tensor.to_data().to_vec::<f32>().unwrap();
    encoding.extend(hand_data.iter().map(|&x| x as f64));
    
    // Encode deck using DeepSets
    let deck_tensor = encoder.encode_cardset(state.deck(), device);
    let deck_data = deck_tensor.to_data().to_vec::<f32>().unwrap();
    encoding.extend(deck_data.iter().map(|&x| x as f64));
    
    encoding
}

/// Encode a BalatroMove into a full action vector using CardEncoder
/// Returns: [move_type, hand_embedding(32)]
/// Note: Hand score feature removed - model must learn evaluation
#[allow(dead_code)]
pub fn encode_action<B: Backend>(
    action: &BalatroMove,
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Vec<f64> {
    let mut encoding = action.encode(); // Just move_type
    
    // Encode the card set in the action
    let cardset_tensor = encoder.encode_cardset(action.cardset(), device);
    let cardset_data = cardset_tensor.to_data().to_vec::<f32>().unwrap();
    encoding.extend(cardset_data.iter().map(|&x| x as f64));
    
    encoding
}

/// Encode a batch of states efficiently
#[allow(dead_code)]
pub fn encode_state_batch<B: Backend>(
    states: &[BalatroState],
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let batch_size = states.len();
    let mut all_features = Vec::with_capacity(batch_size * rl::STATE_SIZE);
    
    for state in states {
        let encoding = encode_state(state, encoder, device);
        all_features.extend(encoding);
    }
    
    Tensor::<B, 1>::from_floats(all_features.as_slice(), device)
        .reshape([batch_size, rl::STATE_SIZE])
}

/// Encode a batch of actions efficiently
#[allow(dead_code)]
pub fn encode_action_batch<B: Backend>(
    actions: &[BalatroMove],
    encoder: &CardEncoder<B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let batch_size = actions.len();
    let mut all_features = Vec::with_capacity(batch_size * rl::ACTION_SIZE);
    
    for action in actions {
        let encoding = encode_action(action, encoder, device);
        all_features.extend(encoding);
    }
    
    Tensor::<B, 1>::from_floats(all_features.as_slice(), device)
        .reshape([batch_size, rl::ACTION_SIZE])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    use crate::low_level::CardSet;
    use crate::embedding::CardEncoderConfig;
    use burn::backend::LibTorch;
    
    type TestBackend = LibTorch;
    
    fn create_test_state() -> BalatroState {
        let mut hand = CardSet::empty();
        hand = hand.insert(Card::new(Spades, Ace));
        hand = hand.insert(Card::new(Hearts, King));
        
        let mut deck = CardSet::empty();
        deck = deck.insert(Card::new(Diamonds, Queen));
        deck = deck.insert(Card::new(Clubs, Jack));
        
        BalatroState {
            target_score: 300,
            score: 150,
            discards_left: 3,
            hands_left: 5,
            hand,
            deck,
        }
    }
    
    #[test]
    fn test_encode_state_size() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let state = create_test_state();
        let encoding = encode_state(&state, &encoder, &device);
        
        assert_eq!(encoding.len(), rl::STATE_SIZE);
    }
    
    #[test]
    fn test_encode_state_scalars() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let state = create_test_state();
        let encoding = encode_state(&state, &encoder, &device);
        
        // Check scalar features are correct
        assert!((encoding[0] - 0.5).abs() < 1e-6, "Score ratio should be 150/300 = 0.5");
        assert!((encoding[1] - 0.5).abs() < 1e-6, "Hands left should be 5/10 = 0.5");
        assert!((encoding[2] - 0.3).abs() < 1e-6, "Discards left should be 3/10 = 0.3");
    }
    
    #[test]
    fn test_encode_action_size() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let hand = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, King));
        let action = BalatroMove::Play(hand);
        
        let encoding = encode_action(&action, &encoder, &device);
        
        assert_eq!(encoding.len(), rl::ACTION_SIZE);
    }
    
    #[test]
    fn test_encode_action_move_type() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let hand = CardSet::empty().insert(Card::new(Spades, Ace));
        
        let play_action = BalatroMove::Play(hand);
        let play_encoding = encode_action(&play_action, &encoder, &device);
        assert_eq!(play_encoding[0], 1.0, "Play action should have move_type=1.0");
        
        let discard_action = BalatroMove::Discard(hand);
        let discard_encoding = encode_action(&discard_action, &encoder, &device);
        assert_eq!(discard_encoding[0], 0.0, "Discard action should have move_type=0.0");
    }
    
    #[test]
    fn test_no_hand_score_in_action() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let hand = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Spades, King))
            .insert(Card::new(Spades, Queen))
            .insert(Card::new(Spades, Jack))
            .insert(Card::new(Spades, Ten));
        
        let action = BalatroMove::Play(hand);
        let encoding = encode_action(&action, &encoder, &device);
        
        // Verify encoding is just [move_type] + [card_embedding(4)]
        // Total size should be 1 + 4 = 5
        assert_eq!(encoding.len(), 5);
        
        // First element is move_type
        assert_eq!(encoding[0], 1.0);
        
        // Remaining 32 are the card set embedding (not hand score!)
        // We can't check exact values but verify they're valid floats
        for &val in &encoding[1..] {
            assert!(val.is_finite(), "Embedding values should be finite");
        }
    }
    
    #[test]
    fn test_encode_state_batch() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let state1 = create_test_state();
        let mut state2 = create_test_state();
        state2.score = 200;
        
        let states = vec![state1, state2];
        let batch_tensor = encode_state_batch(&states, &encoder, &device);
        
        let shape = batch_tensor.shape();
        assert_eq!(shape.dims[0], 2, "Batch size should be 2");
        assert_eq!(shape.dims[1], rl::STATE_SIZE);
    }
    
    #[test]
    fn test_encode_action_batch() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let hand1 = CardSet::empty().insert(Card::new(Spades, Ace));
        let hand2 = CardSet::empty().insert(Card::new(Hearts, King));
        
        let actions = vec![
            BalatroMove::Play(hand1),
            BalatroMove::Discard(hand2),
        ];
        
        let batch_tensor = encode_action_batch(&actions, &encoder, &device);
        
        let shape = batch_tensor.shape();
        assert_eq!(shape.dims[0], 2, "Batch size should be 2");
        assert_eq!(shape.dims[1], rl::ACTION_SIZE);
    }
    
    #[test]
    fn test_different_states_different_encodings() {
        let config = CardEncoderConfig::new();
        let device = Default::default();
        let encoder = config.init::<TestBackend>(&device);
        
        let state1 = create_test_state();
        let mut state2 = create_test_state();
        state2.hand = CardSet::empty().insert(Card::new(Clubs, Two));
        
        let enc1 = encode_state(&state1, &encoder, &device);
        let enc2 = encode_state(&state2, &encoder, &device);
        
        // Should differ in hand encoding portion
        let differs = enc1.iter().zip(enc2.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6);
        
        assert!(differs, "Different states should have different encodings");
    }
}

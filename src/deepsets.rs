//! Attention-based neural network architecture for Balatro.
//!
//! Uses self-attention to model interactions between:
//! - Cards in hand
//! - Cards in deck  
//! - Cards in the action being taken
//! - Action type (play vs discard)
//!
//! Each card gets a type embedding (hand/deck/action) added to its representation,
//! then all cards attend to each other to capture strategic interactions.

use burn::nn::{Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;

use crate::config::ModelConfig;
use crate::game::{BalatroMove, BalatroState};
use crate::low_level::CardSet;

/// Number of cards in a standard deck
pub const NUM_CARDS: usize = 52;

/// Number of scalar features in state: [score_ratio, hands_left, discards_left]
pub const NUM_SCALARS: usize = 3;

/// Number of card types: hand, deck, action
const NUM_CARD_TYPES: usize = 3;

/// Number of action types: play, discard
const NUM_ACTION_TYPES: usize = 2;

/// Number of attention heads
const NUM_HEADS: usize = 4;

#[derive(Module, Debug)]
pub struct DeepSetsModel<B: Backend> {
    // Card embedding: maps card index to embedding
    card_embedding: Linear<B>,
    
    // Card type embeddings: hand=0, deck=1, action=2
    card_type_embedding: Linear<B>,
    
    // Action type embedding: play=0, discard=1 (added to action cards)
    action_type_embedding: Linear<B>,
    
    // Pre-attention projection
    pre_attn: Linear<B>,
    pre_attn_norm: LayerNorm<B>,
    
    // Multi-head self-attention projections
    query_proj: Linear<B>,
    key_proj: Linear<B>,
    value_proj: Linear<B>,
    attn_output: Linear<B>,
    attn_norm: LayerNorm<B>,
    
    // Post-attention MLP
    post_attn_1: Linear<B>,
    post_attn_2: Linear<B>,
    post_attn_norm: LayerNorm<B>,
    gelu: Gelu,
    
    // Scalar encoder for game state
    scalar_encoder: Linear<B>,
    
    // Policy head
    policy_hidden: Linear<B>,
    policy_output: Linear<B>,
    
    // Value head  
    value_hidden: Linear<B>,
    value_output: Linear<B>,
}

impl ModelConfig {
    /// Initialize an attention-based model with this configuration.
    pub fn init_deepsets<B: Backend>(&self, device: &B::Device) -> DeepSetsModel<B> {
        let d = self.hidden_size;
        
        // Card embedding: one-hot (52) -> hidden_size
        let card_embedding = LinearConfig::new(NUM_CARDS, d).init(device);
        
        // Type embeddings
        let card_type_embedding = LinearConfig::new(NUM_CARD_TYPES, d).init(device);
        let action_type_embedding = LinearConfig::new(NUM_ACTION_TYPES, d).init(device);
        
        // Pre-attention
        let pre_attn = LinearConfig::new(d, d).init(device);
        let pre_attn_norm = LayerNormConfig::new(d).init(device);
        
        // Multi-head attention (head_dim = hidden_size / num_heads)
        let query_proj = LinearConfig::new(d, d).init(device);
        let key_proj = LinearConfig::new(d, d).init(device);
        let value_proj = LinearConfig::new(d, d).init(device);
        let attn_output = LinearConfig::new(d, d).init(device);
        let attn_norm = LayerNormConfig::new(d).init(device);
        
        // Post-attention MLP
        let post_attn_1 = LinearConfig::new(d, d * 4).init(device);
        let post_attn_2 = LinearConfig::new(d * 4, d).init(device);
        let post_attn_norm = LayerNormConfig::new(d).init(device);
        let gelu = Gelu::new();
        
        // Scalar encoder: 3 scalars -> hidden_size
        let scalar_encoder = LinearConfig::new(NUM_SCALARS, d).init(device);
        
        // Policy head: state_features (d*3) + action_features (d) -> hidden -> 1
        let policy_hidden = LinearConfig::new(d * 4, d).init(device);
        let policy_output = LinearConfig::new(d, 1).init(device);
        
        // Value head: pooled_hand + pooled_deck + scalars -> hidden -> 1
        let value_hidden = LinearConfig::new(d * 3, d).init(device);
        let value_output = LinearConfig::new(d, 1).init(device);
        
        DeepSetsModel {
            card_embedding,
            card_type_embedding,
            action_type_embedding,
            pre_attn,
            pre_attn_norm,
            query_proj,
            key_proj,
            value_proj,
            attn_output,
            attn_norm,
            post_attn_1,
            post_attn_2,
            post_attn_norm,
            gelu,
            scalar_encoder,
            policy_hidden,
            policy_output,
            value_hidden,
            value_output,
        }
    }
}

impl<B: Backend> DeepSetsModel<B> {
    /// Compute base embeddings for all 52 cards.
    /// Returns tensor of shape [52, hidden_size].
    /// 
    /// Call this once at the start of collection to cache embeddings.
    pub fn compute_all_card_embeddings(&self, device: &B::Device) -> Tensor<B, 2> {
        // Create one-hot matrix for all 52 cards: [52, 52]
        let one_hot = Tensor::<B, 2>::eye(NUM_CARDS, device);
        self.card_embedding.forward(one_hot)
    }
    
    /// Get card indices from a CardSet.
    fn cardset_to_indices(cards: CardSet) -> Vec<i32> {
        let bits = cards.0;
        let mut indices: Vec<i32> = Vec::with_capacity(cards.len());
        for i in 0..NUM_CARDS {
            if (bits >> i) & 1 != 0 {
                indices.push(i as i32);
            }
        }
        indices
    }
    
    /// Select card embeddings for a card set.
    /// Returns tensor of shape [num_cards, hidden_size]
    fn select_cards(
        card_embeddings: &Tensor<B, 2>,
        cards: CardSet,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let indices = Self::cardset_to_indices(cards);
        if indices.is_empty() {
            let hidden_size = card_embeddings.dims()[1];
            return Tensor::zeros([0, hidden_size], device);
        }
        let idx_tensor = Tensor::<B, 1, Int>::from_ints(indices.as_slice(), device);
        card_embeddings.clone().select(0, idx_tensor)
    }
    
    /// Get type embedding for a card type (hand=0, deck=1, action=2).
    fn get_type_embedding(&self, type_id: usize, device: &B::Device) -> Tensor<B, 1> {
        let mut onehot = vec![0.0f32; NUM_CARD_TYPES];
        onehot[type_id] = 1.0;
        let onehot_tensor = Tensor::<B, 1>::from_floats(onehot.as_slice(), device);
        self.card_type_embedding.forward(onehot_tensor.unsqueeze::<2>()).squeeze::<1>()
    }
    
    /// Get action type embedding (play=0, discard=1).
    fn get_action_type_embedding(&self, is_play: bool, device: &B::Device) -> Tensor<B, 1> {
        let onehot = if is_play { [1.0f32, 0.0] } else { [0.0f32, 1.0] };
        let onehot_tensor = Tensor::<B, 1>::from_floats(onehot.as_slice(), device);
        self.action_type_embedding.forward(onehot_tensor.unsqueeze::<2>()).squeeze::<1>()
    }
    
    /// Multi-head self-attention.
    /// Input: [seq_len, hidden_size]
    /// Output: [seq_len, hidden_size]
    fn self_attention(&self, x: Tensor<B, 2>, _device: &B::Device) -> Tensor<B, 2> {
        let [seq_len, d] = x.dims();
        if seq_len == 0 {
            return x;
        }
        
        let head_dim = d / NUM_HEADS;
        
        // Project to Q, K, V
        let q = self.query_proj.forward(x.clone());
        let k = self.key_proj.forward(x.clone());
        let v = self.value_proj.forward(x);
        
        // Reshape for multi-head: [seq_len, num_heads, head_dim]
        let q = q.reshape([seq_len, NUM_HEADS, head_dim]);
        let k = k.reshape([seq_len, NUM_HEADS, head_dim]);
        let v = v.reshape([seq_len, NUM_HEADS, head_dim]);
        
        // Transpose to [num_heads, seq_len, head_dim]
        let q = q.swap_dims(0, 1);
        let k = k.swap_dims(0, 1);
        let v = v.swap_dims(0, 1);
        
        // Compute attention scores: [num_heads, seq_len, seq_len]
        let scale = (head_dim as f64).sqrt();
        let scores = q.matmul(k.swap_dims(1, 2)) / scale;
        let attn_weights = softmax(scores, 2);
        
        // Apply attention to values: [num_heads, seq_len, head_dim]
        let attended = attn_weights.matmul(v);
        
        // Reshape back: [seq_len, hidden_size]
        let attended = attended.swap_dims(0, 1).reshape([seq_len, d]);
        
        self.attn_output.forward(attended)
    }
    
    /// Encode a state using attention over hand cards only.
    /// This is cacheable - call once per state, reuse for multiple actions.
    /// 
    /// # Returns
    /// State features tensor [hidden_size * 3] containing (hand_attn, deck_pool, scalars)
    fn encode_state_with_attention(
        &self,
        card_embeddings: &Tensor<B, 2>,
        state: &BalatroState,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let hidden_size = card_embeddings.dims()[1];
        
        // Get type embeddings
        let hand_type = self.get_type_embedding(0, device);
        let deck_type = self.get_type_embedding(1, device);
        
        // Select cards
        let hand_cards = Self::select_cards(card_embeddings, state.hand, device);
        let deck_cards = Self::select_cards(card_embeddings, state.deck, device);
        
        let n_hand = hand_cards.dims()[0];
        let n_deck = deck_cards.dims()[0];
        
        // Add type embeddings to hand cards
        let hand_typed = if n_hand > 0 {
            hand_cards + hand_type.clone().unsqueeze::<2>().repeat_dim(0, n_hand)
        } else {
            Tensor::zeros([0, hidden_size], device)
        };
        
        // Run attention only on hand cards (main strategic decisions)
        let pooled_hand = if n_hand > 0 {
            let x = self.pre_attn.forward(hand_typed);
            let x = self.gelu.forward(x);
            let x = self.pre_attn_norm.forward(x);
            
            let attn_out = self.self_attention(x.clone(), device);
            let x = self.attn_norm.forward(x + attn_out);
            
            let mlp_out = self.post_attn_1.forward(x.clone());
            let mlp_out = self.gelu.forward(mlp_out);
            let mlp_out = self.post_attn_2.forward(mlp_out);
            let x = self.post_attn_norm.forward(x + mlp_out);
            
            x.mean_dim(0).squeeze::<1>()
        } else {
            hand_type
        };
        
        // Simple mean pooling for deck (no attention needed)
        let pooled_deck = if n_deck > 0 {
            let deck_typed = deck_cards + deck_type.unsqueeze::<2>().repeat_dim(0, n_deck);
            deck_typed.mean_dim(0).squeeze::<1>()
        } else {
            Tensor::zeros([hidden_size], device)
        };
        
        // Encode scalars
        let scalars = state.encode_scalars();
        let scalar_tensor = Tensor::<B, 1>::from_floats(scalars.as_slice(), device);
        let scalar_features = self.scalar_encoder.forward(scalar_tensor.unsqueeze::<2>()).squeeze::<1>();
        
        // Concatenate: [hand_attn, deck_pool, scalars]
        Tensor::cat(vec![pooled_hand, pooled_deck, scalar_features], 0)
    }
    
    /// Encode a single action (card selection + action type).
    /// Returns action features [hidden_size]
    fn encode_single_action(
        &self,
        card_embeddings: &Tensor<B, 2>,
        action: &BalatroMove,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let (action_cards, is_play) = match action {
            BalatroMove::Play(cards) => (*cards, true),
            BalatroMove::Discard(cards) => (*cards, false),
        };
        
        // Get action type embedding
        let action_type_embed = self.get_action_type_embedding(is_play, device);
        let card_type = self.get_type_embedding(2, device);
        
        // Select and pool action cards
        let action_cards_embed = Self::select_cards(card_embeddings, action_cards, device);
        let n_action = action_cards_embed.dims()[0];
        
        let pooled_cards = if n_action > 0 {
            let typed = action_cards_embed 
                + card_type.unsqueeze::<2>().repeat_dim(0, n_action)
                + action_type_embed.clone().unsqueeze::<2>().repeat_dim(0, n_action);
            typed.mean_dim(0).squeeze::<1>()
        } else {
            card_type + action_type_embed
        };
        
        pooled_cards
    }
    
    /// Encode multiple actions for the same state (batchable).
    /// Returns action features [num_actions, hidden_size]
    fn encode_actions_batch(
        &self,
        card_embeddings: &Tensor<B, 2>,
        actions: &[BalatroMove],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let num_actions = actions.len();
        let hidden_size = card_embeddings.dims()[1];
        
        if num_actions == 0 {
            return Tensor::zeros([0, hidden_size], device);
        }
        
        let encoded: Vec<Tensor<B, 1>> = actions
            .iter()
            .map(|a| self.encode_single_action(card_embeddings, a, device))
            .collect();
        
        Tensor::stack(encoded, 0)
    }
    
    /// Encode states for value estimation (without action).
    /// Returns [batch_size, hidden_size * 3]
    pub fn encode_states(
        &self,
        card_embeddings: &Tensor<B, 2>,
        states: &[&BalatroState],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let batch_size = states.len();
        let hidden_size = card_embeddings.dims()[1];
        
        if batch_size == 0 {
            return Tensor::zeros([0, hidden_size * 3], device);
        }
        
        // Encode each state with attention (cacheable for action scoring)
        let features: Vec<Tensor<B, 1>> = states
            .iter()
            .map(|&state| self.encode_state_with_attention(card_embeddings, state, device))
            .collect();
        
        Tensor::stack(features, 0)
    }
    
    /// Forward pass for policy with attention.
    pub fn forward_policy(
        &self,
        state_features: Tensor<B, 2>,
        action_features: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        let combined = Tensor::cat(vec![state_features, action_features], 1);
        let x = self.policy_hidden.forward(combined);
        let x = self.gelu.forward(x);
        self.policy_output.forward(x)
    }
    
    /// Forward pass for value estimation.
    pub fn forward_value(&self, state_features: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.value_hidden.forward(state_features);
        let x = self.gelu.forward(x);
        self.value_output.forward(x)
    }
    
    /// Compute action probabilities for a state with multiple actions.
    /// 
    /// Efficiently encodes the state once, then batches action encoding.
    /// 
    /// # Arguments
    /// * `card_embeddings` - Cached embeddings
    /// * `state` - Current game state
    /// * `actions` - Available actions
    /// * `temperature` - Softmax temperature
    /// 
    /// Returns probabilities for each action
    pub fn action_probabilities(
        &self,
        card_embeddings: &Tensor<B, 2>,
        state: &BalatroState,
        actions: &[BalatroMove],
        temperature: f64,
        device: &B::Device,
    ) -> Vec<f32> {
        let num_actions = actions.len();
        if num_actions == 0 {
            return vec![];
        }
        
        // Encode state ONCE (the expensive attention part)
        let state_features = self.encode_state_with_attention(card_embeddings, state, device);
        
        // Encode all actions (cheap, no attention)
        let action_features = self.encode_actions_batch(card_embeddings, actions, device);
        
        // Expand state features to match actions: [num_actions, state_dim]
        let state_expanded = state_features.unsqueeze::<2>().repeat_dim(0, num_actions);
        
        // Concatenate and score: [num_actions, state_dim + action_dim]
        let combined = Tensor::cat(vec![state_expanded, action_features], 1);
        
        let x = self.policy_hidden.forward(combined);
        let x = self.gelu.forward(x);
        let scores = self.policy_output.forward(x).flatten::<1>(0, 1);
        
        // Apply temperature and softmax
        let scaled = scores / temperature;
        let probs = softmax(scaled, 0);
        
        probs.to_data().to_vec::<f32>().unwrap()
    }
    
    /// Compute action probabilities for multiple states.
    /// 
    /// # Arguments
    /// * `card_embeddings` - Cached embeddings [52, hidden_size]
    /// * `states` - Slice of game states
    /// * `actions_per_state` - For each state, the available actions
    /// * `temperature` - Softmax temperature
    /// 
    /// # Returns
    /// Vector of probability vectors, one per state
    pub fn batch_action_probabilities(
        &self,
        card_embeddings: &Tensor<B, 2>,
        states: &[&BalatroState],
        actions_per_state: &[Vec<BalatroMove>],
        temperature: f64,
        device: &B::Device,
    ) -> Vec<Vec<f32>> {
        let batch_size = states.len();
        if batch_size == 0 {
            return vec![];
        }
        
        debug_assert_eq!(states.len(), actions_per_state.len());
        
        // Process each state (state encoding is cached per state)
        let mut result = Vec::with_capacity(batch_size);
        
        for (state, actions) in states.iter().zip(actions_per_state.iter()) {
            let probs = self.action_probabilities(card_embeddings, state, actions, temperature, device);
            result.push(probs);
        }
        
        result
    }
    
    /// Score all state-action pairs for training.
    /// 
    /// Batches the scoring for efficiency - encodes each unique state once.
    /// 
    /// # Arguments
    /// * `card_embeddings` - Cached embeddings [52, hidden_size]
    /// * `state_action_pairs` - List of (state reference, action) pairs
    /// 
    /// # Returns
    /// Tensor of shape [num_pairs] with scores for each state-action pair
    pub fn score_state_action_pairs(
        &self,
        card_embeddings: &Tensor<B, 2>,
        state_action_pairs: &[(&BalatroState, &BalatroMove)],
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let num_pairs = state_action_pairs.len();
        if num_pairs == 0 {
            return Tensor::zeros([0], device);
        }
        
        // Encode all states (one attention pass per state)
        let state_features: Vec<Tensor<B, 1>> = state_action_pairs
            .iter()
            .map(|(state, _)| self.encode_state_with_attention(card_embeddings, state, device))
            .collect();
        let state_batch: Tensor<B, 2> = Tensor::stack(state_features, 0);
        
        // Encode all actions (cheap, no attention)
        let action_features: Vec<Tensor<B, 1>> = state_action_pairs
            .iter()
            .map(|(_, action)| self.encode_single_action(card_embeddings, action, device))
            .collect();
        let action_batch: Tensor<B, 2> = Tensor::stack(action_features, 0);
        
        // Concatenate and score in one batched forward pass
        let combined: Tensor<B, 2> = Tensor::cat(vec![state_batch, action_batch], 1);
        
        let x = self.policy_hidden.forward(combined);
        let x = self.gelu.forward(x);
        self.policy_output.forward(x).flatten::<1>(0, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use burn::backend::LibTorch;

    type TestBackend = LibTorch;
    
    fn create_test_config() -> ModelConfig {
        ModelConfig {
            embed_dim: 32,
            hidden_size: 64,
            card_mlp_layers: 2,
            policy_mlp_layers: 2,
            value_mlp_layers: 2,
        }
    }
    
    fn create_test_state() -> BalatroState {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King))
            .insert(Card::new(Suit::Diamonds, Rank::Queen));
        let deck = CardSet::new_deck().remove_all(hand);
        
        BalatroState {
            target_score: 300,
            score: 100,
            discards_left: 3,
            hands_left: 4,
            hand,
            deck,
        }
    }
    
    #[test]
    fn test_compute_all_card_embeddings_shape() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let dims = embeddings.dims();
        
        assert_eq!(dims[0], NUM_CARDS);
        assert_eq!(dims[1], config.hidden_size);
    }
    
    #[test]
    fn test_select_cards_empty() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let empty = CardSet::empty();
        
        let result = DeepSetsModel::<TestBackend>::select_cards(&embeddings, empty, &device);
        let dims = result.dims();
        
        assert_eq!(dims[0], 0);
        assert_eq!(dims[1], config.hidden_size);
    }
    
    #[test]
    fn test_select_cards_single() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let single = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        
        let result = DeepSetsModel::<TestBackend>::select_cards(&embeddings, single, &device);
        let dims = result.dims();
        
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], config.hidden_size);
    }
    
    #[test]
    fn test_select_cards_multiple() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let cards = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King))
            .insert(Card::new(Suit::Diamonds, Rank::Queen));
        
        let result = DeepSetsModel::<TestBackend>::select_cards(&embeddings, cards, &device);
        let dims = result.dims();
        
        assert_eq!(dims[0], 3);
        assert_eq!(dims[1], config.hidden_size);
    }
    
    #[test]
    fn test_encode_states_shape() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let states = vec![&state];
        
        let encoded = model.encode_states(&embeddings, &states, &device);
        let dims = encoded.dims();
        
        assert_eq!(dims[0], 1);
        // encode_states returns [hand + deck + scalars] = 3 * hidden_size
        assert_eq!(dims[1], config.hidden_size * 3);
    }
    
    #[test]
    fn test_encode_states_batch() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let states = vec![&state, &state, &state];
        
        let encoded = model.encode_states(&embeddings, &states, &device);
        let dims = encoded.dims();
        
        assert_eq!(dims[0], 3);
        // encode_states returns [hand + deck + scalars] = 3 * hidden_size
        assert_eq!(dims[1], config.hidden_size * 3);
    }
    
    #[test]
    fn test_score_state_action_pairs() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let action = BalatroMove::Play(cards);
        
        let pairs = vec![(&state, &action)];
        let scores = model.score_state_action_pairs(&embeddings, &pairs, &device);
        let dims = scores.dims();
        
        assert_eq!(dims[0], 1);
    }
    
    #[test]
    fn test_score_state_action_pairs_multiple() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let cards1 = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let cards2 = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let action1 = BalatroMove::Play(cards1);
        let action2 = BalatroMove::Discard(cards2);
        
        let pairs = vec![(&state, &action1), (&state, &action2)];
        let scores = model.score_state_action_pairs(&embeddings, &pairs, &device);
        let dims = scores.dims();
        
        assert_eq!(dims[0], 2);
    }
    
    #[test]
    fn test_forward_value_shape() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        
        let state_features = model.encode_states(&embeddings, &[&state], &device);
        let values = model.forward_value(state_features);
        let dims = values.dims();
        
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], 1);
    }
    
    #[test]
    fn test_action_probabilities_sum_to_one() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        
        let cards1 = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let cards2 = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let actions = vec![
            BalatroMove::Play(cards1),
            BalatroMove::Discard(cards1),
            BalatroMove::Play(cards2),
        ];
        
        let probs = model.action_probabilities(&embeddings, &state, &actions, 1.0, &device);
        
        assert_eq!(probs.len(), 3);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "Probabilities should sum to 1.0, got {}", sum);
    }
    
    #[test]
    fn test_action_probabilities_all_positive() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards), BalatroMove::Discard(cards)];
        
        let probs = model.action_probabilities(&embeddings, &state, &actions, 1.0, &device);
        
        assert!(probs.iter().all(|&p| p > 0.0), "All probabilities should be positive");
    }
    
    #[test]
    fn test_temperature_affects_distribution() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        
        let cards1 = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let cards2 = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let actions = vec![BalatroMove::Play(cards1), BalatroMove::Play(cards2)];
        
        let low_temp_probs = model.action_probabilities(&embeddings, &state, &actions, 0.1, &device);
        let high_temp_probs = model.action_probabilities(&embeddings, &state, &actions, 10.0, &device);
        
        // Low temp should be more peaked (max prob higher)
        let low_max = low_temp_probs.iter().cloned().fold(0.0_f32, f32::max);
        let high_max = high_temp_probs.iter().cloned().fold(0.0_f32, f32::max);
        
        assert!(low_max > high_max, "Lower temperature should give more peaked distribution");
    }
    
    #[test]
    fn test_model_deterministic() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards)];
        
        let probs1 = model.action_probabilities(&embeddings, &state, &actions, 1.0, &device);
        let probs2 = model.action_probabilities(&embeddings, &state, &actions, 1.0, &device);
        
        assert_eq!(probs1.len(), probs2.len());
        for (p1, p2) in probs1.iter().zip(probs2.iter()) {
            assert!((p1 - p2).abs() < 1e-6, "Model should be deterministic");
        }
    }
    
    #[test]
    fn test_empty_actions_returns_empty() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let actions: Vec<BalatroMove> = vec![];
        
        let probs = model.action_probabilities(&embeddings, &state, &actions, 1.0, &device);
        
        assert!(probs.is_empty());
    }
    
    #[test]
    fn test_batch_action_probabilities_matches_sequential() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        
        // Create multiple different states
        let state1 = create_test_state();
        let mut state2 = create_test_state();
        state2.score = 200;
        state2.hands_left = 2;
        let mut state3 = create_test_state();
        state3.discards_left = 1;
        
        // Different action sets for each state
        let cards1 = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let cards2 = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let cards3 = CardSet::empty()
            .insert(Card::new(Suit::Diamonds, Rank::Queen))
            .insert(Card::new(Suit::Clubs, Rank::Queen));
        
        let actions1 = vec![BalatroMove::Play(cards1), BalatroMove::Discard(cards1)];
        let actions2 = vec![BalatroMove::Play(cards2), BalatroMove::Play(cards3), BalatroMove::Discard(cards2)];
        let actions3 = vec![BalatroMove::Play(cards1)];
        
        let temperature = 0.5;
        
        // Get sequential results
        let seq1 = model.action_probabilities(&embeddings, &state1, &actions1, temperature, &device);
        let seq2 = model.action_probabilities(&embeddings, &state2, &actions2, temperature, &device);
        let seq3 = model.action_probabilities(&embeddings, &state3, &actions3, temperature, &device);
        
        // Get batched results
        let states = vec![&state1, &state2, &state3];
        let actions_per_state = vec![actions1.clone(), actions2.clone(), actions3.clone()];
        let batch_results = model.batch_action_probabilities(
            &embeddings,
            &states,
            &actions_per_state,
            temperature,
            &device,
        );
        
        // Verify they match
        assert_eq!(batch_results.len(), 3);
        assert_eq!(batch_results[0].len(), seq1.len());
        assert_eq!(batch_results[1].len(), seq2.len());
        assert_eq!(batch_results[2].len(), seq3.len());
        
        for (b, s) in batch_results[0].iter().zip(seq1.iter()) {
            assert!((b - s).abs() < 1e-5, "State 1 mismatch: batch={}, seq={}", b, s);
        }
        for (b, s) in batch_results[1].iter().zip(seq2.iter()) {
            assert!((b - s).abs() < 1e-5, "State 2 mismatch: batch={}, seq={}", b, s);
        }
        for (b, s) in batch_results[2].iter().zip(seq3.iter()) {
            assert!((b - s).abs() < 1e-5, "State 3 mismatch: batch={}, seq={}", b, s);
        }
    }
    
    #[test]
    fn test_batch_action_probabilities_empty() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        
        let states: Vec<&BalatroState> = vec![];
        let actions: Vec<Vec<BalatroMove>> = vec![];
        
        let result = model.batch_action_probabilities(&embeddings, &states, &actions, 1.0, &device);
        assert!(result.is_empty());
    }
}

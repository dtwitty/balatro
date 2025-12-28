//! DeepSets neural network architecture for Balatro.
//!
//! DeepSets provides permutation-invariant processing of card sets by:
//! 1. Embedding each card independently
//! 2. Aggregating via sum pooling (preserves "more cards = more value" intuition)
//! 3. Processing the aggregated representation
//!
//! Key efficiency feature: card embeddings can be cached at the start of each
//! collection run, making rollout steps cheap (just indexing + sum).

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

/// DeepSets model for Balatro policy and value estimation.
/// Dimension for action type embedding
const ACTION_TYPE_DIM: usize = 8;

#[derive(Module, Debug)]
pub struct DeepSetsModel<B: Backend> {
    // Card embedding: maps card index to initial embedding
    card_embedding: Linear<B>,
    
    // Card MLP: transforms embeddings (shared across all card sets)
    card_mlp_1: Linear<B>,
    card_mlp_2: Linear<B>,
    card_gelu: Gelu,
    card_norm: LayerNorm<B>,
    
    // State encoder: combines scalars + hand_repr + deck_repr
    state_encoder: Linear<B>,
    state_gelu: Gelu,
    state_norm: LayerNorm<B>,
    
    // Action type embedding: play vs discard
    action_type_embedding: Linear<B>,
    
    // Policy head: takes state features + action representation
    policy_hidden: Linear<B>,
    policy_gelu: Gelu,
    policy_output: Linear<B>,
    
    // Value head: takes state features
    value_hidden: Linear<B>,
    value_gelu: Gelu,
    value_output: Linear<B>,
}

impl ModelConfig {
    /// Initialize a DeepSets model with this configuration.
    pub fn init_deepsets<B: Backend>(&self, device: &B::Device) -> DeepSetsModel<B> {
        // Card embedding: one-hot (52) -> embed_dim
        let card_embedding = LinearConfig::new(NUM_CARDS, self.embed_dim).init(device);
        
        // Card MLP: embed_dim -> hidden_size
        let card_mlp_1 = LinearConfig::new(self.embed_dim, self.hidden_size).init(device);
        let card_mlp_2 = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let card_gelu = Gelu::new();
        let card_norm = LayerNormConfig::new(self.hidden_size).init(device);
        
        // State encoder input: scalars(3) + hand_repr(hidden) + deck_repr(hidden)
        let state_input_size = NUM_SCALARS + 2 * self.hidden_size;
        let state_encoder = LinearConfig::new(state_input_size, self.hidden_size).init(device);
        let state_gelu = Gelu::new();
        let state_norm = LayerNormConfig::new(self.hidden_size).init(device);
        
        // Action type embedding: 2 types (play=0, discard=1) -> ACTION_TYPE_DIM
        let action_type_embedding = LinearConfig::new(2, ACTION_TYPE_DIM).init(device);
        
        // Policy head input: state_features(hidden) + action_repr(hidden) + action_type_embed
        let policy_input_size = self.hidden_size + self.hidden_size + ACTION_TYPE_DIM;
        let policy_hidden = LinearConfig::new(policy_input_size, self.hidden_size).init(device);
        let policy_gelu = Gelu::new();
        let policy_output = LinearConfig::new(self.hidden_size, 1).init(device);
        
        // Value head
        let value_hidden = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let value_gelu = Gelu::new();
        let value_output = LinearConfig::new(self.hidden_size, 1).init(device);
        
        DeepSetsModel {
            card_embedding,
            card_mlp_1,
            card_mlp_2,
            card_gelu,
            card_norm,
            state_encoder,
            state_gelu,
            state_norm,
            action_type_embedding,
            policy_hidden,
            policy_gelu,
            policy_output,
            value_hidden,
            value_gelu,
            value_output,
        }
    }
}

impl<B: Backend> DeepSetsModel<B> {
    /// Compute embeddings for all 52 cards.
    /// Returns tensor of shape [52, hidden_size].
    /// 
    /// Call this once at the start of collection to cache embeddings.
    pub fn compute_all_card_embeddings(&self, device: &B::Device) -> Tensor<B, 2> {
        // Create one-hot matrix for all 52 cards: [52, 52]
        let one_hot = Tensor::<B, 2>::eye(NUM_CARDS, device);
        
        // Pass through embedding + MLP + LayerNorm
        let embedded = self.card_embedding.forward(one_hot);
        let x = self.card_mlp_1.forward(embedded);
        let x = self.card_gelu.forward(x);
        let x = self.card_mlp_2.forward(x);
        let x = self.card_gelu.forward(x);
        self.card_norm.forward(x)
    }
    
    /// Mean-pool card embeddings for a card set.
    /// 
    /// Uses mean pooling instead of sum to normalize by card count,
    /// preventing scale mismatch between different-sized card sets.
    /// 
    /// # Arguments
    /// * `card_embeddings` - Cached embeddings [52, hidden_size]
    /// * `cards` - The card set to aggregate
    /// 
    /// Returns tensor of shape [hidden_size]
    pub fn aggregate_cards(
        card_embeddings: &Tensor<B, 2>,
        cards: CardSet,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        let bits = cards.0;
        if bits == 0 {
            // Empty set -> zero vector
            let hidden_size = card_embeddings.dims()[1];
            return Tensor::zeros([hidden_size], device);
        }
        
        // Collect indices of present cards
        let mut indices: Vec<i32> = Vec::with_capacity(cards.len());
        for i in 0..NUM_CARDS {
            if (bits >> i) & 1 != 0 {
                indices.push(i as i32);
            }
        }
        
        // Select and mean pool (normalize by card count)
        let idx_tensor = Tensor::<B, 1, Int>::from_ints(indices.as_slice(), device);
        let selected = card_embeddings.clone().select(0, idx_tensor);
        selected.mean_dim(0).squeeze::<1>()
    }
    
    /// Batch aggregate cards for multiple card sets.
    /// Returns tensor of shape [batch_size, hidden_size]
    pub fn batch_aggregate_cards(
        card_embeddings: &Tensor<B, 2>,
        card_sets: &[CardSet],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let batch_size = card_sets.len();
        let hidden_size = card_embeddings.dims()[1];
        
        if batch_size == 0 {
            return Tensor::zeros([0, hidden_size], device);
        }
        
        // Aggregate each card set
        let aggregated: Vec<Tensor<B, 1>> = card_sets
            .iter()
            .map(|cs| Self::aggregate_cards(card_embeddings, *cs, device))
            .collect();
        
        // Stack into batch
        Tensor::stack(aggregated, 0)
    }
    
    /// Encode a batch of states using cached card embeddings.
    /// 
    /// # Arguments
    /// * `card_embeddings` - Cached embeddings [52, hidden_size]
    /// * `states` - Batch of game states
    /// 
    /// Returns state features tensor [batch_size, hidden_size]
    pub fn encode_states(
        &self,
        card_embeddings: &Tensor<B, 2>,
        states: &[&BalatroState],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let batch_size = states.len();
        let hidden_size = card_embeddings.dims()[1];
        
        if batch_size == 0 {
            return Tensor::zeros([0, hidden_size], device);
        }
        
        // Extract hands and decks
        let hands: Vec<CardSet> = states.iter().map(|s| s.hand).collect();
        let decks: Vec<CardSet> = states.iter().map(|s| s.deck).collect();
        
        // Aggregate card sets
        let hand_repr = Self::batch_aggregate_cards(card_embeddings, &hands, device);
        let deck_repr = Self::batch_aggregate_cards(card_embeddings, &decks, device);
        
        // Build scalar features [batch_size, 3]
        let mut scalar_data = Vec::with_capacity(batch_size * NUM_SCALARS);
        for state in states {
            let scalars = state.encode_scalars();
            scalar_data.extend_from_slice(&scalars);
        }
        let scalars = Tensor::<B, 1>::from_floats(scalar_data.as_slice(), device)
            .reshape([batch_size, NUM_SCALARS]);
        
        // Concatenate: [scalars, hand_repr, deck_repr]
        let combined = Tensor::cat(vec![scalars, hand_repr, deck_repr], 1);
        
        // Process through state encoder + LayerNorm
        let x = self.state_encoder.forward(combined);
        let x = self.state_gelu.forward(x);
        self.state_norm.forward(x)
    }
    
    /// Encode a batch of actions using cached card embeddings.
    /// 
    /// Returns tensor [batch_size, hidden_size + ACTION_TYPE_DIM] (action_repr + action_type_embed)
    pub fn encode_actions(
        &self,
        card_embeddings: &Tensor<B, 2>,
        actions: &[BalatroMove],
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let batch_size = actions.len();
        let hidden_size = card_embeddings.dims()[1];
        
        if batch_size == 0 {
            return Tensor::zeros([0, hidden_size + ACTION_TYPE_DIM], device);
        }
        
        // Extract card sets and move types as one-hot [batch_size, 2]
        let mut card_sets: Vec<CardSet> = Vec::with_capacity(batch_size);
        let mut move_type_onehot: Vec<f32> = Vec::with_capacity(batch_size * 2);
        
        for action in actions {
            match action {
                BalatroMove::Play(cards) => {
                    card_sets.push(*cards);
                    move_type_onehot.push(1.0); // play
                    move_type_onehot.push(0.0);
                }
                BalatroMove::Discard(cards) => {
                    card_sets.push(*cards);
                    move_type_onehot.push(0.0);
                    move_type_onehot.push(1.0); // discard
                }
            }
        }
        
        // Aggregate action cards
        let action_repr = Self::batch_aggregate_cards(card_embeddings, &card_sets, device);
        
        // Embed action type: one-hot [batch_size, 2] -> [batch_size, ACTION_TYPE_DIM]
        let move_type_tensor = Tensor::<B, 1>::from_floats(move_type_onehot.as_slice(), device)
            .reshape([batch_size, 2]);
        let action_type_embed = self.action_type_embedding.forward(move_type_tensor);
        
        // Concatenate: [action_repr, action_type_embed]
        Tensor::cat(vec![action_repr, action_type_embed], 1)
    }
    
    /// Forward pass for policy: score state-action pairs.
    /// 
    /// # Arguments
    /// * `state_features` - Encoded states [batch_size, hidden_size]
    /// * `action_features` - Encoded actions [batch_size, hidden_size + ACTION_TYPE_DIM]
    /// 
    /// Returns action scores [batch_size, 1]
    pub fn forward_policy(
        &self,
        state_features: Tensor<B, 2>,
        action_features: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        let combined = Tensor::cat(vec![state_features, action_features], 1);
        let x = self.policy_hidden.forward(combined);
        let x = self.policy_gelu.forward(x);
        self.policy_output.forward(x)
    }
    
    /// Forward pass for value estimation.
    /// 
    /// # Arguments
    /// * `state_features` - Encoded states [batch_size, hidden_size]
    /// 
    /// Returns value estimates [batch_size, 1]
    pub fn forward_value(&self, state_features: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.value_hidden.forward(state_features);
        let x = self.value_gelu.forward(x);
        self.value_output.forward(x)
    }
    
    /// Compute action probabilities for a state with multiple actions.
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
        
        // Encode state once
        let state_features = self.encode_states(card_embeddings, &[state], device);
        
        // Replicate state features for each action
        let state_features_expanded = state_features.repeat_dim(0, num_actions);
        
        // Encode all actions
        let action_features = self.encode_actions(card_embeddings, actions, device);
        
        // Get scores
        let scores = self.forward_policy(state_features_expanded, action_features);
        let scores_flat = scores.flatten::<1>(0, 1);
        
        // Apply temperature and softmax
        let scaled = scores_flat / temperature;
        let probs = softmax(scaled, 0);
        
        probs.to_data().to_vec::<f32>().unwrap()
    }
    
    /// Compute action probabilities for multiple states in a single batched forward pass.
    /// 
    /// This is much more efficient than calling `action_probabilities` repeatedly
    /// because it batches all state encoding and policy forward passes together.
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
        
        // Count total actions and track offsets
        let action_counts: Vec<usize> = actions_per_state.iter().map(|a| a.len()).collect();
        let total_actions: usize = action_counts.iter().sum();
        
        if total_actions == 0 {
            return action_counts.iter().map(|_| vec![]).collect();
        }
        
        // Encode all states at once: [batch_size, hidden_size]
        let state_features = self.encode_states(card_embeddings, states, device);
        
        // Build expansion indices to replicate each state for its actions
        let mut expansion_indices: Vec<i32> = Vec::with_capacity(total_actions);
        for (state_idx, &num_actions) in action_counts.iter().enumerate() {
            for _ in 0..num_actions {
                expansion_indices.push(state_idx as i32);
            }
        }
        
        let expansion_tensor = Tensor::<B, 1, Int>::from_ints(expansion_indices.as_slice(), device);
        let expanded_states = state_features.select(0, expansion_tensor);
        
        // Flatten all actions and encode together
        let all_actions: Vec<BalatroMove> = actions_per_state.iter().flatten().copied().collect();
        let action_features = self.encode_actions(card_embeddings, &all_actions, device);
        
        // Single batched forward pass for all state-action pairs
        let all_scores = self.forward_policy(expanded_states, action_features);
        let all_scores_flat = all_scores.flatten::<1>(0, 1);
        
        // Apply temperature
        let scaled_scores = all_scores_flat / temperature;
        
        // Compute softmax per state using padded tensor approach
        let max_actions = *action_counts.iter().max().unwrap_or(&1);
        
        // Build scatter indices and validity mask
        let mut scatter_indices: Vec<i32> = Vec::with_capacity(total_actions);
        let mut valid_mask_data = vec![0.0f32; batch_size * max_actions];
        
        for (state_idx, &num_actions) in action_counts.iter().enumerate() {
            for action_idx in 0..num_actions {
                scatter_indices.push((state_idx * max_actions + action_idx) as i32);
                valid_mask_data[state_idx * max_actions + action_idx] = 1.0;
            }
        }
        
        let valid_mask = Tensor::<B, 1>::from_floats(valid_mask_data.as_slice(), device)
            .reshape([batch_size, max_actions]);
        let invalid_bias = (valid_mask.clone() - 1.0) * 1e9;
        
        // Scatter scores into padded tensor
        let zero_base = Tensor::<B, 1>::zeros([batch_size * max_actions], device);
        let scatter_idx_tensor = Tensor::<B, 1, Int>::from_ints(scatter_indices.as_slice(), device);
        let padded_scores_flat = zero_base.scatter(0, scatter_idx_tensor, scaled_scores, burn::tensor::IndexingUpdateOp::Add);
        let padded_scores = padded_scores_flat.reshape([batch_size, max_actions]) + invalid_bias;
        
        // Softmax per row
        let probs = softmax(padded_scores, 1) * valid_mask;
        
        // Extract results back to CPU
        let probs_data = probs.to_data().to_vec::<f32>().unwrap();
        
        // Split into per-state probability vectors
        let mut result = Vec::with_capacity(batch_size);
        for (state_idx, &num_actions) in action_counts.iter().enumerate() {
            let start = state_idx * max_actions;
            let state_probs: Vec<f32> = probs_data[start..start + num_actions].to_vec();
            result.push(state_probs);
        }
        
        result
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
    fn test_aggregate_empty_cardset() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let empty = CardSet::empty();
        
        let result = DeepSetsModel::<TestBackend>::aggregate_cards(&embeddings, empty, &device);
        let dims = result.dims();
        
        assert_eq!(dims[0], config.hidden_size);
        // All zeros for empty set
        let data = result.to_data().to_vec::<f32>().unwrap();
        assert!(data.iter().all(|&x| x == 0.0));
    }
    
    #[test]
    fn test_aggregate_single_card() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let single = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        
        let result = DeepSetsModel::<TestBackend>::aggregate_cards(&embeddings, single, &device);
        let dims = result.dims();
        
        assert_eq!(dims[0], config.hidden_size);
    }
    
    #[test]
    fn test_aggregate_is_mean_of_individual() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        
        let card1 = Card::new(Suit::Spades, Rank::Ace);
        let card2 = Card::new(Suit::Hearts, Rank::King);
        
        let single1 = CardSet::empty().insert(card1);
        let single2 = CardSet::empty().insert(card2);
        let combined = single1.insert(card2);
        
        let repr1 = DeepSetsModel::<TestBackend>::aggregate_cards(&embeddings, single1, &device);
        let repr2 = DeepSetsModel::<TestBackend>::aggregate_cards(&embeddings, single2, &device);
        let repr_combined = DeepSetsModel::<TestBackend>::aggregate_cards(&embeddings, combined, &device);
        
        // Combined should equal mean of individuals (sum / 2)
        let mean = (repr1 + repr2) / 2.0;
        let diff = (repr_combined - mean).abs().sum().into_scalar().elem::<f32>();
        
        assert!(diff < 1e-5, "Aggregate should be mean of individual embeddings");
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
        assert_eq!(dims[1], config.hidden_size);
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
        assert_eq!(dims[1], config.hidden_size);
    }
    
    #[test]
    fn test_encode_actions_play() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards)];
        
        let encoded = model.encode_actions(&embeddings, &actions, &device);
        let dims = encoded.dims();
        
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], config.hidden_size + ACTION_TYPE_DIM);
    }
    
    #[test]
    fn test_encode_actions_discard() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let cards = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let actions = vec![BalatroMove::Discard(cards)];
        
        let encoded = model.encode_actions(&embeddings, &actions, &device);
        let dims = encoded.dims();
        
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], config.hidden_size + ACTION_TYPE_DIM);
    }
    
    #[test]
    fn test_forward_policy_shape() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = create_test_config();
        let model: DeepSetsModel<TestBackend> = config.init_deepsets(&device);
        
        let embeddings = model.compute_all_card_embeddings(&device);
        let state = create_test_state();
        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards)];
        
        let state_features = model.encode_states(&embeddings, &[&state], &device);
        let action_features = model.encode_actions(&embeddings, &actions, &device);
        
        let scores = model.forward_policy(state_features, action_features);
        let dims = scores.dims();
        
        assert_eq!(dims[0], 1);
        assert_eq!(dims[1], 1);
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

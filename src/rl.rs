//! Neural network model and RL utilities for PPO training.
//!
//! This module contains:
//! - The actor-critic neural network model
//! - Batch encoding utilities for states and actions
//! - PPO configuration
//! - GAE (Generalized Advantage Estimation) computation
//!
//! The model accepts card indices directly and performs embedding lookup
//! on the GPU as part of the forward pass.

use burn::prelude::{Backend, Config, Module, Tensor, Int};
use crate::embedding::{CardEmbedding, CardEmbeddingConfig, CARD_EMBED_DIM};
use crate::game::{BalatroMove, BalatroState};
use crate::low_level::card_to_index;
use crate::trajectory::GameTrajectory;

// ============================================================================
// Encoding Constants
// ============================================================================

/// Number of scalar features in state encoding
pub const NUM_SCALARS: usize = 3; // score_ratio, hands_left, discards_left

/// State encoding size: scalars + hand_embed + deck_embed
pub const STATE_SIZE: usize = NUM_SCALARS + CARD_EMBED_DIM + CARD_EMBED_DIM; // 11

/// Action encoding size: move_type + cards_embed
pub const ACTION_SIZE: usize = 1 + CARD_EMBED_DIM; // 5

// ============================================================================
// Neural Network Model
// ============================================================================

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        let card_embedding = CardEmbeddingConfig::new().init(device);
        
        // Shared backbone for state encoding (2 hidden layers)
        let state_encoder1 = burn::nn::LinearConfig::new(STATE_SIZE, self.hidden_size).init(device);
        let gelu1 = burn::nn::Gelu::new();
        let state_encoder2 = burn::nn::LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let gelu2 = burn::nn::Gelu::new();
        
        // Policy head: takes state features + action (1 hidden layer)
        let policy_hidden = burn::nn::LinearConfig::new(self.hidden_size + ACTION_SIZE, self.hidden_size).init(device);
        let gelu3 = burn::nn::Gelu::new();
        let policy_output = burn::nn::LinearConfig::new(self.hidden_size, 1).init(device);
        
        // Value head: takes state features (1 hidden layer)
        let value_hidden = burn::nn::LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let gelu4 = burn::nn::Gelu::new();
        let value_output = burn::nn::LinearConfig::new(self.hidden_size, 1).init(device);

        Model {
            card_embedding,
            state_encoder1,
            gelu1,
            state_encoder2,
            gelu2,
            policy_hidden,
            gelu3,
            policy_output,
            value_hidden,
            gelu4,
            value_output,
        }
    }
}

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    /// Card embedding layer (shared for all card sets)
    pub card_embedding: CardEmbedding<B>,
    
    // Shared state encoder (2 hidden layers)
    state_encoder1: burn::nn::Linear<B>,
    gelu1: burn::nn::Gelu,
    state_encoder2: burn::nn::Linear<B>,
    gelu2: burn::nn::Gelu,
    
    // Policy head (1 hidden layer)
    policy_hidden: burn::nn::Linear<B>,
    gelu3: burn::nn::Gelu,
    policy_output: burn::nn::Linear<B>,
    
    // Value head (1 hidden layer)
    value_hidden: burn::nn::Linear<B>,
    gelu4: burn::nn::Gelu,
    value_output: burn::nn::Linear<B>,
}

impl<B: Backend> Model<B> {
    /// Forward pass for policy: takes encoded state + action tensors, returns action scores.
    pub fn forward_policy(&self, state: Tensor<B, 2>, action: Tensor<B, 2>) -> Tensor<B, 2> {
        let state_features = self.state_encoder1.forward(state);
        let state_features = self.gelu1.forward(state_features);
        let state_features = self.state_encoder2.forward(state_features);
        let state_features = self.gelu2.forward(state_features);
        
        let combined = Tensor::cat(vec![state_features, action], 1);
        
        let x = self.policy_hidden.forward(combined);
        let x = self.gelu3.forward(x);
        self.policy_output.forward(x)
    }
    
    /// Forward pass for value: takes encoded state tensor, returns state value.
    pub fn forward_value(&self, state: Tensor<B, 2>) -> Tensor<B, 2> {
        let state_features = self.state_encoder1.forward(state);
        let state_features = self.gelu1.forward(state_features);
        let state_features = self.state_encoder2.forward(state_features);
        let state_features = self.gelu2.forward(state_features);
        
        let x = self.value_hidden.forward(state_features);
        let x = self.gelu4.forward(x);
        self.value_output.forward(x)
    }

    /// Encode a batch of states into tensor format.
    ///
    /// Performs embedding lookup for card sets on GPU.
    pub fn encode_states(&self, states: &[&BalatroState], device: &B::Device) -> Tensor<B, 2> {
        let batch_size = states.len();
        if batch_size == 0 {
            return Tensor::zeros([0, STATE_SIZE], device);
        }

        // Collect scalars
        let mut scalars = Vec::with_capacity(batch_size * NUM_SCALARS);
        for state in states {
            let encoded = state.encode_scalars();
            scalars.push(encoded[0] as f32);
            scalars.push(encoded[1] as f32);
            scalars.push(encoded[2] as f32);
        }
        let scalars_tensor = Tensor::<B, 1>::from_floats(scalars.as_slice(), device)
            .reshape([batch_size, NUM_SCALARS]);

        // Collect hand indices
        let mut hand_indices = Vec::new();
        let mut hand_boundaries = vec![0];
        for state in states {
            for card in state.hand.iter() {
                hand_indices.push(card_to_index(card) as i32);
            }
            hand_boundaries.push(hand_indices.len());
        }
        let hand_indices_tensor = Tensor::<B, 1, Int>::from_ints(hand_indices.as_slice(), device);
        let hand_embeds = self.card_embedding.encode_cardsets_batched(hand_indices_tensor, &hand_boundaries, device);

        // Collect deck indices
        let mut deck_indices = Vec::new();
        let mut deck_boundaries = vec![0];
        for state in states {
            for card in state.deck.iter() {
                deck_indices.push(card_to_index(card) as i32);
            }
            deck_boundaries.push(deck_indices.len());
        }
        let deck_indices_tensor = Tensor::<B, 1, Int>::from_ints(deck_indices.as_slice(), device);
        let deck_embeds = self.card_embedding.encode_cardsets_batched(deck_indices_tensor, &deck_boundaries, device);

        // Concatenate: [scalars, hand_embed, deck_embed]
        Tensor::cat(vec![scalars_tensor, hand_embeds, deck_embeds], 1)
    }

    /// Encode a batch of actions into tensor format.
    pub fn encode_actions(&self, actions: &[BalatroMove], device: &B::Device) -> Tensor<B, 2> {
        let batch_size = actions.len();
        if batch_size == 0 {
            return Tensor::zeros([0, ACTION_SIZE], device);
        }

        // Collect move types
        let mut move_types = Vec::with_capacity(batch_size);
        let mut card_indices = Vec::new();
        let mut card_boundaries = vec![0];

        for action in actions {
            let (move_type, cards) = match action {
                BalatroMove::Play(cards) => (1.0f32, *cards),
                BalatroMove::Discard(cards) => (0.0f32, *cards),
            };
            move_types.push(move_type);
            for card in cards.iter() {
                card_indices.push(card_to_index(card) as i32);
            }
            card_boundaries.push(card_indices.len());
        }

        let move_types_tensor = Tensor::<B, 1>::from_floats(move_types.as_slice(), device)
            .reshape([batch_size, 1]);
        let card_indices_tensor = Tensor::<B, 1, Int>::from_ints(card_indices.as_slice(), device);
        let card_embeds = self.card_embedding.encode_cardsets_batched(card_indices_tensor, &card_boundaries, device);

        Tensor::cat(vec![move_types_tensor, card_embeds], 1)
    }

    /// Replicate a state tensor for batched policy evaluation with multiple actions.
    pub fn replicate_state(&self, state: Tensor<B, 2>, num_actions: usize) -> Tensor<B, 2> {
        state.repeat_dim(0, num_actions)
    }
}

// ============================================================================
// Generalized Advantage Estimation (GAE)
// ============================================================================

/// Compute Generalized Advantage Estimation for a game trajectory.
///
/// GAE balances bias and variance in advantage estimation:
/// - `gamma`: discount factor (typically 0.99)
/// - `lambda`: GAE parameter (typically 0.95)
///
/// Returns advantages for each step.
pub fn compute_gae(trajectory: &GameTrajectory, gamma: f32, lambda: f32) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut advantages = vec![0.0; n];
    let mut gae = 0.0;

    for t in (0..n).rev() {
        let reward = if t == n - 1 {
            trajectory.terminal_reward
        } else {
            0.0 // Only terminal rewards in this formulation
        };

        let next_value = if t == n - 1 {
            0.0
        } else {
            trajectory.steps[t + 1].value_estimate
        };

        let delta = reward + gamma * next_value - trajectory.steps[t].value_estimate;
        gae = delta + gamma * lambda * gae;
        advantages[t] = gae;
    }

    advantages
}

/// Compute discounted returns for each step.
///
/// Returns G_t = gamma^(T-t) * R_terminal for each step t.
pub fn compute_returns(trajectory: &GameTrajectory, gamma: f32) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut returns = vec![0.0; n];
    let mut g = trajectory.terminal_reward;

    for t in (0..n).rev() {
        returns[t] = g;
        g *= gamma;
    }

    returns
}

// ============================================================================
// PPO Configuration
// ============================================================================

/// Configuration for PPO (Proximal Policy Optimization) training.
#[derive(Debug, Clone)]
pub struct PPOConfig {
    /// Learning rate for optimizer
    pub learning_rate: f64,
    /// Discount factor for future rewards
    pub gamma: f64,
    /// GAE lambda parameter
    pub lambda: f64,
    /// Value loss coefficient
    pub value_coef: f64,
    /// Entropy bonus coefficient (encourages exploration)
    pub entropy_coef: f64,
    /// PPO clipping epsilon
    pub clip_epsilon: f64,
    /// Maximum gradient norm (for clipping)
    #[allow(dead_code)]
    pub max_grad_norm: f64,
    /// Number of training epochs per iteration
    pub epochs: usize,
    /// Mini-batch size for training
    pub batch_size: usize,
    /// Weight decay for regularization
    pub weight_decay: f64,
}

impl Default for PPOConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            value_coef: 0.5,
            entropy_coef: 0.01,
            clip_epsilon: 0.2,
            max_grad_norm: 0.5,
            epochs: 4,
            batch_size: 64,
            weight_decay: 1e-4,
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::low_level::CardSet;
    use crate::trajectory::GameStep;

    fn create_test_state(score: u16, target: u16) -> BalatroState {
        BalatroState {
            target_score: target,
            score,
            discards_left: 3,
            hands_left: 4,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        }
    }

    fn create_test_trajectory(values: &[f32], terminal_reward: f32) -> GameTrajectory {
        let mut traj = GameTrajectory::new(300);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));

        for (i, &value) in values.iter().enumerate() {
            traj.add_step(GameStep {
                state: create_test_state(i as u16 * 50, 300),
                legal_moves: vec![action],
                action_index: 0,
                value_estimate: value,
                log_prob: -1.0,
            });
        }
        traj.final_score = 300;
        traj.terminal_reward = terminal_reward;
        traj
    }

    #[test]
    fn test_compute_returns_single_step() {
        let traj = create_test_trajectory(&[0.5], 1.0);
        let returns = compute_returns(&traj, 0.99);

        assert_eq!(returns.len(), 1);
        assert!((returns[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_two_steps() {
        let traj = create_test_trajectory(&[0.5, 0.7], 1.0);
        let gamma = 0.99;
        let returns = compute_returns(&traj, gamma);

        assert_eq!(returns.len(), 2);
        assert!((returns[1] - 1.0).abs() < 1e-6);
        assert!((returns[0] - gamma * 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_multiple_steps() {
        let traj = create_test_trajectory(&[0.3, 0.5, 0.7], 2.0);
        let gamma = 0.9;
        let returns = compute_returns(&traj, gamma);

        assert_eq!(returns.len(), 3);
        assert!((returns[2] - 2.0).abs() < 1e-6);
        assert!((returns[1] - gamma * 2.0).abs() < 1e-6);
        assert!((returns[0] - gamma * gamma * 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_zero_terminal_reward() {
        let traj = create_test_trajectory(&[0.5, 0.7], 0.0);
        let returns = compute_returns(&traj, 0.99);

        assert!((returns[0] - 0.0).abs() < 1e-6);
        assert!((returns[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_single_step() {
        let traj = create_test_trajectory(&[0.8], 1.0);
        let advantages = compute_gae(&traj, 0.99, 0.95);

        assert_eq!(advantages.len(), 1);
        let expected_advantage = 1.0 - 0.8;
        assert!((advantages[0] - expected_advantage).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_two_steps() {
        let traj = create_test_trajectory(&[0.5, 0.7], 1.0);
        let gamma = 0.99;
        let lambda = 0.95;
        let advantages = compute_gae(&traj, gamma, lambda);

        assert_eq!(advantages.len(), 2);

        let delta_1 = 1.0 - 0.7;
        let expected_adv_1 = delta_1;

        let delta_0 = gamma * 0.7 - 0.5;
        let expected_adv_0 = delta_0 + gamma * lambda * delta_1;

        assert!(
            (advantages[1] - expected_adv_1).abs() < 1e-6,
            "Expected {}, got {}",
            expected_adv_1,
            advantages[1]
        );
        assert!(
            (advantages[0] - expected_adv_0).abs() < 1e-6,
            "Expected {}, got {}",
            expected_adv_0,
            advantages[0]
        );
    }

    #[test]
    fn test_compute_gae_perfect_value_estimates() {
        let gamma: f32 = 0.99;
        let terminal_reward: f32 = 1.0;

        let v0 = gamma * gamma * terminal_reward;
        let v1 = gamma * terminal_reward;
        let v2 = terminal_reward;

        let traj = create_test_trajectory(&[v0, v1, v2], terminal_reward);
        let advantages = compute_gae(&traj, gamma, 0.95);

        for (i, &adv) in advantages.iter().enumerate() {
            assert!(
                adv.abs() < 1e-5,
                "Step {}: advantage {} should be near zero",
                i,
                adv
            );
        }
    }
}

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

#![allow(dead_code)]

use burn::prelude::{Backend, Config, Module, Tensor};
use crate::embedding::{encode_cardset_binary, CARD_SET_DIM};
use crate::game::{BalatroMove, BalatroState};
use crate::trajectory::GameTrajectory;

// ============================================================================
// Encoding Constants
// ============================================================================

/// Number of scalar features in state encoding
pub const NUM_SCALARS: usize = 3; // score_ratio, hands_left, discards_left

/// State encoding size: scalars + hand_binary + deck_binary
pub const STATE_SIZE: usize = NUM_SCALARS + CARD_SET_DIM + CARD_SET_DIM; // 3 + 52 + 52 = 107

/// Action encoding size: move_type + cards_binary
pub const ACTION_SIZE: usize = 1 + CARD_SET_DIM; // 1 + 52 = 53

// ============================================================================
// Neural Network Model
// ============================================================================

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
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

    /// Encode a batch of states into tensor format using binary card encoding.
    pub fn encode_states(states: &[&BalatroState], device: &B::Device) -> Tensor<B, 2> {
        let batch_size = states.len();
        if batch_size == 0 {
            return Tensor::zeros([0, STATE_SIZE], device);
        }

        // Build flat buffer: [scalars, hand_binary, deck_binary] for each state
        let mut data = Vec::with_capacity(batch_size * STATE_SIZE);
        for state in states {
            // Scalars
            data.extend_from_slice(&state.encode_scalars());
            // Hand binary encoding
            data.extend_from_slice(&encode_cardset_binary(&state.hand));
            // Deck binary encoding
            data.extend_from_slice(&encode_cardset_binary(&state.deck));
        }

        Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([batch_size, STATE_SIZE])
    }

    /// Encode a batch of actions into tensor format using binary card encoding.
    pub fn encode_actions(actions: &[BalatroMove], device: &B::Device) -> Tensor<B, 2> {
        let batch_size = actions.len();
        if batch_size == 0 {
            return Tensor::zeros([0, ACTION_SIZE], device);
        }

        // Build flat buffer: [move_type, cards_binary] for each action
        let mut data = Vec::with_capacity(batch_size * ACTION_SIZE);
        for action in actions {
            let (move_type, cards) = match action {
                BalatroMove::Play(cards) => (1.0f32, *cards),
                BalatroMove::Discard(cards) => (0.0f32, *cards),
            };
            data.push(move_type);
            data.extend_from_slice(&encode_cardset_binary(&cards));
        }

        Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([batch_size, ACTION_SIZE])
    }

    /// Replicate a state tensor for batched policy evaluation with multiple actions.
    pub fn replicate_state(state: Tensor<B, 2>, num_actions: usize) -> Tensor<B, 2> {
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
        // Terminal reward at last step, plus any step-level shaping rewards
        let reward = if t == n - 1 {
            trajectory.terminal_reward + trajectory.steps[t].step_reward
        } else {
            trajectory.steps[t].step_reward
        };

        let next_value = if t == n - 1 {
            0.0
        } else {
            trajectory.steps[t + 1].value_estimate
        };

        // Guard against NaN from diverged model
        let current_value = trajectory.steps[t].value_estimate;
        if current_value.is_nan() || next_value.is_nan() || reward.is_nan() {
            // If model has diverged, return zero advantages to trigger early detection
            return vec![0.0; n];
        }

        let delta = reward + gamma * next_value - current_value;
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
    /// Number of training epochs per iteration
    pub epochs: usize,
    /// Mini-batch size for training
    pub batch_size: usize,
    /// Weight decay for regularization
    pub weight_decay: f64,
    /// Maximum gradient norm for clipping (0.0 = disabled)
    pub max_grad_norm: f64,
}

impl Default for PPOConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.0003,  // Higher LR for faster learning
            gamma: 0.99,
            lambda: 0.95,
            value_coef: 0.5,
            entropy_coef: 0.01,    // Lower entropy for exploitation
            clip_epsilon: 0.2,     // Standard clip range
            epochs: 4,             // More epochs per batch for faster learning
            batch_size: 64,
            weight_decay: 1e-4,
            max_grad_norm: 0.5,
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
    use burn::module::Module;
    use burn::prelude::ElementConversion;
    use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};

    type TestBackend = burn::backend::LibTorch;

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

    fn create_state_with_cards() -> BalatroState {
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

    // =========================================================================
    // Integration Tests: Model Save/Load
    // =========================================================================

    #[test]
    fn test_model_save_load_roundtrip() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = ModelConfig { hidden_size: 64 };
        let model: Model<TestBackend> = config.init(&device);

        // Save model to temp file
        let temp_dir = std::env::temp_dir();
        let model_path = temp_dir.join("test_model_roundtrip");
        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        
        model.clone().save_file(&model_path, &recorder)
            .expect("Failed to save model");

        // Load model back
        let loaded_model: Model<TestBackend> = config
            .init(&device)
            .load_file(&model_path, &recorder, &device)
            .expect("Failed to load model");

        // Verify loaded model produces same output
        let state = create_state_with_cards();
        let states = vec![&state];
        
        let orig_state_tensor = Model::<TestBackend>::encode_states(&states, &device);
        let orig_value = model.forward_value(orig_state_tensor.clone());
        
        let loaded_state_tensor = Model::<TestBackend>::encode_states(&states, &device);
        let loaded_value = loaded_model.forward_value(loaded_state_tensor);

        let orig_val: f32 = orig_value.into_scalar().elem();
        let loaded_val: f32 = loaded_value.into_scalar().elem();
        
        assert!(
            (orig_val - loaded_val).abs() < 1e-5,
            "Loaded model produces different output: {} vs {}",
            orig_val,
            loaded_val
        );

        // Cleanup
        let _ = std::fs::remove_file(format!("{}.mpk", model_path.display()));
    }

    // =========================================================================
    // Integration Tests: Encoding
    // =========================================================================

    #[test]
    fn test_encode_states_dimensions() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let state = create_state_with_cards();
        let states = vec![&state];

        let tensor = Model::<TestBackend>::encode_states(&states, &device);
        let dims = tensor.dims();

        assert_eq!(dims[0], 1, "Batch size should be 1");
        assert_eq!(dims[1], STATE_SIZE, "State size should be {}", STATE_SIZE);
    }

    #[test]
    fn test_encode_states_batch() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let state1 = create_state_with_cards();
        let state2 = create_test_state(50, 300);
        let states = vec![&state1, &state2];

        let tensor = Model::<TestBackend>::encode_states(&states, &device);
        let dims = tensor.dims();

        assert_eq!(dims[0], 2, "Batch size should be 2");
        assert_eq!(dims[1], STATE_SIZE, "State size should be {}", STATE_SIZE);
    }

    #[test]
    fn test_encode_actions_dimensions() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let cards = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        let actions = vec![
            BalatroMove::Play(cards),
            BalatroMove::Discard(cards),
        ];

        let tensor = Model::<TestBackend>::encode_actions(&actions, &device);
        let dims = tensor.dims();

        assert_eq!(dims[0], 2, "Batch size should be 2");
        assert_eq!(dims[1], ACTION_SIZE, "Action size should be {}", ACTION_SIZE);
    }

    // =========================================================================
    // Integration Tests: Forward Pass
    // =========================================================================

    #[test]
    fn test_forward_value_dimensions() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = ModelConfig { hidden_size: 64 };
        let model: Model<TestBackend> = config.init(&device);

        let state = create_state_with_cards();
        let states = vec![&state];
        let state_tensor = Model::<TestBackend>::encode_states(&states, &device);

        let value = model.forward_value(state_tensor);
        let dims = value.dims();

        assert_eq!(dims[0], 1, "Batch size should be 1");
        assert_eq!(dims[1], 1, "Value output should be scalar per batch");
    }

    #[test]
    fn test_forward_policy_dimensions() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = ModelConfig { hidden_size: 64 };
        let model: Model<TestBackend> = config.init(&device);

        let state = create_state_with_cards();
        let states = vec![&state];
        let state_tensor = Model::<TestBackend>::encode_states(&states, &device);

        let cards = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let actions = vec![BalatroMove::Play(cards)];
        let action_tensor = Model::<TestBackend>::encode_actions(&actions, &device);

        let policy = model.forward_policy(state_tensor, action_tensor);
        let dims = policy.dims();

        assert_eq!(dims[0], 1, "Batch size should be 1");
        assert_eq!(dims[1], 1, "Policy output should be scalar per state-action");
    }

    #[test]
    fn test_forward_policy_batch() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = ModelConfig { hidden_size: 64 };
        let model: Model<TestBackend> = config.init(&device);

        let state = create_state_with_cards();
        let states = vec![&state];
        let state_tensor = Model::<TestBackend>::encode_states(&states, &device);

        // Multiple actions for same state
        let cards1 = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace));
        let cards2 = CardSet::empty().insert(Card::new(Suit::Hearts, Rank::King));
        let actions = vec![
            BalatroMove::Play(cards1),
            BalatroMove::Play(cards2),
            BalatroMove::Discard(cards1),
        ];
        let action_tensor = Model::<TestBackend>::encode_actions(&actions, &device);

        // Replicate state for each action
        let expanded_state = Model::<TestBackend>::replicate_state(state_tensor, 3);
        
        let policy = model.forward_policy(expanded_state, action_tensor);
        let dims = policy.dims();

        assert_eq!(dims[0], 3, "Batch size should be 3");
        assert_eq!(dims[1], 1, "Policy output should be scalar per state-action");
    }

    #[test]
    fn test_model_deterministic() {
        let device = burn::backend::libtorch::LibTorchDevice::Cpu;
        let config = ModelConfig { hidden_size: 64 };
        let model: Model<TestBackend> = config.init(&device);

        let state = create_state_with_cards();
        let states = vec![&state];

        // Run forward pass twice
        let tensor1 = Model::<TestBackend>::encode_states(&states, &device);
        let value1 = model.forward_value(tensor1);

        let tensor2 = Model::<TestBackend>::encode_states(&states, &device);
        let value2 = model.forward_value(tensor2);

        let v1: f32 = value1.into_scalar().elem();
        let v2: f32 = value2.into_scalar().elem();

        assert!(
            (v1 - v2).abs() < 1e-6,
            "Model should be deterministic: {} vs {}",
            v1,
            v2
        );
    }

    fn create_test_trajectory(values: &[f32], terminal_reward: f32) -> GameTrajectory {
        let mut traj = GameTrajectory::new(300);
        let action = BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));

        for (i, &value) in values.iter().enumerate() {
            traj.add_step(GameStep {
                state: create_test_state(i as u16 * 50, 300),
                action_index: 0,
                value_estimate: value,
                log_prob: -1.0,
                step_reward: 0.0,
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

//! Neural network model and encoded trajectory types for PPO training.
//!
//! This module contains:
//! - The actor-critic neural network model
//! - Encoded trajectory types (tensor-ready data for training)
//! - PPO configuration
//!
//! For game-level trajectory types, see the `trajectory` module.

use burn::prelude::{Backend, Config, Module};
use crate::embedding::{CardEncoder, CardEncoderConfig};
use crate::trajectory::GameTrajectory;

// ============================================================================
// Encoding Constants
// ============================================================================

/// State encoding size:
/// - score_ratio: 1
/// - hands_left: 1  
/// - discards_left: 1
/// - hand_encoding: 4 (card embedding sum)
/// - deck_encoding: 4 (card embedding sum)
pub const STATE_SIZE: usize = 3 + 4 + 4; // 11

/// Action encoding size:
/// - move_type: 1 (Play=1.0, Discard=0.0)
/// - card_encoding: 4 (card embedding sum)
pub const ACTION_SIZE: usize = 1 + 4; // 5

// ============================================================================
// Neural Network Model
// ============================================================================

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        // Initialize card encoder with direct 52-card embedding
        let card_encoder = CardEncoderConfig::new().init(device);
        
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
            card_encoder,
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
    // DeepSets card encoder (shared for all card sets)
    pub card_encoder: CardEncoder<B>,
    
    // Shared state encoder (2 hidden layers)
    pub state_encoder1: burn::nn::Linear<B>,
    pub gelu1: burn::nn::Gelu,
    pub state_encoder2: burn::nn::Linear<B>,
    pub gelu2: burn::nn::Gelu,
    
    // Policy head (1 hidden layer)
    pub policy_hidden: burn::nn::Linear<B>,
    pub gelu3: burn::nn::Gelu,
    pub policy_output: burn::nn::Linear<B>,
    
    // Value head (1 hidden layer)
    pub value_hidden: burn::nn::Linear<B>,
    pub gelu4: burn::nn::Gelu,
    pub value_output: burn::nn::Linear<B>,
}

impl<B: Backend> Model<B> {
    /// Forward pass for policy: takes state encoding + action encoding, returns action score
    pub fn forward_policy(&self, state: burn::tensor::Tensor<B, 2>, action: burn::tensor::Tensor<B, 2>) -> burn::tensor::Tensor<B, 2> {
        // 2-layer state encoder
        let state_features = self.state_encoder1.forward(state);
        let state_features = self.gelu1.forward(state_features);
        let state_features = self.state_encoder2.forward(state_features);
        let state_features = self.gelu2.forward(state_features);
        
        // Concatenate state features with action encoding
        let combined = burn::tensor::Tensor::cat(vec![state_features, action], 1);
        
        // 1-layer policy head
        let x = self.policy_hidden.forward(combined);
        let x = self.gelu3.forward(x);
        self.policy_output.forward(x)
    }
    
    /// Forward pass for value: takes only state encoding, returns state value
    pub fn forward_value(&self, state: burn::tensor::Tensor<B, 2>) -> burn::tensor::Tensor<B, 2> {
        // 2-layer state encoder
        let state_features = self.state_encoder1.forward(state);
        let state_features = self.gelu1.forward(state_features);
        let state_features = self.state_encoder2.forward(state_features);
        let state_features = self.gelu2.forward(state_features);
        
        // 1-layer value head
        let x = self.value_hidden.forward(state_features);
        let x = self.gelu4.forward(x);
        self.value_output.forward(x)
    }
}

// ============================================================================
// Encoded Trajectory Types (for training)
// ============================================================================

/// A single step with tensor-encoded state and actions.
///
/// This is the NN-ready format used during training. For game-level
/// representations, see `trajectory::GameStep`.
#[derive(Debug, Clone)]
pub struct EncodedStep {
    /// Encoded state vector [STATE_SIZE]
    pub state: Vec<f32>,
    /// Encoded chosen action vector [ACTION_SIZE]
    pub action: Vec<f32>,
    /// Value estimate from critic
    pub value: f32,
    /// Log probability of chosen action
    pub log_prob: f32,
    /// All legal action encodings (for recomputing probabilities)
    pub all_actions: Vec<Vec<f32>>,
    /// Index of chosen action in `all_actions`
    pub action_index: usize,
}

/// A trajectory with tensor-encoded states and actions.
///
/// This is created by encoding a `GameTrajectory` and is used directly
/// for PPO training.
#[derive(Debug, Clone)]
pub struct EncodedTrajectory {
    pub steps: Vec<EncodedStep>,
    pub terminal_reward: f32,
    pub final_score: u16,
    pub target_score: u16,
}

impl EncodedTrajectory {
    /// Create a new empty encoded trajectory
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            terminal_reward: 0.0,
            final_score: 0,
            target_score: 0,
        }
    }

    /// Add an encoded step
    pub fn add_step(&mut self, step: EncodedStep) {
        self.steps.push(step);
    }

    /// Check if the game was won
    pub fn is_win(&self) -> bool {
        self.final_score >= self.target_score
    }
}

// ============================================================================
// Generalized Advantage Estimation (GAE)
// ============================================================================

/// Compute Generalized Advantage Estimation for an encoded trajectory.
///
/// GAE balances bias and variance in advantage estimation:
/// - `gamma`: discount factor (typically 0.99)
/// - `lambda`: GAE parameter (typically 0.95)
///
/// Returns advantages for each step.
pub fn compute_gae(trajectory: &EncodedTrajectory, gamma: f32, lambda: f32) -> Vec<f32> {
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
            trajectory.steps[t + 1].value
        };

        let delta = reward + gamma * next_value - trajectory.steps[t].value;
        gae = delta + gamma * lambda * gae;
        advantages[t] = gae;
    }

    advantages
}

/// Compute discounted returns for each step.
///
/// Returns G_t = gamma^(T-t) * R_terminal for each step t.
pub fn compute_returns(trajectory: &EncodedTrajectory, gamma: f32) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut returns = vec![0.0; n];
    let mut g = trajectory.terminal_reward;

    for t in (0..n).rev() {
        returns[t] = g;
        g *= gamma;
    }

    returns
}

/// Compute GAE from a game-level trajectory using provided value estimates.
///
/// This allows computing GAE before full encoding, using only the value estimates
/// that were computed during collection.
pub fn compute_gae_from_game_trajectory(
    trajectory: &GameTrajectory,
    gamma: f32,
    lambda: f32,
) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut advantages = vec![0.0; n];
    let mut gae = 0.0;

    for t in (0..n).rev() {
        let reward = if t == n - 1 {
            trajectory.terminal_reward
        } else {
            0.0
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

/// Compute discounted returns from a game-level trajectory.
pub fn compute_returns_from_game_trajectory(trajectory: &GameTrajectory, gamma: f32) -> Vec<f32> {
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

    fn create_test_encoded_trajectory(
        steps: usize,
        values: Vec<f32>,
        terminal_reward: f32,
        target_score: u16,
        final_score: u16,
    ) -> EncodedTrajectory {
        let mut traj = EncodedTrajectory::new();
        traj.terminal_reward = terminal_reward;
        traj.target_score = target_score;
        traj.final_score = final_score;

        for i in 0..steps {
            let mut state = vec![0.0f32; STATE_SIZE];
            state[0] = (i as f32) / (steps as f32); // score_ratio
            state[1] = 0.5; // hands_left
            state[2] = 0.3; // discards_left

            traj.add_step(EncodedStep {
                state,
                action: vec![0.0f32; ACTION_SIZE],
                value: values[i],
                log_prob: -1.0,
                all_actions: vec![vec![0.0f32; ACTION_SIZE]],
                action_index: 0,
            });
        }

        traj
    }

    #[test]
    fn test_compute_returns_single_step() {
        let traj = create_test_encoded_trajectory(1, vec![0.5], 1.0, 300, 300);
        let returns = compute_returns(&traj, 0.99);

        assert_eq!(returns.len(), 1);
        assert!((returns[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_two_steps() {
        let traj = create_test_encoded_trajectory(2, vec![0.5, 0.7], 1.0, 300, 300);
        let gamma = 0.99;
        let returns = compute_returns(&traj, gamma);

        assert_eq!(returns.len(), 2);
        assert!((returns[1] - 1.0).abs() < 1e-6);
        assert!((returns[0] - gamma * 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_multiple_steps() {
        let traj = create_test_encoded_trajectory(3, vec![0.3, 0.5, 0.7], 2.0, 300, 300);
        let gamma = 0.9;
        let returns = compute_returns(&traj, gamma);

        assert_eq!(returns.len(), 3);
        assert!((returns[2] - 2.0).abs() < 1e-6);
        assert!((returns[1] - gamma * 2.0).abs() < 1e-6);
        assert!((returns[0] - gamma * gamma * 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_zero_terminal_reward() {
        let traj = create_test_encoded_trajectory(2, vec![0.5, 0.7], 0.0, 300, 150);
        let returns = compute_returns(&traj, 0.99);

        assert!((returns[0] - 0.0).abs() < 1e-6);
        assert!((returns[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_single_step() {
        let traj = create_test_encoded_trajectory(1, vec![0.8], 1.0, 300, 300);
        let advantages = compute_gae(&traj, 0.99, 0.95);

        assert_eq!(advantages.len(), 1);
        let expected_advantage = 1.0 - 0.8;
        assert!((advantages[0] - expected_advantage).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_two_steps() {
        let traj = create_test_encoded_trajectory(2, vec![0.5, 0.7], 1.0, 300, 300);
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

        let traj = create_test_encoded_trajectory(3, vec![v0, v1, v2], terminal_reward, 300, 300);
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

    #[test]
    fn test_encoded_trajectory_new() {
        let traj = EncodedTrajectory::new();
        assert_eq!(traj.steps.len(), 0);
        assert_eq!(traj.terminal_reward, 0.0);
        assert_eq!(traj.final_score, 0);
        assert_eq!(traj.target_score, 0);
    }

    #[test]
    fn test_encoded_trajectory_add_step() {
        let mut traj = EncodedTrajectory::new();
        let step = EncodedStep {
            state: vec![0.5; STATE_SIZE],
            action: vec![0.3; ACTION_SIZE],
            value: 0.7,
            log_prob: -1.5,
            all_actions: vec![vec![0.3; ACTION_SIZE], vec![0.4; ACTION_SIZE]],
            action_index: 0,
        };

        traj.add_step(step);
        assert_eq!(traj.steps.len(), 1);
        assert_eq!(traj.steps[0].value, 0.7);
    }

    #[test]
    fn test_encoded_trajectory_is_win() {
        let mut traj = EncodedTrajectory::new();
        traj.target_score = 300;
        traj.final_score = 350;
        assert!(traj.is_win());

        traj.final_score = 200;
        assert!(!traj.is_win());
    }

    // Tests for GAE from game trajectory
    mod game_trajectory_tests {
        use super::*;
        use crate::card::{Card, Rank, Suit};
        use crate::game::{BalatroMove, BalatroState};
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

        fn create_game_trajectory(
            value_estimates: &[f32],
            terminal_reward: f32,
        ) -> GameTrajectory {
            let mut traj = GameTrajectory::new(300);
            let action =
                BalatroMove::Play(CardSet::empty().insert(Card::new(Suit::Spades, Rank::Ace)));

            for (i, &value) in value_estimates.iter().enumerate() {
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
        fn test_gae_from_game_trajectory_single_step() {
            let traj = create_game_trajectory(&[0.8], 1.0);
            let advantages = compute_gae_from_game_trajectory(&traj, 0.99, 0.95);

            assert_eq!(advantages.len(), 1);
            let expected = 1.0 - 0.8;
            assert!((advantages[0] - expected).abs() < 1e-6);
        }

        #[test]
        fn test_gae_from_game_trajectory_two_steps() {
            let traj = create_game_trajectory(&[0.5, 0.7], 1.0);
            let gamma = 0.99;
            let lambda = 0.95;
            let advantages = compute_gae_from_game_trajectory(&traj, gamma, lambda);

            assert_eq!(advantages.len(), 2);

            let delta_1 = 1.0 - 0.7;
            let delta_0 = gamma * 0.7 - 0.5;
            let expected_adv_1 = delta_1;
            let expected_adv_0 = delta_0 + gamma * lambda * delta_1;

            assert!((advantages[1] - expected_adv_1).abs() < 1e-6);
            assert!((advantages[0] - expected_adv_0).abs() < 1e-6);
        }

        #[test]
        fn test_returns_from_game_trajectory_single_step() {
            let traj = create_game_trajectory(&[0.5], 1.0);
            let returns = compute_returns_from_game_trajectory(&traj, 0.99);

            assert_eq!(returns.len(), 1);
            assert!((returns[0] - 1.0).abs() < 1e-6);
        }

        #[test]
        fn test_returns_from_game_trajectory_multiple_steps() {
            let traj = create_game_trajectory(&[0.3, 0.5, 0.7], 2.0);
            let gamma = 0.9;
            let returns = compute_returns_from_game_trajectory(&traj, gamma);

            assert_eq!(returns.len(), 3);
            assert!((returns[2] - 2.0).abs() < 1e-6);
            assert!((returns[1] - gamma * 2.0).abs() < 1e-6);
            assert!((returns[0] - gamma * gamma * 2.0).abs() < 1e-6);
        }

        #[test]
        fn test_gae_matches_between_encoded_and_game() {
            // Create game trajectory
            let game_traj = create_game_trajectory(&[0.5, 0.6, 0.7], 1.0);

            // Create equivalent encoded trajectory
            let mut encoded_traj = EncodedTrajectory::new();
            encoded_traj.terminal_reward = 1.0;
            for &v in &[0.5, 0.6, 0.7] {
                encoded_traj.add_step(EncodedStep {
                    state: vec![0.0; STATE_SIZE],
                    action: vec![0.0; ACTION_SIZE],
                    value: v,
                    log_prob: -1.0,
                    all_actions: vec![],
                    action_index: 0,
                });
            }

            let game_gae = compute_gae_from_game_trajectory(&game_traj, 0.99, 0.95);
            let encoded_gae = compute_gae(&encoded_traj, 0.99, 0.95);

            // Should produce identical results
            for (g, e) in game_gae.iter().zip(encoded_gae.iter()) {
                assert!((g - e).abs() < 1e-6);
            }
        }
    }
}

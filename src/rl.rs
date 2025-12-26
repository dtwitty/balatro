use burn::prelude::{Backend, Config, Module};
use crate::embedding::{CardEncoder, CardEncoderConfig};

// State encoding using direct card embedding sum:
// - score_ratio: 1
// - hands_left: 1
// - discards_left: 1
// - hand_encoding: 4 (direct card embedding)
// - deck_encoding: 4 (direct card embedding)
pub const STATE_SIZE: usize = 3 + 4 + 4; // 11

// Action encoding without hand score:
// - move_type: 1 (Play=1, Discard=0.5, Pass=0)
// - hand_encoding: 4 (direct card embedding)
pub const ACTION_SIZE: usize = 1 + 4; // 5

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

/// A single step in a trajectory
#[derive(Debug, Clone)]
pub struct Step {
    pub state: Vec<f32>,
    pub action: Vec<f32>,
    pub value: f32,
    pub log_prob: f32,
    pub all_actions: Vec<Vec<f32>>, // All legal action encodings for recomputing probabilities
    pub action_index: usize, // Which action was chosen
}

/// A complete game trajectory
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub steps: Vec<Step>,
    pub terminal_reward: f32,
    pub final_score: u16,
    pub target_score: u16,
}

impl Trajectory {
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            terminal_reward: 0.0,
            final_score: 0,
            target_score: 0,
        }
    }
    
    pub fn add_step(&mut self, step: Step) {
        self.steps.push(step);
    }
    
    /// Create a hindsight trajectory by pretending the goal was the achieved score
    /// Only useful for failed trajectories - treats them as successes for a lower goal
    #[allow(dead_code)]
    pub fn create_hindsight(&self) -> Option<Self> {
        // Only create hindsight for failures (where final_score < target_score)
        if self.final_score >= self.target_score {
            return None;
        }
        
        // Don't create hindsight if we scored 0 (no useful learning signal)
        if self.final_score == 0 {
            return None;
        }
        
        let mut hindsight = self.clone();
        hindsight.target_score = self.final_score;
        
        // Recompute terminal reward as if we won (since final_score now equals target)
        // score_ratio = 1.0 since final_score == target_score in hindsight
        let resource_efficiency = hindsight.steps.last().map_or(0.0, |s| {
            // Extract hands_left and discards_left from state encoding
            // State encoding: [score_ratio, hands_left, discards_left, ...]
            let hands_left = s.state[1] * 10.0; // Denormalize
            let discards_left = s.state[2] * 10.0; // Denormalize
            (hands_left + discards_left) / 13.0 // MAX_HANDS + MAX_DISCARDS = 10 + 3 = 13
        });
        hindsight.terminal_reward = 1.0 + resource_efficiency * 0.5;
        
        // Update state encodings to reflect new target
        // State encoding: [score_ratio, hands_left, discards_left, deck_bits..., hand_bits...]
        for step in &mut hindsight.steps {
            // Extract current score from the original encoding
            // score_ratio was: score / original_target
            // We need: score / new_target (which is final_score)
            let original_score = step.state[0] * self.target_score as f32;
            let new_ratio = original_score / self.final_score as f32;
            step.state[0] = new_ratio;
        }
        
        Some(hindsight)
    }
}

/// Compute Generalized Advantage Estimation (GAE)
pub fn compute_gae(trajectory: &Trajectory, gamma: f32, lambda: f32) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut advantages = vec![0.0; n];
    let mut gae = 0.0;
    
    for t in (0..n).rev() {
        let reward = if t == n - 1 {
            trajectory.terminal_reward
        } else {
            0.0  // Only terminal rewards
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

/// Compute returns for each step
pub fn compute_returns(trajectory: &Trajectory, gamma: f32) -> Vec<f32> {
    let n = trajectory.steps.len();
    let mut returns = vec![0.0; n];
    let mut g = trajectory.terminal_reward;
    
    for t in (0..n).rev() {
        returns[t] = g;
        g *= gamma;
    }
    
    returns
}

/// PPO training configuration
pub struct PPOConfig {
    pub learning_rate: f64,
    pub gamma: f64,
    pub lambda: f64,
    pub value_coef: f64,
    pub entropy_coef: f64,
    pub clip_epsilon: f64,
    #[allow(dead_code)]
    pub max_grad_norm: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub weight_decay: f64,
}

impl Default for PPOConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            gamma: 0.99,
            lambda: 0.95,
            value_coef: 0.5,
            entropy_coef: 0.01,  // Lower entropy for more exploitation
            clip_epsilon: 0.2,
            max_grad_norm: 0.5,
            epochs: 4,
            batch_size: 64,  // Smaller for GPU memory
            weight_decay: 1e-4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_trajectory(steps: usize, values: Vec<f32>, terminal_reward: f32, target_score: u16, final_score: u16) -> Trajectory {
        let mut traj = Trajectory::new();
        traj.terminal_reward = terminal_reward;
        traj.target_score = target_score;
        traj.final_score = final_score;
        
        for i in 0..steps {
            let mut state = vec![0.0f32; STATE_SIZE];
            // Set score_ratio
            state[0] = (i as f32) / (steps as f32);
            // Set hands_left and discards_left
            state[1] = 0.5;
            state[2] = 0.3;
            
            traj.add_step(Step {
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
        let traj = create_test_trajectory(1, vec![0.5], 1.0, 300, 300);
        let returns = compute_returns(&traj, 0.99);
        
        assert_eq!(returns.len(), 1);
        assert!((returns[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_two_steps() {
        let traj = create_test_trajectory(2, vec![0.5, 0.7], 1.0, 300, 300);
        let gamma = 0.99;
        let returns = compute_returns(&traj, gamma);
        
        assert_eq!(returns.len(), 2);
        // Last step gets terminal reward
        assert!((returns[1] - 1.0).abs() < 1e-6);
        // First step gets discounted terminal reward
        assert!((returns[0] - gamma * 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_multiple_steps() {
        let traj = create_test_trajectory(3, vec![0.3, 0.5, 0.7], 2.0, 300, 300);
        let gamma = 0.9;
        let returns = compute_returns(&traj, gamma);
        
        assert_eq!(returns.len(), 3);
        // Work backwards: G_t = gamma^(T-t) * R_terminal
        assert!((returns[2] - 2.0).abs() < 1e-6);
        assert!((returns[1] - gamma * 2.0).abs() < 1e-6);
        assert!((returns[0] - gamma * gamma * 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_returns_zero_terminal_reward() {
        let traj = create_test_trajectory(2, vec![0.5, 0.7], 0.0, 300, 150);
        let returns = compute_returns(&traj, 0.99);
        
        // All returns should be 0 with zero terminal reward
        assert!((returns[0] - 0.0).abs() < 1e-6);
        assert!((returns[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_single_step() {
        let traj = create_test_trajectory(1, vec![0.8], 1.0, 300, 300);
        let advantages = compute_gae(&traj, 0.99, 0.95);
        
        assert_eq!(advantages.len(), 1);
        // TD error: reward + gamma * 0 - value = 1.0 + 0 - 0.8 = 0.2
        let expected_advantage = 1.0 - 0.8;
        assert!((advantages[0] - expected_advantage).abs() < 1e-6);
    }

    #[test]
    fn test_compute_gae_two_steps() {
        let traj = create_test_trajectory(2, vec![0.5, 0.7], 1.0, 300, 300);
        let gamma = 0.99;
        let lambda = 0.95;
        let advantages = compute_gae(&traj, gamma, lambda);
        
        assert_eq!(advantages.len(), 2);
        
        // Last step: delta = 1.0 + gamma * 0 - 0.7 = 0.3
        let delta_1 = 1.0 - 0.7;
        let expected_adv_1 = delta_1;
        
        // First step: delta = 0 + gamma * 0.7 - 0.5
        let delta_0 = gamma * 0.7 - 0.5;
        let expected_adv_0 = delta_0 + gamma * lambda * delta_1;
        
        assert!((advantages[1] - expected_adv_1).abs() < 1e-6, 
            "Expected {}, got {}", expected_adv_1, advantages[1]);
        assert!((advantages[0] - expected_adv_0).abs() < 1e-6,
            "Expected {}, got {}", expected_adv_0, advantages[0]);
    }

    #[test]
    fn test_compute_gae_perfect_value_estimates() {
        // If value estimates perfectly predict returns, advantages should be near zero
        let gamma: f32 = 0.99;
        let terminal_reward: f32 = 1.0;
        
        // Calculate perfect value estimates
        let v0 = gamma * gamma * terminal_reward;
        let v1 = gamma * terminal_reward;
        let v2 = terminal_reward;
        
        let traj = create_test_trajectory(3, vec![v0, v1, v2], terminal_reward, 300, 300);
        let advantages = compute_gae(&traj, gamma, 0.95);
        
        // All advantages should be near zero
        for (i, &adv) in advantages.iter().enumerate() {
            assert!(adv.abs() < 1e-5, "Step {}: advantage {} should be near zero", i, adv);
        }
    }

    #[test]
    fn test_hindsight_winning_trajectory() {
        // Winning trajectories should not generate hindsight
        let traj = create_test_trajectory(3, vec![0.5, 0.6, 0.7], 1.5, 300, 300);
        let hindsight = traj.create_hindsight();
        
        assert!(hindsight.is_none(), "Winning trajectory should not create hindsight");
    }

    #[test]
    fn test_hindsight_zero_score() {
        // Zero score should not generate hindsight
        let traj = create_test_trajectory(3, vec![0.5, 0.6, 0.7], 0.0, 300, 0);
        let hindsight = traj.create_hindsight();
        
        assert!(hindsight.is_none(), "Zero score should not create hindsight");
    }

    #[test]
    fn test_hindsight_losing_trajectory() {
        let target: u16 = 300;
        let achieved: u16 = 200;
        let traj = create_test_trajectory(3, vec![0.5, 0.6, 0.7], 0.5, target, achieved);
        let hindsight = traj.create_hindsight();
        
        assert!(hindsight.is_some(), "Losing trajectory should create hindsight");
        
        let h = hindsight.unwrap();
        assert_eq!(h.target_score, achieved, "Hindsight target should equal achieved score");
        assert_eq!(h.final_score, achieved);
        assert_eq!(h.steps.len(), 3);
        
        // Check that state encodings were updated
        for (i, step) in h.steps.iter().enumerate() {
            let original_score = traj.steps[i].state[0] * target as f32;
            let new_ratio = original_score / achieved as f32;
            assert!((step.state[0] - new_ratio).abs() < 1e-5,
                "Step {}: score_ratio should be updated to {}, got {}", i, new_ratio, step.state[0]);
        }
    }

    #[test]
    fn test_hindsight_reward_calculation() {
        let target: u16 = 300;
        let achieved: u16 = 150;
        let mut traj = create_test_trajectory(3, vec![0.5, 0.6, 0.7], 0.2, target, achieved);
        
        // Set specific hands_left and discards_left in last step for predictable resource_efficiency
        traj.steps[2].state[1] = 0.2; // 2 hands left out of 10
        traj.steps[2].state[2] = 0.1; // 1 discard left out of 10
        
        let hindsight = traj.create_hindsight().unwrap();
        
        // Expected: base reward = 1.0 (since final_score == target_score in hindsight)
        // resource_efficiency = (2 + 1) / 13 ≈ 0.2308
        // total reward = 1.0 + 0.2308 * 0.5 ≈ 1.1154
        let expected_resource_eff: f32 = (0.2 * 10.0 + 0.1 * 10.0) / 13.0;
        let expected_reward: f32 = 1.0 + expected_resource_eff * 0.5;
        
        assert!((hindsight.terminal_reward - expected_reward).abs() < 1e-3,
            "Expected hindsight reward {}, got {}", expected_reward, hindsight.terminal_reward);
    }

    #[test]
    fn test_hindsight_state_ratio_progression() {
        // Test that score ratios are correctly updated throughout trajectory
        let target: u16 = 400;
        let achieved: u16 = 200;
        
        let mut traj = create_test_trajectory(4, vec![0.4, 0.5, 0.6, 0.7], 0.3, target, achieved);
        
        // Set realistic score progression in original trajectory
        traj.steps[0].state[0] = 50.0 / target as f32;   // 0.125
        traj.steps[1].state[0] = 100.0 / target as f32;  // 0.25
        traj.steps[2].state[0] = 150.0 / target as f32;  // 0.375
        traj.steps[3].state[0] = 200.0 / target as f32;  // 0.5
        
        let hindsight = traj.create_hindsight().unwrap();
        
        // In hindsight, ratios should be relative to achieved score (200)
        let expected_ratios: [f32; 4] = [
            50.0 / achieved as f32,   // 0.25
            100.0 / achieved as f32,  // 0.5
            150.0 / achieved as f32,  // 0.75
            200.0 / achieved as f32,  // 1.0
        ];
        
        for (i, &expected) in expected_ratios.iter().enumerate() {
            assert!((hindsight.steps[i].state[0] - expected).abs() < 1e-5,
                "Step {}: expected ratio {}, got {}", i, expected, hindsight.steps[i].state[0]);
        }
    }

    #[test]
    fn test_trajectory_new() {
        let traj = Trajectory::new();
        assert_eq!(traj.steps.len(), 0);
        assert_eq!(traj.terminal_reward, 0.0);
        assert_eq!(traj.final_score, 0);
        assert_eq!(traj.target_score, 0);
    }

    #[test]
    fn test_trajectory_add_step() {
        let mut traj = Trajectory::new();
        let step = Step {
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
}

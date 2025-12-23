use burn::prelude::{Backend, Config, Module};
use burn::tensor::Tensor;
use burn::optim::{AdamConfig, Optimizer};
use burn::nn::loss::MseLoss;

const DECK_SIZE: usize = 52;
// State: Deck cards + Hand cards + (score, hands left, discards left).
pub const STATE_SIZE: usize = DECK_SIZE * 2 + 3;
// Action: move type + cards (1 + 52)
pub const ACTION_SIZE: usize = 53;

#[derive(Config, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        // Shared backbone for state encoding
        let state_encoder = burn::nn::LinearConfig::new(STATE_SIZE, self.hidden_size).init(device);
        let gelu1 = burn::nn::Gelu::new();
        
        // Policy head: takes state + action (now with 2 hidden layers)
        let policy_hidden1 = burn::nn::LinearConfig::new(self.hidden_size + ACTION_SIZE, self.hidden_size).init(device);
        let gelu2 = burn::nn::Gelu::new();
        let policy_hidden2 = burn::nn::LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let gelu3 = burn::nn::Gelu::new();
        let policy_output = burn::nn::LinearConfig::new(self.hidden_size, 1).init(device);
        
        // Value head: takes only state (now with 2 hidden layers)
        let value_hidden1 = burn::nn::LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let gelu4 = burn::nn::Gelu::new();
        let value_hidden2 = burn::nn::LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let gelu5 = burn::nn::Gelu::new();
        let value_output = burn::nn::LinearConfig::new(self.hidden_size, 1).init(device);

        Model {
            state_encoder,
            gelu1,
            policy_hidden1,
            gelu2,
            policy_hidden2,
            gelu3,
            policy_output,
            value_hidden1,
            gelu4,
            value_hidden2,
            gelu5,
            value_output,
        }
    }
}

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    // Shared state encoder
    pub state_encoder: burn::nn::Linear<B>,
    pub gelu1: burn::nn::Gelu,
    
    // Policy head (2 hidden layers)
    pub policy_hidden1: burn::nn::Linear<B>,
    pub gelu2: burn::nn::Gelu,
    pub policy_hidden2: burn::nn::Linear<B>,
    pub gelu3: burn::nn::Gelu,
    pub policy_output: burn::nn::Linear<B>,
    
    // Value head (2 hidden layers)
    pub value_hidden1: burn::nn::Linear<B>,
    pub gelu4: burn::nn::Gelu,
    pub value_hidden2: burn::nn::Linear<B>,
    pub gelu5: burn::nn::Gelu,
    pub value_output: burn::nn::Linear<B>,
}

impl<B: Backend> Model<B> {
    /// Forward pass for policy: takes state encoding + action encoding, returns action score
    pub fn forward_policy(&self, state: burn::tensor::Tensor<B, 2>, action: burn::tensor::Tensor<B, 2>) -> burn::tensor::Tensor<B, 2> {
        let state_features = self.state_encoder.forward(state);
        let state_features = self.gelu1.forward(state_features);
        
        // Concatenate state features with action encoding
        let combined = burn::tensor::Tensor::cat(vec![state_features, action], 1);
        let x = self.policy_hidden1.forward(combined);
        let x = self.gelu2.forward(x);
        let x = self.policy_hidden2.forward(x);
        let x = self.gelu3.forward(x);
        self.policy_output.forward(x)
    }
    
    /// Forward pass for value: takes only state encoding, returns state value
    pub fn forward_value(&self, state: burn::tensor::Tensor<B, 2>) -> burn::tensor::Tensor<B, 2> {
        let state_features = self.state_encoder.forward(state);
        let state_features = self.gelu1.forward(state_features);
        
        let x = self.value_hidden1.forward(state_features);
        let x = self.gelu4.forward(x);
        let x = self.value_hidden2.forward(x);
        let x = self.gelu5.forward(x);
        self.value_output.forward(x)
    }
}

/// A single step in a trajectory
#[derive(Debug, Clone)]
pub struct Step {
    pub state: Vec<f64>,
    pub action: Vec<f64>,
    pub reward: f64,
    pub value: f64,
    pub log_prob: f64,
    pub all_actions: Vec<Vec<f64>>, // All legal action encodings for recomputing probabilities
    pub action_index: usize, // Which action was chosen
}

/// A complete game trajectory
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub steps: Vec<Step>,
    pub terminal_reward: f64,
    pub final_score: u16,
}

impl Trajectory {
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            terminal_reward: 0.0,
            final_score: 0,
        }
    }
    
    pub fn add_step(&mut self, step: Step) {
        self.steps.push(step);
    }
}

/// Compute Generalized Advantage Estimation (GAE)
pub fn compute_gae(trajectory: &Trajectory, gamma: f64, lambda: f64) -> Vec<f64> {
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
pub fn compute_returns(trajectory: &Trajectory, gamma: f64) -> Vec<f64> {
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
    pub clip_epsilon: f64,
    pub value_coef: f64,
    pub entropy_coef: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub weight_decay: f64,
}

impl Default for PPOConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            epochs: 4,
            batch_size: 32,
            weight_decay: 1e-4,
        }
    }
}

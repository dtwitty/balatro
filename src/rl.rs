use burn::prelude::{Backend, Config, Module};

const DECK_SIZE: usize = 52;
// State: Deck cards + Hand cards + (score, hands left, discards left).
pub const STATE_SIZE: usize = DECK_SIZE * 2 + 3;
// Action: move type + hand score + cards (1 + 1 + 52)
pub const ACTION_SIZE: usize = 54;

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
    pub state: Vec<f64>,
    pub action: Vec<f64>,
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
            let original_score = step.state[0] * self.target_score as f64;
            let new_ratio = original_score / self.final_score as f64;
            step.state[0] = new_ratio;
        }
        
        Some(hindsight)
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
    pub value_coef: f64,
    pub entropy_coef: f64,
    pub clip_epsilon: f64,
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
            entropy_coef: 0.05,
            clip_epsilon: 0.2,
            max_grad_norm: 0.5,
            epochs: 4,
            batch_size: 8,
            weight_decay: 1e-4,
        }
    }
}

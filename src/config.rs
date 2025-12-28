//! Configuration types for CEM training.
//!
//! This module centralizes all configuration parameters for the training system,
//! making them easy to tune and document.

use serde::{Deserialize, Serialize};

/// Configuration for the DeepSets neural network architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Dimension of card embeddings (before MLP processing)
    pub embed_dim: usize,
    /// Hidden size for MLPs throughout the network
    pub hidden_size: usize,
    /// Number of hidden layers in the card embedding MLP
    pub card_mlp_layers: usize,
    /// Number of hidden layers in the policy head
    pub policy_mlp_layers: usize,
    /// Number of hidden layers in the value head (used for baseline, optional)
    pub value_mlp_layers: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            embed_dim: 128,
            hidden_size: 256,
            card_mlp_layers: 2,
            policy_mlp_layers: 2,
            value_mlp_layers: 2,
        }
    }
}

/// Configuration for trajectory collection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectionConfig {
    /// Number of distinct random seeds to use per collection batch.
    /// Using fixed seeds normalizes luck across trajectories.
    pub num_seeds: usize,
    /// Number of games to play per seed.
    /// Total games = num_seeds * games_per_seed
    pub games_per_seed: usize,
    /// Temperature for action sampling during collection.
    /// Lower = more greedy, higher = more exploration.
    /// CEM literature suggests moderate exploration (0.5-1.0).
    pub temperature: f64,
    /// Target score for the game
    pub target_score: u16,
    /// Initial number of cards in hand
    pub initial_hand_size: u8,
    /// Initial number of hands (plays) allowed
    pub initial_hands: u8,
    /// Initial number of discards allowed
    pub initial_discards: u8,
}

impl Default for CollectionConfig {
    fn default() -> Self {
        Self {
            num_seeds: 256,
            games_per_seed: 16,
            temperature: 1.0, // Higher exploration to prevent collapse
            target_score: 300,
            initial_hand_size: 8,
            initial_hands: 4,
            initial_discards: 3,
        }
    }
}

impl CollectionConfig {
    /// Total number of games to collect per iteration
    pub fn total_games(&self) -> usize {
        self.num_seeds * self.games_per_seed
    }
}

/// Configuration for CEM (Cross-Entropy Method) training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CEMConfig {
    /// Fraction of trajectories to use as elites (top performers).
    /// E.g., 0.1 = top 10%
    pub elite_fraction: f64,
    /// Minimum number of elite trajectories to use.
    /// Prevents training on too few samples when elite_fraction yields < min.
    pub min_elites: usize,
    /// Learning rate for the optimizer
    pub learning_rate: f64,
    /// Number of epochs to train on elite trajectories per iteration
    pub epochs: usize,
    /// Mini-batch size for training
    pub batch_size: usize,
    /// Weight decay for regularization
    pub weight_decay: f64,
    /// Maximum gradient norm for clipping (0.0 = disabled)
    pub max_grad_norm: f64,
    /// Entropy bonus coefficient to encourage exploration in policy
    pub entropy_coef: f64,
}

impl Default for CEMConfig {
    fn default() -> Self {
        Self {
            elite_fraction: 0.1,     // Top 10%
            min_elites: 10,          // At least 10 elite trajectories
            learning_rate: 0.001,    // Higher LR than PPO since cleaner signal
            epochs: 3,
            batch_size: 64,
            weight_decay: 1e-4,
            max_grad_norm: 1.0,
            entropy_coef: 1.0,
        }
    }
}

impl CEMConfig {
    /// Calculate number of elites from total trajectories
    pub fn num_elites(&self, total_trajectories: usize) -> usize {
        let by_fraction = (total_trajectories as f64 * self.elite_fraction).ceil() as usize;
        by_fraction.max(self.min_elites).min(total_trajectories)
    }
}

/// Configuration for curriculum learning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurriculumConfig {
    /// Starting target score
    pub start_target: u16,
    /// Maximum target score
    pub end_target: u16,
    /// Win rate threshold to advance to next difficulty
    pub advance_threshold: f64,
    /// Number of iterations to average for advancement decision
    pub eval_window: usize,
    /// Score increment when advancing (for targets < 500)
    pub step_size_small: u16,
    /// Score increment when advancing (for targets >= 500)
    pub step_size_large: u16,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        Self {
            start_target: 600,
            end_target: 1000,
            advance_threshold: 0.50,
            eval_window: 5,
            step_size_small: 100,
            step_size_large: 50,
        }
    }
}

impl CurriculumConfig {
    /// Calculate next target score after advancement
    pub fn next_target(&self, current: u16) -> u16 {
        let step = if current >= 500 {
            self.step_size_large
        } else {
            self.step_size_small
        };
        (current + step).min(self.end_target)
    }
}

/// Configuration for logging and diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    /// Log detailed action statistics (hand types, play/discard ratio)
    pub log_action_stats: bool,
    /// Log elite selection details
    pub log_elite_selection: bool,
    /// Log per-seed performance breakdown
    pub log_seed_breakdown: bool,
    /// Log training loss curves
    pub log_training_loss: bool,
    /// Frequency of progress dots during collection (0 = no dots)
    pub progress_dot_frequency: usize,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            log_action_stats: true,
            log_elite_selection: true,
            log_seed_breakdown: false, // Can be verbose
            log_training_loss: true,
            progress_dot_frequency: 4, // 4 dots during collection
        }
    }
}

/// Master configuration containing all sub-configs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub collection: CollectionConfig,
    pub cem: CEMConfig,
    pub curriculum: CurriculumConfig,
    pub logging: LoggingConfig,
    /// Total number of training iterations
    pub iterations: usize,
    /// Device to use: "cpu" or "mps"
    pub device: String,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            model: ModelConfig::default(),
            collection: CollectionConfig::default(),
            cem: CEMConfig::default(),
            curriculum: CurriculumConfig::default(),
            logging: LoggingConfig::default(),
            iterations: 500,
            device: "mps".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collection_total_games() {
        let config = CollectionConfig {
            num_seeds: 32,
            games_per_seed: 16,
            ..Default::default()
        };
        assert_eq!(config.total_games(), 512);
    }

    #[test]
    fn test_cem_num_elites_by_fraction() {
        let config = CEMConfig {
            elite_fraction: 0.1,
            min_elites: 10,
            ..Default::default()
        };
        // 100 trajectories -> 10% = 10
        assert_eq!(config.num_elites(100), 10);
        // 500 trajectories -> 10% = 50
        assert_eq!(config.num_elites(500), 50);
    }

    #[test]
    fn test_cem_num_elites_respects_minimum() {
        let config = CEMConfig {
            elite_fraction: 0.1,
            min_elites: 20,
            ..Default::default()
        };
        // 100 trajectories -> 10% = 10, but min is 20
        assert_eq!(config.num_elites(100), 20);
    }

    #[test]
    fn test_cem_num_elites_capped_at_total() {
        let config = CEMConfig {
            elite_fraction: 0.1,
            min_elites: 100,
            ..Default::default()
        };
        // 50 trajectories with min_elites=100 -> capped at 50
        assert_eq!(config.num_elites(50), 50);
    }

    #[test]
    fn test_curriculum_next_target_small() {
        let config = CurriculumConfig {
            step_size_small: 100,
            step_size_large: 50,
            end_target: 1000,
            ..Default::default()
        };
        assert_eq!(config.next_target(200), 300);
        assert_eq!(config.next_target(400), 500);
    }

    #[test]
    fn test_curriculum_next_target_large() {
        let config = CurriculumConfig {
            step_size_small: 100,
            step_size_large: 50,
            end_target: 1000,
            ..Default::default()
        };
        assert_eq!(config.next_target(500), 550);
        assert_eq!(config.next_target(700), 750);
    }

    #[test]
    fn test_curriculum_next_target_capped() {
        let config = CurriculumConfig {
            step_size_small: 100,
            step_size_large: 50,
            end_target: 1000,
            ..Default::default()
        };
        assert_eq!(config.next_target(980), 1000);
        assert_eq!(config.next_target(1000), 1000);
    }

    #[test]
    fn test_default_configs_are_valid() {
        let config = TrainingConfig::default();
        
        // Model config sanity
        assert!(config.model.embed_dim > 0);
        assert!(config.model.hidden_size > 0);
        
        // Collection config sanity
        assert!(config.collection.num_seeds > 0);
        assert!(config.collection.games_per_seed > 0);
        assert!(config.collection.temperature > 0.0);
        
        // CEM config sanity
        assert!(config.cem.elite_fraction > 0.0);
        assert!(config.cem.elite_fraction <= 1.0);
        assert!(config.cem.learning_rate > 0.0);
        
        // Curriculum config sanity
        assert!(config.curriculum.start_target <= config.curriculum.end_target);
        assert!(config.curriculum.advance_threshold > 0.0);
        assert!(config.curriculum.advance_threshold <= 1.0);
    }

    #[test]
    fn test_config_serialization_roundtrip() {
        let config = TrainingConfig::default();
        let bytes = bincode::serialize(&config).expect("Failed to serialize");
        let restored: TrainingConfig = bincode::deserialize(&bytes).expect("Failed to deserialize");
        
        assert_eq!(config.model.hidden_size, restored.model.hidden_size);
        assert_eq!(config.cem.elite_fraction, restored.cem.elite_fraction);
        assert_eq!(config.iterations, restored.iterations);
    }
}

//! Adaptive entropy coefficient controller.
//!
//! This module implements SAC-style adaptive entropy targeting to prevent
//! policy collapse during training. The controller automatically adjusts
//! the entropy coefficient to maintain entropy near a target level.
//!
//! # Algorithm
//!
//! The controller uses a simple proportional adjustment:
//! - If entropy < target: increase coefficient to encourage exploration
//! - If entropy > target: decrease coefficient (slowly) to allow exploitation
//!
//! The adjustment is asymmetric: we increase faster than we decrease,
//! because entropy collapse is harder to recover from than excess entropy.

use serde::{Deserialize, Serialize};

/// Configuration for adaptive entropy targeting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveEntropyConfig {
    /// Target entropy level to maintain
    pub target_entropy: f64,
    /// Minimum allowed entropy coefficient
    pub min_coef: f64,
    /// Maximum allowed entropy coefficient
    pub max_coef: f64,
    /// Multiplier when entropy is too low (> 1.0 to increase)
    pub increase_factor: f64,
    /// Multiplier when entropy is too high (< 1.0 to decrease)
    pub decrease_factor: f64,
    /// Entropy threshold below target that triggers increase
    /// (e.g., 0.1 means increase when entropy < target - 0.1 * target)
    pub low_threshold_ratio: f64,
    /// Entropy threshold above target that triggers decrease
    pub high_threshold_ratio: f64,
}

impl Default for AdaptiveEntropyConfig {
    fn default() -> Self {
        Self {
            // Target entropy around 5.5 (healthy exploration for this action space)
            target_entropy: 5.5,
            // Don't let coefficient go below 0.01 or above 0.5
            min_coef: 0.01,
            max_coef: 0.5,
            // Increase 10% when entropy is too low
            increase_factor: 1.1,
            // Decrease only 2% when entropy is too high (asymmetric - collapse is worse)
            decrease_factor: 0.98,
            // Trigger increase when entropy is 10% below target
            low_threshold_ratio: 0.1,
            // Trigger decrease when entropy is 10% above target
            high_threshold_ratio: 0.1,
        }
    }
}

/// Controller state for adaptive entropy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveEntropyController {
    /// Current entropy coefficient
    pub current_coef: f64,
    /// Configuration
    pub config: AdaptiveEntropyConfig,
    /// History of entropy values for smoothing (optional)
    pub entropy_history: Vec<f64>,
    /// Maximum history length for smoothing
    pub history_len: usize,
}

impl AdaptiveEntropyController {
    /// Create a new controller with the given initial coefficient and config.
    pub fn new(initial_coef: f64, config: AdaptiveEntropyConfig) -> Self {
        Self {
            current_coef: initial_coef.clamp(config.min_coef, config.max_coef),
            config,
            entropy_history: Vec::new(),
            history_len: 5,
        }
    }

    /// Create a controller with default configuration.
    pub fn with_defaults(initial_coef: f64) -> Self {
        Self::new(initial_coef, AdaptiveEntropyConfig::default())
    }

    /// Get the current entropy coefficient.
    pub fn coef(&self) -> f64 {
        self.current_coef
    }

    /// Update the controller with an observed entropy value.
    /// Returns the new coefficient and a description of the action taken.
    pub fn update(&mut self, observed_entropy: f64) -> (f64, AdaptiveAction) {
        // Add to history
        self.entropy_history.push(observed_entropy);
        if self.entropy_history.len() > self.history_len {
            self.entropy_history.remove(0);
        }

        // Use smoothed entropy (average of recent values)
        let smoothed_entropy: f64 = self.entropy_history.iter().sum::<f64>() 
            / self.entropy_history.len() as f64;

        let target = self.config.target_entropy;
        let low_threshold = target * (1.0 - self.config.low_threshold_ratio);
        let high_threshold = target * (1.0 + self.config.high_threshold_ratio);

        let (new_coef, action) = if smoothed_entropy < low_threshold {
            // Entropy too low - increase coefficient
            let new = self.current_coef * self.config.increase_factor;
            (new, AdaptiveAction::Increased {
                reason: format!(
                    "entropy {:.3} < low threshold {:.3}",
                    smoothed_entropy, low_threshold
                ),
            })
        } else if smoothed_entropy > high_threshold {
            // Entropy too high - decrease coefficient (slowly)
            let new = self.current_coef * self.config.decrease_factor;
            (new, AdaptiveAction::Decreased {
                reason: format!(
                    "entropy {:.3} > high threshold {:.3}",
                    smoothed_entropy, high_threshold
                ),
            })
        } else {
            // Entropy in acceptable range - no change
            (self.current_coef, AdaptiveAction::Unchanged {
                reason: format!(
                    "entropy {:.3} in range [{:.3}, {:.3}]",
                    smoothed_entropy, low_threshold, high_threshold
                ),
            })
        };

        // Clamp to bounds
        self.current_coef = new_coef.clamp(self.config.min_coef, self.config.max_coef);

        (self.current_coef, action)
    }

    /// Reset the controller to a new coefficient value.
    pub fn reset(&mut self, new_coef: f64) {
        self.current_coef = new_coef.clamp(self.config.min_coef, self.config.max_coef);
        self.entropy_history.clear();
    }
}

/// Action taken by the adaptive controller.
#[derive(Debug, Clone, PartialEq)]
pub enum AdaptiveAction {
    Increased { reason: String },
    Decreased { reason: String },
    Unchanged { reason: String },
}

impl AdaptiveAction {
    /// Returns true if the coefficient was changed.
    pub fn changed(&self) -> bool {
        !matches!(self, AdaptiveAction::Unchanged { .. })
    }

    /// Get a short symbol for logging.
    pub fn symbol(&self) -> &'static str {
        match self {
            AdaptiveAction::Increased { .. } => "↑",
            AdaptiveAction::Decreased { .. } => "↓",
            AdaptiveAction::Unchanged { .. } => "→",
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_controller_creation() {
        let controller = AdaptiveEntropyController::with_defaults(0.1);
        assert_eq!(controller.coef(), 0.1);
        assert!(controller.entropy_history.is_empty());
    }

    #[test]
    fn test_coef_clamped_on_creation() {
        let config = AdaptiveEntropyConfig {
            min_coef: 0.05,
            max_coef: 0.2,
            ..Default::default()
        };
        
        // Below minimum
        let controller = AdaptiveEntropyController::new(0.01, config.clone());
        assert_eq!(controller.coef(), 0.05);
        
        // Above maximum
        let controller = AdaptiveEntropyController::new(0.5, config);
        assert_eq!(controller.coef(), 0.2);
    }

    #[test]
    fn test_increases_when_entropy_too_low() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            low_threshold_ratio: 0.1,  // trigger below 4.95
            increase_factor: 1.1,
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // Entropy well below threshold
        let (new_coef, action) = controller.update(4.0);
        
        assert!(new_coef > 0.1, "Coefficient should increase");
        assert!(matches!(action, AdaptiveAction::Increased { .. }));
        assert!(action.changed());
        assert_eq!(action.symbol(), "↑");
    }

    #[test]
    fn test_decreases_when_entropy_too_high() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            high_threshold_ratio: 0.1,  // trigger above 6.05
            decrease_factor: 0.9,
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // Entropy well above threshold
        let (new_coef, action) = controller.update(7.0);
        
        assert!(new_coef < 0.1, "Coefficient should decrease");
        assert!(matches!(action, AdaptiveAction::Decreased { .. }));
        assert!(action.changed());
        assert_eq!(action.symbol(), "↓");
    }

    #[test]
    fn test_unchanged_when_entropy_in_range() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            low_threshold_ratio: 0.1,   // 4.95
            high_threshold_ratio: 0.1,  // 6.05
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // Entropy in acceptable range
        let (new_coef, action) = controller.update(5.5);
        
        assert_eq!(new_coef, 0.1, "Coefficient should not change");
        assert!(matches!(action, AdaptiveAction::Unchanged { .. }));
        assert!(!action.changed());
        assert_eq!(action.symbol(), "→");
    }

    #[test]
    fn test_respects_max_bound() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            max_coef: 0.15,
            increase_factor: 2.0,  // Would double coefficient
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // Low entropy should increase coefficient
        controller.update(3.0);
        
        // Should be clamped to max
        assert_eq!(controller.coef(), 0.15);
    }

    #[test]
    fn test_respects_min_bound() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            min_coef: 0.05,
            decrease_factor: 0.1,  // Would reduce to 10%
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // High entropy should decrease coefficient
        controller.update(8.0);
        
        // Should be clamped to min
        assert_eq!(controller.coef(), 0.05);
    }

    #[test]
    fn test_smoothing_with_history() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            low_threshold_ratio: 0.1,   // 4.95
            high_threshold_ratio: 0.1,  // 6.05
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        controller.history_len = 3;
        
        // Add some history that averages to in-range
        controller.update(5.0);  // Below threshold alone
        controller.update(6.0);  // Above threshold alone
        let (_, action) = controller.update(5.5);  // Average is 5.5 - in range
        
        // Average of [5.0, 6.0, 5.5] = 5.5, which is in range
        assert!(matches!(action, AdaptiveAction::Unchanged { .. }));
    }

    #[test]
    fn test_history_limited() {
        let mut controller = AdaptiveEntropyController::with_defaults(0.1);
        controller.history_len = 3;
        
        for i in 0..10 {
            controller.update(5.0 + i as f64 * 0.1);
        }
        
        assert_eq!(controller.entropy_history.len(), 3);
    }

    #[test]
    fn test_reset_clears_history() {
        let mut controller = AdaptiveEntropyController::with_defaults(0.1);
        
        controller.update(5.0);
        controller.update(5.5);
        assert!(!controller.entropy_history.is_empty());
        
        controller.reset(0.2);
        
        assert_eq!(controller.coef(), 0.2);
        assert!(controller.entropy_history.is_empty());
    }

    #[test]
    fn test_asymmetric_adjustment() {
        // Test that increase is faster than decrease (by default)
        let config = AdaptiveEntropyConfig::default();
        
        // increase_factor (1.1) > 1/decrease_factor (1/0.98 ≈ 1.02)
        // This means we increase faster than we decrease
        assert!(config.increase_factor > 1.0 / config.decrease_factor);
    }

    #[test]
    fn test_repeated_low_entropy_escalates() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            increase_factor: 1.1,
            max_coef: 1.0,  // High max to see escalation
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.1, config);
        
        // Repeatedly low entropy should keep increasing coefficient
        for _ in 0..5 {
            controller.update(3.0);
        }
        
        // Should have increased significantly
        assert!(controller.coef() > 0.15, "Coefficient should escalate: {}", controller.coef());
    }

    #[test]
    fn test_recovery_from_collapse() {
        let config = AdaptiveEntropyConfig {
            target_entropy: 5.5,
            min_coef: 0.01,
            max_coef: 0.5,
            increase_factor: 1.2,
            ..Default::default()
        };
        let mut controller = AdaptiveEntropyController::new(0.05, config);
        
        // Simulate entropy collapse
        for _ in 0..10 {
            controller.update(4.0);  // Low entropy
        }
        
        // Coefficient should have increased substantially
        assert!(controller.coef() > 0.2, "Should recover from collapse: {}", controller.coef());
    }

    #[test]
    fn test_default_config_reasonable() {
        let config = AdaptiveEntropyConfig::default();
        
        // Check bounds are sensible
        assert!(config.min_coef > 0.0);
        assert!(config.max_coef > config.min_coef);
        assert!(config.target_entropy > 0.0);
        
        // Check factors are sensible
        assert!(config.increase_factor > 1.0);
        assert!(config.decrease_factor < 1.0);
        assert!(config.decrease_factor > 0.0);
        
        // Check thresholds are sensible
        assert!(config.low_threshold_ratio > 0.0);
        assert!(config.low_threshold_ratio < 1.0);
        assert!(config.high_threshold_ratio > 0.0);
    }
}

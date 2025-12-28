//! Learning rate scheduling for PPO training.
//!
//! This module implements learning rate schedules to improve training stability
//! and convergence. The primary scheduler uses linear warmup followed by
//! cosine annealing decay.
//!
//! # Usage
//!
//! ```rust
//! use balatro::lr_schedule::LRScheduler;
//!
//! let scheduler = LRScheduler::new(0.0001, 500, 10); // base_lr, total_iters, warmup_iters
//! for iter in 0..500 {
//!     let lr = scheduler.get_lr(iter);
//!     // Use lr for training...
//! }
//! ```

use serde::{Deserialize, Serialize};

/// Learning rate scheduler with warmup and cosine decay.
///
/// The schedule has two phases:
/// 1. **Warmup** (iterations 0 to warmup_iters): Linear increase from 0 to base_lr
/// 2. **Decay** (iterations warmup_iters to total_iters): Cosine decay from base_lr to min_lr
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LRScheduler {
    /// Base (maximum) learning rate, reached after warmup
    pub base_lr: f64,
    /// Minimum learning rate at the end of training
    pub min_lr: f64,
    /// Total number of training iterations
    pub total_iters: usize,
    /// Number of warmup iterations
    pub warmup_iters: usize,
}

impl LRScheduler {
    /// Create a new scheduler with the given parameters.
    ///
    /// # Arguments
    /// * `base_lr` - The maximum learning rate (reached after warmup)
    /// * `total_iters` - Total number of training iterations
    /// * `warmup_iters` - Number of iterations for linear warmup
    pub fn new(base_lr: f64, total_iters: usize, warmup_iters: usize) -> Self {
        Self {
            base_lr,
            min_lr: base_lr * 0.01, // Default: decay to 1% of base
            total_iters,
            warmup_iters,
        }
    }

    /// Create a scheduler with custom minimum learning rate.
    pub fn with_min_lr(base_lr: f64, min_lr: f64, total_iters: usize, warmup_iters: usize) -> Self {
        Self {
            base_lr,
            min_lr,
            total_iters,
            warmup_iters,
        }
    }

    /// Get the learning rate for a given iteration.
    ///
    /// Returns the scheduled learning rate based on the current iteration:
    /// - During warmup: linearly increases from 0 to base_lr
    /// - After warmup: cosine decay from base_lr to min_lr
    pub fn get_lr(&self, iteration: usize) -> f64 {
        if iteration < self.warmup_iters {
            // Linear warmup: 0 -> base_lr
            self.base_lr * (iteration as f64 / self.warmup_iters.max(1) as f64)
        } else if iteration >= self.total_iters {
            // Past total iterations, return minimum
            self.min_lr
        } else {
            // Cosine annealing: base_lr -> min_lr
            let decay_iters = self.total_iters - self.warmup_iters;
            let progress = (iteration - self.warmup_iters) as f64 / decay_iters.max(1) as f64;
            
            // Cosine decay formula: min + (max - min) * 0.5 * (1 + cos(pi * progress))
            let cosine_factor = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            self.min_lr + (self.base_lr - self.min_lr) * cosine_factor
        }
    }

    /// Get a description of the current schedule phase.
    pub fn phase_description(&self, iteration: usize) -> &'static str {
        if iteration < self.warmup_iters {
            "warmup"
        } else if iteration >= self.total_iters {
            "completed"
        } else {
            "cosine_decay"
        }
    }

    /// Calculate the progress through the schedule (0.0 to 1.0).
    pub fn progress(&self, iteration: usize) -> f64 {
        (iteration as f64 / self.total_iters.max(1) as f64).min(1.0)
    }
}

impl Default for LRScheduler {
    fn default() -> Self {
        Self::new(0.00005, 500, 10)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scheduler_creation() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        assert_eq!(scheduler.base_lr, 0.001);
        assert_eq!(scheduler.total_iters, 100);
        assert_eq!(scheduler.warmup_iters, 10);
    }

    #[test]
    fn test_warmup_starts_at_zero() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        let lr = scheduler.get_lr(0);
        assert!(lr < 1e-10, "LR at iteration 0 should be ~0, got {}", lr);
    }

    #[test]
    fn test_warmup_reaches_base_lr() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        let lr = scheduler.get_lr(10);
        assert!(
            (lr - 0.001).abs() < 1e-10,
            "LR at end of warmup should be base_lr, got {}",
            lr
        );
    }

    #[test]
    fn test_warmup_is_linear() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        // Check midpoint of warmup
        let lr_mid = scheduler.get_lr(5);
        let expected = 0.0005; // 50% of base_lr
        assert!(
            (lr_mid - expected).abs() < 1e-10,
            "LR at warmup midpoint should be {}, got {}",
            expected,
            lr_mid
        );
    }

    #[test]
    fn test_cosine_decay_starts_at_base() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        let lr = scheduler.get_lr(10);
        assert!(
            (lr - 0.001).abs() < 1e-10,
            "LR at start of decay should be base_lr, got {}",
            lr
        );
    }

    #[test]
    fn test_cosine_decay_ends_at_min() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        let lr = scheduler.get_lr(100);
        let expected_min = 0.001 * 0.01; // 1% of base
        assert!(
            (lr - expected_min).abs() < 1e-10,
            "LR at end of decay should be min_lr ({}), got {}",
            expected_min,
            lr
        );
    }

    #[test]
    fn test_cosine_decay_midpoint() {
        let scheduler = LRScheduler::with_min_lr(0.001, 0.0, 100, 0);
        
        // At midpoint (iter 50), cosine should give ~50% of base_lr
        let lr = scheduler.get_lr(50);
        let expected = 0.0005; // cos(π/2) = 0, so 0.5 * (1 + 0) = 0.5
        assert!(
            (lr - expected).abs() < 1e-6,
            "LR at cosine midpoint should be ~{}, got {}",
            expected,
            lr
        );
    }

    #[test]
    fn test_lr_monotonically_decreases_after_warmup() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        let mut prev_lr = scheduler.get_lr(10);
        for iter in 11..=100 {
            let lr = scheduler.get_lr(iter);
            assert!(
                lr <= prev_lr + 1e-10,
                "LR should decrease after warmup: iter {} had {}, iter {} has {}",
                iter - 1,
                prev_lr,
                iter,
                lr
            );
            prev_lr = lr;
        }
    }

    #[test]
    fn test_lr_monotonically_increases_during_warmup() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        let mut prev_lr = scheduler.get_lr(0);
        for iter in 1..=10 {
            let lr = scheduler.get_lr(iter);
            assert!(
                lr >= prev_lr - 1e-10,
                "LR should increase during warmup: iter {} had {}, iter {} has {}",
                iter - 1,
                prev_lr,
                iter,
                lr
            );
            prev_lr = lr;
        }
    }

    #[test]
    fn test_past_total_iters_returns_min() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        let lr_at_end = scheduler.get_lr(100);
        let lr_past_end = scheduler.get_lr(150);
        
        assert!(
            (lr_at_end - lr_past_end).abs() < 1e-10,
            "LR past total_iters should equal min_lr"
        );
    }

    #[test]
    fn test_zero_warmup() {
        let scheduler = LRScheduler::new(0.001, 100, 0);
        
        // Should start at base_lr immediately
        let lr = scheduler.get_lr(0);
        assert!(
            (lr - 0.001).abs() < 1e-10,
            "With zero warmup, LR should start at base_lr, got {}",
            lr
        );
    }

    #[test]
    fn test_phase_description() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        assert_eq!(scheduler.phase_description(0), "warmup");
        assert_eq!(scheduler.phase_description(5), "warmup");
        assert_eq!(scheduler.phase_description(10), "cosine_decay");
        assert_eq!(scheduler.phase_description(50), "cosine_decay");
        assert_eq!(scheduler.phase_description(100), "completed");
        assert_eq!(scheduler.phase_description(150), "completed");
    }

    #[test]
    fn test_progress() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        assert!((scheduler.progress(0) - 0.0).abs() < 1e-10);
        assert!((scheduler.progress(50) - 0.5).abs() < 1e-10);
        assert!((scheduler.progress(100) - 1.0).abs() < 1e-10);
        assert!((scheduler.progress(150) - 1.0).abs() < 1e-10); // Clamped to 1.0
    }

    #[test]
    fn test_custom_min_lr() {
        let scheduler = LRScheduler::with_min_lr(0.001, 0.0001, 100, 10);
        
        let lr_at_end = scheduler.get_lr(100);
        assert!(
            (lr_at_end - 0.0001).abs() < 1e-10,
            "LR at end should be custom min_lr (0.0001), got {}",
            lr_at_end
        );
    }

    #[test]
    fn test_default_scheduler() {
        let scheduler = LRScheduler::default();
        
        assert_eq!(scheduler.base_lr, 0.00005);
        assert_eq!(scheduler.total_iters, 500);
        assert_eq!(scheduler.warmup_iters, 10);
    }

    #[test]
    fn test_lr_values_are_positive() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        for iter in 0..=100 {
            let lr = scheduler.get_lr(iter);
            assert!(lr >= 0.0, "LR should never be negative, got {} at iter {}", lr, iter);
        }
    }

    #[test]
    fn test_lr_values_bounded() {
        let scheduler = LRScheduler::new(0.001, 100, 10);
        
        for iter in 0..=100 {
            let lr = scheduler.get_lr(iter);
            assert!(
                lr <= scheduler.base_lr + 1e-10,
                "LR should never exceed base_lr, got {} at iter {}",
                lr,
                iter
            );
            assert!(
                lr >= scheduler.min_lr - 1e-10 || iter == 0,
                "LR should not go below min_lr (except at iter 0), got {} at iter {}",
                lr,
                iter
            );
        }
    }
}

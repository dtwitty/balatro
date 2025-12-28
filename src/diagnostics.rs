//! Diagnostics and logging utilities for training analysis.
//!
//! This module provides tools to understand agent behavior and diagnose
//! training issues by analyzing trajectories and model decisions.

use crate::game::BalatroMove;
use crate::hand_lut::{lookup_hand_type, HandType};
use crate::trajectory::CEMTrajectory;
use std::collections::HashMap;
use std::fmt;

/// Aggregated statistics from a batch of trajectories.
#[derive(Debug, Clone, Default)]
pub struct BatchStats {
    // === Game Outcomes ===
    pub total_games: usize,
    pub wins: usize,
    pub losses: usize,
    
    // === Score Statistics ===
    pub total_score: u64,
    pub min_score: u16,
    pub max_score: u16,
    pub score_std: f64,
    
    // === Action Statistics ===
    pub total_steps: usize,
    pub total_plays: usize,
    pub total_discards: usize,
    
    // === Hand Type Distribution ===
    pub hand_type_counts: HashMap<HandType, usize>,
    
    // === Resource Usage ===
    pub avg_hands_used: f64,
    pub avg_discards_used: f64,
    
    // === Elite-specific (if applicable) ===
    pub elite_win_rate: Option<f64>,
    pub elite_avg_score: Option<f64>,
}

impl BatchStats {
    /// Compute statistics from a batch of trajectories.
    pub fn from_trajectories(trajectories: &[CEMTrajectory]) -> Self {
        if trajectories.is_empty() {
            return Self::default();
        }
        
        let mut stats = Self {
            total_games: trajectories.len(),
            min_score: u16::MAX,
            max_score: 0,
            ..Default::default()
        };
        
        let mut scores: Vec<u16> = Vec::with_capacity(trajectories.len());
        let mut total_hands_used = 0u64;
        let mut total_discards_used = 0u64;
        
        for traj in trajectories {
            // Outcomes
            if traj.is_win() {
                stats.wins += 1;
            } else {
                stats.losses += 1;
            }
            
            // Scores
            stats.total_score += traj.final_score as u64;
            stats.min_score = stats.min_score.min(traj.final_score);
            stats.max_score = stats.max_score.max(traj.final_score);
            scores.push(traj.final_score);
            
            // Steps
            stats.total_steps += traj.len();
            
            // Resource usage - infer from first step if available
            if let Some(first_step) = traj.steps.first() {
                let initial_hands = first_step.state.hands_left;
                let initial_discards = first_step.state.discards_left;
                total_hands_used += (initial_hands - traj.hands_left) as u64;
                total_discards_used += (initial_discards - traj.discards_left) as u64;
            }
            
            // Action analysis
            for step in &traj.steps {
                match step.chosen_action() {
                    BalatroMove::Play(cards) => {
                        stats.total_plays += 1;
                        let hand_type = lookup_hand_type(cards);
                        *stats.hand_type_counts.entry(hand_type).or_insert(0) += 1;
                    }
                    BalatroMove::Discard(_) => {
                        stats.total_discards += 1;
                    }
                }
            }
        }
        
        // Compute averages and std
        let avg_score = stats.total_score as f64 / stats.total_games as f64;
        stats.score_std = {
            let variance: f64 = scores.iter()
                .map(|&s| (s as f64 - avg_score).powi(2))
                .sum::<f64>() / stats.total_games as f64;
            variance.sqrt()
        };
        
        stats.avg_hands_used = total_hands_used as f64 / stats.total_games as f64;
        stats.avg_discards_used = total_discards_used as f64 / stats.total_games as f64;
        
        stats
    }
    
    /// Win rate as a fraction (0.0 to 1.0)
    pub fn win_rate(&self) -> f64 {
        if self.total_games == 0 {
            0.0
        } else {
            self.wins as f64 / self.total_games as f64
        }
    }
    
    /// Average score
    pub fn avg_score(&self) -> f64 {
        if self.total_games == 0 {
            0.0
        } else {
            self.total_score as f64 / self.total_games as f64
        }
    }
    
    /// Average steps per game
    pub fn avg_steps(&self) -> f64 {
        if self.total_games == 0 {
            0.0
        } else {
            self.total_steps as f64 / self.total_games as f64
        }
    }
    
    /// Play ratio (plays / total actions)
    pub fn play_ratio(&self) -> f64 {
        let total = self.total_plays + self.total_discards;
        if total == 0 {
            0.0
        } else {
            self.total_plays as f64 / total as f64
        }
    }
    
    /// Get hand types sorted by frequency (most common first)
    pub fn hand_types_by_frequency(&self) -> Vec<(HandType, usize)> {
        let mut types: Vec<_> = self.hand_type_counts.iter()
            .map(|(&ht, &count)| (ht, count))
            .collect();
        types.sort_by(|a, b| b.1.cmp(&a.1));
        types
    }
}

impl fmt::Display for BatchStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Batch Statistics ===")?;
        writeln!(f, "Games: {} ({} wins, {} losses, {:.1}% win rate)",
            self.total_games, self.wins, self.losses, self.win_rate() * 100.0)?;
        writeln!(f, "Scores: avg={:.1}, min={}, max={}, std={:.1}",
            self.avg_score(), self.min_score, self.max_score, self.score_std)?;
        writeln!(f, "Steps: {:.1}/game, {:.1}% plays / {:.1}% discards",
            self.avg_steps(), self.play_ratio() * 100.0, (1.0 - self.play_ratio()) * 100.0)?;
        writeln!(f, "Resources: {:.1} hands used, {:.1} discards used",
            self.avg_hands_used, self.avg_discards_used)?;
        
        // Hand types
        let hand_types = self.hand_types_by_frequency();
        if !hand_types.is_empty() {
            let hand_str: String = hand_types.iter()
                .take(5) // Show top 5
                .map(|(ht, count)| format!("{:?}={}", ht, count))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(f, "Top hands: {}", hand_str)?;
        }
        
        Ok(())
    }
}

/// Strategy analysis comparing wins vs losses.
#[derive(Debug, Clone)]
pub struct StrategyAnalysis {
    pub win_stats: BatchStats,
    pub loss_stats: BatchStats,
}

impl StrategyAnalysis {
    /// Analyze strategy differences between winning and losing games.
    pub fn from_trajectories(trajectories: &[CEMTrajectory]) -> Self {
        let wins: Vec<_> = trajectories.iter()
            .filter(|t| t.is_win())
            .cloned()
            .collect();
        let losses: Vec<_> = trajectories.iter()
            .filter(|t| !t.is_win())
            .cloned()
            .collect();
        
        Self {
            win_stats: BatchStats::from_trajectories(&wins),
            loss_stats: BatchStats::from_trajectories(&losses),
        }
    }
    
    /// Log analysis to stderr with strategy insights.
    pub fn log_insights(&self) {
        eprintln!("=== Strategy Analysis ===");
        
        if self.win_stats.total_games > 0 {
            eprintln!("WINS ({} games):", self.win_stats.total_games);
            eprintln!("  Avg score: {:.1}, Avg steps: {:.1}",
                self.win_stats.avg_score(), self.win_stats.avg_steps());
            eprintln!("  Play ratio: {:.1}%, Discards used: {:.1}",
                self.win_stats.play_ratio() * 100.0, self.win_stats.avg_discards_used);
            
            let win_hands = self.win_stats.hand_types_by_frequency();
            if !win_hands.is_empty() {
                let hand_str: String = win_hands.iter().take(3)
                    .map(|(ht, count)| format!("{:?}={}", ht, count))
                    .collect::<Vec<_>>()
                    .join(", ");
                eprintln!("  Top hands: {}", hand_str);
            }
        }
        
        if self.loss_stats.total_games > 0 {
            eprintln!("LOSSES ({} games):", self.loss_stats.total_games);
            eprintln!("  Avg score: {:.1}, Avg steps: {:.1}",
                self.loss_stats.avg_score(), self.loss_stats.avg_steps());
            eprintln!("  Play ratio: {:.1}%, Discards used: {:.1}",
                self.loss_stats.play_ratio() * 100.0, self.loss_stats.avg_discards_used);
            
            let loss_hands = self.loss_stats.hand_types_by_frequency();
            if !loss_hands.is_empty() {
                let hand_str: String = loss_hands.iter().take(3)
                    .map(|(ht, count)| format!("{:?}={}", ht, count))
                    .collect::<Vec<_>>()
                    .join(", ");
                eprintln!("  Top hands: {}", hand_str);
            }
        }
        
        // Insights
        if self.win_stats.total_games > 0 && self.loss_stats.total_games > 0 {
            eprintln!("INSIGHTS:");
            
            // Play ratio comparison
            let play_diff = self.win_stats.play_ratio() - self.loss_stats.play_ratio();
            if play_diff.abs() > 0.05 {
                if play_diff > 0.0 {
                    eprintln!("  - Winners play more aggressively ({:.1}% vs {:.1}%)",
                        self.win_stats.play_ratio() * 100.0,
                        self.loss_stats.play_ratio() * 100.0);
                } else {
                    eprintln!("  - Winners use more discards ({:.1}% vs {:.1}%)",
                        (1.0 - self.win_stats.play_ratio()) * 100.0,
                        (1.0 - self.loss_stats.play_ratio()) * 100.0);
                }
            }
            
            // Discard usage comparison
            let discard_diff = self.win_stats.avg_discards_used - self.loss_stats.avg_discards_used;
            if discard_diff.abs() > 0.5 {
                if discard_diff > 0.0 {
                    eprintln!("  - Winners use more discards ({:.1} vs {:.1})",
                        self.win_stats.avg_discards_used, self.loss_stats.avg_discards_used);
                } else {
                    eprintln!("  - Losers waste discards ({:.1} vs {:.1})",
                        self.loss_stats.avg_discards_used, self.win_stats.avg_discards_used);
                }
            }
        }
    }
}

/// Per-seed performance breakdown for luck normalization analysis.
#[derive(Debug, Clone)]
pub struct SeedBreakdown {
    pub seed_stats: HashMap<u64, SeedStats>,
}

#[derive(Debug, Clone, Default)]
pub struct SeedStats {
    pub games: usize,
    pub wins: usize,
    pub total_score: u64,
}

impl SeedStats {
    pub fn win_rate(&self) -> f64 {
        if self.games == 0 { 0.0 } else { self.wins as f64 / self.games as f64 }
    }
    
    pub fn avg_score(&self) -> f64 {
        if self.games == 0 { 0.0 } else { self.total_score as f64 / self.games as f64 }
    }
}

impl SeedBreakdown {
    /// Analyze performance per seed.
    pub fn from_trajectories(trajectories: &[CEMTrajectory]) -> Self {
        let mut seed_stats: HashMap<u64, SeedStats> = HashMap::new();
        
        for traj in trajectories {
            let stats = seed_stats.entry(traj.seed).or_default();
            stats.games += 1;
            if traj.is_win() {
                stats.wins += 1;
            }
            stats.total_score += traj.final_score as u64;
        }
        
        Self { seed_stats }
    }
    
    /// Log seed breakdown showing variance across seeds.
    pub fn log_breakdown(&self) {
        if self.seed_stats.is_empty() {
            return;
        }
        
        eprintln!("=== Seed Breakdown ({} seeds) ===", self.seed_stats.len());
        
        let mut seeds: Vec<_> = self.seed_stats.iter().collect();
        seeds.sort_by_key(|(seed, _)| *seed);
        
        let win_rates: Vec<f64> = seeds.iter().map(|(_, s)| s.win_rate()).collect();
        let avg_win_rate: f64 = win_rates.iter().sum::<f64>() / win_rates.len() as f64;
        let win_rate_std: f64 = {
            let variance: f64 = win_rates.iter()
                .map(|&r| (r - avg_win_rate).powi(2))
                .sum::<f64>() / win_rates.len() as f64;
            variance.sqrt()
        };
        
        eprintln!("Win rate across seeds: {:.1}% ± {:.1}%",
            avg_win_rate * 100.0, win_rate_std * 100.0);
        
        // Show best and worst seeds
        let mut by_win_rate: Vec<_> = seeds.clone();
        by_win_rate.sort_by(|a, b| b.1.win_rate().partial_cmp(&a.1.win_rate()).unwrap());
        
        if by_win_rate.len() >= 2 {
            let (best_seed, best_stats) = by_win_rate.first().unwrap();
            let (worst_seed, worst_stats) = by_win_rate.last().unwrap();
            eprintln!("Best seed {}: {:.1}% win rate, avg score {:.1}",
                best_seed, best_stats.win_rate() * 100.0, best_stats.avg_score());
            eprintln!("Worst seed {}: {:.1}% win rate, avg score {:.1}",
                worst_seed, worst_stats.win_rate() * 100.0, worst_stats.avg_score());
        }
    }
}

/// Training progress tracker for detecting issues.
#[derive(Debug, Clone, Default)]
pub struct TrainingProgress {
    pub iteration: usize,
    pub win_rates: Vec<f64>,
    pub avg_scores: Vec<f64>,
    pub policy_losses: Vec<f32>,
    pub entropies: Vec<f32>,
}

impl TrainingProgress {
    /// Add metrics from an iteration.
    pub fn record_iteration(
        &mut self,
        win_rate: f64,
        avg_score: f64,
        policy_loss: f32,
        entropy: f32,
    ) {
        self.iteration += 1;
        self.win_rates.push(win_rate);
        self.avg_scores.push(avg_score);
        self.policy_losses.push(policy_loss);
        self.entropies.push(entropy);
    }
    
    /// Check for potential training issues.
    pub fn diagnose(&self) -> Vec<String> {
        let mut issues = Vec::new();
        
        if self.win_rates.len() < 5 {
            return issues; // Need more data
        }
        
        let recent_window = 5;
        let recent_start = self.win_rates.len().saturating_sub(recent_window);
        
        // Check for collapsing entropy
        let recent_entropy: f32 = self.entropies[recent_start..].iter().sum::<f32>() 
            / recent_window as f32;
        if recent_entropy < 0.5 {
            issues.push(format!(
                "Low entropy ({:.2}) - policy may be collapsing. Consider increasing entropy_coef.",
                recent_entropy
            ));
        }
        
        // Check for stagnant win rate
        if self.win_rates.len() >= 10 {
            let early_avg: f64 = self.win_rates[..5].iter().sum::<f64>() / 5.0;
            let recent_avg: f64 = self.win_rates[recent_start..].iter().sum::<f64>() 
                / recent_window as f64;
            
            if (recent_avg - early_avg).abs() < 0.02 && self.win_rates.len() > 20 {
                issues.push(format!(
                    "Win rate stagnant at {:.1}% for {} iterations. Consider adjusting learning rate.",
                    recent_avg * 100.0, self.win_rates.len()
                ));
            }
        }
        
        // Check for exploding loss
        if let Some(&last_loss) = self.policy_losses.last() {
            if last_loss > 10.0 || last_loss.is_nan() {
                issues.push(format!(
                    "High/NaN policy loss ({:.2}). Model may be diverging.",
                    last_loss
                ));
            }
        }
        
        issues
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::game::BalatroState;
    use crate::low_level::CardSet;
    use crate::trajectory::CEMStep;
    
    fn create_test_state(score: u16, target: u16, hands: u8, discards: u8) -> BalatroState {
        let hand = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Ace))
            .insert(Card::new(Suit::Hearts, Rank::King));
        
        BalatroState {
            target_score: target,
            score,
            discards_left: discards,
            hands_left: hands,
            hand,
            deck: CardSet::new_deck().remove_all(hand),
        }
    }
    
    fn create_test_trajectory(final_score: u16, target: u16, is_win: bool) -> CEMTrajectory {
        let state = create_test_state(
            if is_win { target } else { final_score },
            target,
            if is_win { 2 } else { 0 },
            if is_win { 1 } else { 0 },
        );
        
        CEMTrajectory {
            steps: vec![CEMStep { state, action_index: 0 }],
            target_score: target,
            final_score: if is_win { target + 50 } else { final_score },
            hands_left: if is_win { 2 } else { 0 },
            discards_left: if is_win { 1 } else { 0 },
            seed: 42,
        }
    }
    
    #[test]
    fn test_batch_stats_empty() {
        let stats = BatchStats::from_trajectories(&[]);
        assert_eq!(stats.total_games, 0);
        assert_eq!(stats.win_rate(), 0.0);
    }
    
    #[test]
    fn test_batch_stats_wins_and_losses() {
        let trajectories = vec![
            create_test_trajectory(350, 300, true),
            create_test_trajectory(200, 300, false),
            create_test_trajectory(400, 300, true),
        ];
        
        let stats = BatchStats::from_trajectories(&trajectories);
        
        assert_eq!(stats.total_games, 3);
        assert_eq!(stats.wins, 2);
        assert_eq!(stats.losses, 1);
        assert!((stats.win_rate() - 0.666).abs() < 0.01);
    }
    
    #[test]
    fn test_batch_stats_score_stats() {
        let trajectories = vec![
            create_test_trajectory(100, 300, false),
            create_test_trajectory(200, 300, false),
            create_test_trajectory(150, 300, false),
        ];
        
        let stats = BatchStats::from_trajectories(&trajectories);
        
        assert_eq!(stats.min_score, 100);
        assert_eq!(stats.max_score, 200);
        assert!((stats.avg_score() - 150.0).abs() < 0.01);
    }
    
    #[test]
    fn test_strategy_analysis() {
        let trajectories = vec![
            create_test_trajectory(350, 300, true),
            create_test_trajectory(200, 300, false),
        ];
        
        let analysis = StrategyAnalysis::from_trajectories(&trajectories);
        
        assert_eq!(analysis.win_stats.total_games, 1);
        assert_eq!(analysis.loss_stats.total_games, 1);
    }
    
    #[test]
    fn test_seed_breakdown() {
        let mut traj1 = create_test_trajectory(350, 300, true);
        traj1.seed = 1;
        let mut traj2 = create_test_trajectory(200, 300, false);
        traj2.seed = 1;
        let mut traj3 = create_test_trajectory(400, 300, true);
        traj3.seed = 2;
        
        let breakdown = SeedBreakdown::from_trajectories(&[traj1, traj2, traj3]);
        
        assert_eq!(breakdown.seed_stats.len(), 2);
        assert_eq!(breakdown.seed_stats[&1].games, 2);
        assert_eq!(breakdown.seed_stats[&1].wins, 1);
        assert_eq!(breakdown.seed_stats[&2].games, 1);
        assert_eq!(breakdown.seed_stats[&2].wins, 1);
    }
    
    #[test]
    fn test_training_progress_diagnose_low_entropy() {
        let mut progress = TrainingProgress::default();
        for _ in 0..10 {
            progress.record_iteration(0.5, 200.0, 1.0, 0.1); // Very low entropy
        }
        
        let issues = progress.diagnose();
        assert!(issues.iter().any(|i| i.contains("entropy")));
    }
    
    #[test]
    fn test_training_progress_healthy() {
        let mut progress = TrainingProgress::default();
        for i in 0..10 {
            progress.record_iteration(
                0.3 + i as f64 * 0.05, // Improving win rate
                200.0 + i as f64 * 10.0, // Improving score
                1.0 - i as f32 * 0.05, // Decreasing loss
                3.0, // Healthy entropy
            );
        }
        
        let issues = progress.diagnose();
        assert!(issues.is_empty(), "Expected no issues, got: {:?}", issues);
    }
}

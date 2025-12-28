#![allow(dead_code)]

use rand::RngCore;
use wyrand::WyRand;

/// Represents a training scenario with specific resource constraints
#[derive(Debug, Clone, Copy)]
pub struct Scenario {
    pub hands: u8,
    pub discards: u8,
    pub name: &'static str,
}

impl Scenario {
    pub const STANDARD: Scenario = Scenario { hands: 4, discards: 3, name: "Standard" };
    pub const CONSTRAINED: Scenario = Scenario { hands: 2, discards: 2, name: "Constrained" };
    pub const FISHING: Scenario = Scenario { hands: 3, discards: 4, name: "Fishing" };
    pub const MIDGAME: Scenario = Scenario { hands: 3, discards: 2, name: "Midgame" };
    pub const TERMINAL: Scenario = Scenario { hands: 1, discards: 1, name: "Terminal" };
}

/// Scenario distribution for a curriculum phase
struct ScenarioDistribution {
    scenarios: Vec<(Scenario, f32)>, // (scenario, probability)
}

impl ScenarioDistribution {
    fn sample(&self, rng: &mut WyRand) -> Scenario {
        let r = (rng.next_u64() as f64) / (u64::MAX as f64);
        let mut cumsum = 0.0;
        
        for (scenario, prob) in &self.scenarios {
            cumsum += *prob as f64;
            if r < cumsum {
                return *scenario;
            }
        }
        
        self.scenarios.last().unwrap().0
    }
    
    fn early_game() -> Self {
        Self {
            scenarios: vec![
                (Scenario::STANDARD, 0.50),
                (Scenario::FISHING, 0.30),
                (Scenario::CONSTRAINED, 0.15),
                (Scenario::MIDGAME, 0.05),
            ],
        }
    }
    
    fn mid_game() -> Self {
        Self {
            scenarios: vec![
                (Scenario::STANDARD, 0.40),
                (Scenario::CONSTRAINED, 0.25),
                (Scenario::FISHING, 0.20),
                (Scenario::MIDGAME, 0.10),
                (Scenario::TERMINAL, 0.05),
            ],
        }
    }
    
    fn late_game() -> Self {
        Self {
            scenarios: vec![
                (Scenario::CONSTRAINED, 0.35),
                (Scenario::STANDARD, 0.30),
                (Scenario::MIDGAME, 0.20),
                (Scenario::FISHING, 0.10),
                (Scenario::TERMINAL, 0.05),
            ],
        }
    }
}

/// Tracks performance statistics per scenario type
#[derive(Debug, Default)]
pub struct ScenarioStats {
    pub total_games: usize,
    pub wins: usize,
    pub total_score: u64,
}

impl ScenarioStats {
    pub fn win_rate(&self) -> f64 {
        if self.total_games == 0 { 0.0 } else { self.wins as f64 / self.total_games as f64 }
    }
    
    pub fn avg_score(&self) -> f64 {
        if self.total_games == 0 { 0.0 } else { self.total_score as f64 / self.total_games as f64 }
    }
}

/// Manages curriculum learning state and advancement
pub struct CurriculumManager {
    pub current_target: u16,
    pub start_target: u16,
    pub end_target: u16,
    pub base_step: u16,
    pub threshold: f64,
    pub eval_iters: usize,
    pub exam_games: usize,
    pub exam_threshold: f64,
    recent_win_rates: Vec<f64>,
    in_final_exam: bool,
    exam_wins: usize,
    exam_total: usize,
}

impl CurriculumManager {
    pub fn new(
        start_target: u16,
        end_target: u16,
        base_step: u16,
        threshold: f64,
        eval_iters: usize,
        exam_games: usize,
        exam_threshold: f64,
    ) -> Self {
        Self {
            current_target: start_target,
            start_target,
            end_target,
            base_step,
            threshold,
            eval_iters,
            exam_games,
            exam_threshold,
            recent_win_rates: Vec::new(),
            in_final_exam: false,
            exam_wins: 0,
            exam_total: 0,
        }
    }
    
    /// Sample a training scenario based on current difficulty
    pub fn sample_scenario(&self, rng: &mut WyRand) -> Scenario {
        let distribution = match self.current_target {
            0..=300 => ScenarioDistribution::early_game(),
            301..=700 => ScenarioDistribution::mid_game(),
            _ => ScenarioDistribution::late_game(),
        };
        distribution.sample(rng)
    }
    
    /// Get the final exam scenario (always standard + max target)
    pub fn exam_scenario(&self) -> Scenario {
        Scenario::STANDARD
    }
    
    /// Check if currently in final exam mode
    pub fn is_in_exam(&self) -> bool {
        self.in_final_exam
    }
    
    /// Record an exam game result
    pub fn record_exam_result(&mut self, won: bool) {
        self.exam_wins += won as usize;
        self.exam_total += 1;
    }
    
    /// Get current exam progress
    pub fn exam_progress(&self) -> (usize, usize, f64) {
        let win_rate = if self.exam_total == 0 { 0.0 } else { 
            self.exam_wins as f64 / self.exam_total as f64 
        };
        (self.exam_wins, self.exam_total, win_rate)
    }

    /// Record a win rate and check if we should advance or start final exam
    /// Returns Some(new_target) if curriculum advanced, None otherwise
    pub fn update(&mut self, win_rate: f64) -> Option<u16> {
        // If in final exam, don't track regular win rates
        if self.in_final_exam {
            return None;
        }
        
        self.recent_win_rates.push(win_rate);
        if self.recent_win_rates.len() > self.eval_iters {
            self.recent_win_rates.remove(0);
        }

        // Check if we should start final exam
        if self.recent_win_rates.len() == self.eval_iters {
            let avg_win_rate = self.recent_win_rates.iter().sum::<f64>() / self.recent_win_rates.len() as f64;
            if avg_win_rate >= self.threshold && self.current_target < self.end_target {
                println!("\n📝 STARTING FINAL EXAM! Training win rate: {:.1}%", avg_win_rate * 100.0);
                println!("   Must achieve {:.1}% win rate on {} standard games at target {}",
                    self.exam_threshold * 100.0, self.exam_games, self.current_target);
                self.in_final_exam = true;
                self.exam_wins = 0;
                self.exam_total = 0;
            }
        }

        None
    }
    
    /// Check if final exam is complete and handle results
    /// Returns Some(new_target) if passed and advanced, None otherwise
    pub fn check_exam_complete(&mut self) -> Option<u16> {
        if !self.in_final_exam || self.exam_total < self.exam_games {
            return None;
        }
        
        let exam_win_rate = self.exam_wins as f64 / self.exam_total as f64;
        
        if exam_win_rate >= self.exam_threshold {
            // Passed! Advance curriculum
            let step_size = if self.current_target >= 500 {
                self.base_step / 2
            } else {
                self.base_step
            };
            let new_target = (self.current_target + step_size).min(self.end_target);
            
            println!("\n🎓 FINAL EXAM PASSED! {}/{} wins ({:.1}%)",
                self.exam_wins, self.exam_total, exam_win_rate * 100.0);
            println!("   Advancing from target {} -> {}", self.current_target, new_target);
            
            self.current_target = new_target;
            self.recent_win_rates.clear();
            self.in_final_exam = false;
            self.exam_wins = 0;
            self.exam_total = 0;
            
            Some(new_target)
        } else {
            // Failed exam, return to training
            println!("\n❌ FINAL EXAM FAILED: {}/{} wins ({:.1}% < {:.1}% required)",
                self.exam_wins, self.exam_total, exam_win_rate * 100.0, self.exam_threshold * 100.0);
            println!("   Returning to training at target {}", self.current_target);
            
            self.recent_win_rates.clear();
            self.in_final_exam = false;
            self.exam_wins = 0;
            self.exam_total = 0;
            
            None
        }
    }
}

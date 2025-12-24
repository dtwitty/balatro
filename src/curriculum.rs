/// Manages curriculum learning state and advancement
pub struct CurriculumManager {
    pub current_target: u16,
    pub start_target: u16,
    pub end_target: u16,
    pub base_step: u16,
    pub threshold: f64,
    pub eval_iters: usize,
    recent_win_rates: Vec<f64>,
}

impl CurriculumManager {
    pub fn new(
        start_target: u16,
        end_target: u16,
        base_step: u16,
        threshold: f64,
        eval_iters: usize,
    ) -> Self {
        Self {
            current_target: start_target,
            start_target,
            end_target,
            base_step,
            threshold,
            eval_iters,
            recent_win_rates: Vec::new(),
        }
    }

    /// Record a win rate and check if we should advance
    /// Returns Some(new_target) if curriculum advanced, None otherwise
    pub fn update(&mut self, win_rate: f64) -> Option<u16> {
        self.recent_win_rates.push(win_rate);
        if self.recent_win_rates.len() > self.eval_iters {
            self.recent_win_rates.remove(0);
        }

        // Check if we should advance curriculum
        if self.recent_win_rates.len() == self.eval_iters {
            let avg_win_rate = self.recent_win_rates.iter().sum::<f64>() / self.recent_win_rates.len() as f64;
            if avg_win_rate >= self.threshold && self.current_target < self.end_target {
                // Adaptive step size: use smaller increments at higher difficulty levels
                // This helps prevent large jumps that cause training instability
                let step_size = if self.current_target >= 500 {
                    self.base_step / 2  // 50 points at high difficulty
                } else {
                    self.base_step  // 100 points at low difficulty
                };
                let new_target = (self.current_target + step_size).min(self.end_target);
                
                println!("\n🎓 CURRICULUM ADVANCEMENT! Win rate {:.1}% >= {:.1}% threshold", 
                    avg_win_rate * 100.0, self.threshold * 100.0);
                println!("   Advancing from target {} -> {} (step: {})", 
                    self.current_target, new_target, step_size);
                
                self.current_target = new_target;
                self.recent_win_rates.clear();
                return Some(new_target);
            }
        }

        None
    }
}

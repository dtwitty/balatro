use crate::game::{BalatroMove, BalatroState, Outcome};
use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::time::{Duration, Instant};
use wyrand::WyRand;

/// The statistics we keep per node
#[derive(Clone)]
struct NodeStats {
    visits: u32,
    total_reward: f64,
}

impl NodeStats {
    fn new() -> Self {
        Self {
            visits: 0,
            total_reward: 0.0,
        }
    }
}

/// A single node in the MCTS tree
struct TreeNode {
    visits: u32,
    children: FxHashMap<BalatroMove, NodeStats>,
}

impl TreeNode {
    fn new() -> Self {
        Self {
            visits: 0,
            children: FxHashMap::default(),
        }
    }
}

/// Worker that builds its own independent tree (no thread synchronization needed)
struct Worker {
    tree: FxHashMap<BalatroState, TreeNode>,
    exploration_constant: f64,
    seed_pool: Vec<u64>,
    seed_index: usize,
}

impl Worker {
    fn new(exploration_constant: f64, seed_pool: Vec<u64>) -> Self {
        Self {
            tree: FxHashMap::default(),
            exploration_constant,
            seed_pool,
            seed_index: 0,
        }
    }

    fn next_rng(&mut self) -> WyRand {
        let seed = self.seed_pool[self.seed_index % self.seed_pool.len()];
        self.seed_index += 1;
        WyRand::new(seed)
    }

    fn run_simulation(&mut self, state: BalatroState) -> f64 {
        let mut rng = self.next_rng();
        self.simulate(state, &mut rng)
    }

    fn simulate(&mut self, state: BalatroState, rng: &mut WyRand) -> f64 {
        let outcome = state.outcome();
        match outcome {
            Outcome::Undecided => {}
            _ => return state.terminal_reward(),
        }

        let selected_move = {
            let node = self
                .tree
                .entry(state.clone())
                .or_insert_with(TreeNode::new);
            node.visits += 1;

            let total_visits = node.visits as f64;
            let ln_total = total_visits.ln();
            let exploration = self.exploration_constant;

            state
                .legal_moves()
                .max_by_key(|m| {
                    let (visits, total_reward) = node
                        .children
                        .get(m)
                        .map(|s| (s.visits as f64, s.total_reward))
                        .unwrap_or((1.0, 0.0));
                    let visits = visits.max(1.0);
                    let mut avg_reward = total_reward / visits;
                    if visits == 1.0 {
                        avg_reward += 1000000.0;
                    }
                    OrderedFloat(avg_reward + (exploration * ln_total / visits).sqrt())
                })
                .unwrap()
        };

        let next_state = state.apply_move(selected_move, rng);
        let reward = self.simulate(next_state, rng);

        let node = self.tree.get_mut(&state).unwrap();
        let stats = node
            .children
            .entry(selected_move)
            .or_insert_with(NodeStats::new);
        stats.visits += 1;
        stats.total_reward += reward;

        reward
    }

    fn get_root_stats(&self, state: &BalatroState) -> Option<&FxHashMap<BalatroMove, NodeStats>> {
        self.tree.get(state).map(|node| &node.children)
    }
}

enum SearchLimit {
    Simulations(usize),
    Time(Duration),
}

/// Monte Carlo Tree Search using root parallelization
pub struct MonteCarloTreeSearch {
    exploration_constant: f64,
    seed_pool_size: usize,
    merged_stats: FxHashMap<BalatroMove, NodeStats>,
}

const DEFAULT_SEED_POOL_SIZE: usize = 1000;

impl MonteCarloTreeSearch {
    pub fn new(exploration_constant: f64) -> Self {
        Self::with_seed_pool_size(exploration_constant, DEFAULT_SEED_POOL_SIZE)
    }

    pub fn with_seed_pool_size(exploration_constant: f64, seed_pool_size: usize) -> Self {
        Self {
            exploration_constant,
            seed_pool_size,
            merged_stats: FxHashMap::default(),
        }
    }

    fn generate_seed_pool(&self) -> Vec<u64> {
        let mut rng = WyRand::new(rand::rng().next_u64());
        (0..self.seed_pool_size).map(|_| rng.next_u64()).collect()
    }

    /// Run MCTS starting from `state` for `num_simulations` using root parallelization
    pub fn best_move(&mut self, state: &BalatroState, num_simulations: usize) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations))
    }

    /// Run MCTS starting from `state` for up to `max_duration` using root parallelization
    pub fn best_move_timed(&mut self, state: &BalatroState, max_duration: Duration) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Time(max_duration))
    }

    fn best_move_impl(&mut self, state: &BalatroState, limit: SearchLimit) -> BalatroMove {
        if let Some(best_move) = state.try_enumerate_best_move() {
            return best_move;
        }

        let num_threads = rayon::current_num_threads();
        let seed_pool = self.generate_seed_pool();

        let workers: Vec<Worker> = match limit {
            SearchLimit::Simulations(num_simulations) => {
                let sims_per_thread = num_simulations / num_threads;
                let remainder = num_simulations % num_threads;

                (0..num_threads)
                    .into_par_iter()
                    .map(|i| {
                        let mut worker = Worker::new(self.exploration_constant, seed_pool.clone());
                        let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                        for _ in 0..sims {
                            worker.run_simulation(state.clone());
                        }
                        worker
                    })
                    .collect()
            }
            SearchLimit::Time(duration) => {
                let start = Instant::now();

                (0..num_threads)
                    .into_par_iter()
                    .map(|_| {
                        let mut worker = Worker::new(self.exploration_constant, seed_pool.clone());
                        while start.elapsed() < duration {
                            worker.run_simulation(state.clone());
                        }
                        worker
                    })
                    .collect()
            }
        };

        // Merge statistics from all workers at the root
        self.merged_stats.clear();
        for worker in &workers {
            if let Some(stats) = worker.get_root_stats(state) {
                for (mv, worker_stats) in stats {
                    let entry = self
                        .merged_stats
                        .entry(*mv)
                        .or_insert_with(NodeStats::new);
                    entry.visits += worker_stats.visits;
                    entry.total_reward += worker_stats.total_reward;
                }
            }
        }

        // Pick the move with the highest average reward
        self.merged_stats
            .iter()
            .max_by_key(|(_, stats)| {
                if stats.visits == 0 {
                    OrderedFloat(0.0)
                } else {
                    OrderedFloat(stats.total_reward / stats.visits as f64)
                }
            })
            .map(|(mv, _)| *mv)
            .unwrap()
    }

    pub fn estimated_value(&self, mv: &BalatroMove) -> Option<f64> {
        self.merged_stats.get(mv).and_then(|stats| {
            if stats.visits == 0 {
                None
            } else {
                Some(stats.total_reward / stats.visits as f64)
            }
        })
    }

    pub fn top_moves(&self, n: usize) -> Vec<(BalatroMove, f64, u32)> {
        let mut moves: Vec<_> = self
            .merged_stats
            .iter()
            .filter(|(_, stats)| stats.visits > 0)
            .map(|(mv, stats)| {
                let win_rate = stats.total_reward / stats.visits as f64;
                (*mv, win_rate, stats.visits)
            })
            .collect();
        moves.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        moves.truncate(n);
        moves
    }
}

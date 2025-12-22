use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::hash::Hash;
use std::time::{Duration, Instant};
use wyrand::WyRand;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    // The player has won.
    Win,

    // The player has lost.
    Loss,

    // The game is still ongoing.
    Undecided,
}

pub trait GameMove<G: Game>: Hash + Eq + Clone {}

pub trait GameState<G: Game>: Hash + Eq + Clone {
    /// Returns the outcome of the game from this state.
    fn outcome(&self) -> Outcome;

    /// Returns an iterator over all legal moves from this state.
    fn legal_moves(&self) -> impl Iterator<Item = G::Move> + Clone;

    /// Applies a move to the current state and returns the resulting state.
    /// This does not need to be deterministic.
    fn apply_move(&self, mv: G::Move, rng: &mut WyRand) -> G::State;

    /// Returns a reward value for terminal states (used for reward shaping).
    /// This is called when outcome() returns Win or Loss.
    fn terminal_reward(&self) -> f64;

    /// Returns a downsampled version of the state for use as a tree key.
    fn downsample(&self) -> G::TreeKey;

    /// Returns the best move if it can be determined without MCTS.
    /// This is useful for terminal decision cases where enumeration is sufficient.
    fn try_enumerate_best_move(&self) -> Option<G::Move> {
        None
    }
}

pub trait Game: Sized {
    type Move: GameMove<Self>;
    type State: GameState<Self>;
    type TreeKey: Hash + Eq + Clone + Send + Sync;
}

/// The statistics we keep per node
#[derive(Clone)]
struct NodeStats {
    // The total number of times this node was visited in some rollout.
    visits: u32,

    // The cumulative reward from all rollouts through this node.
    // Reward is shaped as: final_score / target_score (capped at 1.0)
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
struct TreeNode<G: Game> {
    visits: u32,

    /// Statistics for each move from this node
    children: FxHashMap<G::Move, NodeStats>,
}

impl<G: Game> TreeNode<G> {
    fn new() -> Self {
        Self {
            visits: 0,
            children: FxHashMap::default(),
        }
    }
}

/// Worker that builds its own independent tree (no thread synchronization needed)
struct Worker<G: Game> {
    tree: FxHashMap<G::TreeKey, TreeNode<G>>,
    exploration_constant: f64,
    rng: WyRand,
}

impl<G: Game> Worker<G>
where
    G::State: Eq + Hash + Clone,
    G::Move: Eq + Hash + Clone,
{
    fn new(exploration_constant: f64) -> Self {
        Self {
            tree: FxHashMap::default(),
            exploration_constant,
            rng: WyRand::new(rand::rng().next_u64()),
        }
    }

    fn simulate(&mut self, state: G::State) -> f64 {
        let outcome = state.outcome();
        match outcome {
            Outcome::Undecided => {}
            _ => return state.terminal_reward(),
        }

        let tree_key = state.downsample();
        let selected_move = {
            let node = self
                .tree
                .entry(tree_key.clone())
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
                        // Encourage exploration of unvisited nodes
                        avg_reward += 1000000.0;
                    }
                    OrderedFloat(avg_reward + (exploration * ln_total / visits).sqrt())
                })
                .unwrap()
        };

        let next_state = state.apply_move(selected_move.clone(), &mut self.rng);
        let reward = self.simulate(next_state);

        let node = self.tree.get_mut(&tree_key).unwrap();
        let stats = node
            .children
            .entry(selected_move)
            .or_insert_with(NodeStats::new);
        stats.visits += 1;
        stats.total_reward += reward;

        reward
    }

    fn get_root_stats(&self, tree_key: &G::TreeKey) -> Option<&FxHashMap<G::Move, NodeStats>> {
        self.tree.get(tree_key).map(|node| &node.children)
    }
}

enum SearchLimit {
    Simulations(usize),
    Time(Duration),
}

/// Monte Carlo Tree Search using root parallelization
pub struct MonteCarloTreeSearch<G: Game> {
    exploration_constant: f64,
    merged_stats: FxHashMap<G::Move, NodeStats>,
}

impl<G: Game> MonteCarloTreeSearch<G>
where
    G::State: Eq + Hash + Clone + Send + Sync,
    G::Move: Eq + Hash + Clone + Send + Sync,
{
    pub fn new(exploration_constant: f64) -> Self {
        Self {
            exploration_constant,
            merged_stats: FxHashMap::default(),
        }
    }

    /// Run MCTS starting from `state` for `num_simulations` using root parallelization
    pub fn best_move(&mut self, state: &G::State, num_simulations: usize) -> G::Move {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations))
    }

    /// Run MCTS starting from `state` for up to `max_duration` using root parallelization
    pub fn best_move_timed(&mut self, state: &G::State, max_duration: Duration) -> G::Move {
        self.best_move_impl(state, SearchLimit::Time(max_duration))
    }

    fn best_move_impl(&mut self, state: &G::State, limit: SearchLimit) -> G::Move {
        if let Some(best_move) = state.try_enumerate_best_move() {
            return best_move;
        }

        let num_threads = rayon::current_num_threads();
        let tree_key = state.downsample();

        let workers: Vec<Worker<G>> = match limit {
            SearchLimit::Simulations(num_simulations) => {
                let sims_per_thread = num_simulations / num_threads;
                let remainder = num_simulations % num_threads;

                (0..num_threads)
                    .into_par_iter()
                    .map(|i| {
                        let mut worker = Worker::new(self.exploration_constant);
                        let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                        for _ in 0..sims {
                            worker.simulate(state.clone());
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
                        let mut worker = Worker::new(self.exploration_constant);
                        while start.elapsed() < duration {
                            worker.simulate(state.clone());
                        }
                        worker
                    })
                    .collect()
            }
        };

        // Merge statistics from all workers at the root
        self.merged_stats.clear();
        for worker in &workers {
            if let Some(stats) = worker.get_root_stats(&tree_key) {
                for (mv, worker_stats) in stats {
                    let entry = self
                        .merged_stats
                        .entry(mv.clone())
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
            .map(|(mv, _)| mv.clone())
            .unwrap()
    }

    pub fn estimated_value(&self, _state: &G::State, mv: &G::Move) -> Option<f64> {
        self.merged_stats.get(mv).and_then(|stats| {
            if stats.visits == 0 {
                None
            } else {
                Some(stats.total_reward / stats.visits as f64)
            }
        })
    }
}

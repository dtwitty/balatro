use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::hash::Hash;
use wyrand::WyRand;

thread_local! {
    static THREAD_RNG: RefCell<WyRand> = RefCell::new(WyRand::new(rand::rng().next_u64()));
}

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
    fn apply_move(&self, mv: G::Move) -> G::State;

    /// Returns a reward value for terminal states (used for reward shaping).
    /// This is called when outcome() returns Win or Loss.
    fn terminal_reward(&self) -> f64;
}

pub trait Game: Sized {
    type Move: GameMove<Self>;
    type State: GameState<Self>;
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
        Self { visits: 0, total_reward: 0.0 }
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
    tree: FxHashMap<G::State, TreeNode<G>>,
    exploration_constant: f64,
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
        }
    }

    fn simulate(&mut self, state: G::State) -> f64 {
        let outcome = state.outcome();
        match outcome {
            Outcome::Undecided => {}
            _ => return state.terminal_reward(),
        }

        let selected_move = {
            let node = self.tree.entry(state.clone()).or_insert_with(TreeNode::new);
            node.visits += 1;

            let total_visits = node.visits as f64;
            let ln_total = total_visits.ln();
            let exploration = self.exploration_constant;

            let mut best_score = OrderedFloat(f64::NEG_INFINITY);
            let mut best_count = 0u32;
            let mut selected = None;
            
            THREAD_RNG.with(|rng| {
                let mut rng = rng.borrow_mut();
                for m in state.legal_moves() {
                    let stats = node.children.get(&m).cloned().unwrap_or(NodeStats::new());
                    let visits = stats.visits.max(1) as f64;
                    let avg_reward = stats.total_reward / visits;
                    let score = OrderedFloat(avg_reward + (exploration * ln_total / visits).sqrt());
                    
                    if score > best_score {
                        best_score = score;
                        best_count = 1;
                        selected = Some(m);
                    } else if score == best_score {
                        best_count += 1;
                        if rng.next_u32() % best_count == 0 {
                            selected = Some(m);
                        }
                    }
                }
            });
            
            selected.unwrap()
        };

        let next_state = state.apply_move(selected_move.clone());
        let reward = self.simulate(next_state);

        let node = self.tree.get_mut(&state).unwrap();
        let stats = node
            .children
            .entry(selected_move)
            .or_insert_with(NodeStats::new);
        stats.visits += 1;
        stats.total_reward += reward;

        reward
    }

    fn get_root_stats(&self, state: &G::State) -> Option<&FxHashMap<G::Move, NodeStats>> {
        self.tree.get(state).map(|node| &node.children)
    }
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
        let num_threads = rayon::current_num_threads();
        let sims_per_thread = num_simulations / num_threads;
        let remainder = num_simulations % num_threads;

        // Run workers in parallel, each building their own tree
        let workers: Vec<Worker<G>> = (0..num_threads)
            .into_par_iter()
            .map(|i| {
                let mut worker = Worker::new(self.exploration_constant);
                let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                for _ in 0..sims {
                    worker.simulate(state.clone());
                }
                worker
            })
            .collect();

        // Merge statistics from all workers at the root
        self.merged_stats.clear();
        for worker in &workers {
            if let Some(stats) = worker.get_root_stats(state) {
                for (mv, worker_stats) in stats {
                    let entry = self.merged_stats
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

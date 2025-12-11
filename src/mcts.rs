use dashmap::DashMap;
use ordered_float::OrderedFloat;
use rand::RngCore;
use rand::prelude::IndexedRandom;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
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

/// Monte Carlo Tree Search using UCT
pub struct MonteCarloTreeSearch<G: Game> {
    tree: DashMap<G::State, TreeNode<G>, FxBuildHasher>,
    exploration_constant: f64,
}

impl<G: Game> MonteCarloTreeSearch<G>
where
    G::State: Eq + Hash + Clone + Send + Sync,
    G::Move: Eq + Hash + Clone + Send + Sync,
{
    pub fn new(exploration_constant: f64) -> Self {
        Self {
            tree: DashMap::default(),
            exploration_constant,
        }
    }

    /// Run MCTS starting from `state` for `num_simulations`
    pub fn best_move(&self, state: &G::State, num_simulations: usize) -> G::Move {
        (0..num_simulations)
            .into_par_iter()
            .with_min_len(1 << 13)  // Larger batches = less thread overhead
            .for_each(|_| {
                self.simulate(state.clone());
            });

        // Pick the move with the highest average reward.
        self.tree
            .get(state)
            .and_then(|node_ref| {
                let node = node_ref.value();
                node.children
                    .iter()
                    .max_by_key(|(_, stats)| {
                        if stats.visits == 0 {
                            return OrderedFloat(0.0);
                        }
                        let avg_reward = stats.total_reward / stats.visits as f64;
                        OrderedFloat(avg_reward)
                    })
                    .map(|(mv, _)| mv.clone())
            })
            .unwrap()
    }

    fn simulate(&self, state: G::State) -> f64 {
        // Return reward if the game is over.
        let outcome = state.outcome();
        match outcome {
            Outcome::Undecided => {}
            _ => return state.terminal_reward(),
        }

        // Select a move using UCT
        let selected_move = {
            let mut node = self.tree.entry(state.clone()).or_insert_with(TreeNode::new);
            node.visits += 1;

            let total_visits = node.visits as f64;

            let moves_and_scores = state
                .legal_moves()
                .map(|m| {
                    let stats = node.children.get(&m).cloned().unwrap_or(NodeStats::new());

                    let visits = stats.visits.max(1) as f64; // Avoid division by zero
                    let avg_reward = stats.total_reward / visits;
                    let f =
                        avg_reward + (self.exploration_constant * total_visits.ln() / visits).sqrt();
                    (m, OrderedFloat(f))
                })
                .collect::<Vec<_>>();

            // Find max score and randomly select from moves with that score
            let best_score = moves_and_scores.iter().map(|(_, s)| *s).max().unwrap();
            let best_moves: Vec<_> = moves_and_scores
                .into_iter()
                .filter(|(_, s)| *s == best_score)
                .map(|(m, _)| m)
                .collect();
            
            THREAD_RNG.with(|rng| {
                best_moves.choose(&mut *rng.borrow_mut()).unwrap().clone()
            })
        };

        // Apply the move (stochastic)
        let next_state = state.apply_move(selected_move.clone());

        // Recursively simulate
        let reward = self.simulate(next_state);

        // Update stats
        let mut node = self.tree.entry(state.clone()).or_insert_with(TreeNode::new);
        let stats = node
            .children
            .entry(selected_move)
            .or_insert_with(NodeStats::new);
        stats.visits += 1;
        stats.total_reward += reward;

        reward
    }

    pub fn estimated_value(&self, state: &G::State, mv: &G::Move) -> Option<f64> {
        self.tree.get(state).and_then(|node_ref| {
            let node = node_ref.value();
            node.children.get(mv).and_then(|stats| {
                if stats.visits == 0 {
                    None
                } else {
                    Some(stats.total_reward / stats.visits as f64)
                }
            })
        })
    }
}

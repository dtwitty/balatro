use dashmap::DashMap;
use ordered_float::OrderedFloat;
use rand::Rng;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::Hash;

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
    fn legal_moves(&self) -> impl Iterator<Item = G::Move>;

    /// Applies a move to the current state and returns the resulting state.
    /// This does not need to be deterministic.
    fn apply_move(&self, mv: G::Move) -> G::State;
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

    // The number of times this node was visited in a winning rollout.
    wins: u32,
}

impl NodeStats {
    fn new() -> Self {
        Self { visits: 0, wins: 0 }
    }
}

/// A single node in the MCTS tree
struct TreeNode<G: Game> {
    visits: u32,

    /// Statistics for each move from this node
    children: HashMap<G::Move, NodeStats>,
}

impl<G: Game> TreeNode<G> {
    fn new() -> Self {
        Self {
            visits: 0,
            children: HashMap::new(),
        }
    }
}

/// Monte Carlo Tree Search using UCT
pub struct MonteCarloTreeSearch<G: Game> {
    tree: DashMap<G::State, TreeNode<G>>,
    exploration_constant: f64,
}

impl<G: Game> MonteCarloTreeSearch<G>
where
    G::State: Eq + Hash + Clone + Send + Sync,
    G::Move: Eq + Hash + Clone + Send + Sync,
{
    pub fn new(exploration_constant: f64) -> Self {
        Self {
            tree: DashMap::new(),
            exploration_constant,
        }
    }

    /// Run MCTS starting from `state` for `num_simulations`
    pub fn best_move(&self, state: &G::State, num_simulations: usize) -> G::Move {
        (0..num_simulations)
            .into_par_iter()
            .for_each(|_| {
                self.simulate(state.clone());
            });

        // Pick the move with the highest average value.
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
                        let win_rate = stats.wins as f64 / stats.visits as f64;
                        OrderedFloat(win_rate)
                    })
                    .map(|(mv, _)| mv.clone())
            })
            .unwrap()
    }

    fn simulate(&self, state: G::State) -> Outcome {
        // Return if the game is over.
        let outcome = state.outcome();
        match outcome {
            Outcome::Undecided => {}
            _ => return outcome,
        }

        let legal_moves: Vec<G::Move> = state.legal_moves().collect();

        // Select a move using UCT
        let selected_move = {
            let mut node = self
                .tree
                .entry(state.clone())
                .or_insert_with(TreeNode::new);
            node.visits += 1;

            let mut rng = rand::rng();
            let total_visits = node.visits as f64;
            legal_moves
                .iter()
                .map(|m| {
                    let stats = node
                        .children
                        .entry((*m).clone())
                        .or_insert(NodeStats::new());

                    let visits = stats.visits.max(1) as f64; // Avoid division by zero
                    let win_rate = stats.wins as f64 / visits;
                    let f =
                        win_rate + (self.exploration_constant * total_visits.ln() / visits).sqrt();
                    (m, OrderedFloat(f))
                })
                .max_by(|(_m1, s1), (_m2, s2)| {
                    use std::cmp::Ordering;
                    match s1.cmp(s2) {
                        Ordering::Equal => {
                            if rng.random_bool(0.5) {
                                Ordering::Equal
                            } else {
                                Ordering::Less
                            }
                        }
                        other => other,
                    }
                })
                .unwrap()
                .0
                .clone()
        };

        // Apply the move (stochastic)
        let next_state = state.apply_move(selected_move.clone());

        // Recursively simulate
        let outcome = self.simulate(next_state);

        // Update stats
        let mut node = self
            .tree
            .entry(state.clone())
            .or_insert_with(TreeNode::new);
        let stats = node
            .children
            .entry(selected_move)
            .or_insert_with(NodeStats::new);
        stats.visits += 1;

        if matches!(outcome, Outcome::Win) {
            stats.wins += 1;
        }

        outcome
    }
}

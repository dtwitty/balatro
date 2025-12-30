use crate::game::{BalatroMove, BalatroState, Outcome};
use dashmap::DashMap;
use ordered_float::OrderedFloat;
use parking_lot::RwLock;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wyrand::WyRand;

// =============================================================================
// Atomic Node Statistics
// =============================================================================

/// Thread-safe statistics for a single move using atomic operations.
/// Stores total_reward as u64 bits (reinterpreted f64) for atomic access.
#[derive(Debug)]
pub struct AtomicNodeStats {
    visits: AtomicU32,
    /// f64 bits stored as u64 for atomic operations
    total_reward_bits: AtomicU64,
}

impl Default for AtomicNodeStats {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicNodeStats {
    pub fn new() -> Self {
        Self {
            visits: AtomicU32::new(0),
            total_reward_bits: AtomicU64::new(0u64), // 0.0f64 as bits
        }
    }

    #[inline]
    pub fn visits(&self) -> u32 {
        self.visits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_reward(&self) -> f64 {
        f64::from_bits(self.total_reward_bits.load(Ordering::Relaxed))
    }

    /// Apply virtual loss: increment visits without adding reward.
    /// This discourages other threads from selecting this path.
    #[inline]
    pub fn apply_virtual_loss(&self, amount: u32) {
        self.visits.fetch_add(amount, Ordering::Relaxed);
    }

    /// Remove virtual loss and add actual result.
    /// `virtual_loss` is the amount previously applied.
    /// `reward` is the actual simulation result.
    #[inline]
    pub fn backpropagate(&self, virtual_loss: u32, reward: f64) {
        // Remove virtual loss visits and add 1 real visit
        // Net change: +1 - virtual_loss visits
        if virtual_loss > 1 {
            self.visits.fetch_sub(virtual_loss - 1, Ordering::Relaxed);
        } else if virtual_loss == 0 {
            self.visits.fetch_add(1, Ordering::Relaxed);
        }
        // virtual_loss == 1 means no change needed for visits

        // Add reward using CAS loop
        loop {
            let old_bits = self.total_reward_bits.load(Ordering::Relaxed);
            let old_reward = f64::from_bits(old_bits);
            let new_reward = old_reward + reward;
            let new_bits = new_reward.to_bits();

            if self
                .total_reward_bits
                .compare_exchange_weak(old_bits, new_bits, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
    }

    /// Get average reward (win rate)
    pub fn average_reward(&self) -> Option<f64> {
        let v = self.visits();
        if v == 0 {
            None
        } else {
            Some(self.total_reward() / v as f64)
        }
    }

    /// Wilson score upper bound for confidence interval
    pub fn wilson_upper_bound(&self, z: f64) -> f64 {
        let n = self.visits() as f64;
        if n == 0.0 {
            return 1.0;
        }
        let p = self.total_reward() / n;
        let z2 = z * z;

        let denominator = 1.0 + z2 / n;
        let center = p + z2 / (2.0 * n);
        let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();

        (center + spread) / denominator
    }

    /// Check if this move is statistically hopeless
    pub fn is_hopeless(&self, threshold: f64, z: f64, min_visits: u32) -> bool {
        if self.visits() < min_visits {
            return false;
        }
        self.wilson_upper_bound(z) < threshold
    }
}

// =============================================================================
// Shared Tree Node
// =============================================================================

/// A node in the shared MCTS tree.
/// Uses RwLock for the children map since we need to insert new moves.
pub struct SharedTreeNode {
    visits: AtomicU32,
    children: RwLock<FxHashMap<BalatroMove, Arc<AtomicNodeStats>>>,
}

impl SharedTreeNode {
    pub fn new() -> Self {
        Self {
            visits: AtomicU32::new(0),
            children: RwLock::new(FxHashMap::default()),
        }
    }

    #[inline]
    pub fn visits(&self) -> u32 {
        self.visits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn increment_visits(&self) {
        self.visits.fetch_add(1, Ordering::Relaxed);
    }

    /// Get or create stats for a move. Returns the stats Arc.
    pub fn get_or_create_stats(&self, mv: BalatroMove) -> Arc<AtomicNodeStats> {
        // Fast path: check if already exists
        {
            let children = self.children.read();
            if let Some(stats) = children.get(&mv) {
                return Arc::clone(stats);
            }
        }

        // Slow path: need to insert
        let mut children = self.children.write();
        // Double-check after acquiring write lock
        if let Some(stats) = children.get(&mv) {
            return Arc::clone(stats);
        }

        let stats = Arc::new(AtomicNodeStats::new());
        children.insert(mv, Arc::clone(&stats));
        stats
    }

    /// Get stats for a move if it exists
    pub fn get_stats(&self, mv: &BalatroMove) -> Option<Arc<AtomicNodeStats>> {
        self.children.read().get(mv).map(Arc::clone)
    }

    /// Get a snapshot of all children stats
    pub fn children_snapshot(&self) -> Vec<(BalatroMove, u32, f64)> {
        self.children
            .read()
            .iter()
            .map(|(mv, stats)| (*mv, stats.visits(), stats.total_reward()))
            .collect()
    }
}

impl Default for SharedTreeNode {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Shared Tree
// =============================================================================

/// A thread-safe MCTS tree using DashMap for concurrent access.
pub struct SharedTree {
    nodes: DashMap<BalatroState, Arc<SharedTreeNode>>,
}

impl SharedTree {
    pub fn new() -> Self {
        Self {
            nodes: DashMap::new(),
        }
    }

    /// Get or create a node for the given state
    pub fn get_or_create_node(&self, state: &BalatroState) -> Arc<SharedTreeNode> {
        // Use entry API for atomic get-or-insert
        self.nodes
            .entry(state.clone())
            .or_insert_with(|| Arc::new(SharedTreeNode::new()))
            .clone()
    }

    /// Get a node if it exists
    pub fn get_node(&self, state: &BalatroState) -> Option<Arc<SharedTreeNode>> {
        self.nodes.get(state).map(|r| Arc::clone(&r))
    }

    /// Number of nodes in the tree
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Clear the tree
    pub fn clear(&mut self) {
        self.nodes.clear();
    }
}

impl Default for SharedTree {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Configuration
// =============================================================================

/// Configuration for hopeless branch pruning
#[derive(Clone, Copy)]
pub struct HopelessConfig {
    pub threshold: f64,
    pub z_score: f64,
    pub min_visits: u32,
}

impl Default for HopelessConfig {
    fn default() -> Self {
        Self {
            threshold: 0.01,
            z_score: 1.96,
            min_visits: 10,
        }
    }
}

impl HopelessConfig {
    pub fn new(threshold: f64, confidence: f64, min_visits: u32) -> Self {
        let z_score = Self::confidence_to_z(confidence);
        Self {
            threshold,
            z_score,
            min_visits,
        }
    }

    fn confidence_to_z(confidence: f64) -> f64 {
        let p = (1.0 + confidence) / 2.0;
        if p >= 1.0 {
            return 4.0;
        }
        if p <= 0.5 {
            return 0.0;
        }

        let t = (-2.0 * (1.0 - p).ln()).sqrt();
        let c0 = 2.515517;
        let c1 = 0.802853;
        let c2 = 0.010328;
        let d1 = 1.432788;
        let d2 = 0.189269;
        let d3 = 0.001308;

        t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)
    }

    pub fn disabled() -> Self {
        Self {
            threshold: 0.0,
            z_score: 0.0,
            min_visits: u32::MAX,
        }
    }
}

/// Configuration for the shared tree MCTS
#[derive(Clone, Copy)]
pub struct SharedMctsConfig {
    pub exploration_constant: f64,
    pub virtual_loss: u32,
    pub hopeless_config: HopelessConfig,
}

impl Default for SharedMctsConfig {
    fn default() -> Self {
        Self {
            exploration_constant: 1.41,
            virtual_loss: 3,
            hopeless_config: HopelessConfig::default(),
        }
    }
}

impl SharedMctsConfig {
    pub fn new(exploration_constant: f64) -> Self {
        Self {
            exploration_constant,
            ..Default::default()
        }
    }

    pub fn with_virtual_loss(mut self, virtual_loss: u32) -> Self {
        self.virtual_loss = virtual_loss;
        self
    }

    pub fn with_hopeless_config(mut self, config: HopelessConfig) -> Self {
        self.hopeless_config = config;
        self
    }
}

// =============================================================================
// Search Statistics
// =============================================================================

#[derive(Default, Clone)]
pub struct SearchStats {
    pub total_simulations: u64,
    pub tree_nodes: usize,
    pub elapsed: Duration,
}

impl SearchStats {
    pub fn simulations_per_second(&self) -> f64 {
        if self.elapsed.as_secs_f64() > 0.0 {
            self.total_simulations as f64 / self.elapsed.as_secs_f64()
        } else {
            0.0
        }
    }
}

// =============================================================================
// Search Limit
// =============================================================================

enum SearchLimit {
    Simulations(usize),
    Time(Duration),
}

// =============================================================================
// Shared Tree MCTS
// =============================================================================

/// Monte Carlo Tree Search with shared tree and virtual loss.
///
/// All threads share a single tree, using virtual loss to encourage
/// exploration diversity. This provides better information sharing
/// than root parallelism while maintaining good parallel efficiency.
pub struct SharedTreeMcts {
    config: SharedMctsConfig,
    tree: SharedTree,
    last_search_stats: SearchStats,
    verbose: bool,
}

impl SharedTreeMcts {
    pub fn new(exploration_constant: f64) -> Self {
        Self::with_config(SharedMctsConfig::new(exploration_constant))
    }

    pub fn with_config(config: SharedMctsConfig) -> Self {
        Self {
            config,
            tree: SharedTree::new(),
            last_search_stats: SearchStats::default(),
            verbose: false,
        }
    }

    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    pub fn last_search_stats(&self) -> &SearchStats {
        &self.last_search_stats
    }

    /// Clear the tree (useful between games or for memory management)
    pub fn clear_tree(&mut self) {
        self.tree.clear();
    }

    /// Run MCTS for a fixed number of simulations
    pub fn best_move(&mut self, state: &BalatroState, num_simulations: usize) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations))
    }

    /// Run MCTS for a fixed duration
    pub fn best_move_timed(&mut self, state: &BalatroState, max_duration: Duration) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Time(max_duration))
    }

    fn best_move_impl(&mut self, state: &BalatroState, limit: SearchLimit) -> BalatroMove {
        // Check for immediate winning move
        if let Some(best_move) = state.try_enumerate_best_move() {
            if self.verbose {
                eprintln!("[SharedMCTS] Immediate win found, skipping search");
            }
            return best_move;
        }

        let start = Instant::now();
        let num_threads = rayon::current_num_threads();

        // Create thread-safe reference to tree and config
        let tree = &self.tree;
        let config = self.config;

        let total_sims = AtomicU64::new(0);

        match limit {
            SearchLimit::Simulations(num_simulations) => {
                let sims_per_thread = num_simulations / num_threads;
                let remainder = num_simulations % num_threads;

                (0..num_threads).into_par_iter().for_each(|i| {
                    let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                    let mut rng = WyRand::new(rand::rng().next_u64());

                    for _ in 0..sims {
                        Self::run_simulation(tree, state, &config, &mut rng);
                    }
                    total_sims.fetch_add(sims as u64, Ordering::Relaxed);
                });
            }
            SearchLimit::Time(duration) => {
                (0..num_threads).into_par_iter().for_each(|_| {
                    let mut rng = WyRand::new(rand::rng().next_u64());
                    let mut local_count = 0u64;

                    while start.elapsed() < duration {
                        Self::run_simulation(tree, state, &config, &mut rng);
                        local_count += 1;
                    }
                    total_sims.fetch_add(local_count, Ordering::Relaxed);
                });
            }
        }

        let elapsed = start.elapsed();
        let total_simulations = total_sims.load(Ordering::Relaxed);

        self.last_search_stats = SearchStats {
            total_simulations,
            tree_nodes: tree.len(),
            elapsed,
        };

        if self.verbose {
            eprintln!(
                "[SharedMCTS] Search complete: {} simulations in {:.2}s ({:.0} sims/sec)",
                total_simulations,
                elapsed.as_secs_f64(),
                self.last_search_stats.simulations_per_second()
            );
            eprintln!(
                "[SharedMCTS] Tree stats: {} nodes (shared across {} threads)",
                tree.len(),
                num_threads
            );
        }

        // Select best move from root
        self.select_best_move(state)
    }

    /// Run a single MCTS simulation with virtual loss
    fn run_simulation(
        tree: &SharedTree,
        state: &BalatroState,
        config: &SharedMctsConfig,
        rng: &mut WyRand,
    ) -> f64 {
        // Path stores (state, move, stats) for backpropagation
        let mut path: Vec<(BalatroState, Arc<AtomicNodeStats>)> = Vec::with_capacity(32);

        let reward = Self::simulate_with_path(tree, state.clone(), config, rng, &mut path);

        // Backpropagate: remove virtual loss and add real result
        for (_state, stats) in path {
            stats.backpropagate(config.virtual_loss, reward);
        }

        reward
    }

    /// Recursive simulation that builds the path for backpropagation
    fn simulate_with_path(
        tree: &SharedTree,
        state: BalatroState,
        config: &SharedMctsConfig,
        rng: &mut WyRand,
        path: &mut Vec<(BalatroState, Arc<AtomicNodeStats>)>,
    ) -> f64 {
        // Terminal check
        match state.outcome() {
            Outcome::Win | Outcome::Loss => return state.terminal_reward(),
            Outcome::Undecided => {}
        }

        let node = tree.get_or_create_node(&state);
        node.increment_visits();

        // Select move using UCB1 with virtual loss
        let selected_move = Self::select_move(&node, &state, config);

        // Get or create stats for selected move
        let stats = node.get_or_create_stats(selected_move);

        // Apply virtual loss before recursing
        stats.apply_virtual_loss(config.virtual_loss);

        // Add to path for backpropagation
        path.push((state.clone(), Arc::clone(&stats)));

        // Recurse
        let next_state = state.apply_move(selected_move, rng);
        Self::simulate_with_path(tree, next_state, config, rng, path)
    }

    /// Select a move using UCB1, considering virtual loss and hopeless pruning
    fn select_move(
        node: &SharedTreeNode,
        state: &BalatroState,
        config: &SharedMctsConfig,
    ) -> BalatroMove {
        let total_visits = node.visits() as f64;
        let ln_total = if total_visits > 0.0 {
            total_visits.ln()
        } else {
            0.0
        };
        let c = config.exploration_constant;
        let hopeless_cfg = &config.hopeless_config;

        let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
        let mut best_non_hopeless: Option<(BalatroMove, OrderedFloat<f64>)> = None;

        for m in state.legal_moves() {
            let stats = node.get_stats(&m);

            let score = match &stats {
                None => OrderedFloat(f64::INFINITY),
                Some(s) => {
                    let visits = s.visits() as f64;
                    if visits == 0.0 {
                        OrderedFloat(f64::INFINITY)
                    } else {
                        let avg_reward = s.total_reward() / visits;
                        let exploration_bonus = c * (ln_total / visits).sqrt();
                        OrderedFloat(avg_reward + exploration_bonus)
                    }
                }
            };

            // Track best overall move
            if best_move.map_or(true, |(_, best_score)| score > best_score) {
                best_move = Some((m, score));
            }

            // Track best non-hopeless move
            let is_hopeless = stats.as_ref().map_or(false, |s| {
                s.is_hopeless(hopeless_cfg.threshold, hopeless_cfg.z_score, hopeless_cfg.min_visits)
            });

            if !is_hopeless && best_non_hopeless.map_or(true, |(_, best_score)| score > best_score) {
                best_non_hopeless = Some((m, score));
            }
        }

        // Prefer non-hopeless moves, fall back to best overall
        best_non_hopeless
            .or(best_move)
            .map(|(m, _)| m)
            .expect("legal_moves should not be empty for undecided state")
    }

    /// Select the best move from the root based on visit counts
    fn select_best_move(&self, state: &BalatroState) -> BalatroMove {
        let node = self
            .tree
            .get_node(state)
            .expect("root node should exist after search");

        let children = node.children_snapshot();

        let best = children
            .iter()
            .max_by_key(|(_, visits, _)| *visits)
            .map(|(mv, _, _)| *mv)
            .expect("root should have children after search");

        if self.verbose {
            if let Some((_, visits, total_reward)) =
                children.iter().find(|(mv, _, _)| *mv == best)
            {
                let avg = if *visits > 0 {
                    total_reward / *visits as f64
                } else {
                    0.0
                };
                eprintln!(
                    "[SharedMCTS] Best move has {} visits, {:.2}% win rate",
                    visits,
                    avg * 100.0
                );
            }
        }

        best
    }

    /// Get estimated value for a move (for analysis)
    pub fn estimated_value(&self, state: &BalatroState, mv: &BalatroMove) -> Option<f64> {
        self.tree
            .get_node(state)
            .and_then(|node| node.get_stats(mv))
            .and_then(|stats| stats.average_reward())
    }

    /// Get total visits at root
    pub fn total_visits(&self, state: &BalatroState) -> u32 {
        self.tree
            .get_node(state)
            .map(|node| node.visits())
            .unwrap_or(0)
    }

    /// Get top N moves by visit count
    pub fn top_moves(&self, state: &BalatroState, n: usize) -> Vec<(BalatroMove, f64, u32)> {
        let Some(node) = self.tree.get_node(state) else {
            return Vec::new();
        };

        let mut moves: Vec<_> = node
            .children_snapshot()
            .into_iter()
            .filter(|(_, visits, _)| *visits > 0)
            .map(|(mv, visits, total_reward)| {
                let win_rate = total_reward / visits as f64;
                (mv, win_rate, visits)
            })
            .collect();

        moves.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        moves.truncate(n);
        moves
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::low_level::CardSet;
    use std::thread;

    fn make_card(suit: Suit, rank: Rank) -> Card {
        Card::new(suit, rank)
    }

    fn cs(cards: &[(Suit, Rank)]) -> CardSet {
        let mut set = CardSet::empty();
        for &(s, r) in cards {
            set = set.insert(make_card(s, r));
        }
        set
    }

    // -------------------------------------------------------------------------
    // AtomicNodeStats tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_atomic_stats_initial_state() {
        let stats = AtomicNodeStats::new();
        assert_eq!(stats.visits(), 0);
        assert_eq!(stats.total_reward(), 0.0);
        assert_eq!(stats.average_reward(), None);
    }

    #[test]
    fn test_atomic_stats_virtual_loss() {
        let stats = AtomicNodeStats::new();

        // Apply virtual loss
        stats.apply_virtual_loss(3);
        assert_eq!(stats.visits(), 3);
        assert_eq!(stats.total_reward(), 0.0);

        // Backpropagate with reward
        stats.backpropagate(3, 1.0);
        assert_eq!(stats.visits(), 1); // 3 - 3 + 1 = 1
        assert_eq!(stats.total_reward(), 1.0);
    }

    #[test]
    fn test_atomic_stats_multiple_backpropagations() {
        let stats = AtomicNodeStats::new();

        // Simulate multiple visits
        for _ in 0..10 {
            stats.apply_virtual_loss(1);
            stats.backpropagate(1, 0.5);
        }

        assert_eq!(stats.visits(), 10);
        assert!((stats.total_reward() - 5.0).abs() < 0.001);
        assert!((stats.average_reward().unwrap() - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_atomic_stats_concurrent_access() {
        let stats = Arc::new(AtomicNodeStats::new());
        let num_threads = 8;
        let ops_per_thread = 1000;

        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                let stats = Arc::clone(&stats);
                thread::spawn(move || {
                    for _ in 0..ops_per_thread {
                        stats.apply_virtual_loss(1);
                        stats.backpropagate(1, 1.0);
                    }
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }

        let expected_visits = num_threads * ops_per_thread;
        assert_eq!(stats.visits(), expected_visits as u32);
        assert!((stats.total_reward() - expected_visits as f64).abs() < 0.001);
    }

    #[test]
    fn test_atomic_stats_wilson_bound() {
        let stats = AtomicNodeStats::new();

        // No visits should return 1.0
        assert_eq!(stats.wilson_upper_bound(1.96), 1.0);

        // Add visits with 0% win rate
        for _ in 0..100 {
            stats.apply_virtual_loss(1);
            stats.backpropagate(1, 0.0);
        }
        let upper = stats.wilson_upper_bound(1.96);
        assert!(upper < 0.05, "0% win rate upper bound should be low: {}", upper);
    }

    #[test]
    fn test_atomic_stats_hopeless_detection() {
        let stats = AtomicNodeStats::new();

        // Add many losses
        for _ in 0..100 {
            stats.apply_virtual_loss(1);
            stats.backpropagate(1, 0.0);
        }

        assert!(stats.is_hopeless(0.05, 1.96, 10));
        assert!(!stats.is_hopeless(0.05, 1.96, 200)); // Not enough visits
        assert!(!stats.is_hopeless(0.0, 1.96, 10)); // Disabled
    }

    // -------------------------------------------------------------------------
    // SharedTreeNode tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_shared_tree_node_basic() {
        let node = SharedTreeNode::new();
        assert_eq!(node.visits(), 0);

        node.increment_visits();
        assert_eq!(node.visits(), 1);
    }

    #[test]
    fn test_shared_tree_node_get_or_create() {
        use Rank::*;
        use Suit::*;

        let node = SharedTreeNode::new();
        let mv = BalatroMove::Play(cs(&[(Spades, Ace)]));

        let stats1 = node.get_or_create_stats(mv);
        let stats2 = node.get_or_create_stats(mv);

        // Should return the same Arc
        assert!(Arc::ptr_eq(&stats1, &stats2));
    }

    #[test]
    fn test_shared_tree_node_concurrent_creation() {
        use Rank::*;
        use Suit::*;

        let node = Arc::new(SharedTreeNode::new());
        let mv = BalatroMove::Play(cs(&[(Hearts, King)]));
        let num_threads = 8;

        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                let node = Arc::clone(&node);
                thread::spawn(move || node.get_or_create_stats(mv))
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        // All threads should get the same stats
        for i in 1..results.len() {
            assert!(Arc::ptr_eq(&results[0], &results[i]));
        }
    }

    // -------------------------------------------------------------------------
    // SharedTree tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_shared_tree_basic() {
        use Rank::*;
        use Suit::*;

        let tree = SharedTree::new();
        assert!(tree.is_empty());

        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let node1 = tree.get_or_create_node(&state);
        assert_eq!(tree.len(), 1);

        let node2 = tree.get_or_create_node(&state);
        assert!(Arc::ptr_eq(&node1, &node2));
    }

    #[test]
    fn test_shared_tree_concurrent_access() {
        use Rank::*;
        use Suit::*;

        let tree = Arc::new(SharedTree::new());
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let num_threads = 8;

        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                let tree = Arc::clone(&tree);
                let state = state.clone();
                thread::spawn(move || tree.get_or_create_node(&state))
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        // All threads should get the same node
        for i in 1..results.len() {
            assert!(Arc::ptr_eq(&results[0], &results[i]));
        }

        // Tree should have exactly one node
        assert_eq!(tree.len(), 1);
    }

    // -------------------------------------------------------------------------
    // SharedTreeMcts integration tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_shared_mcts_finds_winning_move() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Two),
            (Diamonds, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);

        // Pair of aces = 64 points
        let state = BalatroState::new(64, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let best_move = mcts.best_move(&state, 100);

        match best_move {
            BalatroMove::Play(played) => {
                assert!(played.iter().any(|c| c.rank() == Ace));
            }
            BalatroMove::Discard(_) => {
                panic!("Should not discard when a winning play exists");
            }
        }
    }

    #[test]
    fn test_shared_mcts_immediate_win_shortcut() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);

        // High card ace = 16 points
        let state = BalatroState::new(16, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let best_move = mcts.best_move(&state, 1000);

        assert!(matches!(best_move, BalatroMove::Play(_)));
        // Should return without searching, so tree should be empty or minimal
    }

    #[test]
    fn test_shared_mcts_statistics_collected() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Five),
            (Hearts, Six),
            (Clubs, Seven),
            (Diamonds, Eight),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let _ = mcts.best_move(&state, 500);

        let stats = mcts.last_search_stats();
        assert!(stats.total_simulations >= 500);
        assert!(stats.tree_nodes > 0);
        assert!(stats.elapsed.as_nanos() > 0);
    }

    #[test]
    fn test_shared_mcts_top_moves_sorted() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Two),
            (Hearts, Three),
            (Clubs, Four),
            (Diamonds, Five),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let _ = mcts.best_move(&state, 500);

        let top = mcts.top_moves(&state, 5);
        for i in 1..top.len() {
            assert!(top[i - 1].2 >= top[i].2, "Should be sorted by visits");
        }
    }

    #[test]
    fn test_shared_mcts_explores_multiple_moves() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(200, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let _ = mcts.best_move(&state, 200);

        let top = mcts.top_moves(&state, 10);
        assert!(
            top.len() > 1,
            "UCB1 should explore multiple moves, found {}",
            top.len()
        );
    }

    #[test]
    fn test_shared_mcts_timed_search() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Five),
            (Hearts, Six),
            (Clubs, Seven),
            (Diamonds, Eight),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);
        let _ = mcts.best_move_timed(&state, Duration::from_millis(100));

        let stats = mcts.last_search_stats();
        assert!(stats.total_simulations > 0);
        assert!(stats.elapsed >= Duration::from_millis(100));
    }

    #[test]
    fn test_shared_mcts_virtual_loss_config() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        // Test with different virtual loss values
        for vl in [1, 3, 5] {
            let config = SharedMctsConfig::new(1.41).with_virtual_loss(vl);
            let mut mcts = SharedTreeMcts::with_config(config);
            let best_move = mcts.best_move(&state, 100);

            // Should still find a valid move
            assert!(matches!(best_move, BalatroMove::Play(_) | BalatroMove::Discard(_)));
        }
    }

    #[test]
    fn test_shared_mcts_with_hopeless_pruning() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Two),
            (Hearts, Three),
            (Clubs, Four),
            (Diamonds, Five),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(500, 0, 3, 4, hand, deck);

        let hopeless_config = HopelessConfig::new(0.01, 0.95, 5);
        let config = SharedMctsConfig::new(1.41).with_hopeless_config(hopeless_config);
        let mut mcts = SharedTreeMcts::with_config(config);
        let _ = mcts.best_move(&state, 1000);

        let stats = mcts.last_search_stats();
        assert!(stats.total_simulations >= 1000);
    }

    #[test]
    fn test_shared_mcts_tree_reuse() {
        use Rank::*;
        use Suit::*;

        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);

        let mut mcts = SharedTreeMcts::new(1.41);

        // First search
        let _ = mcts.best_move(&state, 100);
        let nodes_after_first = mcts.last_search_stats().tree_nodes;

        // Second search on same state should reuse tree
        let _ = mcts.best_move(&state, 100);
        let nodes_after_second = mcts.last_search_stats().tree_nodes;

        // Tree might grow but should benefit from previous search
        assert!(nodes_after_second >= nodes_after_first);
    }

    #[test]
    fn test_config_builder() {
        let config = SharedMctsConfig::new(2.0)
            .with_virtual_loss(5)
            .with_hopeless_config(HopelessConfig::disabled());

        assert_eq!(config.exploration_constant, 2.0);
        assert_eq!(config.virtual_loss, 5);
        assert_eq!(config.hopeless_config.min_visits, u32::MAX);
    }

    #[test]
    fn test_hopeless_config_z_scores() {
        let config_90 = HopelessConfig::new(0.01, 0.90, 10);
        assert!(
            config_90.z_score > 1.2 && config_90.z_score < 1.8,
            "90% should be ~1.645: {}",
            config_90.z_score
        );

        let config_95 = HopelessConfig::new(0.01, 0.95, 10);
        assert!(
            config_95.z_score > 1.8 && config_95.z_score < 2.1,
            "95% should be ~1.96: {}",
            config_95.z_score
        );

        let config_99 = HopelessConfig::new(0.01, 0.99, 10);
        assert!(
            config_99.z_score > 2.3 && config_99.z_score < 2.7,
            "99% should be ~2.576: {}",
            config_99.z_score
        );
    }
}

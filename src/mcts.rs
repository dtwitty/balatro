use crate::game::{BalatroMove, BalatroState, Outcome};
use crate::low_level::CardSet;
use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wyrand::WyRand;

/// Derive `num_workers` independent seeds from a single master seed. Using a
/// dedicated WyRand here means the worker seeds are fully determined by
/// `master_seed`, so a `--seed` on the CLI makes the full search reproducible.
fn derive_worker_seeds(master_seed: u64, num_workers: usize) -> Vec<u64> {
    let mut rng = WyRand::new(master_seed);
    (0..num_workers).map(|_| rng.next_u64()).collect()
}

/// The statistics we keep per node
#[derive(Clone, Copy, Default)]
struct NodeStats {
    visits: u32,
    total_reward: f64,
}

impl NodeStats {
    /// Compute the Wilson score upper bound for the win rate.
    /// Returns the upper bound of the confidence interval.
    /// `z` is the z-score for desired confidence (e.g., 1.96 for 95%).
    fn wilson_upper_bound(&self, z: f64) -> f64 {
        if self.visits == 0 {
            return 1.0; // No data, assume could be winning
        }
        let n = self.visits as f64;
        let p = self.total_reward / n;
        let z2 = z * z;
        
        // Wilson score interval upper bound:
        // (p + z²/(2n) + z * sqrt(p*(1-p)/n + z²/(4n²))) / (1 + z²/n)
        let denominator = 1.0 + z2 / n;
        let center = p + z2 / (2.0 * n);
        let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
        
        (center + spread) / denominator
    }
    
    /// Check if this move is "hopeless" - win rate upper bound is below threshold.
    /// `#[inline(never)]` so its cost shows up as its own frame in profiles;
    /// otherwise it folds into `Worker::simulate`. One call per child per
    /// visit, so the call-overhead cost is non-zero but small.
    #[inline(never)]
    fn is_hopeless(&self, threshold: f64, z: f64, min_visits: u32) -> bool {
        if self.visits < min_visits {
            return false; // Not enough data to conclude hopelessness
        }
        self.wilson_upper_bound(z) < threshold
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

/// Statistics collected during search for debugging/profiling
#[derive(Default)]
pub struct SearchStats {
    pub total_simulations: u64,
    pub tree_nodes: usize,
    pub tree_hits: u64,
    pub pruned_moves: u64,
    pub instant_wins: u64,
    pub instant_losses: u64,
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

/// Configuration for hopeless branch pruning
#[derive(Clone, Copy)]
pub struct HopelessConfig {
    /// Win rate threshold - branches with upper bound below this are pruned
    pub threshold: f64,
    /// Z-score for confidence interval (1.96 = 95%, 1.645 = 90%, 2.576 = 99%)
    pub z_score: f64,
    /// Minimum visits before considering a branch hopeless
    pub min_visits: u32,
}

impl Default for HopelessConfig {
    fn default() -> Self {
        Self {
            threshold: 0.01, // 1% win rate threshold
            z_score: 1.96,   // 95% confidence
            min_visits: 10,  // Need at least 10 visits
        }
    }
}

impl HopelessConfig {
    pub fn new(threshold: f64, confidence: f64, min_visits: u32) -> Self {
        // Convert confidence level to z-score
        // Common values: 0.90 -> 1.645, 0.95 -> 1.96, 0.99 -> 2.576
        let z_score = Self::confidence_to_z(confidence);
        Self {
            threshold,
            z_score,
            min_visits,
        }
    }
    
    fn confidence_to_z(confidence: f64) -> f64 {
        // Approximate inverse normal CDF for common confidence levels
        // Using rational approximation for the upper tail
        let p = (1.0 + confidence) / 2.0; // Convert to one-sided
        if p >= 1.0 {
            return 4.0; // Cap at ~99.997% confidence
        }
        if p <= 0.5 {
            return 0.0;
        }
        
        // Abramowitz and Stegun approximation
        let t = (-2.0 * (1.0 - p).ln()).sqrt();
        let c0 = 2.515517;
        let c1 = 0.802853;
        let c2 = 0.010328;
        let d1 = 1.432788;
        let d2 = 0.189269;
        let d3 = 0.001308;
        
        t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)
    }
    
    /// Disabled hopeless pruning. Exercised by unit tests; kept as part of
    /// the public configuration surface for callers that want pure UCB1.
    #[allow(dead_code)]
    pub fn disabled() -> Self {
        Self {
            threshold: 0.0,
            z_score: 0.0,
            min_visits: u32::MAX,
        }
    }
}

/// Worker that builds its own independent tree
struct Worker {
    tree: FxHashMap<BalatroState, TreeNode>,
    exploration_constant: f64,
    hopeless_config: HopelessConfig,
    rng: WyRand,
    simulations: u64,
    tree_hits: u64,
    pruned_moves: u64,
    instant_wins: u64,
    instant_losses: u64,
}

/// UCB1 score for a child: `avg_reward + c * sqrt(ln(N) / n)`. Unvisited
/// children get `+infinity` so they're prioritized.
///
/// `#[inline(never)]` is a diagnostic hint — folded into `Worker::simulate`
/// otherwise. Called once per child per visit (branching factor × node
/// count × sims = a lot of calls), so the call-overhead cost is the
/// thing to watch when interpreting the profile delta.
#[inline(never)]
fn ucb_score(stats: Option<&NodeStats>, ln_total: f64, c: f64) -> OrderedFloat<f64> {
    match stats {
        None => OrderedFloat(f64::INFINITY),
        Some(s) if s.visits == 0 => OrderedFloat(f64::INFINITY),
        Some(s) => {
            let visits = s.visits as f64;
            let avg_reward = s.total_reward / visits;
            let exploration_bonus = c * (ln_total / visits).sqrt();
            OrderedFloat(avg_reward + exploration_bonus)
        }
    }
}

impl Worker {
    fn new(exploration_constant: f64, hopeless_config: HopelessConfig, seed: u64) -> Self {
        Self {
            // Pre-allocate for typical tree sizes to reduce rehashing
            tree: FxHashMap::with_capacity_and_hasher(4096, Default::default()),
            exploration_constant,
            hopeless_config,
            rng: WyRand::new(seed),
            simulations: 0,
            tree_hits: 0,
            pruned_moves: 0,
            instant_wins: 0,
            instant_losses: 0,
        }
    }

    fn run_simulation(&mut self, state: BalatroState) -> f64 {
        self.simulations += 1;
        // Generate a fresh seed from self.rng so each simulation gets different randomness
        let seed = self.rng.rand();
        let mut sim_rng = WyRand::new(seed);
        self.simulate(state, &mut sim_rng)
    }

    fn simulate(&mut self, state: BalatroState, rng: &mut WyRand) -> f64 {
        match state.outcome() {
            Outcome::Win | Outcome::Loss => return state.terminal_reward(),
            Outcome::Undecided => {}
        }

        // Terminal-step short-circuit: when this is the last hand and we can't
        // discard, the round outcome is a deterministic function of which Play
        // we pick. Decide it inline against `hand.hands()` and skip the tree
        // entry, `legal_moves` Vec allocation, and UCB scoring entirely.
        if state.hands_left == 1 && state.discards_left == 0 {
            let score_needed = state.target_score - state.score;
            for hand in state.hand.hands() {
                if crate::game::score_hand(hand) >= score_needed {
                    self.instant_wins += 1;
                    return 1.0;
                }
            }
            self.instant_losses += 1;
            return 0.0;
        }

        // Use entry API to avoid double lookup (contains_key + entry)
        let (hopeless_count, selected_move) = {
            use std::collections::hash_map::Entry;
            let entry = self.tree.entry(state);
            let is_new_node = matches!(&entry, Entry::Vacant(_));
            if !is_new_node {
                self.tree_hits += 1;
            }

            let node = entry.or_insert_with(TreeNode::new);
            node.visits += 1;

            // Precompute score needed for winning move check
            let score_needed = state.target_score.saturating_sub(state.score);
            // 028: skip score_hand calls on hands too small to possibly win.
            let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);

            if is_new_node {
                // Fast path (027): bypass legal_moves entirely. The
                // first-visit always selects Play(first_hand) — the
                // strict-> UCB tiebreak picks the first yielded move
                // when all children are unvisited, and that's
                // Play(first_hand). Discards yield no instant-wins, so
                // legal_moves' Play/Discard interleaving is pure
                // overhead here. Iterate hand.hands() directly.
                let mut first_hand: Option<CardSet> = None;
                for hand in state.hand.hands() {
                    if hand.0.count_ones() >= min_winning_size
                        && crate::game::score_hand(hand) >= score_needed
                    {
                        self.instant_wins += 1;
                        return 1.0;
                    }
                    if first_hand.is_none() {
                        first_hand = Some(hand);
                    }
                }
                let h = first_hand.expect("undecided state has legal moves");
                (0u64, BalatroMove::Play(h))
            } else {
                let total_visits = node.visits as f64;
                let ln_total = total_visits.ln();
                let c = self.exploration_constant;
                let hopeless_cfg = self.hopeless_config;

                // Collect moves with their UCB scores, filtering hopeless ones
                let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
                let mut best_non_hopeless: Option<(BalatroMove, OrderedFloat<f64>)> = None;
                let mut hopeless_count = 0u64;

                for m in state.legal_moves() {
                    // Check for winning move inline - take it immediately
                    if let BalatroMove::Play(hand) = m {
                        if hand.0.count_ones() >= min_winning_size
                            && crate::game::score_hand(hand) >= score_needed
                        {
                            self.instant_wins += 1;
                            return 1.0; // Winning move found, return win reward
                        }
                    }

                    let stats = node.children.get(&m);
                    let score = ucb_score(stats, ln_total, c);

                    // Track best overall move
                    if best_move.map_or(true, |(_, best_score)| score > best_score) {
                        best_move = Some((m, score));
                    }

                    // Track best non-hopeless move
                    let is_hopeless = stats.map_or(false, |s| {
                        s.is_hopeless(hopeless_cfg.threshold, hopeless_cfg.z_score, hopeless_cfg.min_visits)
                    });

                    if is_hopeless {
                        hopeless_count += 1;
                    } else if best_non_hopeless.map_or(true, |(_, best_score)| score > best_score) {
                        best_non_hopeless = Some((m, score));
                    }
                }

                let m = best_non_hopeless
                    .or(best_move)
                    .map(|(m, _)| m)
                    .expect("legal_moves should not be empty for undecided state");
                (hopeless_count, m)
            }
        };

        self.pruned_moves += hopeless_count;
        let next_state = state.apply_move(selected_move, rng);
        let reward = self.simulate(next_state, rng);

        // Backpropagate
        let node = self.tree.get_mut(&state).expect("node must exist");
        let stats = node.children.entry(selected_move).or_default();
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
    hopeless_config: HopelessConfig,
    merged_stats: FxHashMap<BalatroMove, NodeStats>,
    last_search_stats: SearchStats,
    verbose: bool,
    /// If true, use single-threaded search (useful for profiling without Rayon overhead)
    single_threaded: bool,
}

impl MonteCarloTreeSearch {
    #[allow(dead_code)] // convenience constructor used by tests / downstream callers
    pub fn new(exploration_constant: f64) -> Self {
        Self::with_options(exploration_constant, HopelessConfig::default())
    }

    pub fn with_options(exploration_constant: f64, hopeless_config: HopelessConfig) -> Self {
        Self {
            exploration_constant,
            hopeless_config,
            merged_stats: FxHashMap::default(),
            last_search_stats: SearchStats::default(),
            verbose: false,
            single_threaded: false,
        }
    }
    
    /// Set hopeless pruning configuration
    #[allow(dead_code)] // public API for downstream callers / future tuning
    pub fn set_hopeless_config(&mut self, config: HopelessConfig) {
        self.hopeless_config = config;
    }

    /// Enable or disable verbose logging
    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    /// Enable or disable single-threaded mode (useful for profiling)
    pub fn set_single_threaded(&mut self, single_threaded: bool) {
        self.single_threaded = single_threaded;
    }

    /// Run MCTS starting from `state` for `num_simulations` using root parallelization.
    /// `seed` controls the worker RNGs: identical (state, num_simulations, seed) inputs
    /// produce identical decisions.
    pub fn best_move(&mut self, state: &BalatroState, num_simulations: usize, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations), seed)
    }

    /// Run MCTS starting from `state` for up to `max_duration` using root parallelization.
    /// `seed` controls the worker RNGs. Note that even with a fixed seed timed search
    /// is not reproducible because each worker stops based on wall-clock elapsed time.
    pub fn best_move_timed(&mut self, state: &BalatroState, max_duration: Duration, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Time(max_duration), seed)
    }

    /// Get statistics from the last search
    #[allow(dead_code)] // used by tests; public so callers can read telemetry
    pub fn last_search_stats(&self) -> &SearchStats {
        &self.last_search_stats
    }

    fn best_move_impl(&mut self, state: &BalatroState, limit: SearchLimit, seed: u64) -> BalatroMove {
        if let Some(best_move) = state.try_enumerate_best_move() {
            if self.verbose {
                eprintln!("[MCTS] Immediate win found, skipping search");
            }
            return best_move;
        }
        if let Some(loss_move) = state.try_enumerate_definitive_loss() {
            if self.verbose {
                eprintln!("[MCTS] Definitive loss at root, skipping search");
            }
            return loss_move;
        }

        let start = Instant::now();
        let num_threads = if self.single_threaded { 1 } else { rayon::current_num_threads() };
        let worker_seeds = derive_worker_seeds(seed, num_threads);

        // Atomic counter for progress reporting in timed mode
        let total_sims = Arc::new(AtomicU64::new(0));

        let workers: Vec<Worker> = match limit {
            SearchLimit::Simulations(num_simulations) => {
                let sims_per_thread = num_simulations / num_threads;
                let remainder = num_simulations % num_threads;

                if self.single_threaded {
                    worker_seeds
                        .into_iter()
                        .enumerate()
                        .map(|(i, seed)| {
                            let mut worker = Worker::new(self.exploration_constant, self.hopeless_config, seed);
                            let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                            for _ in 0..sims {
                                worker.run_simulation(state.clone());
                            }
                            worker
                        })
                        .collect()
                } else {
                    worker_seeds
                        .into_par_iter()
                        .enumerate()
                        .map(|(i, seed)| {
                            let mut worker = Worker::new(self.exploration_constant, self.hopeless_config, seed);
                            let sims = sims_per_thread + if i < remainder { 1 } else { 0 };
                            for _ in 0..sims {
                                worker.run_simulation(state.clone());
                            }
                            worker
                        })
                        .collect()
                }
            }
            SearchLimit::Time(duration) => {
                let total_sims = Arc::clone(&total_sims);

                if self.single_threaded {
                    worker_seeds
                        .into_iter()
                        .map(|seed| {
                            let mut worker = Worker::new(self.exploration_constant, self.hopeless_config, seed);
                            let mut local_count = 0u64;
                            while start.elapsed() < duration {
                                worker.run_simulation(state.clone());
                                local_count += 1;
                            }
                            total_sims.fetch_add(local_count, Ordering::Relaxed);
                            worker
                        })
                        .collect()
                } else {
                    worker_seeds
                        .into_par_iter()
                        .map(|seed| {
                            let mut worker = Worker::new(self.exploration_constant, self.hopeless_config, seed);
                            let mut local_count = 0u64;
                            while start.elapsed() < duration {
                                worker.run_simulation(state.clone());
                                local_count += 1;
                            }
                            total_sims.fetch_add(local_count, Ordering::Relaxed);
                            worker
                        })
                        .collect()
                }
            }
        };

        let elapsed = start.elapsed();

        self.last_search_stats = SearchStats {
            total_simulations: workers.iter().map(|w| w.simulations).sum(),
            tree_nodes: workers.iter().map(|w| w.tree.len()).sum(),
            tree_hits: workers.iter().map(|w| w.tree_hits).sum(),
            pruned_moves: workers.iter().map(|w| w.pruned_moves).sum(),
            instant_wins: workers.iter().map(|w| w.instant_wins).sum(),
            instant_losses: workers.iter().map(|w| w.instant_losses).sum(),
            elapsed,
        };

        if self.verbose {
            let s = &self.last_search_stats;
            eprintln!(
                "[MCTS] Search complete: {} simulations in {:.2}s ({:.0} sims/sec)",
                s.total_simulations,
                s.elapsed.as_secs_f64(),
                s.simulations_per_second()
            );
            eprintln!(
                "[MCTS] Tree stats: {} total nodes across {} workers, {} transposition hits",
                s.tree_nodes, num_threads, s.tree_hits
            );
            eprintln!(
                "[MCTS] Pruning stats: {} hopeless branches skipped, {} instant wins, {} instant losses",
                s.pruned_moves, s.instant_wins, s.instant_losses
            );
        }

        // Merge statistics from all workers at the root
        self.merged_stats.clear();
        for worker in &workers {
            if let Some(stats) = worker.get_root_stats(state) {
                for (mv, worker_stats) in stats {
                    let entry = self.merged_stats.entry(*mv).or_default();
                    entry.visits += worker_stats.visits;
                    entry.total_reward += worker_stats.total_reward;
                }
            }
        }

        // Pick the move with the most visits (more robust than highest average)
        let best = self
            .merged_stats
            .iter()
            .max_by_key(|(_, stats)| stats.visits)
            .map(|(mv, _)| *mv)
            .expect("merged_stats should not be empty");

        if self.verbose {
            if let Some(stats) = self.merged_stats.get(&best) {
                let avg = if stats.visits > 0 {
                    stats.total_reward / stats.visits as f64
                } else {
                    0.0
                };
                eprintln!(
                    "[MCTS] Best move has {} visits, {:.2}% win rate",
                    stats.visits,
                    avg * 100.0
                );
            }
        }

        best
    }

    #[allow(dead_code)] // public introspection helper used by external callers
    pub fn estimated_value(&self, mv: &BalatroMove) -> Option<f64> {
        self.merged_stats.get(mv).and_then(|stats| {
            if stats.visits == 0 {
                None
            } else {
                Some(stats.total_reward / stats.visits as f64)
            }
        })
    }

    #[allow(dead_code)] // public introspection helper used by external callers
    pub fn total_visits(&self) -> u32 {
        self.merged_stats.values().map(|s| s.visits).sum()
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
        // Sort by visits (primary) then win rate (secondary)
        moves.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        moves.truncate(n);
        moves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};
    use crate::low_level::CardSet;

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

    #[test]
    fn test_mcts_finds_winning_move() {
        use Rank::*;
        use Suit::*;

        // Create a state where playing a pair of aces wins immediately
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Two),
            (Diamonds, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);

        // Pair of aces = (10 + 11 + 11) * 2 = 64 points
        let state = BalatroState::new(64, 0, 3, 4, hand, deck);

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let best_move = mcts.best_move(&state, 100, 42);

        // Should find the winning move
        match best_move {
            BalatroMove::Play(played) => {
                // Should play at least the aces
                assert!(played.iter().any(|c| c.rank() == Ace));
            }
            BalatroMove::Discard(_) => {
                panic!("Should not discard when a winning play exists");
            }
        }
    }

    #[test]
    fn test_mcts_immediate_win_shortcut() {
        use Rank::*;
        use Suit::*;

        // State where any play wins
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);

        // High card ace = (5 + 11) * 1 = 16 points
        let state = BalatroState::new(16, 0, 3, 4, hand, deck);

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let best_move = mcts.best_move(&state, 1000, 42);

        // Should return immediately without searching
        assert!(matches!(best_move, BalatroMove::Play(_)));
    }

    #[test]
    fn test_mcts_prefers_higher_scoring_hands() {
        use Rank::*;
        use Suit::*;

        // Hand with options: pair vs high card
        let hand = cs(&[
            (Spades, King),
            (Hearts, King),
            (Clubs, Two),
            (Diamonds, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);

        // Target that requires multiple hands
        let state = BalatroState::new(500, 0, 3, 4, hand, deck);

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let best_move = mcts.best_move(&state, 1000, 42);

        // Should prefer playing the pair (higher value)
        if let BalatroMove::Play(played) = best_move {
            let kings: Vec<_> = played.iter().filter(|c| c.rank() == King).collect();
            // Most likely plays the pair of kings
            assert!(kings.len() >= 1, "Should play at least one king");
        }
    }

    #[test]
    fn test_mcts_statistics_collected() {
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

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let _ = mcts.best_move(&state, 500, 42);

        let stats = mcts.last_search_stats();
        assert!(stats.total_simulations >= 500);
        assert!(stats.tree_nodes > 0);
        assert!(stats.elapsed.as_nanos() > 0);
    }

    #[test]
    fn test_mcts_top_moves_sorted_by_visits() {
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

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let _ = mcts.best_move(&state, 500, 42);

        let top = mcts.top_moves(5);
        // Verify sorted by visits descending
        for i in 1..top.len() {
            assert!(top[i - 1].2 >= top[i].2, "Should be sorted by visits");
        }
    }

    #[test]
    fn test_ucb1_formula_correctness() {
        // This test verifies the UCB1 formula is applied correctly
        // by checking that exploration happens for unvisited nodes
        use Rank::*;
        use Suit::*;

        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(200, 0, 3, 4, hand, deck);

        let mut mcts = MonteCarloTreeSearch::new(1.41);
        let _ = mcts.best_move(&state, 100, 42);

        // With proper UCB1, multiple moves should be explored
        let moves_explored = mcts.merged_stats.values().filter(|s| s.visits > 0).count();
        assert!(
            moves_explored > 1,
            "UCB1 should explore multiple moves, found {}",
            moves_explored
        );
    }

    #[test]
    fn test_wilson_score_bounds() {
        // Test Wilson score upper bound calculation
        let mut stats = NodeStats::default();
        
        // No visits should return 1.0 (assume could be winning)
        assert_eq!(stats.wilson_upper_bound(1.96), 1.0);
        
        // 0% win rate with many visits should have low upper bound
        stats.visits = 100;
        stats.total_reward = 0.0;
        let upper = stats.wilson_upper_bound(1.96);
        assert!(upper < 0.05, "0% win rate upper bound should be low: {}", upper);
        
        // 100% win rate should have upper bound near 1.0
        stats.total_reward = 100.0;
        let upper = stats.wilson_upper_bound(1.96);
        assert!(upper > 0.95, "100% win rate upper bound should be near 1.0: {}", upper);
        
        // 50% win rate should have upper bound between 0.5 and 0.7
        stats.total_reward = 50.0;
        let upper = stats.wilson_upper_bound(1.96);
        assert!(upper > 0.5 && upper < 0.7, "50% win rate upper bound should be ~0.6: {}", upper);
    }

    #[test]
    fn test_hopeless_detection() {
        let mut stats = NodeStats::default();
        stats.visits = 100;
        stats.total_reward = 0.0; // 0% win rate
        
        // Wilson upper bound for 0/100 is ~0.036, so use 5% threshold
        assert!(stats.is_hopeless(0.05, 1.96, 10));
        
        // Should NOT be hopeless if min_visits not met
        assert!(!stats.is_hopeless(0.05, 1.96, 200));
        
        // Should NOT be hopeless with 0 threshold (disabled)
        assert!(!stats.is_hopeless(0.0, 1.96, 10));
        
        // 50% win rate should never be hopeless with 5% threshold
        stats.total_reward = 50.0;
        assert!(!stats.is_hopeless(0.05, 1.96, 10));
        
        // With many more visits, 0% should be hopeless even with 1% threshold
        stats.visits = 1000;
        stats.total_reward = 0.0;
        assert!(stats.is_hopeless(0.01, 1.96, 10));
    }

    #[test]
    fn test_hopeless_config_z_scores() {
        // Test that confidence levels map to reasonable z-scores
        let config_90 = HopelessConfig::new(0.01, 0.90, 10);
        assert!(config_90.z_score > 1.2 && config_90.z_score < 1.8, "90% should be ~1.645: {}", config_90.z_score);
        
        let config_95 = HopelessConfig::new(0.01, 0.95, 10);
        assert!(config_95.z_score > 1.8 && config_95.z_score < 2.1, "95% should be ~1.96: {}", config_95.z_score);
        
        let config_99 = HopelessConfig::new(0.01, 0.99, 10);
        assert!(config_99.z_score > 2.3 && config_99.z_score < 2.7, "99% should be ~2.576: {}", config_99.z_score);
    }

    #[test]
    fn test_hopeless_config_disabled() {
        let disabled = HopelessConfig::disabled();
        assert_eq!(disabled.threshold, 0.0);
        assert_eq!(disabled.min_visits, u32::MAX);
        
        // Even with terrible stats, should never be considered hopeless
        let mut stats = NodeStats::default();
        stats.visits = 1000;
        stats.total_reward = 0.0;
        assert!(!stats.is_hopeless(disabled.threshold, disabled.z_score, disabled.min_visits));
    }

    #[test]
    fn test_mcts_with_hopeless_pruning() {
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

        // Run with hopeless pruning enabled
        let hopeless_config = HopelessConfig::new(0.01, 0.95, 5);
        let mut mcts = MonteCarloTreeSearch::with_options(1.41, hopeless_config);
        let _ = mcts.best_move(&state, 1000, 42);

        let stats = mcts.last_search_stats();
        // With pruning, we should have skipped some branches
        // (can't guarantee pruning happens, but stats should be collected)
        assert!(stats.total_simulations >= 1000);
    }

    #[test]
    fn test_mcts_seed_makes_search_reproducible() {
        // Two searches with the same seed and the same simulation count must
        // produce the same move and the same root-stat distribution.
        use Rank::*;
        use Suit::*;

        let hand = cs(&[
            (Spades, Two),
            (Hearts, Three),
            (Clubs, Four),
            (Diamonds, Five),
            (Hearts, Six),
            (Spades, Seven),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(500, 0, 3, 4, hand, deck);

        let mut a = MonteCarloTreeSearch::with_options(1.41, HopelessConfig::default());
        a.set_single_threaded(true);
        let mv_a = a.best_move(&state, 500, 12345);
        let visits_a: u32 = a.merged_stats.values().map(|s| s.visits).sum();

        let mut b = MonteCarloTreeSearch::with_options(1.41, HopelessConfig::default());
        b.set_single_threaded(true);
        let mv_b = b.best_move(&state, 500, 12345);
        let visits_b: u32 = b.merged_stats.values().map(|s| s.visits).sum();

        assert_eq!(mv_a, mv_b, "same seed must yield same move");
        assert_eq!(visits_a, visits_b, "same seed must yield same total visits");
    }
}

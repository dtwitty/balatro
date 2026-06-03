//! Tree-parallel MCTS with virtual loss.
//!
//! All worker threads descend a single shared `DashMap`-backed tree. Visit
//! counts and win counts are inline `AtomicU32` per `(state, action)`
//! pair. Virtual loss is applied via `fetch_add(VLOSS)` on descent and
//! undone via `fetch_sub(VLOSS) + fetch_add(1)` on backprop, so workers
//! see each other's pending visits and naturally diverge across promising
//! branches.
//!
//! Adopted from experiment 037 after the 100K-sim audit showed it beats
//! root parallelism and single-thread at both target=1000 and target=1200.
//! Default `virtual_loss = 1` matched the empirically best setting.
//!
//! Hopeless pruning (Wilson upper-bound, threshold=0.01, z=1.96,
//! min_visits=10) and 028's size-gated instant-win check are preserved.

use crate::game::{BalatroMove, BalatroState, Outcome};
use dashmap::DashMap;
use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
// 041: triomphe's Arc stores a header + trailing slice in ONE allocation
// (`from_header_and_iter`) and carries no weak count. Aliased to avoid
// colliding with `std::sync::Arc` (still used for the tree / counters).
use triomphe::Arc as NodeRc;
use triomphe::HeaderSlice;
use std::time::{Duration, Instant};
use wyrand::WyRand;

// ---------------------------------------------------------------------------
// HopelessConfig (unchanged from the prior root-parallel implementation)
// ---------------------------------------------------------------------------

/// Configuration for hopeless branch pruning.
#[derive(Clone, Copy)]
pub struct HopelessConfig {
    /// Win-rate Wilson-upper-bound threshold below which a child is pruned.
    pub threshold: f64,
    /// Z-score for confidence interval (1.96 = 95%).
    pub z_score: f64,
    /// Minimum visits before considering pruning a child.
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
        Self {
            threshold,
            z_score: Self::confidence_to_z(confidence),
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

    /// Disabled hopeless pruning. Kept as part of the public API for tests
    /// and downstream callers.
    #[allow(dead_code)]
    pub fn disabled() -> Self {
        Self {
            threshold: 0.0,
            z_score: 0.0,
            min_visits: u32::MAX,
        }
    }
}

// ---------------------------------------------------------------------------
// SearchStats
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Shared atomic tree
// ---------------------------------------------------------------------------

struct AtomicStats {
    /// Includes virtual-loss "pending" visits. UCB reads this directly so
    /// concurrent descenders naturally see each other's in-flight work.
    visits: AtomicU32,
    /// Sum of rewards. Rewards are exactly `0.0` or `1.0`, so wins is an
    /// integer count — no CAS-on-f64 loop required.
    wins: AtomicU32,
}

impl AtomicStats {
    fn new() -> Self {
        Self {
            visits: AtomicU32::new(0),
            wins: AtomicU32::new(0),
        }
    }

    #[inline]
    fn load(&self) -> (u32, u32) {
        (
            self.visits.load(Ordering::Relaxed),
            self.wins.load(Ordering::Relaxed),
        )
    }
}

/// 041: a tree node is a single allocation — the `visits` counter (header)
/// plus the per-legal-move stats slice (`children`), laid out contiguously
/// by `triomphe::Arc::from_header_and_iter`. Replaces the previous two
/// allocations (`Arc<{visits, Box<[..]>}>`). `header` = visits,
/// `slice` = children.
/// 041+043 stacked: the node header carries the visit counter and 043's
/// precomputed 028 instant-win verdict (a pure function of the state, set
/// once at creation). `has_instant_win` is an `AtomicBool` only so it can be
/// stored after `from_header_and_iter` builds the slice — reusing the built
/// children rather than re-enumerating `legal_moves`. Read with a Relaxed
/// load (free).
struct NodeHeader {
    visits: AtomicU32,
    has_instant_win: AtomicBool,
}
type AtomicTreeNode = HeaderSlice<NodeHeader, [(BalatroMove, AtomicStats)]>;
type NodeArc = NodeRc<AtomicTreeNode>;

/// Build a node in one allocation, directly from the legal-move iterator
/// (no intermediate `Vec`). `from_header_and_iter` needs an exact length, so
/// `ExactMoves` carries the O(1) move count.
#[inline]
fn new_node(state: &BalatroState) -> NodeArc {
    let moves = ExactMoves {
        inner: state.legal_moves(),
        remaining: legal_move_count(state),
    };
    let node = NodeRc::from_header_and_iter(
        NodeHeader {
            visits: AtomicU32::new(0),
            has_instant_win: AtomicBool::new(false),
        },
        moves.map(|m| (m, AtomicStats::new())),
    );
    // 043: compute the 028 winning-play verdict once, from the just-built
    // children (no re-enumeration).
    let score_needed = state.target_score.saturating_sub(state.score);
    let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
    let hiw = node.slice.iter().any(|(m, _)| {
        matches!(m, BalatroMove::Play(hand)
            if hand.0.count_ones() >= min_winning_size
                && crate::game::score_hand(*hand) >= score_needed)
    });
    node.header.has_instant_win.store(hiw, Ordering::Relaxed);
    node
}

#[inline]
fn find<'a>(node: &'a AtomicTreeNode, mv: &BalatroMove) -> Option<&'a AtomicStats> {
    node.slice.iter().find(|(m, _)| m == mv).map(|(_, s)| s)
}

/// Number of legal moves for `state`, in O(1), so the node's single
/// allocation can be sized up front. Mirrors `LegalMovesIter`: `num_hands`
/// Plays, plus the same number of Discards when discards remain.
/// `num_hands = Σ_{k=1..=min(5,n)} C(n, k)` for `n` cards in hand (`n ≤ 8`).
#[inline]
fn legal_move_count(state: &BalatroState) -> usize {
    const NUM_HANDS: [usize; 9] = [0, 1, 3, 7, 15, 31, 62, 119, 218];
    let n = state.hand.0.count_ones() as usize;
    let hands = NUM_HANDS[n];
    if state.discards_left > 0 {
        hands * 2
    } else {
        hands
    }
}

/// `LegalMovesIter` wrapped with an exact remaining count so it satisfies
/// `ExactSizeIterator` (required by `from_header_and_iter`). `Map` preserves
/// `ExactSizeIterator`, so the `.map(...)` in `new_node` stays exact.
struct ExactMoves {
    inner: crate::game::LegalMovesIter,
    remaining: usize,
}
impl Iterator for ExactMoves {
    type Item = BalatroMove;
    #[inline]
    fn next(&mut self) -> Option<BalatroMove> {
        let m = self.inner.next();
        if m.is_some() {
            self.remaining -= 1;
        }
        m
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl ExactSizeIterator for ExactMoves {}

// 038-B: FxHash instead of the default SipHash. The key is an integer-packed
// BalatroState; SipHash's DoS resistance buys nothing here and costs ~1% of
// self-time. Shard placement changes; node identity/results do not. (B only
// pays off once C's 256 shards are present — see ablation in 038 doc.)
type SharedTree = DashMap<BalatroState, NodeArc, FxBuildHasher>;

/// Per-search atomic counters that aggregate into `SearchStats`.
#[derive(Default)]
struct SimCounters {
    sims: AtomicU64,
    tree_hits: AtomicU64,
    pruned_moves: AtomicU64,
    instant_wins: AtomicU64,
    instant_losses: AtomicU64,
}

#[inline]
fn ucb_score(visits: u32, wins: u32, ln_total: f64, c: f64) -> OrderedFloat<f64> {
    if visits == 0 {
        return OrderedFloat(f64::INFINITY);
    }
    let v = visits as f64;
    let avg = wins as f64 / v;
    let bonus = c * (ln_total / v).sqrt();
    OrderedFloat(avg + bonus)
}

#[inline]
fn is_hopeless_atomic(
    visits: u32,
    wins: u32,
    threshold: f64,
    z: f64,
    min_visits: u32,
) -> bool {
    if visits < min_visits {
        return false;
    }
    let n = visits as f64;
    let p = wins as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((center + spread) / denom) < threshold
}

// ---------------------------------------------------------------------------
// Simulate
// ---------------------------------------------------------------------------

fn simulate(
    tree: &SharedTree,
    counters: &SimCounters,
    state: BalatroState,
    c: f64,
    hcfg: HopelessConfig,
    vloss: u32,
    rng: &mut WyRand,
) -> f64 {
    match state.outcome() {
        Outcome::Win | Outcome::Loss => return state.terminal_reward(),
        Outcome::Undecided => {}
    }

    // Last-hand short-circuit (027): no UCB selection needed, the outcome
    // is deterministic given the hand.
    if state.hands_left == 1 && state.discards_left == 0 {
        let score_needed = state.target_score - state.score;
        for hand in state.hand.hands() {
            if crate::game::score_hand(hand) >= score_needed {
                counters.instant_wins.fetch_add(1, Ordering::Relaxed);
                return 1.0;
            }
        }
        counters.instant_losses.fetch_add(1, Ordering::Relaxed);
        return 0.0;
    }

    // Get or create the node. Hold an Arc so we can release the DashMap
    // shard mutex before descending.
    //
    // 038-A: read fast path. The common case is a hit (existing node); take a
    // shard *read* lock via `get()` first so readers don't block readers, and
    // fall through to the write-locked `entry()` only on a genuine miss.
    // The `if let … { … } else { … }` form drops the read guard before the
    // `else` arm runs — calling `entry()` while the `get()` guard is alive
    // would self-deadlock on the same shard. Do not hoist the guard out of
    // the branch.
    let node = if let Some(existing) = tree.get(&state) {
        counters.tree_hits.fetch_add(1, Ordering::Relaxed);
        NodeRc::clone(&existing)
    } else {
        // Miss: `entry()` re-checks under the write lock, so a node inserted
        // by another worker between our `get()` and here is still found
        // (Occupied), never double-inserted.
        match tree.entry(state.clone()) {
            dashmap::mapref::entry::Entry::Occupied(o) => {
                counters.tree_hits.fetch_add(1, Ordering::Relaxed);
                NodeRc::clone(o.get())
            }
            dashmap::mapref::entry::Entry::Vacant(v) => {
                let n = new_node(&state);
                v.insert(NodeRc::clone(&n));
                n
            }
        }
    };

    let total_visits = node.header.visits.fetch_add(1, Ordering::Relaxed) + 1;

    // 028/043: winning-play check, cached on the node at creation — a single
    // bool read instead of scanning all children every descent.
    if node.header.has_instant_win.load(Ordering::Relaxed) {
        counters.instant_wins.fetch_add(1, Ordering::Relaxed);
        return 1.0;
    }

    // UCB1 selection over atomic-snapshot stats.
    let ln_total = (total_visits as f64).ln();
    let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
    let mut best_nh: Option<(BalatroMove, OrderedFloat<f64>)> = None;
    let mut hopeless_count = 0u64;
    for (m, s) in node.slice.iter() {
        let (v, w) = s.load();
        let score = ucb_score(v, w, ln_total, c);
        if best_move.map_or(true, |(_, b)| score > b) {
            best_move = Some((*m, score));
        }
        if is_hopeless_atomic(v, w, hcfg.threshold, hcfg.z_score, hcfg.min_visits) {
            hopeless_count += 1;
        } else if best_nh.map_or(true, |(_, b)| score > b) {
            best_nh = Some((*m, score));
        }
    }
    counters.pruned_moves.fetch_add(hopeless_count, Ordering::Relaxed);
    let selected = best_nh
        .or(best_move)
        .map(|(m, _)| m)
        .expect("non-empty children");

    // Apply virtual loss on the selected child.
    let sel_stats = find(&node, &selected).expect("selected must exist");
    sel_stats.visits.fetch_add(vloss, Ordering::Relaxed);

    let next_state = state.apply_move(selected, rng);
    let reward = simulate(tree, counters, next_state, c, hcfg, vloss, rng);

    // Undo virtual loss and apply the real result.
    sel_stats.visits.fetch_sub(vloss, Ordering::Relaxed);
    sel_stats.visits.fetch_add(1, Ordering::Relaxed);
    if reward >= 0.5 {
        sel_stats.wins.fetch_add(1, Ordering::Relaxed);
    }

    reward
}

// ---------------------------------------------------------------------------
// MonteCarloTreeSearch — public API
// ---------------------------------------------------------------------------

enum SearchLimit {
    Simulations(usize),
    Time(Duration),
}

/// MCTS with a shared atomic tree and virtual loss.
pub struct MonteCarloTreeSearch {
    exploration_constant: f64,
    hopeless_config: HopelessConfig,
    virtual_loss: u32,
    verbose: bool,
    /// When true, runs all sims on a single thread (preserves
    /// per-seed determinism for `play-many`).
    single_threaded: bool,
    last_search_stats: SearchStats,
    /// Root visit distribution from the last search, exposed via
    /// `top_moves`, `estimated_value`, and `total_visits`.
    last_root_stats: FxHashMap<BalatroMove, (u32, u32)>,
}

impl MonteCarloTreeSearch {
    pub fn new(exploration_constant: f64) -> Self {
        Self::with_options(exploration_constant, HopelessConfig::default())
    }

    pub fn with_options(exploration_constant: f64, hopeless_config: HopelessConfig) -> Self {
        Self {
            exploration_constant,
            hopeless_config,
            virtual_loss: 1,
            verbose: false,
            single_threaded: false,
            last_search_stats: SearchStats::default(),
            last_root_stats: FxHashMap::default(),
        }
    }

    #[allow(dead_code)]
    pub fn set_hopeless_config(&mut self, config: HopelessConfig) {
        self.hopeless_config = config;
    }

    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    pub fn set_single_threaded(&mut self, single_threaded: bool) {
        self.single_threaded = single_threaded;
    }

    /// Set the virtual-loss amount applied on descent. Default is 1.
    #[allow(dead_code)]
    pub fn set_virtual_loss(&mut self, vloss: u32) {
        self.virtual_loss = vloss;
    }

    pub fn best_move(&mut self, state: &BalatroState, num_simulations: usize, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations), seed)
    }

    pub fn best_move_timed(&mut self, state: &BalatroState, max_duration: Duration, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Time(max_duration), seed)
    }

    #[allow(dead_code)]
    pub fn last_search_stats(&self) -> &SearchStats {
        &self.last_search_stats
    }

    #[allow(dead_code)]
    pub fn estimated_value(&self, mv: &BalatroMove) -> Option<f64> {
        self.last_root_stats.get(mv).and_then(|(v, w)| {
            if *v == 0 {
                None
            } else {
                Some(*w as f64 / *v as f64)
            }
        })
    }

    #[allow(dead_code)]
    pub fn total_visits(&self) -> u32 {
        self.last_root_stats.values().map(|(v, _)| *v).sum()
    }

    pub fn top_moves(&self, n: usize) -> Vec<(BalatroMove, f64, u32)> {
        let mut moves: Vec<_> = self
            .last_root_stats
            .iter()
            .filter(|(_, (v, _))| *v > 0)
            .map(|(mv, (v, w))| (*mv, *w as f64 / *v as f64, *v))
            .collect();
        moves.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        moves.truncate(n);
        moves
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
        let mut seed_rng = WyRand::new(seed);
        let worker_seeds: Vec<u64> = (0..num_threads).map(|_| seed_rng.next_u64()).collect();

        // 038-C: 256 shards (power of two, required) spread insert write-locks
        // across distinct keys, and a presized capacity avoids mid-search
        // resizes. Measured searches grow to ~135K–699K nodes; 1<<19 (~524K)
        // covers the insert-heavy t800/t1200 regime with load-factor headroom.
        let tree: Arc<SharedTree> = Arc::new(
            DashMap::with_capacity_and_hasher_and_shard_amount(
                1 << 19,
                FxBuildHasher::default(),
                256,
            ),
        );
        let counters = Arc::new(SimCounters::default());
        let c = self.exploration_constant;
        let hcfg = self.hopeless_config;
        let vloss = self.virtual_loss;

        match limit {
            SearchLimit::Simulations(num_simulations) => {
                let per_thread: Vec<usize> = (0..num_threads)
                    .map(|i| {
                        num_simulations / num_threads
                            + if i < num_simulations % num_threads { 1 } else { 0 }
                    })
                    .collect();
                let run = |seed: u64, sims: usize| {
                    let mut rng = WyRand::new(seed);
                    for _ in 0..sims {
                        let s = rng.rand();
                        let mut sim_rng = WyRand::new(s);
                        simulate(&tree, &counters, state.clone(), c, hcfg, vloss, &mut sim_rng);
                        counters.sims.fetch_add(1, Ordering::Relaxed);
                    }
                };
                if self.single_threaded {
                    worker_seeds
                        .into_iter()
                        .zip(per_thread)
                        .for_each(|(s, sims)| run(s, sims));
                } else {
                    worker_seeds
                        .into_par_iter()
                        .zip(per_thread.into_par_iter())
                        .for_each(|(s, sims)| run(s, sims));
                }
            }
            SearchLimit::Time(duration) => {
                let run = |seed: u64| {
                    let mut rng = WyRand::new(seed);
                    while start.elapsed() < duration {
                        let s = rng.rand();
                        let mut sim_rng = WyRand::new(s);
                        simulate(&tree, &counters, state.clone(), c, hcfg, vloss, &mut sim_rng);
                        counters.sims.fetch_add(1, Ordering::Relaxed);
                    }
                };
                if self.single_threaded {
                    worker_seeds.into_iter().for_each(run);
                } else {
                    worker_seeds.into_par_iter().for_each(run);
                }
            }
        }

        let elapsed = start.elapsed();

        // Aggregate root visit distribution.
        self.last_root_stats.clear();
        if let Some(root_node) = tree.get(state) {
            for (m, s) in root_node.slice.iter() {
                let (v, w) = s.load();
                self.last_root_stats.insert(*m, (v, w));
            }
        }

        let tree_nodes = tree.len();
        let total_sims = counters.sims.load(Ordering::Relaxed);
        let tree_hits = counters.tree_hits.load(Ordering::Relaxed);
        let pruned_moves = counters.pruned_moves.load(Ordering::Relaxed);
        let instant_wins = counters.instant_wins.load(Ordering::Relaxed);
        let instant_losses = counters.instant_losses.load(Ordering::Relaxed);

        self.last_search_stats = SearchStats {
            total_simulations: total_sims,
            tree_nodes,
            tree_hits,
            pruned_moves,
            instant_wins,
            instant_losses,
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
                "[MCTS] Tree stats: {} nodes, {} transposition hits",
                s.tree_nodes, s.tree_hits
            );
            eprintln!(
                "[MCTS] Pruning stats: {} hopeless branches skipped, {} instant wins, {} instant losses",
                s.pruned_moves, s.instant_wins, s.instant_losses
            );
        }

        let best = self
            .last_root_stats
            .iter()
            .max_by_key(|(_, (v, _))| *v)
            .map(|(mv, _)| *mv)
            .expect("root should have visited children");

        if self.verbose {
            if let Some((v, w)) = self.last_root_stats.get(&best) {
                let avg = if *v > 0 { *w as f64 / *v as f64 } else { 0.0 };
                eprintln!(
                    "[MCTS] Best move has {} visits, {:.2}% win rate",
                    v,
                    avg * 100.0
                );
            }
        }

        best
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Two),
            (Diamonds, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(64, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(1.41);
        mcts.set_single_threaded(true);
        let best_move = mcts.best_move(&state, 100, 42);
        match best_move {
            BalatroMove::Play(played) => {
                assert!(played.iter().any(|c| c.rank() == Ace));
            }
            BalatroMove::Discard(_) => panic!("Should not discard when a winning play exists"),
        }
    }

    #[test]
    fn test_mcts_immediate_win_shortcut() {
        use Rank::*;
        use Suit::*;
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(16, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(1.41);
        mcts.set_single_threaded(true);
        let best_move = mcts.best_move(&state, 1000, 42);
        assert!(matches!(best_move, BalatroMove::Play(_)));
    }

    #[test]
    fn test_mcts_prefers_higher_scoring_hands() {
        use Rank::*;
        use Suit::*;
        let hand = cs(&[
            (Spades, King),
            (Hearts, King),
            (Clubs, Two),
            (Diamonds, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(500, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(1.41);
        mcts.set_single_threaded(true);
        let best_move = mcts.best_move(&state, 1000, 42);
        if let BalatroMove::Play(played) = best_move {
            let kings: Vec<_> = played.iter().filter(|c| c.rank() == King).collect();
            assert!(!kings.is_empty(), "Should play at least one king");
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
        mcts.set_single_threaded(true);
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
        mcts.set_single_threaded(true);
        let _ = mcts.best_move(&state, 500, 42);
        let top = mcts.top_moves(5);
        for i in 1..top.len() {
            assert!(top[i - 1].2 >= top[i].2, "Should be sorted by visits");
        }
    }

    #[test]
    fn test_ucb1_formula_correctness() {
        use Rank::*;
        use Suit::*;
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(200, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(1.41);
        mcts.set_single_threaded(true);
        let _ = mcts.best_move(&state, 100, 42);
        let moves_explored = mcts.top_moves(usize::MAX).len();
        assert!(
            moves_explored > 1,
            "UCB1 should explore multiple moves, found {}",
            moves_explored
        );
    }

    #[test]
    fn test_hopeless_config_z_scores() {
        let c90 = HopelessConfig::new(0.01, 0.90, 10);
        assert!(c90.z_score > 1.2 && c90.z_score < 1.8);
        let c95 = HopelessConfig::new(0.01, 0.95, 10);
        assert!(c95.z_score > 1.8 && c95.z_score < 2.1);
        let c99 = HopelessConfig::new(0.01, 0.99, 10);
        assert!(c99.z_score > 2.3 && c99.z_score < 2.7);
    }

    #[test]
    fn test_hopeless_config_disabled() {
        let disabled = HopelessConfig::disabled();
        assert_eq!(disabled.threshold, 0.0);
        assert_eq!(disabled.min_visits, u32::MAX);
        // 1000 visits / 0 wins should NOT be hopeless under disabled cfg.
        assert!(!is_hopeless_atomic(1000, 0, disabled.threshold, disabled.z_score, disabled.min_visits));
    }

    #[test]
    fn test_hopeless_detection_atomic() {
        // 0 wins out of 100 visits should be hopeless under default cfg.
        assert!(is_hopeless_atomic(100, 0, 0.05, 1.96, 10));
        // Not enough visits → not hopeless yet.
        assert!(!is_hopeless_atomic(100, 0, 0.05, 1.96, 200));
        // 50% win rate → never hopeless at 5% threshold.
        assert!(!is_hopeless_atomic(100, 50, 0.05, 1.96, 10));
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
        let hopeless_config = HopelessConfig::new(0.01, 0.95, 5);
        let mut mcts = MonteCarloTreeSearch::with_options(1.41, hopeless_config);
        mcts.set_single_threaded(true);
        let _ = mcts.best_move(&state, 1000, 42);
        let stats = mcts.last_search_stats();
        assert!(stats.total_simulations >= 1000);
    }

    #[test]
    fn test_mcts_seed_makes_search_reproducible() {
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
        let mut a = MonteCarloTreeSearch::new(1.41);
        a.set_single_threaded(true);
        let mut b = MonteCarloTreeSearch::new(1.41);
        b.set_single_threaded(true);
        let mv_a = a.best_move(&state, 500, 12345);
        let mv_b = b.best_move(&state, 500, 12345);
        assert_eq!(mv_a, mv_b);
        let top_a = a.top_moves(10);
        let top_b = b.top_moves(10);
        assert_eq!(top_a, top_b);
    }
}

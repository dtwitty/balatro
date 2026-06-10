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
use crate::low_level::CardSet;
use crate::value_model::LeafValue;
use dashmap::DashMap;
use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
// 040: bumpalo-herd is a thread-safe pool of bump arenas. Each worker grabs
// one `Member` (a private `Bump`); allocations carry the herd's lifetime
// `'h`, so a `DashMap<.., &'h Node>` is sound with no raw pointers and no
// `unsafe`. The whole per-search tree is freed in O(1) when the `Herd`
// drops — replacing 041's per-node `triomphe::Arc` (single-alloc node + the
// per-descent refcount atomics + ~700K individual frees at search end).
use bumpalo_herd::{Herd, Member};
use std::sync::Arc;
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

/// Fixed-point scale for the reward sum (055 option D). Rewards live in `[0, 1]`;
/// a leaf value can be fractional (a value-net / rollout blend), but `wins` must
/// stay an integer atomic to avoid a CAS-on-f64 loop in the hot backprop. We
/// accumulate `round(reward * REWARD_SCALE)` and divide on read. A power of two
/// makes the off-arm exact: a `0.0`/`1.0` reward maps to `0`/`REWARD_SCALE`, and
/// `(k * REWARD_SCALE) as f64 / REWARD_SCALE == k` bit-for-bit, so with no value
/// model the win-rate every UCB/pruning decision sees is byte-identical to the
/// pre-055 integer-count tree. `1<<20 ≈ 1e6` keeps `visits * REWARD_SCALE` far
/// under `2^53` (and `u64`) even at millions of visits.
const REWARD_SCALE: u64 = 1 << 20;
const REWARD_SCALE_F: f64 = REWARD_SCALE as f64;

struct AtomicStats {
    /// Includes virtual-loss "pending" visits. UCB reads this directly so
    /// concurrent descenders naturally see each other's in-flight work.
    visits: AtomicU32,
    /// Fixed-point sum of rewards: `Σ round(reward * REWARD_SCALE)`. For the
    /// integer 0/1 rewards of the off-arm this is exactly `wins * REWARD_SCALE`.
    wins: AtomicU64,
}

impl AtomicStats {
    fn new() -> Self {
        Self {
            visits: AtomicU32::new(0),
            wins: AtomicU64::new(0),
        }
    }

    /// Returns `(visits, win_sum)` where `win_sum` is the real reward sum in
    /// `[0, visits]` (fixed point decoded). For 0/1 rewards `win_sum` is the
    /// exact integer win count as an `f64`.
    #[inline]
    fn load(&self) -> (u32, f64) {
        (
            self.visits.load(Ordering::Relaxed),
            self.wins.load(Ordering::Relaxed) as f64 / REWARD_SCALE_F,
        )
    }
}

/// A tree node lives in a per-search bump arena (a worker's `Member`): `visits`
/// and the precomputed 028 instant-win verdict are inline, `children` is a
/// second bump allocation in the same arena. The map stores `&'h Node` (a `Copy`
/// pointer, no refcount); the whole arena — headers and child slices — is freed
/// in O(1) when the `Herd` drops at search end. `has_instant_win` is written
/// once at creation and read with a Relaxed load.
///
/// 054: only *tree* nodes (states reached by selection, or the one leaf expanded
/// per simulation) are allocated. Rollout/playout states are no longer
/// materialized as nodes — that is what bounds the tree to ~one new node per
/// simulation instead of one per rollout step.
struct Node<'h> {
    visits: AtomicU32,
    has_instant_win: AtomicBool,
    children: &'h [(BalatroMove, AtomicStats)],
    /// Per-child PUCT prior `P(a)`, aligned by index with `children`. `None`
    /// (the default) ⇒ plain UCB1 selection, byte-identical to master. `Some`
    /// ⇒ PUCT (056 policy-prior diagnostic).
    priors: Option<&'h [f32]>,
}

/// PUCT prior config (056 diagnostic). When set, expanded nodes carry a
/// per-child prior and selection switches UCB1 → PUCT:
/// `Q + c_puct·P(a)·√N_parent/(1+N_a)`. The cheap "oracle" prior concentrates
/// mass `alpha` on the discard-aware greedy move (the proven-good rollout move),
/// the rest uniform — a stand-in for a learned policy head, to measure whether
/// ANY prior converts to win rate at fixed sims.
#[derive(Clone, Copy)]
struct PriorCfg {
    c_puct: f64,
    alpha: f64,
}

/// Where a single node's PUCT prior comes from (056). `None` ⇒ no prior on this
/// node ⇒ plain UCB1 (`Node.priors = None`).
enum NodePrior<'a> {
    None,
    /// D3 oracle: mass `alpha` on the discard-aware greedy move, rest uniform.
    Greedy { alpha: f64 },
    /// Teacher-visit oracle: an explicit per-move distribution (a strong search's
    /// root visit shares). Missing/zero moves get a tiny floor; renormalized.
    Explicit(&'a FxHashMap<BalatroMove, f32>),
    /// Uniform `1/M` over all `M` legal moves — no information, just the PUCT+FPU
    /// selection structure. The teacher-less, production form of D4's `B_uniform`
    /// control (which got its support from an 80K teacher pass, but visits ~all
    /// moves at t1200 so it reduces to this).
    Uniform,
}

/// Search-wide prior mode (056), threaded through `simulate`. Picks each node's
/// prior: `Greedy` applies to ALL nodes (D3); `Teacher` applies ONLY at the root
/// decision node (via the `is_root` flag), deeper nodes fall back to UCB1 — a
/// stand-in for "we have a strong policy signal at the decision point."
#[derive(Clone, Copy)]
enum PriorMode<'a> {
    Off,
    Greedy { c_puct: f64, alpha: f64 },
    Teacher { c_puct: f64, dist: &'a FxHashMap<BalatroMove, f32> },
    /// Production "free win" (056 D4): uniform PUCT + FPU=parent-Q at the ROOT
    /// only, UCB1 below. No learned signal — just replaces UCB1's "+∞ forces all
    /// ~436 moves visited once" root pathology with Q-driven allocation.
    UniformRoot { c_puct: f64 },
}

impl PriorMode<'_> {
    /// The c_puct used at selection wherever a node carries priors.
    #[inline]
    fn c_puct(&self) -> Option<f64> {
        match self {
            PriorMode::Off => None,
            PriorMode::Greedy { c_puct, .. }
            | PriorMode::Teacher { c_puct, .. }
            | PriorMode::UniformRoot { c_puct } => Some(*c_puct),
        }
    }

    /// The prior to build into a node at this position in the tree.
    #[inline]
    fn node_prior(&self, is_root: bool) -> NodePrior<'_> {
        match self {
            PriorMode::Off => NodePrior::None,
            PriorMode::Greedy { alpha, .. } => NodePrior::Greedy { alpha: *alpha },
            PriorMode::Teacher { dist, .. } => {
                if is_root {
                    NodePrior::Explicit(dist)
                } else {
                    NodePrior::None
                }
            }
            PriorMode::UniformRoot { .. } => {
                if is_root {
                    NodePrior::Uniform
                } else {
                    NodePrior::None
                }
            }
        }
    }
}

/// 063 — progressive widening on the move dimension. The selection loop is
/// restricted to the first `m(N) = clamp(ceil(k·N^α), 1, num_children)` children
/// in a per-node order; this struct sets that order and schedule. `Off` (default)
/// ⇒ all children eligible in legal-move order ⇒ **byte-identical to master**.
#[derive(Clone, Copy)]
enum WideningMode {
    /// All children eligible; legal-move order. Byte-identical master.
    Off,
    /// Per-node seeded-random child order (never systematically excludes a move).
    Random,
    /// Class-balanced order: best play, best discard, 2nd play, … (plays by
    /// `score_hand`; discards by isolated-chaff count = 060's smart-discard idea).
    Heuristic,
}

#[derive(Clone, Copy)]
pub struct WideningConfig {
    mode: WideningMode,
    k: f64,
    alpha: f64,
}

impl Default for WideningConfig {
    fn default() -> Self {
        // Off ⇒ the selection loop sees all children in legal-move order.
        Self { mode: WideningMode::Off, k: 2.0, alpha: 0.5 }
    }
}

impl WideningConfig {
    /// Byte-identical-master widening (all children eligible). Same as `default`.
    pub fn off() -> Self {
        Self::default()
    }
    /// Per-node random child order with schedule `m(N)=ceil(k·N^α)`.
    pub fn random(k: f64, alpha: f64) -> Self {
        Self { mode: WideningMode::Random, k, alpha }
    }
    /// Class-balanced heuristic child order with schedule `m(N)=ceil(k·N^α)`.
    pub fn heuristic(k: f64, alpha: f64) -> Self {
        Self { mode: WideningMode::Heuristic, k, alpha }
    }

    /// Eligible-child count `m(N)` for a node with `n` children at `total_visits`.
    /// `Off` ⇒ `n` (all). Monotonically non-decreasing in `total_visits`.
    #[inline]
    fn eligible(&self, total_visits: u32, n: usize) -> usize {
        match self.mode {
            WideningMode::Off => n,
            _ => ((self.k * (total_visits as f64).powf(self.alpha)).ceil() as usize).clamp(1, n),
        }
    }
}

/// How reasonable a discard is as a *candidate to consider* (063 heuristic arm):
/// the number of thrown cards that are isolated chaff — not part of a flush
/// (suit ≥ 3 in hand) or pair (rank ≥ 2) draw. Higher ⇒ throws junk, keeps draws.
/// Reuses 060's smart-discard signal in the role it is suited for (which discards
/// to look at), not as a rollout policy.
#[inline]
fn discard_reasonableness(hand: CardSet, thrown: CardSet) -> i32 {
    let hr = hand.rank_histogram();
    let hs = hand.suit_histogram();
    let mut score = 0i32;
    for c in thrown.iter() {
        let connected = hs[c.suit() as usize] >= 3 || hr[c.rank() as usize] >= 2;
        if connected {
            score -= 1; // throwing a draw card is bad
        } else {
            score += 1; // throwing isolated chaff is good
        }
    }
    score
}

/// Order the legal moves of `state` per the widening mode (063). `Off` returns
/// `None` (caller keeps the zero-Vec legal-move-order fast path); the other modes
/// return the reordered move list. Determinism: `Random` seeds from a stable hash
/// of `state`, so a node's order is fixed across its lifetime and reproducible.
fn widened_move_order(state: &BalatroState, mode: WideningMode) -> Option<Vec<BalatroMove>> {
    match mode {
        WideningMode::Off => None,
        WideningMode::Random => {
            let mut moves: Vec<BalatroMove> = state.legal_moves().collect();
            let mut h = rustc_hash::FxHasher::default();
            state.hash(&mut h);
            let mut rng = WyRand::new(h.finish());
            // Fisher–Yates.
            for i in (1..moves.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                moves.swap(i, j);
            }
            Some(moves)
        }
        WideningMode::Heuristic => {
            let mut plays: Vec<(BalatroMove, i64)> = Vec::new();
            let mut discards: Vec<(BalatroMove, i64)> = Vec::new();
            for m in state.legal_moves() {
                match m {
                    BalatroMove::Play(h) => plays.push((m, crate::game::score_hand(h) as i64)),
                    BalatroMove::Discard(d) => {
                        discards.push((m, discard_reasonableness(state.hand, d) as i64))
                    }
                }
            }
            // Best first within each class.
            plays.sort_by(|a, b| b.1.cmp(&a.1));
            discards.sort_by(|a, b| b.1.cmp(&a.1));
            // Interleave: play, discard, play, discard, … then the remainder.
            let mut out = Vec::with_capacity(plays.len() + discards.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < plays.len() || j < discards.len() {
                if i < plays.len() {
                    out.push(plays[i].0);
                    i += 1;
                }
                if j < discards.len() {
                    out.push(discards[j].0);
                    j += 1;
                }
            }
            Some(out)
        }
    }
}

/// Build a node in the worker's arena: one bump allocation for the children
/// slice (filled directly from the legal-move iterator, no intermediate
/// `Vec`) and one for the node itself. `alloc_slice_fill_iter` needs an exact
/// length, so `ExactMoves` carries the O(1) move count. Returns `&'h Node`,
/// valid for the whole search (the arena only grows until it is dropped).
///
/// 063: when `widening.mode != Off`, the children are emitted in the widening
/// order (`widened_move_order`); the eligible-prefix restriction is applied later
/// at selection. `Off` keeps the zero-`Vec` legal-move-order fast path.
#[inline]
fn new_node<'h>(
    member: &Member<'h>,
    state: &BalatroState,
    node_prior: NodePrior<'_>,
    widening: WideningConfig,
) -> &'h Node<'h> {
    let children: &'h [(BalatroMove, AtomicStats)] = match widened_move_order(state, widening.mode) {
        Some(ordered) => member.alloc_slice_fill_iter(ordered.into_iter().map(|m| (m, AtomicStats::new()))),
        None => {
            let moves = ExactMoves {
                inner: state.legal_moves(),
                remaining: legal_move_count(state),
            };
            member.alloc_slice_fill_iter(moves.map(|m| (m, AtomicStats::new())))
        }
    };
    // 028/043: winning-play verdict, computed once from the just-built children.
    let score_needed = state.target_score.saturating_sub(state.score);
    let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
    let hiw = children.iter().any(|(m, _)| {
        matches!(m, BalatroMove::Play(hand)
            if hand.0.count_ones() >= min_winning_size
                && crate::game::score_hand(*hand) >= score_needed)
    });
    // 056: per-child PUCT prior. Computed once per node, only when a prior is
    // enabled on this node (greedy oracle = all nodes; explicit teacher = root).
    let priors: Option<&'h [f32]> = match node_prior {
        NodePrior::None => None,
        NodePrior::Greedy { alpha } => {
            let greedy = discard_aware_greedy_move(state);
            let n = children.len();
            let off = if n > 1 {
                ((1.0 - alpha) / (n as f64 - 1.0)) as f32
            } else {
                1.0
            };
            let on = alpha as f32;
            let it = children
                .iter()
                .map(|(m, _)| if m == &greedy { on } else { off });
            Some(&*member.alloc_slice_fill_iter(it))
        }
        NodePrior::Explicit(dist) => {
            // Strong-search visit shares as the prior; floor missing moves so a
            // genuinely-good move the teacher never visited can still be found,
            // then renormalize so Σ P = 1 (consistent c_puct scaling).
            let raws: Vec<f32> = children
                .iter()
                .map(|(m, _)| dist.get(m).copied().unwrap_or(0.0).max(1e-6))
                .collect();
            let sum: f32 = raws.iter().sum();
            let it = raws.into_iter().map(move |w| w / sum);
            Some(&*member.alloc_slice_fill_iter(it))
        }
        NodePrior::Uniform => {
            let p = 1.0f32 / children.len() as f32;
            let it = children.iter().map(|_| p);
            Some(&*member.alloc_slice_fill_iter(it))
        }
    };
    member.alloc(Node {
        visits: AtomicU32::new(0),
        has_instant_win: AtomicBool::new(hiw),
        children,
        priors,
    })
}

/// The discard-aware greedy rollout move for `state`, computed without
/// allocating a node (adopted 053; drives the node-free playout in 054). Play
/// the highest-scoring hand when it clears the per-hand share
/// `ceil(need / hands_left)`; otherwise, if a discard is available, throw away
/// the chaff — the cards not in the best hand, lowest 5 by rank — to build.
#[inline]
fn discard_aware_greedy_move(state: &BalatroState) -> BalatroMove {
    let score_needed = state.target_score.saturating_sub(state.score);
    let mut best = 0u16;
    let mut best_hand = CardSet::empty();
    for hand in state.hand.hands() {
        let sc = crate::game::score_hand(hand);
        if sc > best {
            best = sc;
            best_hand = hand;
        }
    }
    let hands_left = (state.hands_left as u16).max(1);
    let per_hand_need = score_needed.div_ceil(hands_left);
    if state.discards_left > 0 && best < per_hand_need {
        let chaff = state.hand.remove_all(best_hand);
        if chaff.len() > 0 {
            let target = chaff
                .iter()
                .take(5)
                .fold(CardSet::empty(), |s, c| s.insert(c));
            return BalatroMove::Discard(target);
        }
    }
    BalatroMove::Play(best_hand)
}

/// Node-free playout to terminal from `state` (054), returning the terminal
/// reward. This is where 053's rollout *return* comes from — playing the
/// discard-aware greedy policy (or, when `greedy` is off, taking any immediate
/// win else the first legal move — the pre-052 rollout) all the way down,
/// without allocating tree nodes. Separating this from tree expansion is the
/// memory fix: one expanded leaf per simulation instead of a node per step.
#[inline]
fn playout(
    mut state: BalatroState,
    greedy: bool,
    counters: &mut LocalCounters,
    rng: &mut WyRand,
    scenario: Option<u64>,
) -> f64 {
    loop {
        match state.outcome() {
            Outcome::Win => return 1.0,
            Outcome::Loss => return 0.0,
            Outcome::Undecided => {}
        }
        // Last-hand short-circuit (027): the outcome is deterministic given the
        // hand, so resolve it exactly instead of playing a final move.
        if state.hands_left == 1 && state.discards_left == 0 {
            let score_needed = state.target_score - state.score;
            for hand in state.hand.hands() {
                if crate::game::score_hand(hand) >= score_needed {
                    counters.instant_wins += 1;
                    return 1.0;
                }
            }
            counters.instant_losses += 1;
            return 0.0;
        }
        let mv = if greedy {
            // A winning play, if one exists, is the max-score hand and clears
            // `per_hand_need`, so the greedy move takes it and wins next loop.
            discard_aware_greedy_move(&state)
        } else {
            // Pre-052 rollout: take any immediate win, else the first legal move.
            if state.try_enumerate_best_move().is_some() {
                counters.instant_wins += 1;
                return 1.0;
            }
            state.legal_moves().next().expect("undecided state has a move")
        };
        state = match scenario {
            Some(s) => state.apply_move_crn(mv, s),
            None => state.apply_move(mv, rng),
        };
    }
}

/// Run the discard-aware greedy playout (053/054) from `state` to terminal and
/// return its reward (1.0 win / 0.0 loss). This is *exactly* the rollout the
/// value head replaces at a leaf, exposed so offline tooling (055 gate 1) can
/// compute the single-greedy-rollout baseline byte-faithfully rather than
/// re-deriving it. Per-call counters are discarded.
pub fn greedy_rollout_value(state: &BalatroState, rng: &mut WyRand) -> f64 {
    let mut counters = LocalCounters::default();
    playout(*state, true, &mut counters, rng, None)
}

/// Leaf evaluator for newly expanded nodes (055 option D). `lambda` is the
/// rollout weight: `V_leaf = (1-λ)·net(state) + λ·rollout(state)`.
/// - `λ = 1` or `model = None` ⇒ pure rollout — the exact pre-055 master path
///   (no net call, identical rng consumption).
/// - `λ = 0` ⇒ pure net — no rollout, so no rng is drawn.
/// - `0 < λ < 1` ⇒ both are computed and blended.
///
/// The net is applied **only here**, at the single-visit expanded frontier
/// (where rollout variance is highest and averaging has not yet kicked in), and
/// never at the 027 last-hand terminal frontier — that exact-`{0,1}`
/// short-circuit in `simulate` runs *before* expansion, so a leaf reaching this
/// function always has `hands_left ≥ 2` or a discard left, exactly where gate 2
/// showed the net is trustworthy (and where it cannot be circular with the
/// exact value it never sees).
#[derive(Clone, Copy)]
struct LeafEval<'m> {
    model: Option<&'m dyn LeafValue>,
    lambda: f64,
}

impl LeafEval<'_> {
    /// Pure-rollout evaluator (the off-arm / master leaf): byte-identical to a
    /// bare `playout`.
    #[inline]
    fn rollout_only() -> Self {
        Self { model: None, lambda: 1.0 }
    }

    #[inline]
    fn eval(
        &self,
        state: BalatroState,
        greedy: bool,
        counters: &mut LocalCounters,
        rng: &mut WyRand,
        scenario: Option<u64>,
    ) -> f64 {
        match self.model {
            Some(m) if self.lambda < 1.0 => {
                let net = m.leaf_value(&state);
                if self.lambda <= 0.0 {
                    net
                } else {
                    let roll = playout(state, greedy, counters, rng, scenario);
                    (1.0 - self.lambda) * net + self.lambda * roll
                }
            }
            // No model, or λ = 1: the exact master rollout path.
            _ => playout(state, greedy, counters, rng, scenario),
        }
    }
}

#[inline]
fn find<'a>(node: &'a Node, mv: &BalatroMove) -> Option<&'a AtomicStats> {
    node.children.iter().find(|(m, _)| m == mv).map(|(_, s)| s)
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
// 040: the value is a `&'h Node` borrowed from the per-search arena (the
// `Herd`), not an owned `Arc`. The map must not outlive the herd; `best_move`
// guarantees this by declaring the herd first (dropped last).
type SharedTree<'h> = DashMap<BalatroState, &'h Node<'h>, FxBuildHasher>;

/// Per-search atomic counters that aggregate into `SearchStats`. Written once
/// per worker now (048) — each worker accumulates into a thread-local
/// `LocalCounters` and folds it in here after its sim loop.
#[derive(Default)]
struct SimCounters {
    sims: AtomicU64,
    tree_hits: AtomicU64,
    pruned_moves: AtomicU64,
    instant_wins: AtomicU64,
    instant_losses: AtomicU64,
}

/// 048: per-thread counter accumulation. These are diagnostics, read only once
/// at the end of the search, so there is no reason to touch a shared cache line
/// per node. Each worker threads `&mut LocalCounters` through `simulate`
/// (plain stack adds, no atomics) and `flush_into` the shared `SimCounters`
/// exactly once when its loop finishes — turning millions of contended
/// `fetch_add`s on one shared line into `num_threads` writes.
#[derive(Default)]
struct LocalCounters {
    sims: u64,
    tree_hits: u64,
    pruned_moves: u64,
    instant_wins: u64,
    instant_losses: u64,
}

impl LocalCounters {
    #[inline]
    fn flush_into(&self, shared: &SimCounters) {
        shared.sims.fetch_add(self.sims, Ordering::Relaxed);
        shared.tree_hits.fetch_add(self.tree_hits, Ordering::Relaxed);
        shared.pruned_moves.fetch_add(self.pruned_moves, Ordering::Relaxed);
        shared.instant_wins.fetch_add(self.instant_wins, Ordering::Relaxed);
        shared.instant_losses.fetch_add(self.instant_losses, Ordering::Relaxed);
    }
}

#[inline]
fn ucb_score(visits: u32, wins: f64, ln_total: f64, c: f64) -> OrderedFloat<f64> {
    if visits == 0 {
        return OrderedFloat(f64::INFINITY);
    }
    let v = visits as f64;
    let avg = wins / v;
    let bonus = c * (ln_total / v).sqrt();
    OrderedFloat(avg + bonus)
}

/// Wilson upper-bound "hopeless" test. `wins` is the reward sum (fractional once
/// a value net is in play). Note Wilson assumes Bernoulli counts; for a bounded
/// `[0,1]` reward with mean `p` the variance is at most `p(1-p)` (Bernoulli is
/// the maximizer), so the Wilson spread is an *over*-estimate and the upper
/// bound is conservative — it prunes no branch a tighter bound would have kept.
/// That keeps the off-arm exact (0/1 ⇒ true Bernoulli) and the value-arm safe
/// without a separate Hoeffding parameterization.
#[inline]
fn is_hopeless_atomic(
    visits: u32,
    wins: f64,
    threshold: f64,
    z: f64,
    min_visits: u32,
) -> bool {
    if visits < min_visits {
        return false;
    }
    let n = visits as f64;
    let p = wins / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((center + spread) / denom) < threshold
}

// ---------------------------------------------------------------------------
// Simulate
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn simulate<'h>(
    tree: &SharedTree<'h>,
    member: &Member<'h>,
    counters: &mut LocalCounters,
    state: BalatroState,
    c: f64,
    hcfg: HopelessConfig,
    vloss: u32,
    greedy: bool,
    leaf: LeafEval<'_>,
    mode: PriorMode<'_>,
    is_root: bool,
    rng: &mut WyRand,
    scenario: Option<u64>,
    widening: WideningConfig,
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
                counters.instant_wins += 1;
                return 1.0;
            }
        }
        counters.instant_losses += 1;
        return 0.0;
    }

    // Get or create the node, classifying this visit as either *selection* (the
    // node already existed — descend it via UCB) or *expansion* (we just created
    // it — estimate its value with a node-free playout and return). 054: exactly
    // one node is created per simulation, the expanded leaf; rollout states are
    // played out by `playout` without touching the tree, which is what bounds
    // memory to ~one new node per sim instead of one per rollout step.
    //
    // 038-A: read fast path. The common case is a hit; take a shard *read* lock
    // via `get()` first so readers don't block readers, and fall through to the
    // write-locked `entry()` only on a genuine miss. The `if let { } else { }`
    // form drops the read guard before the `else` arm runs — calling `entry()`
    // while the `get()` guard is alive would self-deadlock on the same shard.
    // Both arms copy the `Copy` `&'h Node` out so every guard drops here, before
    // any playout or recursive descent. Do not hoist a guard out of the branch.
    enum Visit<'h> {
        Select(&'h Node<'h>),
        Expand(&'h Node<'h>),
    }
    let visit = if let Some(existing) = tree.get(&state) {
        counters.tree_hits += 1;
        Visit::Select(*existing)
    } else {
        // Miss: `entry()` re-checks under the write lock, so a node inserted by
        // another worker between our `get()` and here is found (Occupied), never
        // double-inserted — and only the worker that wins the Vacant slot expands.
        match tree.entry(state.clone()) {
            dashmap::mapref::entry::Entry::Occupied(o) => {
                counters.tree_hits += 1;
                Visit::Select(*o.get())
            }
            dashmap::mapref::entry::Entry::Vacant(v) => {
                let n = new_node(member, &state, mode.node_prior(is_root), widening);
                v.insert(n);
                Visit::Expand(n)
            }
        }
    };

    let node = match visit {
        Visit::Expand(n) => {
            // Newly added leaf: count the visit, honor the 028 instant-win
            // shortcut, otherwise estimate its value with a node-free playout.
            // The reward is backed up by the caller onto the edge that led here.
            n.visits.fetch_add(1, Ordering::Relaxed);
            if n.has_instant_win.load(Ordering::Relaxed) {
                counters.instant_wins += 1;
                return 1.0;
            }
            return leaf.eval(state, greedy, counters, rng, scenario);
        }
        Visit::Select(node) => node,
    };

    let total_visits = node.visits.fetch_add(1, Ordering::Relaxed) + 1;

    // 028/043: winning-play check, cached on the node at creation — a single
    // bool read instead of scanning all children every descent.
    if node.has_instant_win.load(Ordering::Relaxed) {
        counters.instant_wins += 1;
        return 1.0;
    }

    // Selection over atomic-snapshot stats. Default: UCB1, where unvisited
    // children score `+∞` so each is expanded once before exploitation begins.
    // 056: when this node carries priors, use PUCT instead —
    // `Q + c_puct·P(a)·√N_parent/(1+N_a)`. First-play urgency (the Q assigned to
    // an unvisited child) is the parent's visit-weighted child mean (`fpu`), NOT
    // 0 — with FPU=0 a near-flat prior pathologically under-explores (unvisited
    // children look strictly worse than any move with a positive estimate, and
    // the small `U` from a flat prior never overcomes that). FPU=parent-Q treats
    // an unexplored move as "about as good as here", the standard Leela choice,
    // so the prior — not an FPU artifact — drives the allocation.
    let ln_total = (total_visits as f64).ln();
    let sqrt_total = (total_visits as f64).sqrt();
    let puct = node.priors.zip(mode.c_puct());
    let fpu = if puct.is_some() {
        let (mut sw, mut sv) = (0.0f64, 0u64);
        for (_, s) in node.children.iter() {
            let (cv, cw) = s.load();
            sv += cv as u64;
            sw += cw;
        }
        if sv > 0 {
            sw / sv as f64
        } else {
            0.0
        }
    } else {
        0.0
    };
    let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
    let mut best_nh: Option<(BalatroMove, OrderedFloat<f64>)> = None;
    let mut hopeless_count = 0u64;
    // 063: progressive widening — only the first `m` children (in this node's
    // widening order) are eligible for selection. `Off` ⇒ `m == len` ⇒ the full
    // slice, byte-identical to master. Newly-eligible unvisited children still
    // score `+∞` and get tried once as `m` grows with visits.
    let eligible = widening.eligible(total_visits, node.children.len());
    for (i, (m, s)) in node.children.iter().enumerate().take(eligible) {
        let (v, w) = s.load();
        let score = match puct {
            Some((priors, c_puct)) => {
                let q = if v > 0 { w / v as f64 } else { fpu };
                let u = c_puct * priors[i] as f64 * sqrt_total / (1.0 + v as f64);
                OrderedFloat(q + u)
            }
            None => ucb_score(v, w, ln_total, c),
        };
        if best_move.map_or(true, |(_, b)| score > b) {
            best_move = Some((*m, score));
        }
        if is_hopeless_atomic(v, w, hcfg.threshold, hcfg.z_score, hcfg.min_visits) {
            hopeless_count += 1;
        } else if best_nh.map_or(true, |(_, b)| score > b) {
            best_nh = Some((*m, score));
        }
    }
    counters.pruned_moves += hopeless_count;
    let selected = best_nh
        .or(best_move)
        .map(|(m, _)| m)
        .expect("non-empty children");

    // Apply virtual loss on the selected child.
    let sel_stats = find(&node, &selected).expect("selected must exist");
    sel_stats.visits.fetch_add(vloss, Ordering::Relaxed);

    let next_state = match scenario {
        Some(s) => state.apply_move_crn(selected, s),
        None => state.apply_move(selected, rng),
    };
    let reward = simulate(tree, member, &mut *counters, next_state, c, hcfg, vloss, greedy, leaf, mode, false, rng, scenario, widening);

    // Undo virtual loss and apply the real result. The reward is accumulated as
    // fixed point (`round(reward * REWARD_SCALE)`); for the 0/1 off-arm this is
    // `0` or `REWARD_SCALE`, i.e. exactly the old integer win increment.
    sel_stats.visits.fetch_sub(vloss, Ordering::Relaxed);
    sel_stats.visits.fetch_add(1, Ordering::Relaxed);
    let inc = (reward * REWARD_SCALE_F).round() as u64;
    if inc > 0 {
        sel_stats.wins.fetch_add(inc, Ordering::Relaxed);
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
    /// Discard-aware greedy rollout at unexpanded nodes: play the best hand when
    /// it clears the per-hand share `ceil(need / hands_left)`, else discard the
    /// chaff to build. Adopted (053) as the default; toggled off only to A/B
    /// against the old "play first enumerated move" rollout.
    greedy_rollout: bool,
    /// Optional learned value head (055 option D). When set with `lambda < 1`,
    /// expanded leaves are scored `(1-λ)·net + λ·rollout` instead of a pure
    /// rollout. `None` ⇒ the master pure-rollout leaf. `Arc` so one model is
    /// shared across the many short-lived per-game searches without re-parsing
    /// or deep-cloning the trees.
    value_model: Option<Arc<dyn LeafValue>>,
    /// Rollout weight λ for the leaf blend (055 option D). `1.0` (default) is the
    /// master path; `0.0` is pure-net; in between blends. Ignored when
    /// `value_model` is `None`.
    lambda: f64,
    /// PUCT policy-prior config (056 diagnostic). `None` (default) ⇒ plain UCB1.
    /// The D3 greedy oracle (all nodes).
    prior_cfg: Option<PriorCfg>,
    /// Teacher-visit oracle (056): an explicit `(c_puct, dist)` prior applied at
    /// the ROOT node only, set per decision from a strong search's visit shares.
    /// Takes precedence over `prior_cfg` when set. `None` (default) ⇒ unused.
    root_teacher: Option<(f64, FxHashMap<BalatroMove, f32>)>,
    /// Uniform-root PUCT (056 D4 "free win"): when `Some(c_puct)`, the root uses
    /// PUCT + FPU=parent-Q with a uniform `1/M` prior (UCB1 below). No learned
    /// signal; lowest precedence (overridden by `root_teacher`/`prior_cfg`).
    uniform_root: Option<f64>,
    /// 059 — common-random-numbers / determinization. `Some(M)` runs the search
    /// over a fixed pool of `M` shared draw scenarios so sibling-move estimates
    /// are coupled (variance reduction for the ~0.002 win-prob Q-gaps). `None`
    /// (default) ⇒ today's independent per-sim stochastic draws (byte-identical
    /// to master). `M` is the bias↔variance knob: small M ⇒ strong coupling but
    /// determinization (strategy-fusion) bias; large M ⇒ approaches stochastic.
    crn: Option<usize>,
    /// 063 — progressive widening on the move dimension. Default `Off` ⇒ the
    /// selection loop sees all children in legal-move order, byte-identical master.
    widening: WideningConfig,
    verbose: bool,
    /// When true, runs all sims on a single thread (preserves
    /// per-seed determinism for `play-many`).
    single_threaded: bool,
    last_search_stats: SearchStats,
    /// Root visit distribution from the last search, exposed via
    /// `top_moves`, `estimated_value`, and `total_visits`. The second field is
    /// the reward sum (fractional once a value net is in play), not an int count.
    last_root_stats: FxHashMap<BalatroMove, (u32, f64)>,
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
            greedy_rollout: true,
            value_model: None,
            lambda: 1.0,
            prior_cfg: None,
            root_teacher: None,
            uniform_root: None,
            crn: None,
            widening: WideningConfig::default(),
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

    /// Toggle the discard-aware greedy rollout (default on, adopted 053).
    /// Set `false` to A/B against the old "play first enumerated move" rollout.
    pub fn set_greedy_rollout(&mut self, greedy: bool) {
        self.greedy_rollout = greedy;
    }

    /// Install (or clear) the learned value head used at expanded leaves
    /// (055 option D). With a model set and `lambda < 1`, leaves are scored
    /// `(1-λ)·net + λ·rollout`; `None` restores the pure-rollout master leaf.
    pub fn set_value_model(&mut self, model: Option<Arc<dyn LeafValue>>) {
        self.value_model = model;
    }

    /// Set the rollout weight λ ∈ [0, 1] for the leaf blend (055 option D).
    /// `1.0` = pure rollout (master), `0.0` = pure net. Clamped to [0, 1].
    pub fn set_lambda(&mut self, lambda: f64) {
        self.lambda = lambda.clamp(0.0, 1.0);
    }

    /// Enable/disable the PUCT policy prior (056 diagnostic). `alpha <= 0`
    /// disables it (plain UCB1); otherwise selection uses PUCT with `c_puct` and
    /// an oracle prior placing mass `alpha` on the discard-aware greedy move.
    pub fn set_prior(&mut self, c_puct: f64, alpha: f64) {
        self.prior_cfg = if alpha > 0.0 {
            Some(PriorCfg { c_puct, alpha })
        } else {
            None
        };
    }

    /// Install (or clear) the teacher-visit oracle prior (056 H1/H2 test): an
    /// explicit per-move distribution applied at the ROOT node only, set fresh
    /// each decision from a strong search's visit shares. `Some` takes precedence
    /// over `set_prior`; `None` clears it (back to UCB1 or the greedy oracle).
    pub fn set_root_prior(&mut self, prior: Option<(f64, FxHashMap<BalatroMove, f32>)>) {
        self.root_teacher = prior;
    }

    /// Enable/disable uniform-root PUCT (056 D4 "free win"): `Some(c_puct)` makes
    /// the root use PUCT + FPU=parent-Q over a uniform `1/M` prior (UCB1 below),
    /// no learned signal. `None` (default) ⇒ plain UCB1 root. Lowest precedence.
    pub fn set_uniform_root(&mut self, c_puct: Option<f64>) {
        self.uniform_root = c_puct;
    }

    /// 059 — enable common-random-numbers / determinization. `Some(M)` (M ≥ 1)
    /// runs the search over a fixed pool of `M` shared draw scenarios so sibling
    /// moves are compared on the same sampled futures; `None`/`Some(0)` ⇒ the
    /// default independent stochastic draws (byte-identical to master).
    pub fn set_crn(&mut self, m: Option<usize>) {
        self.crn = match m {
            Some(0) => None,
            other => other,
        };
    }

    /// 063 — configure progressive widening. `mode` selects the child-ordering
    /// (off/random/heuristic); `k`,`alpha` set the schedule `m(N)=ceil(k·N^α)`.
    /// `WideningConfig::off()` (the default) restores the byte-identical master
    /// selection over all children.
    pub fn set_widening(&mut self, cfg: WideningConfig) {
        self.widening = cfg;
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
                Some(*w / *v as f64)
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
            .map(|(mv, (v, w))| (*mv, *w / *v as f64, *v))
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

        // 040: per-search arena pool. Declared BEFORE `tree` so it drops
        // LAST: every `&'h Node` the map holds stays valid for the whole
        // search, and the map (dropped first) never outlives the herd. The
        // whole tree is freed in O(1) when `herd` drops at function end.
        let herd = Herd::new();

        // 038-C: 256 shards (power of two, required) spread insert write-locks
        // across distinct keys, and a presized capacity avoids mid-search
        // resizes. Measured searches grow to ~135K–699K nodes; 1<<19 (~524K)
        // covers the insert-heavy t800/t1200 regime with load-factor headroom.
        let tree: SharedTree<'_> = DashMap::with_capacity_and_hasher_and_shard_amount(
            1 << 19,
            FxBuildHasher::default(),
            256,
        );
        let counters = SimCounters::default();
        let c = self.exploration_constant;
        let hcfg = self.hopeless_config;
        let vloss = self.virtual_loss;
        let greedy = self.greedy_rollout;
        let widening = self.widening;
        // 055 option D leaf evaluator. With no model (or λ=1) this is the master
        // pure-rollout leaf and the search is byte-identical to pre-055. `Copy`,
        // so every worker shares the borrow of the (immutable) value model.
        let leaf = match &self.value_model {
            Some(m) => LeafEval { model: Some(m.as_ref()), lambda: self.lambda },
            None => LeafEval::rollout_only(),
        };
        // 056 prior mode. Teacher (root-only explicit dist) takes precedence over
        // the D3 greedy oracle. Cloned into a local so the parallel closures
        // borrow it (not `self`, which is mutated when stats are written below).
        let root_teacher = self.root_teacher.clone();
        let prior_cfg = self.prior_cfg;
        let uniform_root = self.uniform_root;
        let mode = match &root_teacher {
            Some((c_puct, dist)) => PriorMode::Teacher { c_puct: *c_puct, dist },
            None => match prior_cfg {
                Some(cfg) => PriorMode::Greedy { c_puct: cfg.c_puct, alpha: cfg.alpha },
                None => match uniform_root {
                    Some(c_puct) => PriorMode::UniformRoot { c_puct },
                    None => PriorMode::Off,
                },
            },
        };

        // 059 — build the shared CRN scenario pool ONCE, deterministically from
        // the search seed, so every worker and (statistically) every root move is
        // evaluated against the SAME `M` draw worlds — that shared evaluation is
        // what couples sibling-move estimates. `None` ⇒ stochastic master path.
        // `Option<&[u64]>` is `Copy`, so the parallel closures capture it freely.
        let crn_pool_vec: Option<Vec<u64>> = self.crn.map(|m| {
            let mut r = WyRand::new(seed ^ 0xC121_5EED_C0DE_0059);
            (0..m.max(1)).map(|_| r.rand()).collect()
        });
        let crn_pool: Option<&[u64]> = crn_pool_vec.as_deref();

        // Each worker grabs ONE `Member` (its own bump arena) and reuses it
        // across all of its simulations — `herd.get()` locks the pool, so it
        // must be amortized, never called per node. One rayon task per worker
        // (worker_seeds has `num_threads` entries), so `get()` runs
        // `num_threads` times total.
        match limit {
            SearchLimit::Simulations(num_simulations) => {
                let per_thread: Vec<usize> = (0..num_threads)
                    .map(|i| {
                        num_simulations / num_threads
                            + if i < num_simulations % num_threads { 1 } else { 0 }
                    })
                    .collect();
                if self.single_threaded {
                    let member = herd.get();
                    for (seed, sims) in worker_seeds.into_iter().zip(per_thread) {
                        let mut local = LocalCounters::default();
                        let mut rng = WyRand::new(seed);
                        for k in 0..sims {
                            let mut sim_rng = WyRand::new(rng.rand());
                            let scenario = crn_pool.map(|p| p[k % p.len()]);
                            simulate(&tree, &member, &mut local, state.clone(), c, hcfg, vloss, greedy, leaf, mode, true, &mut sim_rng, scenario, widening);
                            local.sims += 1;
                        }
                        local.flush_into(&counters);
                    }
                } else {
                    worker_seeds
                        .into_par_iter()
                        .zip(per_thread.into_par_iter())
                        .for_each(|(seed, sims)| {
                            let member = herd.get();
                            let mut local = LocalCounters::default();
                            let mut rng = WyRand::new(seed);
                            for k in 0..sims {
                                let mut sim_rng = WyRand::new(rng.rand());
                                let scenario = crn_pool.map(|p| p[k % p.len()]);
                                simulate(&tree, &member, &mut local, state.clone(), c, hcfg, vloss, greedy, leaf, mode, true, &mut sim_rng, scenario, widening);
                                local.sims += 1;
                            }
                            local.flush_into(&counters);
                        });
                }
            }
            SearchLimit::Time(duration) => {
                if self.single_threaded {
                    let member = herd.get();
                    for seed in worker_seeds {
                        let mut local = LocalCounters::default();
                        let mut rng = WyRand::new(seed);
                        let mut k = 0usize;
                        while start.elapsed() < duration {
                            let mut sim_rng = WyRand::new(rng.rand());
                            let scenario = crn_pool.map(|p| p[k % p.len()]);
                            simulate(&tree, &member, &mut local, state.clone(), c, hcfg, vloss, greedy, leaf, mode, true, &mut sim_rng, scenario, widening);
                            local.sims += 1;
                            k += 1;
                        }
                        local.flush_into(&counters);
                    }
                } else {
                    worker_seeds.into_par_iter().for_each(|seed| {
                        let member = herd.get();
                        let mut local = LocalCounters::default();
                        let mut rng = WyRand::new(seed);
                        let mut k = 0usize;
                        while start.elapsed() < duration {
                            let mut sim_rng = WyRand::new(rng.rand());
                            let scenario = crn_pool.map(|p| p[k % p.len()]);
                            simulate(&tree, &member, &mut local, state.clone(), c, hcfg, vloss, greedy, leaf, mode, true, &mut sim_rng, scenario, widening);
                            local.sims += 1;
                            k += 1;
                        }
                        local.flush_into(&counters);
                    });
                }
            }
        }

        let elapsed = start.elapsed();

        // Aggregate root visit distribution.
        self.last_root_stats.clear();
        if let Some(root_node) = tree.get(state) {
            for (m, s) in root_node.children.iter() {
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
                let avg = if *v > 0 { *w / *v as f64 } else { 0.0 };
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
        assert!(!is_hopeless_atomic(1000, 0.0, disabled.threshold, disabled.z_score, disabled.min_visits));
    }

    #[test]
    fn test_hopeless_detection_atomic() {
        // 0 wins out of 100 visits should be hopeless under default cfg.
        assert!(is_hopeless_atomic(100, 0.0, 0.05, 1.96, 10));
        // Not enough visits → not hopeless yet.
        assert!(!is_hopeless_atomic(100, 0.0, 0.05, 1.96, 200));
        // 50% win rate → never hopeless at 5% threshold.
        assert!(!is_hopeless_atomic(100, 50.0, 0.05, 1.96, 10));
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

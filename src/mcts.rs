//! Tree-parallel MCTS with virtual loss.
//!
//! All worker threads descend a single shared `DashMap`-backed tree. Visit
//! counts and win counts are inline `AtomicU32` per `(state, action)` pair.
//! Virtual loss is applied via `fetch_add(VLOSS)` on descent and undone via
//! `fetch_sub(VLOSS) + fetch_add(1)` on backprop, so workers see each other's
//! pending visits and naturally diverge across promising branches.
//!
//! Selection is UCB1; leaves are evaluated by a node-free discard-aware greedy
//! rollout. Two prunes cut work: a Wilson upper-bound "hopeless" test drops
//! provably-losing children, and a size-gated instant-win check resolves a node
//! whose hand already clears the target.

use crate::card::{Rank, Suit};
use crate::fmt;
use crate::game::{BalatroMove, BalatroState, Outcome};
use crate::low_level::CardSet;
use crate::played_hand::HandType;
use strum::VariantArray;
use dashmap::DashMap;
use ordered_float::OrderedFloat;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
// 040: bumpalo-herd is a thread-safe pool of bump arenas. Each worker grabs
// one `Member` (a private `Bump`); allocations carry the herd's lifetime
// `'h`, so a `DashMap<.., &'h Node>` is sound with no raw pointers and no
// `unsafe`. The whole per-search tree is freed in O(1) when the `Herd`
// drops — replacing 041's per-node `triomphe::Arc` (single-alloc node + the
// per-descent refcount atomics + ~700K individual frees at search end).
use bumpalo_herd::{Herd, Member};
use std::time::{Duration, Instant};
use wyrand::WyRand;

/// The strongest UCB1 exploration constant for this game (empirically tuned).
/// The single source of truth for the default every binary should run with.
pub const DEFAULT_EXPLORATION_CONSTANT: f64 = 0.5;

// ---------------------------------------------------------------------------
// HopelessConfig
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

/// Per-edge `(visits, wins)` stats, both inline `AtomicU32`. Rewards are 0/1
/// (win/loss), so `wins` is a plain integer count: UCB and the Wilson test read
/// `wins / visits` directly, with no float in the hot selection scan. At 8 bytes
/// this packs two children per cache line — the children array is scanned in full
/// on every descent, so its density is the dominant cache axis (064).
struct AtomicStats {
    /// Includes virtual-loss "pending" visits. UCB reads this directly so
    /// concurrent descenders naturally see each other's in-flight work.
    visits: AtomicU32,
    /// Integer win count. `wins ≤ visits ≤` a few million ≪ `u32::MAX`.
    wins: AtomicU32,
}

impl AtomicStats {
    fn new() -> Self {
        Self {
            visits: AtomicU32::new(0),
            wins: AtomicU32::new(0),
        }
    }

    /// Returns `(visits, wins)` where `wins` is the integer win count as an
    /// `f64` (in `[0, visits]`), the form every UCB/pruning consumer expects.
    #[inline]
    fn load(&self) -> (u32, f64) {
        (
            self.visits.load(Ordering::Relaxed),
            self.wins.load(Ordering::Relaxed) as f64,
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
}

/// Build a node in the worker's arena: one bump allocation for the children
/// slice (filled directly from the legal-move iterator, no intermediate
/// `Vec`) and one for the node itself. `alloc_slice_fill_iter` needs an exact
/// length, so `ExactMoves` carries the O(1) move count. Returns `&'h Node`,
/// valid for the whole search (the arena only grows until it is dropped).
#[inline]
fn new_node<'h>(member: &Member<'h>, state: &BalatroState) -> &'h Node<'h> {
    let moves = ExactMoves {
        inner: state.legal_moves(),
        remaining: legal_move_count(state),
    };
    let children: &'h [(BalatroMove, AtomicStats)] =
        member.alloc_slice_fill_iter(moves.map(|m| (m, AtomicStats::new())));
    // 028/043: winning-play verdict, computed once from the just-built children.
    let score_needed = state.target_score.saturating_sub(state.score);
    let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
    let hiw = children.iter().any(|(m, _)| {
        matches!(m, BalatroMove::Play(hand)
            if hand.0.count_ones() >= min_winning_size
                && crate::game::score_hand(*hand) >= score_needed)
    });
    member.alloc(Node {
        visits: AtomicU32::new(0),
        has_instant_win: AtomicBool::new(hiw),
        children,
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
    let mut it = state.hand.hands();
    while let Some((hand, sc)) = it.next_with_score() {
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

/// Last-hand short-circuit (027): at `hands_left == 1 && discards_left == 0`
/// the outcome is deterministic given the hand — some 5-card subset clears the
/// gap (win) or none does (loss), with no draw left to change it. Returns the
/// terminal reward, or `None` when this isn't the last-hand state. Bumps the
/// caller's win/loss counters so the tree path (`simulate`) and the rollout
/// path (`playout`) resolve it identically.
#[inline]
fn resolve_last_hand(state: &BalatroState, counters: &mut LocalCounters) -> Option<f64> {
    if state.hands_left == 1 && state.discards_left == 0 {
        let score_needed = state.target_score - state.score;
        let mut it = state.hand.hands();
        while let Some((_, sc)) = it.next_with_score() {
            if sc >= score_needed {
                counters.instant_wins += 1;
                return Some(1.0);
            }
        }
        counters.instant_losses += 1;
        return Some(0.0);
    }
    None
}

/// Node-free playout to terminal from `state` (054), returning the terminal
/// reward (1.0 win / 0.0 loss). Plays the discard-aware greedy policy (053) all
/// the way down without allocating tree nodes — separating playout from tree
/// expansion is the memory fix that bounds growth to one expanded leaf per
/// simulation instead of a node per rollout step.
#[inline]
fn playout(mut state: BalatroState, counters: &mut LocalCounters, rng: &mut WyRand) -> f64 {
    loop {
        match state.outcome() {
            Outcome::Win => return 1.0,
            Outcome::Loss => return 0.0,
            Outcome::Undecided => {}
        }
        if let Some(reward) = resolve_last_hand(&state, counters) {
            return reward;
        }
        // A winning play, if one exists, is the max-score hand and clears
        // `per_hand_need`, so the greedy move takes it and wins next loop.
        let mv = discard_aware_greedy_move(&state);
        state = state.apply_move(mv, rng);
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

/// Wilson upper-bound "hopeless" test: prune a child whose win-rate upper
/// confidence bound is below `threshold`. Rewards are Bernoulli 0/1, so the
/// Wilson interval is exact here.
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
// Line projection — what the recommended move tends to play out as
// ---------------------------------------------------------------------------

/// Aggregate over many sampled play-outs of the search's own greedy policy,
/// starting from a fixed first move. Built for the advisor/teaching surface
/// (`assist`, `balatro`): it answers "if I make this move, what hands do I
/// tend to end up playing, and how often does the line win?" rather than
/// driving search. Distributions are over `HandType` (index = `HandType as u8`).
#[derive(Clone, Default)]
pub struct LineStats {
    /// Number of play-outs sampled for this move.
    pub samples: usize,
    /// How many of those play-outs reached the target.
    pub wins: usize,
    /// Total Play moves made across all samples.
    pub total_plays: u64,
    /// Total Discard moves made across all samples.
    pub total_discards: u64,
    /// Count of Play moves of each hand type, summed over all samples.
    pub plays_by_type: [u64; 9],
    /// Count of *winning* lines whose strongest played hand was this type — the
    /// "goal" the move wins with (one tally per winning play-out). Conditioned
    /// on wins: a losing line's best play is debris, not a target, so it is not
    /// counted here. Sums to `wins`. This is the teaching distribution: it's
    /// grouped at the coarse `HandType` level on purpose, because the per-rank
    /// specifics fragment one plan across many tiny buckets ("9-J" vs "J-9 Full
    /// House" are the same boat) and make a fragmenting type look rarer than a
    /// non-fragmenting one (a flush has only 4 suits).
    pub goal_by_type: [u64; 9],
    /// Suit tally of winning lines whose goal was a flush (plain or straight),
    /// indexed by `Suit as usize`. Lets the breakdown annotate which flush to
    /// chase — "flush (♥)" — without rank fragmentation.
    pub flush_suits: [u64; 4],
    /// Per-coarse-type tally of the goal's *defining rank* (`[type][rank]`, see
    /// [`fmt::primary_rank`]). Lets the breakdown annotate the dominant specific
    /// of each row — "four of a kind (7s)", "full house (Ks)" — parallel to the
    /// flush suit, again without splitting the distribution by rank.
    pub goal_ranks: [[u64; 13]; 9],
}

impl LineStats {
    pub fn win_rate(&self) -> f64 {
        if self.samples == 0 { 0.0 } else { self.wins as f64 / self.samples as f64 }
    }
    pub fn avg_plays(&self) -> f64 {
        if self.samples == 0 { 0.0 } else { self.total_plays as f64 / self.samples as f64 }
    }
    pub fn avg_discards(&self) -> f64 {
        if self.samples == 0 { 0.0 } else { self.total_discards as f64 / self.samples as f64 }
    }

    fn ranked(arr: &[u64; 9], denom: f64) -> Vec<(HandType, f64)> {
        let mut v: Vec<(HandType, f64)> = (0..9u8)
            .filter(|&i| arr[i as usize] > 0)
            .map(|i| (HandType::from_u8(i), arr[i as usize] as f64 / denom))
            .collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v
    }

    /// Per-line "goal" hand (strongest hand a *winning* line played), as a
    /// fraction of winning lines — "when this move wins, what does it win
    /// with?". Conditioned on wins, so losing-line debris doesn't masquerade as
    /// a target; the win *rate* is reported separately.
    pub fn goals_ranked(&self) -> Vec<(HandType, f64)> {
        Self::ranked(&self.goal_by_type, self.wins.max(1) as f64)
    }
    /// Each hand type as a fraction of all Play moves made down this line.
    pub fn plays_ranked(&self) -> Vec<(HandType, f64)> {
        Self::ranked(&self.plays_by_type, self.total_plays.max(1) as f64)
    }

    /// Display labels for the goal distribution, coarse-type-grouped to match
    /// the intent headline, as a fraction of *winning* lines, most common
    /// first. Each row is annotated with its dominant specific — the flush suit
    /// ("flush (♥)") or the defining rank ("four of a kind (7s)", "full house
    /// (Ks)", "straight (to Q)") — the part that teaches what to chase, without
    /// splitting the distribution by it. Ties broken by label for determinism.
    pub fn goals_display(&self) -> Vec<(String, f64)> {
        let denom = self.wins.max(1) as f64;
        let mut v: Vec<(String, f64)> = (0..9u8)
            .filter(|&i| self.goal_by_type[i as usize] > 0)
            .map(|i| {
                let ht = HandType::from_u8(i);
                let frac = self.goal_by_type[i as usize] as f64 / denom;
                let label = match self.goal_specifier(ht) {
                    Some(spec) => format!("{} ({spec})", fmt::hand_name(ht)),
                    None => fmt::hand_name(ht).to_string(),
                };
                (label, frac)
            })
            .collect();
        v.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        v
    }

    /// The parenthetical specific to annotate a goal row with: the dominant
    /// flush suit, or the dominant defining rank rendered to taste per type.
    fn goal_specifier(&self, ht: HandType) -> Option<String> {
        match ht {
            // Single-identity types: one rank or one suit names the whole hand.
            HandType::Flush | HandType::StraightFlush => self.dominant_flush_suit().map(|s| s.to_string()),
            HandType::FourOfAKind | HandType::ThreeOfAKind | HandType::Pair => {
                self.dominant_rank(ht).map(|r| format!("{r}s"))
            }
            HandType::Straight => self.dominant_rank(ht).map(|r| format!("to {r}")),
            // Two-rank hands: a single dominant rank can't name them honestly
            // (a full house is "tens full of nines", not "tens"), and the second
            // rank varies across the aggregated winning lines, so leave them
            // plain rather than print a misleading tag.
            HandType::FullHouse | HandType::TwoPair | HandType::HighCard => None,
        }
    }

    /// The suit most winning flush-lines chased, for annotating the flush row.
    fn dominant_flush_suit(&self) -> Option<Suit> {
        let (i, &best) = self.flush_suits.iter().enumerate().max_by_key(|&(_, &c)| c)?;
        if best == 0 { None } else { Some(Suit::VARIANTS[i]) }
    }

    /// The most common defining rank among winning goals of type `ht`.
    fn dominant_rank(&self, ht: HandType) -> Option<Rank> {
        let hist = &self.goal_ranks[ht as usize];
        let (i, &best) = hist.iter().enumerate().max_by_key(|&(_, &c)| c)?;
        if best == 0 { None } else { Some(Rank::VARIANTS[i]) }
    }

    /// Classify the win-conditioned goal distribution into a committed plan, a
    /// two-way fork, or a diffuse fish — the shared basis for the intent line.
    /// Committed requires a clear leader (a fragmenting type summed across its
    /// ranks can top the list at a low absolute share, so a bare argmax would
    /// over-claim); two-way requires two real, comparable options.
    fn goal_shape(&self) -> GoalShape {
        // A committed plan needs both an absolute floor and a clear margin over
        // the runner-up, so a 35%-leader-in-a-flat-field doesn't read as a plan.
        const DOMINANT_FRAC: f64 = 0.40;
        const DOMINANT_RATIO: f64 = 1.5;
        // Two goals each this common, and close enough in weight, read as a
        // deliberate fork rather than one plan plus noise.
        const TWOWAY_MIN: f64 = 0.25;
        const TWOWAY_CLOSE: f64 = 0.60;

        let g = self.goals_ranked();
        match (g.first(), g.get(1)) {
            (Some(&(t1, f1)), second) => {
                let f2 = second.map_or(0.0, |&(_, f)| f);
                if f1 >= DOMINANT_FRAC && f1 >= DOMINANT_RATIO * f2 {
                    GoalShape::Committed(t1)
                } else if let Some(&(t2, f2)) = second {
                    if f1 >= TWOWAY_MIN && f2 >= TWOWAY_MIN && f2 >= TWOWAY_CLOSE * f1 {
                        GoalShape::TwoWay(t1, t2)
                    } else {
                        GoalShape::Diffuse
                    }
                } else {
                    // Only one goal type appeared, but below the dominance floor
                    // (few wins) — still the only thing it wins with.
                    GoalShape::Committed(t1)
                }
            }
            (None, _) => GoalShape::Diffuse,
        }
    }

    /// One first-person sentence describing what this move is reaching for,
    /// inferred from the *shape* of the goal distribution over sampled lines —
    /// the teaching headline. A concentrated distribution reads as a committed
    /// plan ("hunting a flush"); two co-dominant goals as deliberately keeping
    /// options open; a flat distribution as an uncommitted fish with no
    /// direction. For a Play, the move's own hand is contrasted against the
    /// line's modal goal so a weak hand played en route to a stronger one reads
    /// as a stepping stone rather than the target.
    ///
    /// `mv` is the move this `LineStats` was collected for; `hands_left` is the
    /// root count, so the final play reads as a commitment, not a fish. Stays
    /// at the coarse `HandType` level for clean prose — the suit/rank specifics
    /// live in the `hunting:` detail line.
    pub fn intent_line(&self, mv: &BalatroMove, hands_left: u8) -> String {
        // No sampled line wins → there is no goal distribution to read. Say so
        // plainly rather than inventing a plan (the goal stats are conditioned
        // on wins, so they're empty here).
        if self.wins == 0 {
            return match mv {
                BalatroMove::Play(h) => format!(
                    "Playing {} — no sampled line reaches the target from here.",
                    fmt::hand_phrase(HandType::classify_hand(*h))
                ),
                BalatroMove::Discard(_) => {
                    "No winning line found — every sampled line loses.".to_string()
                }
            };
        }

        let shape = self.goal_shape();
        match mv {
            BalatroMove::Play(h) => {
                let played = HandType::classify_hand(*h);
                if hands_left <= 1 {
                    // The final play ends the game; it's a commitment whatever
                    // the distribution says.
                    return format!("Playing {} — last hand, going for the score.", fmt::hand_phrase(played));
                }
                // Only call it "fishing for X" when X is a genuinely dominant
                // goal *stronger* than the hand being played; otherwise the move
                // is either banking points toward no single target, or already
                // the hand the line wins with.
                match shape {
                    GoalShape::Committed(t) if t > played => {
                        format!("Playing {} now — fishing for {}.", fmt::hand_phrase(played), fmt::hand_phrase(t))
                    }
                    GoalShape::TwoWay(a, b) if a > played && b > played => {
                        format!(
                            "Playing {} now — fishing for {} or {}.",
                            fmt::hand_phrase(played),
                            fmt::hand_phrase(a),
                            fmt::hand_phrase(b)
                        )
                    }
                    GoalShape::TwoWay(a, b) if a > played || b > played => {
                        let up = if a > played { a } else { b };
                        format!("Playing {} now — fishing for {}.", fmt::hand_phrase(played), fmt::hand_phrase(up))
                    }
                    _ if self.upside_above(played) >= 0.25 => {
                        // Diffuse, or a committed/two-way goal no stronger than
                        // what's being played, but a meaningful share of wins
                        // still upgrade — banking now, no single target.
                        format!("Playing {} now — banking points, fishing for a bigger hand.", fmt::hand_phrase(played))
                    }
                    _ => format!("Committing to {}.", fmt::hand_phrase(played)),
                }
            }
            BalatroMove::Discard(_) => match shape {
                GoalShape::Committed(t) => format!("Discarding to hunt {}.", fmt::hand_phrase(t)),
                GoalShape::TwoWay(a, b) => {
                    format!("Discarding to keep both {} and {} open.", fmt::hand_phrase(a), fmt::hand_phrase(b))
                }
                GoalShape::Diffuse => {
                    "This hand points nowhere — discarding to churn for a better direction.".to_string()
                }
            },
        }
    }

    /// Fraction of winning lines whose goal is *stronger* than `played` — how
    /// much of the upside a stepping-stone play is reaching toward.
    fn upside_above(&self, played: HandType) -> f64 {
        self.goals_ranked().iter().filter(|(t, _)| *t > played).map(|(_, f)| f).sum()
    }

    /// Compact human-readable lines for the advisor to print under a move: the
    /// narrated intent (headline), the line's win/length stats, and the
    /// specific goal breakdown as a secondary detail.
    pub fn summary_lines(&self, mv: &BalatroMove, hands_left: u8) -> Vec<String> {
        let hunting = self
            .goals_display()
            .iter()
            .take(4)
            .map(|(h, f)| format!("{h} {:.0}%", f * 100.0))
            .collect::<Vec<_>>()
            .join(" · ");
        vec![
            self.intent_line(mv, hands_left),
            format!(
                "line: win {:.0}%   {:.1} plays · {:.1} discards   ({} samples)",
                self.win_rate() * 100.0,
                self.avg_plays(),
                self.avg_discards(),
                self.samples
            ),
            format!("hunting: {hunting}"),
        ]
    }
}

/// The shape of a win-conditioned goal distribution: a single committed plan, a
/// genuine two-way fork, or a diffuse field with no clear target. Produced by
/// `LineStats::goal_shape` and consumed by `intent_line`.
enum GoalShape {
    Committed(HandType),
    TwoWay(HandType, HandType),
    Diffuse,
}

/// One sampled play-out's tally: outcome, hand-type counts, discard count, and
/// the strongest hand the line played (its "goal", `None` if it played none).
struct LineSample {
    won: bool,
    plays: [u64; 9],
    discards: u32,
    goal: Option<CardSet>,
}

/// The move the search would actually make at this node: the most-visited
/// child (the same argmax `best_move` uses), win rate breaking ties. Returns
/// `None` if no child has been visited (a just-expanded leaf), so the caller
/// can fall back to the greedy policy.
#[inline]
fn tree_policy_move(node: &Node) -> Option<BalatroMove> {
    let mut best: Option<(BalatroMove, u32, f64)> = None;
    for (m, s) in node.children.iter() {
        let (v, w) = s.load();
        if v == 0 {
            continue;
        }
        let wr = w / v as f64;
        let take = match best {
            None => true,
            Some((_, bv, bwr)) => v > bv || (v == bv && wr > bwr),
        };
        if take {
            best = Some((*m, v, wr));
        }
    }
    best.map(|(m, _, _)| m)
}

/// Sample one play-out: apply `first`, then follow the tree's greedy policy
/// (most-visited child) at every state still in the tree, sampling draws with
/// `rng`, until terminal. Where the line leaves the tree the search built, fall
/// back to the discard-aware greedy policy — exactly the rollout MCTS itself
/// uses — so the projection stays faithful past the tree's frontier.
fn walk_line(tree: &SharedTree, root: &BalatroState, first: BalatroMove, rng: &mut WyRand) -> LineSample {
    let mut plays = [0u64; 9];
    let mut discards = 0u32;
    // Strongest hand played so far: (type, score, cards), type-then-score order.
    let mut goal: Option<(HandType, u16, CardSet)> = None;
    let mut state = root.clone();
    let mut mv = first;
    loop {
        match mv {
            BalatroMove::Play(h) => {
                let ht = HandType::classify_hand(h);
                plays[ht as usize] += 1;
                let sc = crate::game::score_hand(h);
                let stronger = goal.map_or(true, |(gt, gs, _)| ht > gt || (ht == gt && sc > gs));
                if stronger {
                    goal = Some((ht, sc, h));
                }
            }
            BalatroMove::Discard(_) => discards += 1,
        }
        state = state.apply_move(mv, rng);
        let goal_cards = goal.map(|(_, _, h)| h);
        match state.outcome() {
            Outcome::Win => return LineSample { won: true, plays, discards, goal: goal_cards },
            Outcome::Loss => return LineSample { won: false, plays, discards, goal: goal_cards },
            Outcome::Undecided => {}
        }
        let node = tree.get(&state).map(|r| *r);
        mv = node
            .and_then(tree_policy_move)
            .unwrap_or_else(|| discard_aware_greedy_move(&state));
    }
}

/// For each candidate first move, sample `samples` play-outs and aggregate into
/// a `LineStats`. Cheap relative to the search itself (samples × depth ≤ a few
/// thousand `apply_move`s per move), and runs while the tree is still alive.
fn collect_line_stats(
    tree: &SharedTree,
    root: &BalatroState,
    candidates: &[BalatroMove],
    samples: usize,
    seed: u64,
) -> FxHashMap<BalatroMove, LineStats> {
    let mut out = FxHashMap::default();
    let mut rng = WyRand::new(seed);
    for &first in candidates {
        let mut stats = LineStats::default();
        for _ in 0..samples {
            let s = walk_line(tree, root, first, &mut rng);
            stats.samples += 1;
            if s.won {
                stats.wins += 1;
            }
            stats.total_discards += s.discards as u64;
            for i in 0..9 {
                if s.plays[i] > 0 {
                    stats.plays_by_type[i] += s.plays[i];
                    stats.total_plays += s.plays[i];
                }
            }
            // The strongest hand the line played — the move's "goal" — but only
            // for lines that WON. A losing line's strongest play is debris (it
            // churned, found nothing, and dumped a sub-target hand on its last
            // play); counting it would label "2 High" as an aspiration. The
            // teaching question is "when this move wins, what does it win with?"
            // so the distribution is conditioned on wins; the win *rate* is
            // tracked separately above.
            if s.won {
                if let Some(h) = s.goal {
                    let ht = HandType::classify_hand(h);
                    stats.goal_by_type[ht as usize] += 1;
                    // Remember the goal's dominant specific so the breakdown can
                    // annotate what to chase — the suit for flushes, the defining
                    // rank for everything else — without splitting the
                    // distribution by it (that fragmentation was the bug coarse
                    // grouping fixed).
                    let scoring = ht.matching_cards(h).unwrap_or(h);
                    if matches!(ht, HandType::Flush | HandType::StraightFlush) {
                        if let Some(c) = scoring.iter().next() {
                            stats.flush_suits[c.suit() as usize] += 1;
                        }
                    }
                    if let Some(r) = fmt::primary_rank(ht, scoring) {
                        stats.goal_ranks[ht as usize][r as usize] += 1;
                    }
                }
            }
        }
        out.insert(first, stats);
    }
    out
}

// ---------------------------------------------------------------------------
// Search — one simulation's worth of tree descent
// ---------------------------------------------------------------------------

/// The search-invariant context threaded through a single worker's
/// simulations: the shared tree, this worker's arena `Member`, and the tuned
/// constants (`c`, hopeless config, virtual loss). Built once per worker in
/// `best_move_impl`; only `(counters, state, rng)` vary per recursive descent.
/// Collapsing the invariants here is what keeps `simulate` a 3-arg method
/// instead of the 8-arg free function it grew into — and gives a future lever
/// one struct to extend rather than a recursive signature to re-thread.
struct Search<'a, 'h> {
    tree: &'a SharedTree<'h>,
    member: &'a Member<'h>,
    c: f64,
    hcfg: HopelessConfig,
    vloss: u32,
}

impl<'h> Search<'_, 'h> {
    fn simulate(&self, counters: &mut LocalCounters, state: BalatroState, rng: &mut WyRand) -> f64 {
        match state.outcome() {
            Outcome::Win | Outcome::Loss => return state.terminal_reward(),
            Outcome::Undecided => {}
        }

        // Last-hand short-circuit (027): no UCB selection needed, the outcome
        // is deterministic given the hand.
        if let Some(reward) = resolve_last_hand(&state, counters) {
            return reward;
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
        let visit = if let Some(existing) = self.tree.get(&state) {
            counters.tree_hits += 1;
            Visit::Select(*existing)
        } else {
            // Miss: `entry()` re-checks under the write lock, so a node inserted by
            // another worker between our `get()` and here is found (Occupied), never
            // double-inserted — and only the worker that wins the Vacant slot expands.
            match self.tree.entry(state.clone()) {
                dashmap::mapref::entry::Entry::Occupied(o) => {
                    counters.tree_hits += 1;
                    Visit::Select(*o.get())
                }
                dashmap::mapref::entry::Entry::Vacant(v) => {
                    let n = new_node(self.member, &state);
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
                return playout(state, counters, rng);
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

        // Selection over atomic-snapshot stats via UCB1: unvisited children score
        // `+∞` so each is expanded once before exploitation begins. `best_move` is the
        // overall argmax; `best_nh` excludes children the Wilson test flags hopeless,
        // and is preferred unless every child is hopeless (then fall back to `best_move`).
        let ln_total = (total_visits as f64).ln();
        let mut best_move: Option<(BalatroMove, OrderedFloat<f64>)> = None;
        let mut best_nh: Option<(BalatroMove, OrderedFloat<f64>)> = None;
        let mut hopeless_count = 0u64;
        for (m, s) in node.children.iter() {
            let (v, w) = s.load();
            let score = ucb_score(v, w, ln_total, self.c);
            if best_move.map_or(true, |(_, b)| score > b) {
                best_move = Some((*m, score));
            }
            if is_hopeless_atomic(v, w, self.hcfg.threshold, self.hcfg.z_score, self.hcfg.min_visits) {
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
        let sel_stats = find(node, &selected).expect("selected must exist");
        sel_stats.visits.fetch_add(self.vloss, Ordering::Relaxed);

        let next_state = state.apply_move(selected, rng);
        let reward = self.simulate(counters, next_state, rng);

        // Undo virtual loss and apply the real result: the reward is 0.0/1.0, so
        // `inc` is 0 or 1 added to the integer win count.
        sel_stats.visits.fetch_sub(self.vloss, Ordering::Relaxed);
        sel_stats.visits.fetch_add(1, Ordering::Relaxed);
        let inc = reward.round() as u32;
        if inc > 0 {
            sel_stats.wins.fetch_add(inc, Ordering::Relaxed);
        }

        reward
    }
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
    /// Root visit distribution from the last search, exposed via `top_moves`,
    /// `estimated_value`, and `total_visits`: per move, `(visits, win_count)`.
    last_root_stats: FxHashMap<BalatroMove, (u32, f64)>,
    /// Line-projection config (advisor/teaching): sample this many play-outs of
    /// the search's greedy policy per move, for the top `line_top` moves by
    /// visits. `line_samples == 0` disables it (the default — pure search pays
    /// nothing). Populated into `last_line_stats` at the end of a search.
    line_samples: usize,
    line_top: usize,
    last_line_stats: FxHashMap<BalatroMove, LineStats>,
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
            line_samples: 0,
            line_top: 0,
            last_line_stats: FxHashMap::default(),
        }
    }

    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    pub fn set_single_threaded(&mut self, single_threaded: bool) {
        self.single_threaded = single_threaded;
    }

    /// Enable line projection: after the search, sample `samples` greedy
    /// play-outs for each of the top `top_moves` root moves (by visits) and
    /// expose the aggregates via `line_stats`. `samples == 0` disables it.
    pub fn set_line_samples(&mut self, samples: usize, top_moves: usize) {
        self.line_samples = samples;
        self.line_top = top_moves;
    }

    /// Projected-line aggregates for `mv` from the last search, if line
    /// projection was enabled and `mv` was among the projected top moves.
    pub fn line_stats(&self, mv: &BalatroMove) -> Option<&LineStats> {
        self.last_line_stats.get(mv)
    }

    pub fn best_move(&mut self, state: &BalatroState, num_simulations: usize, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Simulations(num_simulations), seed)
    }

    pub fn best_move_timed(&mut self, state: &BalatroState, max_duration: Duration, seed: u64) -> BalatroMove {
        self.best_move_impl(state, SearchLimit::Time(max_duration), seed)
    }

    pub fn last_search_stats(&self) -> &SearchStats {
        &self.last_search_stats
    }

    pub fn estimated_value(&self, mv: &BalatroMove) -> Option<f64> {
        self.last_root_stats.get(mv).and_then(|(v, w)| {
            if *v == 0 {
                None
            } else {
                Some(*w / *v as f64)
            }
        })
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
                eprintln!("[MCTS] immediate win — skipping search");
            }
            return best_move;
        }
        if let Some(loss_move) = state.try_enumerate_definitive_loss() {
            if self.verbose {
                eprintln!("[MCTS] definitive loss at root — skipping search");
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

        // One worker: grab ONE `Member` (its own bump arena) and reuse it across
        // all of its simulations — `herd.get()` locks the pool, so it is amortized
        // here, never called per node. Runs sims until `stop(i)` (i = sims done so
        // far), then folds its thread-local counters into the shared totals once.
        // The stop predicate is the only thing the two search limits differ in.
        let run_worker = |seed: u64, stop: &dyn Fn(usize) -> bool| {
            let member = herd.get();
            let search = Search { tree: &tree, member: &member, c, hcfg, vloss };
            let mut local = LocalCounters::default();
            let mut rng = WyRand::new(seed);
            let mut i = 0usize;
            while !stop(i) {
                let mut sim_rng = WyRand::new(rng.rand());
                search.simulate(&mut local, state.clone(), &mut sim_rng);
                local.sims += 1;
                i += 1;
            }
            local.flush_into(&counters);
        };

        // One rayon task per worker (`worker_seeds` has `num_threads` entries).
        match limit {
            SearchLimit::Simulations(num_simulations) => {
                // Split the sim budget across workers, remainder to the first few.
                let per_thread: Vec<usize> = (0..num_threads)
                    .map(|i| {
                        num_simulations / num_threads
                            + if i < num_simulations % num_threads { 1 } else { 0 }
                    })
                    .collect();
                if self.single_threaded {
                    for (seed, sims) in worker_seeds.into_iter().zip(per_thread) {
                        run_worker(seed, &move |i| i >= sims);
                    }
                } else {
                    worker_seeds
                        .into_par_iter()
                        .zip(per_thread.into_par_iter())
                        .for_each(|(seed, sims)| run_worker(seed, &move |i| i >= sims));
                }
            }
            SearchLimit::Time(duration) => {
                let stop = |_: usize| start.elapsed() >= duration;
                if self.single_threaded {
                    for seed in worker_seeds {
                        run_worker(seed, &stop);
                    }
                } else {
                    worker_seeds.into_par_iter().for_each(|seed| run_worker(seed, &stop));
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

        // Line projection (advisor/teaching): while the tree is still alive,
        // sample greedy play-outs for the top moves so callers can show what
        // each recommended move tends to develop into. Off by default.
        self.last_line_stats.clear();
        if self.line_samples > 0 && self.line_top > 0 && !self.last_root_stats.is_empty() {
            let mut cands: Vec<(BalatroMove, u32)> = self
                .last_root_stats
                .iter()
                .filter(|(_, (v, _))| *v > 0)
                .map(|(m, (v, _))| (*m, *v))
                .collect();
            cands.sort_by(|a, b| b.1.cmp(&a.1));
            cands.truncate(self.line_top);
            let moves: Vec<BalatroMove> = cands.into_iter().map(|(m, _)| m).collect();
            // Deterministic given `seed`, independent of the worker streams.
            let line_seed = seed ^ 0x9E37_79B9_7F4A_7C15;
            self.last_line_stats = collect_line_stats(&tree, state, &moves, self.line_samples, line_seed);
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
                "[MCTS] {} simulations in {:.2}s ({} sims/sec)",
                fmt::commas(s.total_simulations),
                s.elapsed.as_secs_f64(),
                fmt::commas(s.simulations_per_second().round() as u64),
            );
            eprintln!(
                "[MCTS] tree: {} nodes · {} transposition hits",
                fmt::commas(s.tree_nodes as u64),
                fmt::commas(s.tree_hits),
            );
            eprintln!(
                "[MCTS] pruning: {} hopeless · {} instant wins · {} instant losses",
                fmt::commas(s.pruned_moves),
                fmt::commas(s.instant_wins),
                fmt::commas(s.instant_losses),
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
                    "[MCTS] best move: {} visits, {:.2}% win rate",
                    fmt::commas(*v as u64),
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
    fn test_line_stats_collected_when_enabled() {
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
        let state = BalatroState::new(300, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(0.5);
        mcts.set_single_threaded(true);
        mcts.set_line_samples(200, 3);
        let best = mcts.best_move(&state, 1000, 42);
        // The chosen move is among the top-by-visits, so it has a projection.
        let ls = mcts.line_stats(&best).expect("best move should have line stats");
        assert_eq!(ls.samples, 200);
        assert!(ls.wins <= ls.samples);
        // Every sampled line plays at least one hand, so totals are populated
        // and a goal hand type was recorded for each line.
        assert!(ls.total_plays >= ls.samples as u64);
        // Goals are conditioned on wins: the coarse tally sums to exactly `wins`.
        assert_eq!(ls.goal_by_type.iter().sum::<u64>(), ls.wins as u64);
        // A winning move surfaces at least one displayable goal.
        assert!(!ls.goals_display().is_empty());
        assert_eq!(ls.summary_lines(&best, state.hands_left).len(), 3);
    }

    #[test]
    fn test_goals_display_groups_coarse_and_annotates_flush_suit() {
        // 60 wins via flushes (mostly hearts), 40 via full houses. The display
        // groups by coarse type (no rank fragmentation) and tags the flush suit.
        let mut ls = LineStats { wins: 100, ..Default::default() };
        ls.goal_by_type[HandType::Flush as usize] = 60;
        ls.goal_by_type[HandType::FullHouse as usize] = 40;
        ls.flush_suits[Suit::Hearts as usize] = 45;
        ls.flush_suits[Suit::Spades as usize] = 15;
        let display = ls.goals_display();
        // Flush leads (0.60), full house second (0.40); flush is suit-annotated.
        assert_eq!(display[0], ("flush (♥)".to_string(), 0.60));
        assert_eq!(display[1], ("full house".to_string(), 0.40));
    }

    #[test]
    fn test_intent_line_classifies_shape() {
        use Rank::*;
        use Suit::*;
        // Helper: a LineStats whose winning lines have the given coarse-goal
        // distribution. Goals are conditioned on wins, so `wins` is the sum of
        // the goal counts (every winning line contributes exactly one goal).
        let with_goals = |goals: &[(HandType, u64)]| {
            let mut ls = LineStats::default();
            for &(t, n) in goals {
                ls.goal_by_type[t as usize] = n;
                ls.wins += n as usize;
            }
            ls.samples = ls.wins + 10; // some losing lines too; irrelevant to goals
            ls
        };
        let discard = BalatroMove::Discard(cs(&[(Spades, Two)]));

        // One coarse goal carrying most winning lines → committed plan.
        let committed = with_goals(&[(HandType::Flush, 80), (HandType::Straight, 10)]);
        assert_eq!(committed.intent_line(&discard, 3), "Discarding to hunt a flush.");

        // Two co-dominant goals (each < 50% of wins, close to each other) →
        // keeping options open. Flush (idx 5) outranks Straight (idx 4) so it
        // leads when counts are close. The third bucket keeps both below the
        // dominant threshold.
        let twoway =
            with_goals(&[(HandType::Flush, 38), (HandType::Straight, 36), (HandType::Pair, 26)]);
        assert_eq!(
            twoway.intent_line(&discard, 3),
            "Discarding to keep both a flush and a straight open."
        );

        // Flat distribution (top goal < 25% of wins) → no direction, churning.
        let fishing = with_goals(&[
            (HandType::Pair, 24),
            (HandType::TwoPair, 22),
            (HandType::Flush, 20),
            (HandType::Straight, 18),
            (HandType::ThreeOfAKind, 16),
        ]);
        assert_eq!(
            fishing.intent_line(&discard, 3),
            "This hand points nowhere — discarding to churn for a better direction."
        );

        // Play a weak hand while the line's modal goal is stronger → stepping stone.
        let play_pair = BalatroMove::Play(cs(&[(Spades, King), (Hearts, King)]));
        let stepping = with_goals(&[(HandType::FullHouse, 60)]);
        assert_eq!(
            stepping.intent_line(&play_pair, 3),
            "Playing a pair now — fishing for a full house."
        );

        // The final hand reads as a commitment regardless of the distribution.
        assert_eq!(
            stepping.intent_line(&play_pair, 1),
            "Playing a pair — last hand, going for the score."
        );

        // Playing the hand the line was built around → commitment.
        let play_flush =
            BalatroMove::Play(cs(&[(Hearts, Two), (Hearts, Five), (Hearts, Eight), (Hearts, Jack), (Hearts, King)]));
        let commit = with_goals(&[(HandType::Flush, 70)]);
        assert_eq!(commit.intent_line(&play_flush, 3), "Committing to a flush.");

        // No winning line sampled → no goal distribution to read; say so plainly
        // rather than naming a phantom plan.
        let hopeless = LineStats { samples: 100, wins: 0, ..Default::default() };
        assert_eq!(
            hopeless.intent_line(&discard, 3),
            "No winning line found — every sampled line loses."
        );
    }

    #[test]
    fn test_line_stats_empty_when_disabled() {
        use Rank::*;
        use Suit::*;
        let hand = cs(&[(Spades, Two), (Hearts, Three), (Clubs, Four), (Diamonds, Five)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(300, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::new(0.5);
        mcts.set_single_threaded(true);
        let best = mcts.best_move(&state, 500, 42);
        assert!(mcts.line_stats(&best).is_none(), "disabled by default");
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

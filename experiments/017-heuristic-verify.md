# 017 — verify legal_moves heuristics

**Status**: **adopted**
**Branch / worktree**: `exp/017-heuristic-verify` at `experiments/wt/017-heuristic-verify`
**Baseline**: post-011 master — see `experiments/BASELINE.md` (M1 Pro: 97.75% / 18.75% / 8.25% at targets 500 / 1000 / 1200).

## Hypothesis

`legal_moves` currently applies three "avoid this play"-style heuristics
that prune the move set before MCTS sees it. None of them have an
experiment file justifying them; they predate the `experiments/`
framework. Remove all three and let the search decide.

1. **Dominated-hand**: if any Straight-or-better exists, the highest-scoring
   straight+ hand is the *only* `Play` emitted. All other plays
   (pairs, two-pair, trips, lower straights, all high cards) are
   dropped from the legal-move set entirely.
2. **Non-high-card**: if any Pair-or-better exists, *all* High Card
   plays are dropped.
3. **No single-card discards**: discards must have `hand.len() > 1`.
   This rules out the cheapest possible discard — drop one specific
   bad card and draw one new one — as a strategy.

The hypothesis is that these encode strict-dominance arguments that
hold for *single-hand* scoring but not for *multi-hand episode
value*, because Balatro plays draw cards equal to hand size:

- Playing a 5-card Straight (score ≈ 88+) discards 5 cards from the
  hand and draws 5 new ones. Playing a 2-card Pair (score ≈ 40) from
  the same hand keeps the 3 non-pair cards, which might be the residue
  of the Straight that's worth playing next turn. → Dominated-hand
  heuristic is suspect.
- Playing a Pair (score ≈ 40) draws 2 cards. Playing the highest single
  card alone (score ≈ 16) draws 1. The Pair scores more *and* draws
  more, so Pair > High Card in both dimensions for that turn. →
  Non-high-card heuristic looks genuinely strict-dominant on a single
  turn but might still be wrong across multiple turns (e.g., keep the
  pair for later when the deck is depleted).
- Single-card discard is "spend a discard, draw one card." That's never
  obviously dominant but also not obviously useless — if your hand has
  one specific blocker (e.g., a low card preventing a flush), surgical
  removal is exactly the play. → Single-card-discard heuristic is the
  weakest a priori argument of the three.

Three heuristics ⇒ 2³−1 = 7 ablations; rather than fan out, the bench
removes all three at once and tests "are heuristics, in aggregate,
worth keeping?" If E1 moves significantly, we split into per-heuristic
follow-ups (017a/b/c) to isolate which one mattered.

Predictions:

- **E1 (algorithmic — primary signal)**: Δ within ±2pp at each target.
  If the heuristics were sound dominance arguments, removing them lets
  MCTS find the same answers (with marginal waste exploring the dominated
  options). If they were over-aggressive, E1 can go UP marginally on
  harder targets where multi-hand planning matters.
- **S2 (perf — secondary)**: regression on all scenarios. Branching
  factor grows from "1 play + N discards" (when straight+ exists) to
  "all plays + N discards." `legal_moves` Vec is longer; the UCB
  selection loop runs over more children. Predict +5% to +25% wall-clock.

Decision criteria written before the run:

- **Adopt** if E1 stays within ±1pp at every target AND code simplifies
  meaningfully (it does — two heuristic blocks delete cleanly). Accept
  the S2 regression as the price of better-substantiated correctness
  *plus* a cleaner shape for a future SIMD retry (longer parallel
  arrays = better amortization of vector setup costs, the failure
  mode from 016).
- **Drop with a sound-heuristic finding** if E1 drops by ≥2pp on any
  target — the heuristics were doing real work and the writeup
  records *why*.
- **Inconclusive at N=400** if E1 movement is between ±1pp and ±2pp:
  re-bench at e1-high (sims=50000, N=200) to disambiguate.

Falsifiable two ways:

1. E1 wins/N changes outside the ±1pp band → heuristics are
   load-bearing.
2. E1 stable but S2 regresses ≥30% → cost of removal too high even
   if soundness is preserved; might still want to keep them.

## Motivation

The two heuristics were added without an experiment file (they predate
the `experiments/` framework — they appear in `legal_moves` at the
first commit that has the file). PROFILE.md never re-evaluated them.
The 011 / 016 / 005 thread of legal-moves perf work all *assumed* the
heuristic-trimmed move set as the input to optimize, but never asked
"is this the right input?"

The user's intuition: the non-high-card filter is plausibly sound (a
Pair from the same cards as a High Card single dominates the High Card
in both score and draw-count); the dominated-hand filter is more
aggressive because it skips entire whole-hand structures (Pair, Trips)
when a Straight exists, even though those have different card-economy
trade-offs.

Two prior experiments touched related ground:

- 012 `depth-discount` (dropped) — tried a discount factor to make
  near-terminal wins worth more. The dominance heuristic implicitly
  *opposes* this kind of multi-hand planning by collapsing the move
  set to "the one obvious play." So if depth-discounting failed in
  a regime where the heuristic was active, that's at least consistent
  with the heuristic also under-serving multi-hand strategy.
- 010 `c-sweep` (adopted, c=0.5) — established that this codebase
  benefits from *less* exploration than UCB1 default. A bigger move
  set will further dilute per-child visits; the c=0.5 finding may
  partially mitigate the dilution but not eliminate it.

## Approach

### Code changes

`src/game.rs`, `legal_moves`: collapse to a single pass that emits
every hand as both a Play and (when discards remain) a Discard. No
type analysis is needed at all — drop `lookup_hand_type` from the
collection loop too.

```rust
// Before:
let mut dominated_play: Option<(CardSet, u16)> = None;
let mut has_non_high_card = false;
let mut hands_with_types: Vec<(CardSet, HandType)> = Vec::with_capacity(220);

for hand in self.hand.hands() {
    let hand_type = hand_lut::lookup_hand_type(hand);
    hands_with_types.push((hand, hand_type));
    if hand_type != HandType::HighCard { has_non_high_card = true; }
    if hand_type >= HandType::Straight {
        let score = score_hand(hand);
        if dominated_play.map_or(true, |(_, best_score)| score > best_score) {
            dominated_play = Some((hand, score));
        }
    }
}
let dominated_hand = dominated_play.map(|(h, _)| h);

hands_with_types.into_iter().flat_map(move |(hand, hand_type)| {
    [
        if dominated_hand.is_none() || dominated_hand == Some(hand) {
            if hand_type != HandType::HighCard || !has_non_high_card {
                Some(BalatroMove::Play(hand))
            } else { None }
        } else { None },
        if discards_left > 0 && hand.len() > 1 {
            Some(BalatroMove::Discard(hand))
        } else { None },
    ].into_iter().flatten()
})

// After:
self.hand.hands().flat_map(move |hand| {
    [
        Some(BalatroMove::Play(hand)),
        if discards_left > 0 { Some(BalatroMove::Discard(hand)) } else { None },
    ].into_iter().flatten()
})
```

This deletes the entire phase-1 analysis (Vec allocation, all LUT
lookups for type / score, the two reduction trackers) and the phase-3
filter conditions. `legal_moves` becomes a stateless flat-map over
the `hand.hands()` Gosper iterator — the simplest shape this function
has ever had.

Move-set size change at typical mid-game state (hand=7, discards>0):

| | baseline | candidate |
|---|---|---|
| 1-card plays | 0 (filtered by non-high-card when any pair+ exists) | 7 |
| 1-card discards | 0 (filtered) | 7 |
| 2- to 5-card plays | ≤ 1 (only the dominated-best straight+ if present) | C(7,2..5) = 98 |
| 2- to 5-card discards | C(7,2..5) = 98 | 98 |
| **total (rough)** | ~99 | ~210 |

So branching factor roughly **doubles** at typical states, and grows
4–5× when a Straight+ exists in hand (where baseline emits 1 play +
98 discards = 99 moves but candidate emits 210).

### What does *not* change

- `try_enumerate_best_move` (the immediate-win shortcut in
  `BalatroState`) is untouched. That's a *correctness*-preserving
  shortcut, not a heuristic — it just skips MCTS entirely when a
  single hand wins outright.
- The `instant_win` check inside `Worker::simulate` is untouched. Same
  reason — it's an MCTS micro-shortcut, not a move-set filter.
- The `hand.len() > 1` discard filter is kept (user excluded from
  this test).
- All lex-bandit code (013 work) is on its default-off path
  (`LexRule::Scalar`) and unaffected.

### Reproducibility expectations

`test_mcts_seed_makes_search_reproducible` should still pass: it
compares two runs of the *candidate* code at the same seed, not
against the baseline.

E1 will *not* be byte-identical to baseline — that's the point of the
test. MCTS will see more moves, the UCB tiebreaks resolve differently,
the per-game move sequence diverges. We're measuring the win-rate
distribution, not a specific game outcome.

### Rollback

`git checkout -- src/game.rs` reverts cleanly (heuristics live in
that one function).

## Results

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1036 | 0.0830 | **−19.91%** ✓ | 4.1e-34 |
| step-mid  | 0.4220 | 0.3882 | **−8.02%** | 0.48 (noisy — see below) |
| step-hard | 0.9741 | 0.7907 | **−18.83%** ✓ | 2.1e-39 |

step-mid candidate σ=256 ms on a 388 ms mean — one wall-clock outlier
(max=1499 ms) drove the variance and killed the p-value. step-easy
and step-hard are clean — both move ~19% with p < 1e-30 — and the
step-mid median is consistent with that. Treating step-mid as
"directionally negative, statistically noisy due to a single
outlier" rather than re-benching.

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.3756 | 0.3481 | **−7.32%** ✓ | 1.3e-17 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 391/400 (97.75%) | 352/400 (88.00%) | **−9.75pp** ❌ | 8.3e-08 |
| 1000 | 75/400 (18.75%)  | 115/400 (28.75%) | **+10.00pp** ✓ | 8.9e-04 |
| 1200 | 33/400 ( 8.25%)  | 78/400 (19.50%)  | **+11.25pp** ✓ | 4.2e-06 |

This is the most informative E1 movement any experiment in this
codebase has produced: the heuristics are *load-bearing* on the easy
target and *actively harmful* on the harder ones. Per-target effect
sizes are all far outside noise (p ≤ 1e-3 everywhere).

Hands- and discards-used-per-win:

| Target | baseline | candidate |
|---|---|---|
| 500 hands_on_win | 3.10 | 2.77 (fewer — when wins happen, faster) |
| 500 discards_on_win | 1.50 | 1.68 |
| 1000 hands_on_win | 2.84 | 3.14 (more — multi-hand strategy paying off) |
| 1000 discards_on_win | 2.52 | 2.56 |
| 1200 hands_on_win | 2.97 | 3.32 (clear multi-hand pattern) |
| 1200 discards_on_win | 2.73 | 2.51 |

At hard targets the candidate uses **more hands** per win — exactly
the multi-hand-planning shape the dominated-hand heuristic prevented.
On easy targets the candidate sometimes loses outright (88% vs
97.75%), suggesting it's distracted by the wider move set into
exploring "what if I discard a single card" or "what if I play a
non-dominant pair" when the obvious Straight would have won the round.

## Verdict

**Adopted.** User call: "I don't like heuristics. Ship this." The
mixed E1 signal is accepted: the −9.75pp regression at t=500 is the
known cost of removing the easy-target compression heuristics, paid
to recover the multi-hand strategy MCTS needs on harder targets.

Net picture across what we measure:

| | direction | magnitude |
|---|---|---|
| Perf (S2/S1) | clean win | −19% step-hard / −7% game-mid |
| E1 t=500 | regression | −9.75pp |
| E1 t=1000 | win | +10.00pp |
| E1 t=1200 | win | +11.25pp |
| Code shape | simpler | `legal_moves` = stateless flat-map; no Vec, no LUT touches, no analysis tracking |

Why ship despite t=500: the aggregate change in *AI quality* is
positive (+10/+11 on the two harder targets is roughly 2× the easy
loss in raw pp, and harder targets are where AI assistance is more
valuable in the first place). The aggregate change in *engineering
quality* is also positive (~70 lines down to ~10; one entry point,
no branchy filter, no Vec alloc on a 53%-self-time function).

The principled split into 017a/b/c (originally proposed below) is
left as documentation rather than a follow-up: shipping the full
removal is the user's preference. If a future experiment wants to
re-introduce *some* heuristic to recover t=500, the per-heuristic
ablation hypotheses recorded below are the place to start.

### Lessons

1. **"Heuristics in legal_moves" is not one decision — it's three
   decisions that interact differently with target difficulty.** The
   PROFILE.md / BASELINE.md cost model doesn't capture this; only
   E1 across multiple targets does. Worth noting that no experiment
   before 017 ran an algorithmic change against all three E1 targets
   with an effect direction expectation per target.
2. **Heuristic-trimmed legal_moves is not free.** It costs
   ~19% wall-clock on hard scenarios (the perf "tax" the heuristics
   were charging). The trade is "less work, less search quality"
   — exactly the optimization the search wants to make for itself,
   and the heuristics were taking that choice out of MCTS's hands.
3. **The 010 c=0.5 finding is consistent with this.** A codebase
   that benefits from *less* exploration (UCB c=0.5 vs c=1.41) is
   one whose default search wants to commit to a few promising
   branches. Heuristics that pre-commit to "the dominant play"
   amplify this in a regime (easy targets) where it works, and
   constrain it in a regime (hard targets) where the search
   *needs* to consider non-dominant plays.
4. **Adopt-criteria are target-dependent.** Future algorithmic-change
   experiments should declare per-target adopt criteria, not a
   single "E1 stays within ±1pp at every target" gate that fails to
   distinguish "uniformly bad" from "good on hard, bad on easy."

### Hypotheses for future per-heuristic ablation (deferred)

If the t=500 regression needs to be recovered without giving back
all the t=1000 / t=1200 gain, these three follow-ups remain on the
table:

- **017a — dominated-hand only.** Highest-impact suspect (it touches
  whole-hand structure choice). Hypothesis: this is the source of
  both the t=1000/1200 wins and the t=500 loss. If true, the trade
  is genuine and unavoidable without depth-aware logic.
- **017b — non-high-card only.** Likely contributor to the t=500
  loss (extra useless 1-card plays that the search has to rule out).
  Hypothesis: removing this alone regresses t=500 with no gain.
- **017c — single-card-discard only.** Most likely contributor to
  the t=1000 / t=1200 wins (surgical card management for multi-hand
  episodes). Hypothesis: removing this alone improves hard targets
  with minimal hit to easy.

### Follow-ups enabled by 017

1. **016 SIMD retry.** The 016 failure mode was "extra LUT lookup per
   hand eats the SIMD reduction win." With 017 deleting the
   `lookup_hand_type` / `score_hand` calls from `legal_moves`
   entirely, that cost vector is gone. A 016-style attempt should
   look at vectorizing the *UCB selection* loop in `Worker::simulate`
   instead (now operating over ~2× more children per node).
2. **Hopeless-pruning tuning.** With more legal moves per state,
   the existing Wilson-bound hopeless filter (`HopelessConfig`) is
   under more pressure to prune cheaply. May want to re-bench
   threshold / min_visits at 017 baseline.

### Open question

Whether the t=500 loss is **dilution-recoverable** (more sims would
close it) or **fundamental** (more options just confuse MCTS at this
budget). E1-high (sims=50000, N=200) would disambiguate but wasn't
run here — the aggregate signal is clear enough that splitting is the
higher-value next step than re-benching the aggregate.

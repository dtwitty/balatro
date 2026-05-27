# 005 — legal-moves-alloc

**Status**: dropped
**Branch / worktree**: `exp/005-legal-moves-alloc` at `experiments/wt/005-legal-moves-alloc`
**Baseline**: `a0e95c6` — see `experiments/results/baseline-a0e95c6-*` for the
exact numbers being compared against. The hot-path source files
(`mcts.rs`, `game.rs`, `low_level.rs`) are unchanged between `a0e95c6`
and the current master `30ff2c9`, so the baseline JSONs remain the
correct reference.

## Hypothesis

Eliminate the `Vec::with_capacity(220)` allocation in
`BalatroState::legal_moves` — currently every legal-moves call allocates
a buffer of `(CardSet, HandType)` tuples, fills it in pass 1 (analysis),
then drains it in pass 2 (move emission). Replace with: pass 1
re-iterates `self.hand.hands()` to compute `dominated_hand` and
`has_non_high_card` without storage; pass 2 re-iterates `hand.hands()`
and yields moves. Trade is **one heap alloc/free of ~3.5KB** for **~220
extra `lookup_hand_type` LUT calls** per `legal_moves` invocation.

The LUT lookup is two array indices into precomputed tables (see
`hand_lut::lookup_hand_type` — `mask_to_index` + a `match len` dispatch
to one of five `HAND_TYPES_N[i]` reads), so ~10 ns per call. 220 extra
LUT calls ≈ 2 µs. A 3.5KB alloc/free under the system allocator is also
~50–200 ns. The win is not the cycle count of the alloc itself, but
that the alloc/free pattern stresses the global allocator on every
MCTS descent and shows up in allocator profiles.

Expect: small wall-clock improvement on step-easy (legal_moves dominates
per-sim cost when the tree is small), smaller on step-mid / step-hard
(amortized over deeper trees). E1 must be unchanged.

If the prediction is wrong and LUT re-cost > alloc savings, the
candidate will regress — that's a clean falsification.

## Motivation

Backlog item P1. Direct read of `src/game.rs:68`:

```rust
let mut hands_with_types: Vec<(CardSet, HandType)> = Vec::with_capacity(220);
```

220 entries × 16 bytes (CardSet u64 + HandType padded) = 3520 bytes per
call. `legal_moves` is called once per descent step (1 + ~game-depth
times per simulation); at ~5,000 sims × ~10 descent steps that's
~50,000 alloc/free pairs per `best_move()`. Even at 100 ns per pair
that's 5 ms — visible on step-easy (~100 ms baseline).

## Approach

Restructure `BalatroState::legal_moves` into:

1. **Analysis pass**: iterate `self.hand.hands()` once, computing
   `dominated_hand: Option<CardSet>` and `has_non_high_card: bool`. No
   storage.
2. **Emission pass**: re-iterate `self.hand.hands()` and `flat_map` to
   yield `Play` / `Discard` moves using the analysis results. One LUT
   lookup per hand for `hand_type`, same as today.

Both `dominated_hand` and `has_non_high_card` are functions of the input
`hand` only, so re-iterating is deterministic. `hand.hands()` is a
`CombinationIterator` chain — pure compute, no allocation itself.

Rollback plan: `git worktree remove experiments/wt/005-legal-moves-alloc
&& git branch -D exp/005-legal-moves-alloc`.

## Results

Baseline JSONs in the table below are from `baseline-30ff2c9-*` (the
current master, identical hot-path code to `a0e95c6` — re-benched on the
same machine pass for matched conditions).

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1059 | 0.1568 | **+48.10%** | 5.12e-53 |
| step-mid  | 0.4240 | 0.6460 | **+52.35%** | 9.5e-44 |
| step-hard | 1.0311 | 1.6362 | **+58.69%** | 6.64e-49 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4261 | 0.6317 | **+48.26%** | 4.16e-35 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

## Verdict

**Dropped — clean falsification.** Every S1/S2 scenario regresses by
~50%, with p ≪ 10⁻³⁰. E1 is byte-identical (algorithm unchanged), so
this is a pure wall-clock test of the alloc/LUT trade. The cost
prediction in the hypothesis was wildly wrong.

### Where the cost actually went

The hypothesis treated the ~220 extra `lookup_hand_type` LUT calls per
`legal_moves` as ~2 µs of work (10 ns × 220). That estimate was
several × too low. The actual cost comes from three places that
weren't in the napkin math:

1. `lookup_hand_type` calls `mask_to_index`, which is a small bit-loop
   over `cards.0` — not a single LUT read but ~`hand.len()` iterations
   of `trailing_zeros + BINOMIAL_LUT[..][..]` (`hand_lut.rs:33`).
   Inside a tight 220-iteration outer loop the indirect index work is
   visible.
2. The two-pass form iterates `hand.hands()` (a 5-way
   `CombinationIterator` chain calling Gosper's hack) **twice**.
   `hand.hands()` is pure compute, but it's a non-trivial state
   machine — ~200 step transitions per pass.
3. The original "fused" version's `Vec::with_capacity(220)` is, on
   M1's allocator, essentially free: the same 3.5 KB region is reused
   immediately via the thread-local size-class freelist. The "saving"
   we were chasing was already amortized to zero.

Sum: roughly **2× the per-`legal_moves` cost** for ~0 saving. The
~50% scenario-wide hit is consistent with `legal_moves` accounting
for ~half of `simulate`'s cost (one call per descent step, and a tight
LUT loop inside).

### What this means for P1 in the backlog

P1 ("Eliminate `Vec::with_capacity(220)` allocation") is **not** a
straightforward win. The alloc isn't the bottleneck. A future
revision should keep the buffer **but** eliminate redundant LUT
lookups (backlog P2), e.g.:

- Hoist the `Vec<(CardSet, HandType)>` (and possibly score) onto the
  `Worker` so it's reused across `legal_moves` calls — same buffer
  semantics, no per-call alloc, no LUT re-cost.
- Or merge `legal_moves` with the UCB child enumeration so each hand
  is LUT-looked-up exactly once per descent step (P2 territory).

In either case the alloc-removal angle alone is the wrong frame.

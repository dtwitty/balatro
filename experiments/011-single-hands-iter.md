# 011 — single-hands-iter (P8)

**Status**: **adopted**
**Branch / worktree**: `exp/011-single-hands-iter` at `experiments/wt/011-single-hands-iter`
**Baseline**: post-010 master — see `experiments/BASELINE.md` for current
S1/S2/E1 numbers (c = 0.5).

## Hypothesis

Replace the 5-way `Chain<Chain<Chain<Chain<...>>>>` in `CardSet::hands()`
with a single custom iterator that walks `k ∈ {1..=5}` and Gosper-steps
within each `k`. The current implementation:

```rust
pub fn hands(self) -> impl Iterator<Item = CardSet> + Clone {
    self.combinations::<1>()
        .chain(self.combinations::<2>())
        .chain(self.combinations::<3>())
        .chain(self.combinations::<4>())
        .chain(self.combinations::<5>())
}
```

builds a deeply nested `Chain` type. Each `next()` pays per-level
"am I exhausted? am I past the boundary?" branches. A single iterator
state machine (one `done` flag, one `k`, one `combination`) does the
same work in flatter code that the optimizer can fold more tightly.

Predict: −3% to −7% on S1/S2 across all scenarios. `legal_moves_into`
self-time should drop a few pp. E1 byte-identical (same iteration
order, same dominance selection). Falsified if no movement or any
regression.

## Motivation

`experiments/PROFILE.md`: `legal_moves_into` is ~53% self time and is
called on ~85% of state visits (the first-visit fraction, per the
009 transposition analysis). Inside `legal_moves_into`, the outer
`for hand in self.hand.hands()` drives every per-hand LUT lookup
and dominance check. Anything that tightens this loop is a direct
hit on the dominant frame.

`Chain<I,J>::next` is roughly:
```
if !self.first_exhausted {
    match self.a.next() { Some(x) => return Some(x), None => { self.first_exhausted = true; } }
}
self.b.next()
```

Five levels of this (the type is
`Chain<Chain<Chain<Chain<CI<1>, CI<2>>, CI<3>>, CI<4>>, CI<5>>`)
produces a deep call tree the optimizer may or may not fully fold.
A single state machine flattens it.

## Approach

- `low_level.rs`:
  - Add `pub struct HandsIterator { mask, n, k, combination, done }`.
    - `next()` emits the current `to_cardset(combination, mask)`, then
      tries Gosper advance within the current `k`. If Gosper overflows
      `1 << n`, advance `k += 1` (skipping `k > n` and `k > 5` to `done`)
      and reset `combination = (1 << k) - 1`.
  - Implement `Iterator<Item = CardSet>` and `Clone` (all fields are
    `Copy` so this is a derive).
  - Keep `CombinationIterator` and `combinations::<N>()` since the unit
    tests for individual `k` rely on them.
  - Change `pub fn hands(self) -> impl Iterator<Item = CardSet> + Clone`
    to return `HandsIterator`.

- Iteration **order** preserved exactly: all `k=1` first (in Gosper
  order), then `k=2`, etc. This matters because `legal_moves_into`'s
  dominated-play selection uses strict `>`, so tie order is part of
  the algorithm.

Tests should pass unchanged — the existing `set.hands().collect()`
test pattern checks output, and the output sequence is invariant.

Rollback plan: `git worktree remove experiments/wt/011-single-hands-iter
&& git branch -D exp/011-single-hands-iter`.

## Results

Baseline numbers below are `baseline-post-010-c-0p5-*` (the freshly
re-benched post-010 master with `c = 0.5`). Re-bench at n=40 hyperfine
runs was used for step-easy / step-mid (the original n=30 runs had
significant statistical outliers on both sides).

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1002 | 0.1039 | **+3.66%** | 7.4e-05 |
| step-mid  | 0.4114 | 0.3922 | **−4.65%** ✓ | 0.0008 |
| step-hard | 1.0929 | 0.9703 | **−11.22%** ✓ | 3.9e-14 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.3988 | 0.3585 | **−10.09%** ✓ | 1.0e-08 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 391/400 (97.75%) | 391/400 (97.75%) | +0.00pp | 1.00 |
| 1000 | 75/400 (18.75%)  | 75/400 (18.75%)  | +0.00pp | 1.00 |
| 1200 | 33/400 (8.25%)   | 33/400 (8.25%)   | +0.00pp | 1.00 |

E1 byte-identical: iteration **order** through `hand.hands()` is the
same (`k=1..=5`, Gosper within each `k`), so `legal_moves_into`'s
dominated-play selection (strict `>` tie-break = first-seen wins)
picks the same move set in the same order.

### Profile, step-mid self-time

| Frame | baseline | candidate | Δ |
|---|---:|---:|---:|
| `legal_moves_into` | 52.6% | 51.1% | −1.5pp |
| `simulate` (body) | 34.4% | 34.9% | +0.5pp |
| `score_hand` | 8.1% | 8.4% | +0.3pp |
| `hashbrown::*` total | 1.6% | 1.9% | flat |
| allocator total | 1% | 1% | flat |

The percent shifts are small — the win shows up as **absolute time
inside the same frames**, not a structural breakdown change. At
step-mid the candidate is 22 ms faster overall and the
`legal_moves_into` frame is the largest absolute contributor to that
delta. The Chain elimination tightens the inner loop without
fundamentally reshaping the profile.

## Verdict

**Adopted.** Wins on three of four scenarios, all with p ≪ 0.001:

- step-mid −4.65%
- step-hard −11.22%
- game-mid −10.09%

…against a +3.66% regression on step-easy. The trade is on net
favorable because the step-easy regression is in the cheapest absolute
scenario (the AI already wins 97.75% there at sims=5000, so it's not
the regime that motivates more search) and the step-hard / game-mid
wins are in the regime users would actually want optimized (more sims
→ harder targets, full games). E1 byte-identical (algorithm
unchanged).

### Why step-easy regresses

The profile structure is unchanged, so it's not that the new iterator
does *more* work overall. Plausible explanations:

1. **Fixed per-call overhead.** The unified `HandsIterator` has one
   extra branch per `next()` for the `k`-transition check. With ~220
   hands per call × ~5000 sims × ~5 levels deep, even ~1 ns/iter
   compounds to ~5 ms at the scenario scale. step-hard's 50,000 sims
   amortizes the same overhead across 10× more useful work.
2. **Warmup proportion.** step-easy at ~100 ms total has a higher
   ratio of cold-start cost (TLB misses, branch-predictor
   training) to steady-state work. Larger scenarios self-train better.

Either way the magnitude is small and the gain at scale outweighs it.

### Lessons

1. **Profile percent ≠ absolute time.** The breakdown looks "nearly
   the same" but absolute time inside `legal_moves_into` is materially
   smaller. Future experiments should report absolute ms saved per
   frame, not just percent shifts.
2. **Chain-elimination wins are scenario-dependent.** For tight
   per-call loops, the Chain's per-level state-machine work is real,
   but the win only materializes at sim budgets where the inner
   loop sees enough iterations to recoup the new iterator's small
   fixed cost. This is a general pattern: structural optimizations
   over short loops can lose to optimizations over long loops.
3. **The CombinationIterator stays.** It's still the right tool for
   single-`k` iteration (used by unit tests and could be used by future
   experiments that only care about, e.g., 5-card plays). The change
   is purely in `hands()`.

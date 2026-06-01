# 030 — Decouple `to_cardset` loop iterations

**Status**: adopted
**Branch / worktree**: none — change limited to `src/low_level.rs`.
**Baseline**: `0dc733c` master (post-029 writeup; codebase = post-028).

## Hypothesis

The recursive profile (`PROFILE-post-028-recursive.md`) showed
`HandsIterator::to_cardset` at **36–37% of self time** across all bench
scenarios. Its body is a 5-iter loop with a serial data dependency through
`remaining_mask`:

```rust
fn to_cardset(&self) -> CardSet {
    let mut result = 0u64;
    let mut comb = self.combination;
    let mut remaining_mask = self.mask;
    while comb != 0 {
        let lowest_bit = remaining_mask & remaining_mask.wrapping_neg();
        let select_mask = (comb & 1).wrapping_neg();
        result |= lowest_bit & select_mask;
        remaining_mask ^= lowest_bit;   // serial chain
        comb >>= 1;
    }
    CardSet(result)
}
```

The `remaining_mask ^= lowest_bit` carries a dep across iters: each iter's
`lowest_bit` waits on the previous iter's clear-lowest-bit step. Even with
full unrolling the critical path is k × (andn + xor) ≈ 5–10 cycles, with no
ILP because the dependencies are real.

### Proposed change

Precompute the bit positions of `mask` at `HandsIterator::new` into a
fixed-size array `bit_masks: [u64; 8]`, where `bit_masks[i] = 1u64 << pos(i)`
and `pos(i)` is the position of the i-th set bit in `mask` (from the bottom).

Then `to_cardset` iterates over the *set bits* of `combination` (exactly k of
them, k ≤ 5) and OR-s in the precomputed mask:

```rust
fn to_cardset(&self) -> CardSet {
    let mut result = 0u64;
    let mut comb = self.combination;
    while comb != 0 {
        let i = comb.trailing_zeros() as usize;
        result |= self.bit_masks[i];
        comb &= comb - 1;
    }
    CardSet(result)
}
```

Two structural wins:
1. **Loop iters drop from `log2(combination)+1` to exactly `k`.** For k=1 with
   combination = `1 << (n-1)` (a 1-card hand using the last card), the old
   loop ran n=8 iters doing nothing 7 times. The new loop runs once.
2. **No serial dep between iters.** Each `bit_masks[i]` load is independent
   of all the others — LLVM can issue all 5 loads in parallel, and the M4's
   superscalar core can dispatch them across pipelines. Critical path drops
   from a 5-deep andn/xor chain to a single load latency (~3–4 cycles) plus
   a 5-input OR reduce.

### Construction cost

`HandsIterator::new` now does up to 8 iterations of (lowest-bit extract +
xor + store) to populate `bit_masks`. This is ~30 cycles per construction.
HandsIterator is constructed once per `state.hand.hands()` call:

- Slow path: once per `legal_moves()` call → once per slow-path visit
- Fast path (027): once per fast-path visit
- Terminal short-circuit: once per terminal sim

Per simulate, that's 1 construction. Per yield, no construction cost.
HandsIterator yields ~100–250 hands per construction on step-mid, so the
~30 construction cycles are amortized over 100–250 yields ≈ ~0.1–0.3 cycles
per yield. Strictly dominated by the per-yield savings.

### Struct size

Old `HandsIterator`: `mask (8) + n (1) + k (1) + combination (8) + done (1) +
pad` ≈ 24 bytes.

New `HandsIterator`: `bit_masks (64) + n (1) + k (1) + combination (8) +
done (1) + pad` ≈ 80 bytes. (`mask` is no longer needed — only used inside
`to_cardset`.)

Net increase: ~56 bytes. HandsIterator is stack-allocated; this is fine. The
8-element bit_masks array fits in 2 cache lines (M4's L1d line is 128 B).

### Why `[u64; 8]`?

In production, `HandsIterator` is only constructed from `CardSet::hands()`,
which is only called on `state.hand` (Balatro hands cap at 7–8 cards) and
the tests' 5- and 8-card examples. A `debug_assert!(n <= 8)` catches misuse.

A `[u64; 16]` would give safety margin for 9–16-card masks if someone later
wants to use it for non-hand subsets, at the cost of another 64 bytes. The
extra bytes don't hurt because the loop only reads `bit_masks[0..n]` — the
upper half is dead. But for now 8 is sufficient and matches the existing
game constraint.

## Approach

### Code change

`src/low_level.rs`:

1. Add `bit_masks: [u64; 8]` to `HandsIterator`.
2. Remove `mask: u64` (no longer used after the change).
3. Update `HandsIterator::new` to precompute `bit_masks`.
4. Rewrite `to_cardset` to use `bit_masks` and iterate by set bits of
   `combination`.

`#[inline]` on `next` and `to_cardset` stays. Both should fold into
`Worker::simulate` in release.

### What does not change

- Public API: `CardSet::hands() -> HandsIterator`.
- Iteration order: yields k=1..=5 in the same lexicographic order as before
  (Gosper walk in `next` is unchanged).
- The `n`, `k`, `combination`, `done` state.
- `Worker::simulate`, `legal_moves`, `score_hand`, all unchanged.

### Correctness

`bit_masks[i]` is set to `1u64 << pos_i`, where `pos_i` is the position of
the i-th set bit of `mask`. The new `to_cardset` OR-s `bit_masks[i]` for
every set bit `i` of `combination`, which is exactly the set of positions
that the old loop would have selected (the i-th set bit of `combination`
maps to the pos_i-th set bit of `mask` → bit `pos_i` of the result). The
output is bit-identical to the old implementation.

The `hands_*_card_count` tests verify that the iterator yields the correct
number of hands. The `hands_from_three_cards` test verifies the exact
content. Both will pass without modification.

### Rollback

`git checkout -- src/low_level.rs`. Single-file scope.

### What's deliberately NOT in this experiment

- Specializing `to_cardset` by `k` (P3 from the recursive profile). Save for
  follow-up if P1's win is smaller than predicted.
- Passing `k` through to consumers (P4).
- Touching `LegalMovesIter` or `Worker::simulate`. The new `to_cardset` plugs
  in transparently.

### Pre-bench predictions

- **S2 step-mid**: −15% to −25% wall-clock. The `to_cardset` frame was
  ~37% — if we cut its cost in half (which the dep-decoupling and shorter
  loop should do at minimum), expected wall-clock saving is
  ~37% × 0.5 = ~18%.
- **S2 step-easy / step-hard**: same ballpark, possibly slightly more on
  step-easy (where fast-path fraction is highest and `to_cardset` was
  37.0% pre-split).
- **S1 game-mid**: same ballpark (game-mid `to_cardset` was 36.2%).
- **E1**: byte-identical. Move ordering preserved, iteration order
  preserved, no UCB/hopeless changes.

### Decision criteria (set pre-bench)

- **Adopt** if wall-clock drops by ≥5% at step-mid AND E1 doesn't regress
  by more than 1pp at any target (it should be byte-identical, so a regression
  would indicate a correctness bug).
- **Drop** if wall-clock doesn't move (< ±2%), or if E1 changes (correctness
  failure).

## Results

### Bench tags

- `exp028` / `exp028-r2` — post-028 baseline (`0dc733c`). Two recordings
  because background cargo activity made the first cross-comparison noisy;
  the second was paired against `exp030-r2`/`exp030-r3` under matching load.
- `exp030` / `exp030-r2` / `exp030-r3` — this change.

### E1 (win rate, sims=5000, N=400) — PRIMARY CORRECTNESS METRIC

| Target | exp028 wins/N | exp030 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 |

**Byte-identical** at every seed. `diff` on the raw E1 text files confirms
the same wins per game. Move ordering is preserved as predicted.

### S2 (per-call wall-clock, hyperfine)

| Scenario | exp028 mean ± σ (s) | exp030 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0493 ± 0.0048 (n=41) | 0.0414 ± 0.0047 (n=68) | **−16.0%** | 1.4e-12 |
| step-mid  | 0.1561 ± 0.0023 (n=30) | 0.1354 ± 0.0127 (n=30) | **−13.3%** | 6.3e-10 |
| step-hard | 0.4079 ± 0.0411 (n=30) | 0.3373 ± 0.0189 (n=30) | **−17.3%** | 1.3e-10 |

All three scenarios cleared the −5% drop bar by a large margin and landed
inside (or near) the −15% to −25% prediction.

### S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | exp028 mean ± σ (s) | exp030 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.1688 ± 0.0025 | 0.1449 ± 0.0054 | **−14.2%** | 2.6e-24 |

game-mid is single-threaded so it's untouched by the background-load noise
that affected step-* — the σ is back to clean territory (5.4 ms).

### Bench environment notes

Several other rustc/cargo processes were running on the machine during the
S2 bench window. They didn't affect the single-threaded `game-mid` bench but
inflated σ on `step-*`. To get clean comparisons I re-ran each scenario's
baseline and candidate side-by-side under matching load (the `*-r2` /
`*-r3` tags). The step-mid σ of 12.7 ms is still ~5× higher than the
post-028 publication σ (2.3 ms) but the effect size dwarfs the noise
(t=−8.8, p < 1e-9), so the verdict is unambiguous.

## Verdict

**Adopted.** Decision criterion "Adopt if wall-clock drops by ≥5% at
step-mid AND E1 doesn't regress" was met decisively at all four
wall-clock targets simultaneously, with E1 byte-identical.

### Decision criteria (as written pre-bench)

- **Adopt** if wall-clock drops by ≥5% at step-mid AND E1 doesn't regress
  by more than 1pp at any target. → **Met** (step-mid −13.3%, E1 identical).
- **Drop** if wall-clock doesn't move (< ±2%) or E1 changes (correctness
  failure). → Not met.

### Post-mortem

**Why the win matched the prediction.** The hypothesis was that the serial
`remaining_mask` dep in the old `to_cardset` loop was the binding bottleneck.
Two corroborating signals:

1. **Cross-scenario uniformity.** −13% to −17% across step-easy /
   step-mid / step-hard / game-mid (which differ in sim budget,
   fast/slow-path fraction, and tree topology). A uniform improvement
   matches "we sped up code that runs the same way in every scenario" —
   precisely what `HandsIterator::to_cardset` is.
2. **Byte-identical E1.** No move-ordering or numerical drift. This is a
   pure micro-optimization with the same logical output.

The actual win (~−15% mean) came in slightly below the predicted midpoint
(−20%). Two likely contributors:

- The old `to_cardset` was already a tight branchless loop; some of the
  37% profile share was function-call overhead from the diagnostic
  `#[inline(never)]` marker (which was removed before the bench).
- The construction cost (the new `bit_masks` precomputation) eats a few
  percent of the win on short scenarios. On step-easy this is most
  visible — but it still produced the largest percentage gain (−16.0%)
  because the fast-path fraction is highest there and `to_cardset` is
  called per-yield.

### Cumulative speedup since post-011

Combined with 014 + 017 + 018 + 020 + 021A + 027 + 028 + **030**:

- step-easy: ~−61% wall-clock (from 0.1054 → 0.0414 s)
- step-mid:  ~−68% (from 0.4288 → 0.1354 s)
- step-hard: ~−67% (from 1.0160 → 0.3373 s)
- game-mid:  ~−62% (from 0.3771 → 0.1449 s)

Approximately **3.0× faster** than post-011, on the same machine.

### Follow-up

- **P3 (size-specialized `to_cardset_1`..`_5`)** loses leverage now that
  the dependency chain is gone — the dynamic loop bound is probably the
  last factor preventing full unrolling, but the residual gain is small.
- **P2 (single-pass UCB + hopeless)** unchanged in expected size.
- **P4 (pass k through)** unchanged.
- A fresh recursive profile to see how the share of `to_cardset` has
  shifted is the right immediate next step.


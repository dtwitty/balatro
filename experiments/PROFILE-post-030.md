# Recursive Profile, Post-030

Re-run of the recursive `#[inline(never)]` decomposition after 030 cut
`to_cardset`'s share by ~37% relative and improved wall-clock by 13–17%
across all scenarios. Goal: see whether `to_cardset` is still the largest
target or if a new hotspot has emerged.

All numbers are samply self-time, 4 kHz, 10 iterations per scenario, on
the M4 Pro. Background `cargo` activity from sibling repos caused step-mid
sample counts to drift slightly between runs but the per-frame *shares*
are stable across multiple repeats.

## Baseline (post-030, no diagnostic markers — round 0)

| Frame | step-easy | step-mid | step-hard | game-mid |
|---|---:|---:|---:|---:|
| `Worker::simulate` (body) | 60.2% | 61.9% | 65.7% | 65.4% |
| `game::score_hand` | 24.6% | 19.8% | 16.3% | 18.4% |
| `NodeStats::is_hopeless` | 4.1% | 6.3% | 6.9% | 4.8% |
| `mcts::ucb_score` | 3.2% | 5.2% | 4.9% | 5.9% |
| hashbrown total | ~2% | ~2% | ~2% | ~2% |
| `apply_move`, malloc, etc. | ~6% | ~5% | ~4% | ~4% |

**Shift from post-028 baseline** (also no markers):
- `Worker::simulate` body: 76.2% → 61.9% (step-mid, **−14pp**). The
  iterator cost compressed.
- `score_hand`: 9.5% → 19.8% (step-mid). The absolute cost is roughly
  the same; the relative share doubled because the total shrank around it.
- Everything else moved by a few pp in the same compression direction.

## Fully-split profile (round 1+2+3 applied to post-030)

`select_fast_path` / `select_slow_path` / `do_backprop` / `terminal_decide`
extracted as `#[inline(never)]` free fns. `HandsIterator::next`,
`HandsIterator::to_cardset`, `LegalMovesIter::next` marked
`#[inline(never)]`. Same shape as the post-028 round 3 split.

| Frame | step-easy | step-mid | step-hard | game-mid |
|---|---:|---:|---:|---:|
| `HandsIterator::to_cardset` | **24.7%** | **23.4%** | **22.9%** | **23.3%** |
| `HandsIterator::next` shell (Gosper) | 16.9% | 21.0% | 20.6% | 19.1% |
| `select_slow_path` shell | 13.7% | 18.2% | 19.9% | 18.0% |
| `score_hand` | 19.5% | 11.9% | 10.6% | 17.5% |
| `is_hopeless` | 4.7% | 6.3% | 6.5% | 3.9% |
| `select_fast_path` shell | 4.6% | 4.3% | 4.7% | 3.4% |
| `LegalMovesIter::next` | 4.3% | 3.8% | 3.8% | 4.4% |
| `ucb_score` | 3.9% | 4.0% | 4.1% | 4.1% |
| `Worker::simulate` shell | 1.0% | 0.5% | 0.8% | 0.8% |
| `do_backprop` | 0.5% | 0.4% | 0.5% | 0.5% |
| `terminal_decide` | not visible | not visible | not visible | 0.5% |
| hashbrown, malloc, misc | ~6% | ~6% | ~5% | ~5% |

## Post-028 vs post-030 split (step-mid only, side-by-side)

| Frame | post-028 split | post-030 split | Δabs |
|---|---:|---:|---:|
| `HandsIterator::to_cardset` | 37.2% | **23.4%** | **−13.8pp** |
| `HandsIterator::next` shell | 16.5% | 21.0% | +4.5pp |
| `select_slow_path` shell | 18.2% | 18.2% | flat |
| `score_hand` | 8.8% | 11.9% | +3.1pp |
| `is_hopeless` | 4.6% | 6.3% | +1.7pp |
| `ucb_score` | 3.1% | 4.0% | +0.9pp |
| `select_fast_path` shell | 3.0% | 4.3% | +1.3pp |
| `LegalMovesIter::next` | 2.6% | 3.8% | +1.2pp |
| total samples (step-mid) | 7,081 | 6,482 | −8.5% |

**`to_cardset` lost 13.8pp** (37.2% → 23.4%). That's the only frame whose
*absolute* cost moved meaningfully. All other frames grew a few pp in
share because the denominator shrank. The relative ordering changed:

- Iterator surface (`to_cardset + next + LegalMoves`): 56.3% → **48.2%**
- Selection surface (`fast + slow + ucb + hopeless`): 28.9% → **32.8%**
  (rose proportionally because iterator shrank)

## Where the time goes now (post-030, step-mid, recursively decomposed)

| Concern | Share |
|---|---:|
| Iterator (`to_cardset` 23 + `next` shell 21 + `LegalMoves` 4) | **~48%** |
| Slow-path tree work (`select_slow_path` shell + `is_hopeless` + `ucb_score`) | **~29%** |
| `score_hand` (LUT dispatch + serial mask peel) | ~12% |
| `select_fast_path` shell (size gate, first_hand tracking) | ~4% |
| Misc (`apply_move`, `outcome`, `do_backprop`, malloc, hashbrown) | ~7% |

**Iterator work is still the largest cost concern.** `to_cardset` shrank
but the Gosper-step shell in `next()` is now a comparable size.

## What's actually inside the post-030 `next()` shell

```rust
let result = self.to_cardset();         // → to_cardset frame
let smallest = self.combination & self.combination.wrapping_neg();
let ripple = self.combination.wrapping_add(smallest);
let ones = self.combination ^ ripple;
let ones = (ones >> 2) / smallest;      // <-- 64-bit DIVISION
let next_comb = ripple | ones;
if next_comb < (1u64 << self.n) { ... } else { /* advance k */ }
Some(result)
```

The `(ones >> 2) / smallest` is a **64-bit unsigned division** in a
function called ~100–250× per simulate. On the M4 a 64-bit `udiv` is
~7–22 cycles (vs ~1 cycle for a shift). And `smallest` is always a power
of two (it's `combination & -combination`), so the division can be
rewritten as a shift by `smallest.trailing_zeros()`. That's a one-line
correctness-preserving change.

## What's actually inside `score_hand` (12–20% across scenarios)

`score_hand` dispatches to `raw_score_5` (most common). `raw_score_5` runs
a 5-deep serial peel of the mask:

```rust
let c1 = (mask.trailing_zeros() & 63) as usize;
let m  = mask & (mask - 1);     // serial dep
let c2 = (m.trailing_zeros() & 63) as usize;
let m  = m & (m - 1);           // serial dep
...
```

Exactly the same "serial mask peel" pattern that `to_cardset` had before
030. But this time the LUT loads are independent (`BINOMIAL_LUT[c_i][i]`),
so the bottleneck is the dependent `m &= m - 1` chain on the critical
path. Same fix applies — precompute card positions once per hand and use
parallel loads.

**Crucial coupling**: the score_hand consumer is mostly
`select_fast_path` / `select_slow_path`, which iterate `HandsIterator`,
which **already** precomputes `bit_masks`. The played hand's bit
positions are a subset of the iterator's bit_masks indexed by the set
bits of `combination`. If the iterator yielded a richer item type
(`(k, CardSet)` or `(positions, combination)`), score_hand could compute
its index without the trailing_zeros walk.

## Inflation caveat (same as before)

`#[inline(never)]` on inner-loop methods inflates their share by ~function
call overhead per yield (~5–10 cycles). Production code inlines these.
The relative breakdown above is correct for prioritization; the absolute
percentages are biased upward for the marked frames.

## Proposals

Ranked by leverage. Estimated wall-clock impact is on top of post-030.

### Q1 — Replace 64-bit division in Gosper step  *(MEDIUM-HIGH, simple)*

`(ones >> 2) / smallest` → `ones >> (2 + smallest.trailing_zeros())`.
`smallest` is `comb & -comb`, always a single-bit power of two.

The division was hidden by `to_cardset`'s dominance before 030. Now that
`to_cardset` shrank, the `next()` shell is 21% of self-time and the
division is a meaningful fraction of it. A 64-bit `udiv` is ~7–22 cycles
on the M4; a shift is 1. Replacing it should cut maybe a third of the
`next()` shell cost on the hot path.

Expected: **−3% to −6%** wall-clock. E1 byte-identical (mathematically
equivalent). Effort: 1-line change in `HandsIterator::next` and
`CombinationIterator::next`. Lowest-risk experiment available.

### Q2 — Decouple `score_hand`'s mask-peel chain  *(MEDIUM, mirrors P1)*

`raw_score_1`..`raw_score_5` currently chain `m &= m - 1` for k iters. A
faithful port of P1's approach: at HandsIterator yield time, compute the
exact `BINOMIAL_LUT` indices using the precomputed `bit_masks` positions
(the indices are essentially the original-mask bit positions of the cards
in the played hand). Then score_hand becomes a single `SCORES_N[idx]`
load.

There are two ways to do this:

- **(2a) Push computation into the iterator**: yield `(idx_into_scores_N,
  CardSet)` so the consumer can call `SCORES_N[idx]` directly. Requires
  changing the public iterator item type or adding a parallel API. Larger
  blast radius but bigger win — eliminates the whole `raw_score_N` body.

- **(2b) Speed up `raw_score_N` standalone**: precompute the original-mask
  positions of the *hand* by passing them in. Modest gain (LUT loads are
  already parallel; only the position walk is serial).

(2a) is a real refactor; (2b) is more like P1's lift to the LUT path.

Expected: **−5% to −10%** wall-clock if 2a; **−2% to −4%** if 2b.
Effort: 2a is high (API change), 2b is medium.

### Q3 — Specialize `to_cardset` by k  *(LOW–MEDIUM)*

`to_cardset_1`..`to_cardset_5`. Eliminates the loop bound. LLVM can SROA
all locals into registers. Expected: **−2% to −4%** standalone, ~50% of
that may be already realized in post-030's loop because k≤5 is small.

### Q4 — Single-pass UCB + hopeless  *(LOW, ~1–2%)*

Fuse `ucb_score` (4%) + `is_hopeless` (6%) for slow-path children — they
share `(visits, total_reward)`. Combined sqrt math, one return tuple.
Same as before.

### Q5 — Slab-indexed tree nodes  *(LOW, ~0.5–1%)*

`Vec<TreeNode>` + side index. Saves one HashMap probe per backprop.
Hashbrown total is ~2%. Same as before.

## Recommended order

1. **Q1** (1-line shift). Lowest risk, ≥3% expected — should adopt
   without ceremony.
2. **Q2** — biggest expected win after Q1, but design choice between
   (2a) and (2b) matters. Recursive profile after Q1 to confirm where
   to invest.
3. **Q3** as a polish pass once Q1 + Q2 land.
4. **Q4** + **Q5** are background-tier work.

E1 stays byte-identical for Q1, Q3, Q4, Q5. Q2a *might* shift if the
iterator API change re-orders move emission; Q2b is byte-identical.

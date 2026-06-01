# Recursive Profile, Post-028

Recursive `#[inline(never)]` decomposition of the hot path. Goal: trace where the
~181 ms step-mid wall-clock actually goes after 027 + 028 left
`Worker::simulate` body at 76.2% of self time. All numbers are samply self-time,
4 kHz, 10 iterations per scenario, on the M4 Pro.

## Baseline (post-028, no diagnostic markers — round 0)

| Frame | step-mid |
|---|---:|
| `Worker::simulate` (body) | **76.2%** |
| `game::score_hand` | 9.5% |
| `NodeStats::is_hopeless` | 4.8% |
| `mcts::ucb_score` | 3.9% |
| hashbrown (combined) | ~2% |
| `apply_move`, `outcome`, malloc, etc. | ~3% |

The `simulate` body is the giant opaque blob.

## Round 1 — split `simulate` into fast/slow/backprop

Extracted `select_fast_path`, `select_slow_path`, `do_backprop`,
`terminal_decide` as `#[inline(never)]` free functions. Same shape as 026.

| Frame | step-mid |
|---|---:|
| `select_fast_path` | 44.0% |
| `select_slow_path` | 31.6% |
| `score_hand` | 9.3% |
| `is_hopeless` | 4.5% |
| `ucb_score` | 3.8% |
| `Worker::simulate` shell | 0.7% |
| `do_backprop` | 0.5% |
| `terminal_decide` | not visible (<0.1%) |

**Shift since 026** (which was pre-027/028):
- fast_path 33.8% → **44.0%** (+10pp) — 027 moved the legal_moves iteration *into* fast_path
- slow_path 25.0% → **31.6%** (+6.6pp) — same total, larger share after score_hand shrank
- score_hand 28.9% → **9.3%** (−19.6pp) — 028's size gate skips ~2/3 of calls

## Round 2 — split `HandsIterator::next` and `LegalMovesIter::next`

| Frame | step-mid |
|---|---:|
| `HandsIterator::next` | **52.4%** |
| `select_slow_path` shell | 17.5% |
| `score_hand` | 8.1% |
| `is_hopeless` | 5.4% |
| `select_fast_path` shell | 3.8% |
| `ucb_score` | 3.7% |
| `LegalMovesIter::next` | 2.9% |
| simulate shell, apply, backprop | ~1.4% combined |

`HandsIterator::next` absorbed almost all of what was charged to
`select_fast_path` and a big chunk of `select_slow_path`. **It's the dominant
single frame on the entire hot path.**

## Round 3 — split `HandsIterator::to_cardset` out of `next`

| Frame | step-easy | step-mid | game-mid |
|---|---:|---:|---:|
| `HandsIterator::to_cardset` | **37.0%** | **37.2%** | **36.2%** |
| `HandsIterator::next` shell (Gosper) | 17.0% | 16.5% | 16.4% |
| `score_hand` | 18.6% | 8.8% | 14.7% |
| `select_slow_path` shell | 9.6% | 18.2% | 14.5% |
| `is_hopeless` | 2.8% | 4.6% | 3.5% |
| `select_fast_path` shell | 3.4% | 3.0% | 2.7% |
| `ucb_score` | 2.5% | 3.1% | 3.7% |
| `LegalMovesIter::next` | 2.6% | 2.6% | 3.9% |
| misc (simulate, apply, backprop, malloc) | ~6% | ~5% | ~5% |

**`to_cardset` is the single hottest function in the codebase**, consistent
across scenarios (36–37% of self time, ±1pp).

Cross-scenario notes:
- step-easy's `score_hand` share rises to 18.6% — fast-path fraction is highest
  (small sim budget → more first-visit nodes per state).
- step-mid's `select_slow_path` is largest (18.2%) — revisit fraction peaks
  there.
- game-mid: `score_hand` rises to 14.7% — late-game no-discard regime means
  more Play-only iter.

## Inflation caveat

`#[inline(never)]` on an inner-loop method (`HandsIterator::next` is called
~100–250× per simulate) adds a function-call overhead per yield (~5–10 cycles
each). The 52.4% / 37% numbers above are *inflated* relative to the inlined
production code — but the *relative* breakdown is correct, and the ordering
of optimization targets is unchanged.

## Where the time actually goes

Synthesizing the recursive splits, the per-visit cost decomposes roughly as:

| Concern | Share |
|---|---:|
| HandsIterator bit-mapping (`to_cardset` + Gosper) | **~54%** |
| Slow-path tree work (HashMap probe + UCB/hopeless) | ~26% |
| `score_hand` (LUT dispatch + load) | ~9% |
| Fast-path body work (size gate, first_hand tracking) | ~4% |
| `LegalMovesIter` wrapping (Play/Discard branching) | ~3% |
| Misc (`apply_move`, `outcome`, `do_backprop`, malloc) | ~4% |

The headline: **>half of wall-clock is bit-mapping in `HandsIterator`.**

## Why `to_cardset` is so hot

```rust
fn to_cardset(&self) -> CardSet {
    let mut result = 0u64;
    let mut comb = self.combination;
    let mut remaining_mask = self.mask;
    while comb != 0 {
        let lowest_bit = remaining_mask & remaining_mask.wrapping_neg();
        let select_mask = (comb & 1).wrapping_neg();
        result |= lowest_bit & select_mask;
        remaining_mask ^= lowest_bit;   // <-- serial dep, carries 5 deep
        comb >>= 1;
    }
    CardSet(result)
}
```

The 5-iter loop has a **serial data dependency** through `remaining_mask`: each
iter depends on the previous iter's clear-lowest-bit step. Even fully unrolled,
the critical path is 5 × (latency of `andn` + `xor`) ≈ 5–10 cycles, with no
ILP opportunity because LLVM can't reorder dependent ops.

The Gosper step in `next` (~17%) is also a serial dep but only across yields
(once per `to_cardset`), not within.

## Proposals

Ranked by expected leverage on wall-clock.

### P1 — Decouple `to_cardset`'s loop iterations  *(HIGH leverage)*

Precompute the bit positions of `mask` at `HandsIterator::new` into a small
fixed-size array, so each `to_cardset` iter is an independent table load.

```rust
struct HandsIterator {
    // Pre-baked: each entry is `1u64 << bit_pos`, indexed 0..n.
    bit_masks: [u64; 8],
    n: u8, k: u8, combination: u64, done: bool,
}

#[inline]
fn to_cardset(&self) -> CardSet {
    let mut result = 0u64;
    let mut comb = self.combination;
    let mut i = 0;
    while comb != 0 {
        let sel = (comb & 1).wrapping_neg();
        result |= self.bit_masks[i] & sel;
        comb >>= 1;
        i += 1;
    }
    CardSet(result)
}
```

The `bit_masks[i]` loads are independent across iters (no `remaining_mask`
chain), so LLVM/the M4's superscalar core can issue them in parallel. The
unrolled critical path drops from 5 × (andn + xor) to roughly 1 × (load) for
all 5 iters in flight, then a 5-input OR-reduce.

Cost: 8 × 8 = **64 bytes** added to HandsIterator (it's already on the stack;
this is fine). Construction does `popcount` (= n) loads of the form
`mask & -mask` to fill `bit_masks`. Amortized over many `to_cardset` calls.

Expected: **−15% to −25%** wall-clock on step-mid; uniform across scenarios.
E1: byte-identical (move ordering preserved).

### P2 — Single-pass UCB + hopeless on slow path  *(MEDIUM leverage)*

`select_slow_path` currently does, per child:
- `node.children.get(&m)` → HashMap probe
- `ucb_score(stats, …)` → div + sqrt + add
- `stats.is_hopeless(…)` → second sqrt for Wilson bound

Both `ucb_score` and `is_hopeless` consume the same `(visits, total_reward)`.
Fuse them so we compute the avg + UCB + Wilson upper bound in one function
call, share the `n_inv = 1/visits` reciprocal, and avoid a redundant float
dispatch.

Expected: −1% to −3%. E1: byte-identical.

### P3 — Specialize `to_cardset` by k  *(LOW–MEDIUM, only after P1)*

Dispatch into `to_cardset_1` … `to_cardset_5` (no loop, no branch). Useful if
P1 doesn't fully unroll because the loop bound is dynamic (`k`).

The dispatch adds a 5-way branch in `next`, but eliminates the loop overhead
inside `to_cardset` and lets LLVM SROA all locals into registers.

Expected: small standalone (~3%), additive with P1.

### P4 — Pass `k` through to consumers  *(LOW leverage)*

The fast-path size gate runs `hand.0.count_ones() >= min_winning_size`. We
already know `k` (iterator state). Expose a `(k, CardSet)` yield type so the
consumer skips a popcount per hand. Likely ~1% on step-easy where the
fast-path fraction is highest.

### P5 — Slab-indexed tree nodes  *(LOW leverage)*

Replace `FxHashMap<BalatroState, TreeNode>` with `Vec<TreeNode>` + a side
HashMap mapping `BalatroState → node_id: u32`. Saves one HashMap probe per
backprop. Hashbrown ops total ~2% currently. Expected: 0.5–1%. Same idea
already noted in PROFILE.md.

### Lower priority (already saturated or low surface)

- `score_hand` LUT (8–18%): 028 already gates it; remaining calls are the
  ones that genuinely need scoring.
- `LegalMovesIter::next` wrapping (2.6–3.9%): tiny, mostly necessary.
- `apply_move`, `outcome`, `do_backprop` (<1% each): nothing to attack.

## Recommended order

1. **P1** (the big one). One change, 64 bytes of stack, expected
   −15 to −25% wall-clock. This is the single highest-leverage idea
   currently visible.
2. **P3** if P1's win is smaller than predicted (i.e. LLVM didn't unroll
   cleanly).
3. **P2** for incremental compaction of slow-path math.
4. **P4** if going for double-digit polish.
5. **P5** if anyone wants to attack the long-tail HashMap cost.

E1 stays byte-identical across all of P1–P5 (none change move ordering or
selection).

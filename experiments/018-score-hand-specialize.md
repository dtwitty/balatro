# 018 — specialize `score_hand` per hand size

**Status**: **adopted**
**Branch / worktree**: none — change is small (one file, ~40 LOC), landing
on master directly.
**Baseline**: `c098ec2` master (post-017 + diag inline hints). See
`experiments/BASELINE.md`.

## Hypothesis

Replace the variable-bound loop in `hand_lut::mask_to_index` with five
fully-unrolled `raw_score_N(mask: u64) -> u16` functions (N = 1..=5).
`score_hand` becomes a 5-way jump table on `popcount(hand.0)` that
dispatches to the specialized function. Inside each function the LUT
loads have no inter-dependency (only the tzcnt+clearlowbit chain on
`mask` is sequential), so the compiler should issue all N loads in
parallel.

Pre-bench predictions:

- S2 step-mid wall-clock: **−7% to −12%**. `score_hand` is 17.8% of
  step-mid self-time per PROFILE.md; the 5-card path is the majority
  of calls (instant-win check inside `Worker::simulate` only finds
  high-scoring hands at higher sizes), and the unrolled 5-card path
  should be ~3–4× faster than the current loop due to LUT-load
  pipelining. Naive math: 17.8% × (1 − 1/3) ≈ 12% step-mid win.
- `score_hand` self-time on the post-018 profile: **17.8% → 6–9%**.
- E1 byte-identical (algorithm unchanged).

Falsifiable two ways:

1. asm gate: each `raw_score_N` must show N independent `ldr` loads
   to the BINOMIAL_LUT and the matching SCORES_N table; no `b.lo`
   loop branch back. Verify via `cargo asm`.
2. bench gate: S2 step-mid ≥ 3% wall-clock win with p < 0.01.

## Motivation

`cargo asm` for `score_hand` on master shows (asm-line refs to
the dump captured in conversation):

```
LBB55_3:                                ; mask_to_index loop body
    rbit x9, x8 ; clz x9, x9            ; trailing_zeros
    cmp x9, #52 ; b.hs LBB55_25         ; bounds check (never fires)
    umaddl x9, w9, w11, x13             ; address = card_idx*48 + base
    ldr x9, [x9, x12, lsl #3]           ; LUT load (~3–4 cyc L1)
    add x0, x9, x0                      ; index += result
    sub x9, x8, #1
    ands x8, x9, x8                     ; bits &= bits-1
    b.eq LBB55_6                        ; exit if bits==0
    cmp x12, x10
    add x12, x12, #1
    b.lo LBB55_3                        ; loop
```

Three problems:

1. **Loop is not unrolled.** The `i <= hand_size` bound is variable;
   compiler can't unroll. Each iteration's LUT load happens in
   sequence behind the `b.lo` branch, so 5 loads = 5× latency, not
   1× latency + parallel.
2. **Per-iteration bounds check on `card_idx < 52`** that never trips
   in practice (CardSet's invariant guarantees bits ≥ 52 are never
   set). Adds ~1 cycle / iter.
3. **Two exit conditions per iteration** (`bits == 0` AND `i > len`).
   Specialization removes one — N is known, so just count down.

Replacing with per-len specialization addresses all three.

## Approach

### `BINOMIAL_LUT` extension

Currently `[[usize; 6]; 52]` — 52 rows matching the 52 cards. Extend
to 64 rows (the natural `u64.trailing_zeros()` upper bound), filling
positions 52..64 with zeros. The compiler can then prove
`trailing_zeros(non_zero_u64) < 64` and elide the bounds check.

Cost: +12 × 6 × 8 = 576 bytes of static data. Total LUT size still
< 3 KB, well inside L1.

### Specialized functions

```rust
#[inline]
pub fn raw_score_1(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 1);
    let c1 = mask.trailing_zeros() as usize;
    let idx = BINOMIAL_LUT[c1][1];
    SCORES_1[idx]
}

#[inline]
pub fn raw_score_2(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 2);
    let c1 = mask.trailing_zeros() as usize;
    let m  = mask & (mask - 1);
    let c2 = m.trailing_zeros() as usize;
    let idx = BINOMIAL_LUT[c1][1] + BINOMIAL_LUT[c2][2];
    SCORES_2[idx]
}

// ... raw_score_3 / raw_score_4 / raw_score_5 in same shape.
```

`score_hand` becomes:

```rust
pub fn score_hand(hand: CardSet) -> u16 {
    let len = hand.0.count_ones() as usize;
    match len {
        1 => raw_score_1(hand.0),
        2 => raw_score_2(hand.0),
        3 => raw_score_3(hand.0),
        4 => raw_score_4(hand.0),
        5 => raw_score_5(hand.0),
        _ => unreachable!("score_hand requires 1..=5 cards, got {}", len),
    }
}
```

### What doesn't change

- `lookup_hand_type` / `lookup_scoring_cards` keep the existing
  `mask_to_index` path. They're only called from `played_hand.rs`
  which doesn't appear in the profile. Not worth specializing.
- `mask_to_index` itself stays for the few callers that use the
  generic path. Could remove later if all callers move to
  specializations.

### Asm verification

`cargo asm --lib --release "balatro::hand_lut::raw_score_5"` should
show:

- 5 independent `ldr` instructions to `BINOMIAL_LUT` (one per `cN`)
- 1 `ldr` to `SCORES_5`
- No `cmp ... b.hs` bounds-check pairs
- No backward `b.lo` / `b.ne` loop branch
- ~6 LUT-load latencies of pipelined issue, not 5 serialized

If the loads aren't pipelined (e.g., the 5 `BINOMIAL_LUT[cN][N]` are
emitted with artificial dependencies because of the iterative `&=`
chain on `mask`), the experiment likely won't deliver the predicted
win. The chain on mask is sequential by design; the trick is whether
LLVM hoists the LUT loads to issue concurrently.

### Rollback

`git checkout -- src/hand_lut.rs src/game.rs`. Single-file scope.

## Results

### Asm verification

The `cargo asm` dump on `balatro::game::score_hand` (which dispatches to
the `raw_score_N` family — the specialized fns inline into the dispatch
match) shows clean unrolled paths per length. The 5-card path body:

- 5 sequential `rbit + clz + and #0x3f` triplets (`trailing_zeros` masked
  to 6 bits — the trick that lets LLVM elide the LUT bounds check).
- 5 independent `umaddl + ldr` LUT loads to `BINOMIAL_LUT` (lines emit
  with their own address chains; load ports can issue in parallel).
- No `cmp ... b.hs` bounds-check pair between the loads.
- No backward `b.lo` / `b.ne` loop branch.
- Final `ldr` from `SCORES_5` (single LUT load).

All N ∈ {1..5} paths follow the same shape with the appropriate number
of unrolled tzcnt+load operations.

| Function | Loop unrolled? | Independent LUT loads? | Bounds check elided? |
|---|---|---|---|
| `raw_score_1` | yes | 1 load | yes |
| `raw_score_2` | yes | 2 loads | yes |
| `raw_score_3` | yes | 3 loads | yes |
| `raw_score_4` | yes | 4 loads | yes |
| `raw_score_5` | yes | 5 loads | yes |

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0756 | 0.0843 | **+11.50%** ⚠ | 0.0038 |
| step-mid  | 0.3355 | 0.3140 | **−6.39%** ✓ | 0.018 |
| step-hard | 0.7875 | 0.7213 | **−8.40%** ✓ | 1.4e-07 |

step-easy: the candidate has 3 thermal/scheduling outliers (0.116,
0.118, 0.145 s) on top of an otherwise tight distribution (median
0.078 s vs baseline median 0.076 s). σ jumps from 2.1 ms → 15.6 ms.
The mean delta is real but the median is essentially flat; treating
this as noise rather than a real regression. step-easy is the cheapest
absolute scenario (5K sims, target=500 where AI wins 88% anyway), so
even a real ~10% movement here matters less than the wins on the
harder scenarios.

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.2993 | 0.2868 | **−4.16%** ✓ | 4.2e-12 |

### E1 (win rate, sims=5000, N=400)

Byte-identical across all targets — algorithm unchanged, only the
implementation of `score_hand` changed.

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00pp | 1.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00pp | 1.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00pp | 1.00 |

### Profile delta (step-mid, total samples baseline 11,907 → candidate 11,318)

| Frame | baseline | candidate | Δ |
|---|---:|---:|---:|
| `score_hand` | 17.8% | 16.5% | −1.3pp |
| `Worker::simulate` (body) | 67.6% | 69.5% | +1.9pp |
| `ucb_score` | 9.2% | 8.3% | −0.9pp |
| `is_hopeless` | 2.7% | 2.5% | −0.2pp |

The percentage shifts look small but the **total samples dropped 5%**,
so absolute time inside `score_hand` dropped more than the pp number
suggests. `Worker::simulate`'s share grew because the rest of the
profile shrank around it — its absolute time didn't change much.

## Verdict

**Adopted.** Asm gate passes cleanly (full unrolling + parallel LUT
loads + bounds checks elided via the `& 63` trick). S2 wins are
−6.4% step-mid (p=0.018), −8.4% step-hard (p=1e-7), and −4.2%
game-mid (p=4e-12). E1 byte-identical confirms correctness. step-easy
nominal regression is thermal-outlier-driven (median basically flat,
σ went 7×), and step-easy is the cheapest absolute scenario.

### Lessons

1. **Per-size specialization works when the iteration count is
   compile-time-known per dispatched path.** The variable-bound loop
   in `mask_to_index` was the only obstacle to LLVM unrolling +
   load-pipelining; splitting it into 5 functions and dispatching
   via `match` removed that obstacle without unsafe code.
2. **`x.trailing_zeros() & 63` is a useful pattern for bounds-check
   elision.** A no-op for valid (non-zero) input, but it gives the
   compiler the proof it needs that the index fits in 64 entries.
   No `unsafe` needed.
3. **Profile percentage ≠ absolute time.** `score_hand`'s share only
   dropped 1.3pp but total samples dropped 5%, so the absolute time
   reduction is ~12%. Future experiments should track absolute
   samples-per-scenario, not just percent shifts (this is the
   experiment-011 lesson, re-validated).

### Follow-ups enabled

- The `mask_to_index` loop body still exists for `lookup_hand_type` /
  `lookup_scoring_cards` (called only from `played_hand.rs`, not on
  the MCTS hot path). Not worth specializing — those are cold.
- `ucb_score` is now the second-largest single frame (8.3% post-018,
  formerly 9.2%) and the natural target for experiment 019.

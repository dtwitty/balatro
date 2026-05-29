# 019 — SIMD-vectorize UCB scoring in the selection loop

**Status**: **dropped**
**Branch / worktree**: none — landing on master directly.
**Baseline**: `0a30925` master (post-018). See `experiments/BASELINE.md`.

## Hypothesis

Restructure `Worker::simulate`'s selection loop into three phases so
the UCB math is exposed to auto-vectorization. Today the per-child
work — HashMap probe, instant-win check, `ucb_score`, hopeless check,
best-tracking — is fused into one sequential loop that the
auto-vectorizer can't touch.

After 018, `ucb_score` is 8.3% of step-mid samples. NEON gives 2× FP64
parallelism per 128-bit register; if LLVM auto-vectorizes the UCB
compute (division + sqrt + division + multiply + add per child), the
math fraction roughly halves. Add a SIMD horizontal argmax in phase 3
and we get a clean win on `simulate`'s 69.5% too.

Pre-bench predictions:

- S2 step-mid wall-clock: **−4% to −8%**.
- `ucb_score` self-time post-019: 8.3% → essentially gone (folded into
  the phase-2 loop, which itself becomes a small frame).
- `Worker::simulate` body: 69.5% → 65–67%.
- E1 byte-identical (algorithm unchanged; just iteration shape).

Falsifiable two ways:

1. asm gate: phase-2 loop must emit NEON FP64 ops (`fdiv.2d`,
   `fsqrt.2d`, `fmul.2d`, `fadd.2d`) and a vectorized reduction in
   phase 3. Verify via `cargo asm` on `Worker::simulate`.
2. bench gate: S2 step-mid ≥ 2% wall-clock win with p < 0.01.

## Motivation

`ucb_score` body is:

```rust
let v = visits as f64;
let avg = total_reward / v;
let bonus = c * (ln_total / v).sqrt();
avg + bonus
```

Pure FP64 math, per-child. The current loop interleaves this with
HashMap probes and tracking variables that have data dependencies
across iterations (`best_move`, `best_non_hopeless`). LLVM won't
vectorize that shape. Splitting into phases breaks the cross-iteration
dependencies for the math pass.

The 016 attempt failed because the work it tried to SIMD (legal_moves
classification) was small and the surrounding refactor cost exceeded
the win. Post-017 and post-018, the relative picture is different:
the UCB compute is now a bigger chunk of `simulate`, the surrounding
work (legal_moves, score_hand) is much cheaper, and the materialized-
arrays pattern that 016 reached for is appropriate here.

## Approach

### Per-Worker reusable buffers

Add fields to `Worker`:

```rust
struct Worker {
    // ... existing
    move_buf:     Vec<BalatroMove>,
    visits_buf:   Vec<u32>,
    rewards_buf:  Vec<f64>,
    hopeless_buf: Vec<bool>,
    scores_buf:   Vec<f64>,
}
```

Initialized with `Vec::with_capacity(256)` (typical mid-game branching
factor is ~50; 256 is the safe ceiling for 8-card hands). Reused
across all visits — `clear()` at the top of phase 1, no allocation
in steady state.

### Phase 1: collect (sequential, unavoidable)

Walk `state.legal_moves()`. For each move:

- Instant-win check (preserves the early `return 1.0` fast path).
- HashMap probe to fetch `Option<&NodeStats>`.
- Push to `move_buf`, push `visits` / `total_reward` to parallel
  buffers (default 0 if unvisited), push `is_hopeless()` result.

This phase still runs scalar — the HashMap probes and `legal_moves`
iteration aren't vectorizable. The win comes from what *isn't* in
this phase: the UCB math.

### Phase 2: vectorizable UCB compute

```rust
let n = move_buf.len();
let scores = &mut scores_buf[..n];
let visits = &visits_buf[..n];
let rewards = &rewards_buf[..n];

// Per-iteration body uses only the position-i values — no
// inter-iteration dependency. LLVM should vectorize this.
for i in 0..n {
    let v = visits[i].max(1) as f64;  // avoid div-by-zero
    let avg = rewards[i] / v;
    let bonus = c * (ln_total / v).sqrt();
    scores[i] = avg + bonus;
}

// Mask unvisited children to +∞ in a second pass (separate from the
// math loop so the math vectorizes cleanly).
for i in 0..n {
    if visits[i] == 0 { scores[i] = f64::INFINITY; }
}
```

The math loop is pure data-parallel: scalar avg + scalar bonus
computation per element. NEON 2-wide FP64 should pick this up.

### Phase 3: argmax (track best-overall + best-non-hopeless)

```rust
let mut best_score = f64::NEG_INFINITY;
let mut best_idx = 0usize;
let mut best_nh_score = f64::NEG_INFINITY;
let mut best_nh_idx: Option<usize> = None;
let mut hopeless_count = 0u64;

for i in 0..n {
    if scores[i] > best_score {
        best_score = scores[i];
        best_idx = i;
    }
    if hopeless_buf[i] {
        hopeless_count += 1;
    } else if scores[i] > best_nh_score {
        best_nh_score = scores[i];
        best_nh_idx = Some(i);
    }
}
```

Two argmaxes in one loop. LLVM may or may not vectorize this — the
data-dependent best-tracking is the 016 antipattern. If it doesn't,
the loop runs scalar at ~1 cycle/iter (cheap; the math is fast).
This is the "okay if it doesn't SIMD" part — vs phase 2 which has to.

If the argmax loop turns out to be a problem, fallback: precompute
`masked_scores[i] = if hopeless_buf[i] { -∞ } else { scores[i] }`,
then run a single SIMD horizontal max over `masked_scores`. The
"best overall" path then needs a separate horizontal max over
`scores`. Two clean reductions, both SIMD-able.

### What doesn't change

- The recursive `simulate` shape (top-level, terminal short-circuit,
  HashMap entry/insert, backprop) stays.
- `ucb_score` and `is_hopeless` keep their `#[inline(never)]` hints
  but the inlining decisions change — `ucb_score` may end up unused
  after the refactor (folded into phase 2).
- `legal_moves` stays as-is.

### Rollback

`git checkout -- src/mcts.rs`. Single-file scope.

### Asm verification

`cargo asm --lib --release "balatro::mcts::Worker::simulate"` should
show, somewhere inside the function:

- Phase 2 math loop: `fdiv.2d`, `fsqrt.2d`, `fmul.2d`, `fadd.2d`,
  and `ldp q/q` (paired f64 loads for visits/rewards).
- The +∞ masking pass: `cmeq.4s` or similar on visits, `bsl.16b`
  to select between computed scores and +∞.
- Phase 3 either vectorizes (less likely) or stays scalar with `fcsel`.

If phase 2 doesn't vectorize, document what shape it took (e.g.,
serialized FP64 with `csel` on the unvisited check) and drop.

## Results

### Asm verification — gate **passed**

Phase 2's math loop emitted exactly the NEON FP64 instruction set
predicted, with 2-way unrolling on top of the 2-wide SIMD:

| Loop | NEON FP64 emitted? | Instructions observed |
|---|---|---|
| Phase 2 math | **yes** | `ucvtf.2d` × 2 (u32 → f64), `fdiv.2d` × 4, `fsqrt.2d` × 2, `fmul.2d` × 2, `fadd.2d` × 2 |
| Phase 2 ∞-mask | scalar | `cset` + scalar store |
| Phase 3 argmax | scalar | `csel` chain (data-dependent best update, classic auto-vec antipattern) |

Each phase-2 iteration processes 4 children (2 SIMD lanes × 2 unroll).
This is the exact shape 016 was trying to reach.

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0680 | 0.0965 | **+41.90%** ❌ | 1.6e-57 |
| step-mid  | 0.2774 | 0.3922 | **+41.38%** ❌ | 4.3e-36 |
| step-hard | 0.6846 | 0.9767 | **+42.68%** ❌ | 9.6e-51 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.2795 | 0.3780 | **+35.22%** ❌ | 1.6e-50 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00pp | 1.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00pp | 1.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00pp | 1.00 |

E1 byte-identical at every target — the refactor was algorithm-
preserving. This is a pure perf measurement, and the perf is much
worse.

### Profile delta — not recorded

A profile run on a +40% slower binary doesn't reveal anything useful
beyond what the bench shows. The candidate was reverted before any
profiling effort.

## Verdict

**Dropped.** The asm gate passed cleanly — phase 2 vectorizes exactly
as predicted, and 016's "did it actually SIMD" failure mode is gone.
But the candidate is **+40% wall-clock slower** across the board,
p ≪ 1e-30 everywhere.

### Why it failed

The SIMD math win was real but tiny relative to the memory-traffic
overhead the refactor added:

1. **Per-child stores in phase 1.** Each move now writes 4 fields to
   per-Worker `Vec`s (move, visits, total_reward, is_hopeless). Each
   `push` is L1 store + capacity check. With branching factor ~50
   and ~118K visits × 20K sims, that's ~12 billion stores per
   step-mid run, plus capacity checks.
2. **Phase 2 reads + writes.** Math loop reads `visits[i]`,
   `rewards[i]`, writes `scores[i]`. The ∞-mask pass reads
   `visits[i]` and `scores[i]` again, writes `scores[i]`. Two
   full passes over the array per visit.
3. **Phase 3 reads.** Argmax reads `scores[i]` and `hopeless[i]`.
   Third pass over the materialized data.

Original code kept best-score, best-move, and the running hopeless
count in **registers** the whole time. The SIMD candidate replaces
register traffic with L1 traffic plus the extra `Vec` machinery.

Rough cycle accounting per child:
- Original: ~10 cycles (serialized `ucb_score` + scalar best-tracking)
- Candidate phase 1: ~8 cycles (4 pushes + is_hopeless call)
- Candidate phase 2 (amortized): ~2 cycles (SIMD math, 4 elements per iter)
- Candidate phase 3: ~3 cycles (argmax with `csel`)
- Plus capacity checks, fixed setup per visit (clear, resize)

Net: candidate ≈ 13+ cycles per child vs original 10. The SIMD wins
~5 cycles on math but loses ~8 cycles on memory shuffling. Net
regression on every child, then multiplied by branching factor × node
count × sims.

### Lessons

1. **Asm gate isn't sufficient for "is this faster."** 016 dropped
   because the asm gate failed; 019 dropped because the asm gate
   passed AND the refactor was still too expensive. The thing the
   asm gate actually proves is "the SIMD pattern is achievable" —
   it doesn't bound the cost of the surrounding restructuring.
2. **Materialize-to-vec patterns lose when the original keeps state
   in registers.** This is a stronger statement than "small reductions
   don't pay for SIMD" — the issue isn't the reduction's *size*, it's
   that you're paying memory traffic to expose data parallelism that
   the original didn't need (because registers handled the state).
3. **MCTS's selection-loop body is a register-resident algorithm.**
   `best_move` and `best_score` (and the hopeless tally) are small,
   live for the duration of one selection, and stay in registers
   under any sane compiler. Forcing them through L1 is a structural
   loss.
4. **SIMD wins in MCTS will come from a different shape entirely.**
   The materialize-and-batch pattern is fundamentally wrong here.
   Future SIMD attempts in `simulate` would need to vectorize work
   that's already going through memory (e.g., HashMap probes, which
   we wouldn't want to mess with, or rollout state in
   `BalatroState::apply_move`).

### What to do next

- Drop the SIMD-in-simulate idea for now. The selection loop is
  best-served by tight scalar code with `ucb_score` inlined back.
- The `#[inline(never)]` hint on `ucb_score` is no longer useful
  (the function is gone in this experiment, but on master it's
  still there from the diagnostic round). Worth removing in a
  follow-up commit since the diagnostic served its purpose and the
  call overhead is ~1% of step-mid.
- The 8.3% `ucb_score` self-time stays where it is. The math is
  inherently sequential at the per-child granularity, and the
  inter-child parallelism isn't extractable without the
  materialization cost that killed this experiment.

### Decision criteria (recorded for reference)

- **Adopt** if asm gate passes AND Δ S2 step-mid ≤ −2% with p < 0.01.
- **Drop early** if phase 2 doesn't vectorize on either single-pass or
  two-pass shape.
- **Drop after bench** if S2 step-mid > −1% or step-hard regresses.

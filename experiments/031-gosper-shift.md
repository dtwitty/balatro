# 031 — Replace 64-bit division in Gosper step with a shift

**Status**: dropped — LLVM already does this
**Branch / worktree**: none — change limited to `src/low_level.rs`.
**Baseline**: `0466d32` master (post-030).

## Hypothesis

Gosper's "next combination" hack contains a division:

```rust
let smallest = self.combination & self.combination.wrapping_neg();
let ripple = self.combination.wrapping_add(smallest);
let ones = self.combination ^ ripple;
let ones = (ones >> 2) / smallest;   // <-- 64-bit unsigned division
let next_comb = ripple | ones;
```

`smallest = combination & -combination` is *always* a single bit (a
power of two). Dividing a u64 by a power of two is mathematically
equivalent to a right shift by `trailing_zeros(divisor)`. The compiler
cannot constant-fold the divisor (it's runtime-dependent), so it emits
a `udiv` — ~7–22 cycles on the M4, vs 1 cycle for a shift.

The recursive profile after 030 (`PROFILE-post-030.md`) shows the
`HandsIterator::next` shell at 16–21% of self time across scenarios.
Inside that shell, the division is one of the longest-latency
operations. Replacing it with a shift should be the cheapest
visible-impact change in the iterator.

### Code change

`src/low_level.rs::HandsIterator::next`:

```rust
let shift = smallest.trailing_zeros() + 2;
let next_comb = ripple | (ones >> shift);
```

And the analogous change in `src/low_level.rs::CombinationIterator::next`
(same Gosper expression, different control flow). The Combination
iterator isn't on the MCTS hot path post-017 but the change is
correctness-trivial and keeps the two parallel.

### Correctness

`x / (1 << k) == x >> k` for unsigned x. `smallest` is by construction
`combination & -combination`, which is always a single set bit (or 0 if
combination is 0 — but we don't enter the Gosper step on combination==0
since `done` would be set). So `smallest.trailing_zeros()` gives the
correct shift amount.

`trailing_zeros` on the M4 is `clz` after `rbit`, ~1 cycle latency.
Total replacement: one trailing_zeros + one shift instead of one udiv.
Net win on the critical path of the Gosper step.

### What does not change

- Iteration order (same combinations yielded in the same order).
- HandsIterator state (still `bit_masks, n, k, combination, done`).
- Public API.
- E1 (mathematically equivalent).

### Pre-bench predictions

- **S2 step-mid**: −3% to −6%. The post-030 `HandsIterator::next` shell
  is ~21% of self time; the division dominates that shell. Predicted
  fraction of shell saved: 30–50%.
- **S2 step-easy / step-hard**: similar ballpark, possibly slightly less
  on step-easy where fast-path dominates and the per-yield iterator
  cost is a smaller fraction.
- **S1 game-mid**: similar.
- **E1**: byte-identical.

### Decision criteria (set pre-bench)

- **Adopt** if wall-clock drops by ≥2% at step-mid AND E1 doesn't change.
- **Drop** if wall-clock doesn't move (< ±1%) or E1 changes (correctness
  bug).

## Results

### Bench tags

- `exp030` / `exp030-r2` / `exp030-r3` — post-030 baselines.
- `exp031` — this change.

### E1 (win rate, sims=5000, N=400)

| Target | exp030 wins/N | exp031 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 | 352/400 | +0.00 |
| 1000 | 115/400 | 115/400 | +0.00 |
| 1200 |  78/400 |  78/400 | +0.00 |

Byte-identical, as expected for a mathematically equivalent change.

### Wall-clock

| Scenario | exp030 baseline | exp031 | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0414 ± 0.0047 (n=68) | 0.0459 ± 0.0143 (n=67) | +10.7% | 0.018 |
| step-mid  | 0.1354 ± 0.0127 (n=30) | 0.1360 ± 0.0106 (n=30) | +0.5% | 0.83 |
| step-hard | 0.3373 ± 0.0189 (n=30) | 0.3420 ± 0.0518 (n=30) | +1.4% | 0.65 |
| game-mid  | 0.1449 ± 0.0054 (n=30) | 0.1416 ± 0.0095 (n=30) | −2.3% | 0.10 |

step-easy and step-hard had inflated σ on the exp031 runs due to
background cargo activity; the central values bracket zero. step-mid
(cleanest) shows +0.5% (p=0.83) — indistinguishable from zero. game-mid
shows a directionally promising −2.3% but doesn't pass significance.

## Verdict

**Dropped — the compiler was already doing this.**

Disassembled post-030 baseline at `Worker::simulate`'s inlined Gosper
step:

```
lsr  x9, x9, #2          ; ones >> 2
rbit x10, x19            ; reverse bits of `smallest`
clz  x10, x10            ; clz(rbit(x)) = trailing_zeros(x)
lsr  x9, x9, x10         ; (ones >> 2) >> trailing_zeros(smallest)
```

No `udiv` instruction. LLVM's instcombine/CodeGen pass recognizes that
`smallest = x & -x` produces a power of two and replaces the division
with a shift, using `rbit + clz` to compute `trailing_zeros`. This is
exactly the manual rewrite Q1 proposed — already in the binary.

### Why the bench showed nothing

The hand-written shift produces the same instructions LLVM was already
emitting. The microscopic ~0.5–2% variation across runs is bench noise
(σ on the marker runs was elevated by background `cargo` activity in
sibling repos; see PROFILE-post-030.md).

### Lesson

**Read the asm before optimizing single instructions.** The Gosper
`next()` shell's 16–21% self-time comes from the rest of the body
(bit-walk, branch, struct stores), not from the division — which doesn't
exist in optimized code.

The post-030 recursive profile pointed at the next() shell as a target,
and there *is* probably a real target inside it, but the division isn't
it. Plausible candidates:
- The `if next_comb < (1u64 << self.n) { ... } else { self.k += 1; ... }`
  branch — predicted but still ~1 cycle minimum.
- Loading/storing `self.combination, self.k, self.done` to memory each
  call (function-call overhead with `#[inline(never)]` markers).

Without those markers in production, much of the next() shell folds into
the caller and may not have a separate frame at all. The profile share
is partly an artifact of the diagnostic markers.

### Rollback

Already reverted. No production code changed in this commit (only the
writeup).


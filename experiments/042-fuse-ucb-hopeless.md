# 042 — Fuse UCB + hopeless into one per-child pass

**Status**: **dropped** — fusion regresses t1200 (+3.5%); tracking adds +2.3pp more. Selection loop already well-compiled (031 lesson).
**Branch / worktree**: `exp/042-fuse-ucb-hopeless` at `experiments/wt/042-fuse-ucb-hopeless`
**Baseline**: post-038 (A+B+C DashMap stack adopted). Measured against the
`PROFILE-post-038.md` MT profile and `baseline-<sha>` once 038 is merged to
master. **Pure-perf, byte-identical** — predict E1 unchanged on every target.

## Hypothesis

The MCTS selection loop computes two independent functions per child —
`ucb_score` and `is_hopeless_atomic` — from the *same* `(visits, wins)`
atomic snapshot, each redundantly recomputing `n = visits as f64` and
`p = wins / n`. Fusing them into one function that takes a single snapshot
and returns `(score, hopeless)`, plus removing a redundant post-loop linear
scan, will cut selection-surface self-time. Predict **S2 −5% to −12%** at
t800/t1200 and **−8% to −15%** at t300 (where `simulate` is 40% of cycles
and selection is the bulk of it), with **E1 byte-identical** (the arithmetic
is unchanged — only restructured).

## Motivation

`PROFILE-post-038.md`: `simulate` (UCB + hopeless + instant-win, all inlined)
is **40.5% / 20.5% / 20.3%** of MT self-time (t300/t800/t1200). The post-037
recursive ST split decomposed that selection surface as:

| Frame | t800 ST self |
|---|---:|
| `sim_ucb_select` shell (loop + atomic loads) | 12.0% |
| `is_hopeless_atomic` (Wilson-UB sqrt) | 12.0% |
| `ucb_score` (avg + sqrt bonus) | 6.6% |

The post-037 profile's sub-finding #1: *"`is_hopeless_atomic` costs as much
as the UCB math plus the loop shell, and it does its own `sqrt` on a Wilson
interval — entirely separate from `ucb_score`'s `sqrt`. Both run for every
child every descent. This is the strongest case yet for fusing UCB +
hopeless: they read the same `(visits, wins)` atomic pair and could share
one snapshot and combine the math."*

Two distinct `sqrt`s remain (the exploration bonus and the Wilson spread are
genuinely different quantities — fusion does **not** eliminate a `sqrt`),
but the snapshot load, the `visits as f64` conversion, the `wins / visits`
division, the `min_visits` branch, and the function-call/inlining overhead
are all shared today only by luck of inlining. Making the sharing explicit
lets the compiler keep `n`, `p` in registers across both computations.

## Current code (`src/mcts.rs`)

```rust
// ucb_score(v, w, ln_total, c):  n = v as f64; avg = w/n; bonus = c*sqrt(ln_total/n)
// is_hopeless_atomic(v, w, ...):  n = v as f64; p = w/n; Wilson UB sqrt; < threshold

for (m, s) in node.children.iter() {
    let (v, w) = s.load();
    let score = ucb_score(v, w, ln_total, c);              // computes n, p, sqrt
    if best_move.map_or(true, |(_, b)| score > b) { best_move = Some((*m, score)); }
    if is_hopeless_atomic(v, w, hcfg.threshold, hcfg.z_score, hcfg.min_visits) { // computes n, p again, sqrt
        hopeless_count += 1;
    } else if best_nh.map_or(true, |(_, b)| score > b) {
        best_nh = Some((*m, score));
    }
}
...
let sel_stats = node.find(&selected).expect("selected must exist");  // SECOND O(n) linear scan
```

## Approach

All changes confined to `src/mcts.rs`. No algorithm change; identical
selection result, identical hopeless set.

1. **Fuse.** Replace the two free functions with one:

   ```rust
   #[inline]
   fn ucb_and_hopeless(
       visits: u32, wins: u32, ln_total: f64, c: f64,
       threshold: f64, z: f64, min_visits: u32,
   ) -> (OrderedFloat<f64>, bool) {
       if visits == 0 {
           return (OrderedFloat(f64::INFINITY), false); // unvisited: max score, never hopeless
       }
       let n = visits as f64;
       let p = wins as f64 / n;                 // shared division
       let score = p + c * (ln_total / n).sqrt();
       let hopeless = if visits < min_visits {
           false
       } else {
           let z2 = z * z;
           let denom = 1.0 + z2 / n;
           let center = p + z2 / (2.0 * n);
           let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
           (center + spread) / denom < threshold
       };
       (OrderedFloat(score), hopeless)
   }
   ```

   Note `ucb_score` returns `avg = wins/n` then `+bonus`; `is_hopeless`'s `p`
   is the same `wins/n`. The `visits == 0` early-out (currently inside
   `ucb_score`) and the `visits < min_visits` early-out (inside
   `is_hopeless`) are both preserved with identical semantics.

2. **Track the selected child's stats in the loop**, eliminating the second
   linear scan. Carry `&AtomicStats` (or the index) alongside `best_nh` /
   `best_move` so the virtual-loss `fetch_add` at line ~310 uses it directly
   instead of re-scanning all ~200–400 children via `node.find(&selected)`.
   This removes the **only hot caller of `find`** — which is why a sorted-
   children + binary-search `find` (the `AtomicTreeNode` comment's
   suggestion, needing `BalatroMove: Ord`) is moot: deleting the scan (0
   comparisons) strictly beats binary-searching it (~8), and the UCB /
   instant-win loops must visit every child regardless.

3. Keep `ucb_score` / `is_hopeless_atomic` only if still referenced
   elsewhere (e.g. tests); otherwise inline-delete.

Rollback: `git worktree remove experiments/wt/042-fuse-ucb-hopeless &&
git branch -D exp/042-fuse-ucb-hopeless`.

## Correctness / what does not change

- The fused function returns the **same** `OrderedFloat` score and the
  **same** boolean hopeless verdict for every `(visits, wins)` input — it is
  a pure refactor of arithmetic already present. Float operations are
  performed in the same order (avg-then-bonus; Wilson center/spread/denom),
  so results are bit-for-bit identical, not merely close.
- Tie-breaking is unchanged: `best_move` / `best_nh` keep the first-max rule
  over children in the same iteration order.
- Removing the `node.find` scan changes only *how* the selected child's
  stats pointer is obtained — same pointer, same node.
- **E1: byte-identical single-threaded** (selection result unchanged); MT
  aggregate within noise as always.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 (fuse + drop redundant scan) | −8% to −15% | −5% to −12% | −5% to −12% |
| E1 | byte-identical | byte-identical | byte-identical |

The redundant `node.find` scan removal is a second, independent slice: it
deletes one full O(children) pass per descent. If the fusion alone
underdelivers, the scan removal should still bank a few percent — report
them separately (fuse-only vs fuse+scan) if the combined number is
ambiguous.

## Decision criteria (set pre-bench)

- **Adopt** if S2 improves ≥4% on at least t800 **and** t1200 (the
  production-representative cases) with **E1 single-threaded byte-identical**
  (hard gate — any divergence means the refactor changed the math and is a
  bug, not a regression to weigh).
- **Drop** if S2 is flat (≤2%) everywhere — would mean the compiler was
  already sharing `n`/`p` across the two inlined calls and the fusion buys
  nothing (cf. the 031 lesson: LLVM sometimes already did it).
- If fusion is flat but the scan removal isn't, adopt **only** the scan
  removal.

## Bench plan

1. S2 (hyperfine n=30) t300/t800/t1200: baseline, fuse-only, fuse+scan.
2. E1 single-threaded byte-identical smoke
   (`play-many --target-score 1000 --num-simulations 5000
   --single-threaded-mcts --num-seeds 400`) — must match post-038's
   116/400 = 29.00% exactly.
3. No MT E1 strength run needed (byte-identical), but run the standard MT
   E1 (sims=200000, N=100) once as a sanity check that interleaving wasn't
   perturbed.

## Results

Benched in one clean serialized session against a freshly-measured post-038
baseline (`post038-base`), hyperfine n=30. Two cells:
- **fuse+track** = fused `ucb_and_hopeless` **and** the per-loop
  `&AtomicStats` tracking that drops the `find` scan.
- **fuse-only** (ablation) = fused function, but tracking reverted (linear
  `find` restored) — isolates the fusion from the tracking.

### S2 (hyperfine, n=30) — Δ% vs baseline (p, Welch)

| Scenario | fuse+track | fuse-only |
|---|---|---|
| t300  | −6.1% (p=0.021) | −7.4% (p=4e-04) |
| t800  | −2.7% (p=0.097, ns) | +0.7% (p=0.70, ns) |
| t1200 | **+5.8% (p=4e-04)** | **+3.5% (p=0.012)** |

### E1

Single-threaded byte-identical smoke: **116/400 = 29.00%** (the math is
unchanged, as designed).

## Verdict

**Dropped.** Both components independently **regress the large tree (t1200)**:

- **The fusion itself** regresses t1200 **+3.5%** even with tracking reverted
  (fuse-only cell). This is the 031 lesson again — LLVM was already CSE-ing
  the shared `(visits, wins)` snapshot across the two inlined calls, so
  fusing buys no compute; worse, forcing the combined branch structure
  produces *worse* codegen on the large, fully-explored t1200 selection loop
  (it helps only the small discard-bound t300).
- **The per-loop `&AtomicStats` tracking** adds a further **+2.3pp** to the
  t1200 regression (5.8% vs 3.5%). Removing the `find` scan this way is a
  wash-to-negative: carrying the pointer bloats the `best_move`/`best_nh`
  tuples 24 → 32 bytes and copies them every iteration — O(children) per
  descent, the same order as the single `find` scan it eliminates, but with
  more register pressure.

Net: a small t300 win bought at a significant t1200/t800 cost — fails the
pre-registered bar (≥4% at t800 **and** t1200; got ns and a regression). The
selection surface is genuinely ~20–40% of cycles, but it is **already
well-compiled**; squeezing it needs a different idea (e.g. SIMD over the
child stats — though 019 already found SIMD-UCB unprofitable), not this
refactor. E1 byte-identical throughout, so nothing was broken — it just
isn't faster. `find` and the separate `ucb_score`/`is_hopeless_atomic` stay
as they were on master.

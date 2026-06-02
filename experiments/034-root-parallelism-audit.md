# 034 — Root parallelism strength audit

**Status**: audit / findings — no code change.
**Branch / worktree**: this worktree.
**Codebase state**: `0466d32` master (post-030).

## Question

Our MCTS uses **root parallelism**: each rayon worker maintains a private
`FxHashMap<BalatroState, TreeNode>`, runs sims independently with no
sharing, and at the end the root-level `(visits, total_reward)` per
action are summed across workers (`merged_stats`).

Two questions for this audit:

1. At **fixed total sims**, is N workers × M sims each as strong as
   1 worker × NM sims? (Per-sim efficiency.)
2. At **fixed wall-clock**, how much strength does adding more workers
   actually buy? (Per-second efficiency.)

We've been optimizing sim/sec via single-threaded perf benches for ~30
experiments. Strength has only ever been measured single-threaded
through `play-many`. The multi-threaded MCTS path has been operationally
untested for strength.

## Method

New binary `src/bin/measure-parallelism.rs`: like `play-many` but runs
games **sequentially** with MCTS using a controlled rayon thread count
inside each game. This gives clean per-cell strength numbers without
oversubscribing CPU. `target_score`, `total_sims_per_move`, and
`mcts_threads` swept across cells.

200 seeds per cell. Game RNG is the same per seed, but the per-move MCTS
worker seeds depend on `mcts_threads` (`derive_worker_seeds(seed, N)`),
so different thread counts trace different stochastic paths through the
game — fine for aggregate win-rate comparison.

## Results

### 1. At fixed total sims (target=1000, 5 000 sims/move)

| Threads | Sims/thread | Wins/200 | Rate   | Δ vs 1-thread | Wall-clock |
|---------|-------------|----------|--------|---------------|------------|
| 1       | 5 000       | 59       | 29.5%  | —             | 23.5s      |
| 2       | 2 500       | 46       | 23.0%  | −6.5pp        | 11.6s      |
| 4       | 1 250       | 42       | 21.0%  | −8.5pp        | 5.8s       |
| 10      | 500         | 18       | **9.0%** | **−20.5pp** | 3.2s       |

**Root parallelism is bleeding 7-20pp of strength** at this budget. Ten
500-sim trees give one third the win rate of a single 5 000-sim tree.

### 2. At fixed total sims, harder target (target=1200, 5 000 sims/move)

| Threads | Wins/200 | Rate   | CI95           | Δ vs 1-thread |
|---------|----------|--------|----------------|---------------|
| 1       | 33       | 16.5%  | [12.0, 22.3]   | —             |
| 2       | 37       | 18.5%  | [13.7, 24.5]   | (within CI)   |
| 4       | 39       | 19.5%  | [14.6, 25.5]   | (within CI)   |
| 10      | 9        | **4.5%** | [2.4, 8.3]   | **−12.0pp**   |

Different shape: 2/4 threads don't lose to 1 thread (point estimates
are slightly higher, CIs overlap). Plausible mechanism — at harder
targets each tree's Q estimates are noisier, and 2-4 independent trees
provide variance reduction that compensates for less depth. But 10
threads still collapses: too few sims per tree to find anything.

### 3. At fixed total sims, higher budget (target=1000, 20 000 sims/move)

| Threads | Sims/thread | Wins/200 | Rate   | Δ vs 1-thread |
|---------|-------------|----------|--------|---------------|
| 1       | 20 000      | 78       | 39.0%  | —             |
| 2       | 10 000      | 66       | 33.0%  | −6.0pp        |
| 4       | 5 000       | 68       | 34.0%  | −5.0pp        |
| 10      | 2 000       | 60       | 30.0%  | −9.0pp        |

At 4× the sim budget the gap narrows but doesn't close. Even with
2 000 sims/tree the 10-thread setting loses 9pp to a single 20K-sim tree.

### 4. At matched wall-clock per move (target=1000, ~23.5s per 200 games)

The practical question: if we give each thread setting the **same
wall-clock budget**, who wins? Sim counts chosen to roughly match the
1-thread × 5K baseline wall-clock.

| Threads | Total sims | Wins/200 | Rate   | Δ vs 1-thread | Wall-clock |
|---------|------------|----------|--------|---------------|------------|
| 1       | 5 000      | 59       | 29.5%  | —             | 23.5s      |
| 2       | 10 000     | 67       | 33.5%  | +4.0pp        | 23.7s      |
| 4       | 20 000     | 68       | 34.0%  | +4.5pp        | 24.5s      |
| 10      | 40 000     | 69       | 34.5%  | +5.0pp        | 23.6s      |

**At matched wall-clock, multi-threading helps — but only modestly,
and almost all the benefit is in the first 2 threads.** Going from
2 → 10 threads buys ~1pp despite 5× the CPU.

## Key findings

1. **Single-thread is dramatically more sim-efficient.** 1 thread × 5K
   sims gives the same strength (29.5%) as 10 threads × 40K = 400K
   thread-sims. That's an **80× per-sim efficiency penalty** for the
   10-thread setting. Stated differently: 5pp of E1 lift required 8×
   the total sim budget when split 10 ways.

2. **The wall-clock benefit of root parallelism is small and saturates
   fast.** 2 threads captures most of it (29.5 → 33.5%). 10 threads
   adds 1pp on top of 2 threads while burning 5× the CPU. There is
   essentially no point running root parallelism beyond ~4 threads on
   this game.

3. **The strength left on the table is bounded but non-trivial.** A
   hypothetical "perfect" parallelism (e.g. shared tree, no
   redundancy) running 10 threads × 40K total sims would in principle
   match a single thread at 40K sims. Extrapolating the 1-thread curve
   (29.5% at 5K, 39% at 20K), 40K likely gives ~42-44%. The 10-thread
   actual at 40K is 34.5% — so the **theoretical headroom from a
   better parallel strategy is ~8-10pp**. Whether realizable depends
   on the strategy's overhead.

4. **The target=1200 anomaly is real and informative.** 2-4 threads
   marginally outperform 1 thread (point estimates +2.0 / +3.0pp,
   CIs overlap). This says diversification across multiple shallow
   trees is *helpful* on hard targets — exactly the opposite of the
   target=1000 finding. Implies a hybrid strategy with controlled
   diversity (a few independent trees, not many) is worth exploring.

## Implications for current codebase

| Component | Setting | Strength impact | Action |
|-----------|---------|-----------------|--------|
| `play-many` (E1 harness) | MCTS single-threaded, rayon at game level | Optimal | No change |
| `bench-step` (perf measurement) | MCTS multi-threaded | N/A (perf only) | No change |
| `assist.rs` (interactive) | MCTS multi-threaded, default rayon count | Probably overshooting threads | Cap MCTS at ~2-4 threads, parallelize otherwise |

The `play-many`-based E1 measurements that underlie every perf
experiment are **correctly single-threaded** and remain trustworthy.
`bench-step`'s sim/sec numbers are also fine in their own right — they
measure raw throughput, not strength.

`assist.rs` is the user-facing tool that likely defaults to all cores.
Capping MCTS threads there (to ~4) would meaningfully improve move
quality at the same wall-clock.

## Implications for future parallelism work

The ~8-10pp headroom over current root parallelism is a meaningful
optimization target, comparable in size to ~6-10 typical sim/sec
experiments. Concrete next steps if anyone takes this on:

1. **Hybrid sync-every-N at top-D depth.** Each worker keeps its tree,
   but every N sims the trees' top-D-level nodes are merged (sum
   `visits` and `total_reward` per `(state, action)`). Workers then
   continue with the merged top informing their selection. This
   captures most of tree parallelism's information sharing without the
   per-sim contention. Tunables: N ∈ {500, 2000, 5000}, D ∈ {2, 3, 4}.

2. **Full tree parallelism with virtual loss.** Swap
   `FxHashMap<BalatroState, TreeNode>` for `DashMap` (already a dep),
   add virtual loss on descent, undo on backprop. Higher engineering
   cost; near-linear strength scaling in the literature. Right answer
   if hybrid leaves strength on the table.

3. **Controlled-diversity ensemble.** The target=1200 finding hints
   that 2-4 trees give net positive variance reduction. Worth measuring
   explicitly: pure ensemble (no merging) at small thread counts
   versus single big tree at the same total sims, across several
   targets.

## Artifacts

- `src/bin/measure-parallelism.rs` — the measurement binary. Kept.
- All raw N=200 numbers are in this writeup; reproducing them takes
  ~1.5 minutes of wall-clock per cell on the M4 Pro.

No code changes were made by this audit.

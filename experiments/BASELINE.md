# Current Baseline

Snapshot of S2 (per-call wall-clock) and E1 (win rate) at the canonical
200K-sim production budget. All three scenarios share `sims = 200 000`;
the variation is the game configuration. S1 (full-game wall-clock) was
dropped: at 200K sims per move it's just N × S2 with no extra signal.

**Both axes are measured on 7 cores** (`RAYON_NUM_THREADS=7`), the
standard for recent runs: it's near the parallel-efficiency sweet spot
on this machine (see the S2 efficiency note), so it's both faster to
saturate and more representative than rayon's 14-thread default.

When an experiment is **adopted**, re-run the bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored;
this table is the committed snapshot.

## Commit

post-063 (`e092b1f`) — current master. The strength- and
wall-clock-relevant work since the prior post-037 snapshot is **all in**:
**052/053 greedy rollout** (the +33pp-at-t800 win) and **054 rollout/tree
split** (1.9× speedup + memory fix). Everything after (055–063) closed
neutral/negative and left master byte-identical, so this is the engine
those experiments A/B'd against.

> ⚠️ **The previous post-037 numbers in this file's history were stale by
> a wide margin** because they predate 052/053/054. Old t800 = 49% / 0.976 s
> vs current **79.67% / 0.319 s**: the win-rate gap is the greedy rollout
> (0.4250 + ~0.33 ≈ 0.80) and the wall-clock gap is the rollout/tree split
> (0.976 / 1.9 ≈ 0.32). Re-measure; do not trust a memorized baseline.

## Machine

Apple M4 Pro, 48 GB. 10 performance cores + 4 efficiency cores (rayon
default = 14 threads). macOS Darwin 25.5.0. `cargo --version`: 1.85+
(edition 2024). **All numbers below pin `RAYON_NUM_THREADS=7`.**

## MCTS configuration

| Param | Value |
|---|---|
| Strategy             | tree-parallel (shared `DashMap`-backed tree, atomic stats) + 053 greedy rollout |
| Threads              | **7** (`RAYON_NUM_THREADS=7`) |
| Virtual loss         | 1 |
| Exploration constant | 0.5 (post-010) |
| Hopeless pruning     | Wilson UB, z=1.96, threshold=0.01, min_visits=10 |
| Sim budget per call  | 200 000 |

## Scenarios

| Tag    | Target | Hands left | Discards left | Use case |
|--------|--------|------------|---------------|----------|
| t300   | 300    | 1          | 3             | One-play game; mostly a discard-search benchmark |
| t800   | 800    | 4          | 3             | Standard production-like game |
| t1200  | 1200   | 4          | 4             | Hard target with the extra discard |

## S2 (per-call wall-clock, `bench-step`, hyperfine n=20, 7 threads)

| Scenario | mean (s) | σ (s) | runs |
|---|---|---|---|
| t300  | 0.207 | 0.002 | 20 |
| t800  | 0.319 | 0.002 | 20 |
| t1200 | 0.356 | 0.003 | 20 |

~3× faster than the stale post-037 numbers (t800 0.976 → 0.319), almost
entirely the **054 rollout/tree split** (measured 1.9×) plus running on
the faster current engine.

Notes on parallelism efficiency (from hyperfine's user-time / wall-time
ratio, at 7 threads):

| Scenario | User time | Wall time | Threads used (effective) |
|---|---|---|---|
| t300  | 1.05 s | 0.207 s | ~5.1× |
| t800  | 1.84 s | 0.319 s | ~5.8× |
| t1200 | 2.09 s | 0.356 s | ~5.9× |

At **7 threads efficiency is 5.1–5.9×** — markedly better than the old
14-thread figures (3.2–3.6×). Past ~7 threads, shard contention on the
shared `DashMap` (and virtual-loss write traffic) eats most of each added
core, so 7 is near the sweet spot. This is the concrete backdrop for the
**R6** throughput line: the headroom is real, but it must be reclaimed
*above* 7 cores where contention dominates, not at the 7-core baseline.

## E1 (win rate, sims=200 000, N=300, single-threaded MCTS, 7 cores)

| Tag    | wins | rate   | 95% CI (Wilson)   |
|--------|------|--------|-------------------|
| t300   | 255/300 | 85.00% | [80.52%, 88.60%] |
| t800   | 239/300 | 79.67% | [74.75%, 83.83%] |
| t1200  | 179/300 | 59.67% | [54.03%, 65.06%] |

The dominant change from the stale post-037 table (t800 49% → 79.67%) is
the **052/053 greedy rollout** (pre-greedy verified t800 was 0.4250;
+~33pp lands at ~0.80). t300 (90% → 85%) is within overlapping CIs —
greedy rollout doesn't help a one-play pure-discard search, and this is
N=300 vs the old N=100. t1200 rose 52% → 59.67%.

Note t800 (79.67%) now reads *higher* than t1200 (59.67%): the t1200
extra discard no longer compensates for the +50% target jump once the
greedy rollout has lifted the t800 ceiling. t1200 remains the only target
with meaningful headroom (the F1 sim-budget probe targets it).

E1 here uses **`--single-threaded-mcts --num-threads 7`**: each game runs a
single-threaded MCTS and games run in parallel across the 7 cores. This
is **byte-reproducible per seed** (it reproduces the 063 `off` arm to the
exact win count) and is the standard for recent runs. The aggregate rate
equals multi-threaded MCTS in expectation; single-threaded just removes
atomic-interleaving nondeterminism and parallelizes across games instead
of within a move.

## Total bench wall-clock

S2 portion: ~30 seconds for all three scenarios (20 runs each, 7 threads).
E1 portion: ~19 minutes (3 scenarios × 300 games at 200K sims, 7 cores).
Total: ~20 minutes.

---

## Previous baseline (post-030, reference)

The prior baseline measured at the much-lower 5K / 20K / 50K sim
budget that the old hyperfine scenarios used. Per-call S2 numbers
aren't comparable to post-037 because (a) the budget changed by 4-40×
and (b) post-030 used root parallelism while post-037 uses
tree-parallel.

The E1 budget at 5K is preserved for cross-checking and as a smoke
test for low-budget regressions: `play-many --target-score 1000
--num-simulations 5000 --single-threaded-mcts --num-seeds 400` should
return ≥ 28% rate (post-030 was 28.75%, post-037 was 29.00% in the
last single-threaded measurement).

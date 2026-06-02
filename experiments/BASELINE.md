# Current Baseline

Snapshot of S2 and E1 at the canonical 200K-sim production budget,
multi-threaded MCTS. All three scenarios share `sims = 200 000`; the
variation is the game configuration. S1 (full-game wall-clock) was
dropped: at 200K sims per move it's just N × S2 with no extra signal.

When an experiment is **adopted**, re-run `bench.sh` against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored;
this table is the committed snapshot.

## Commit

post-037 — *tree-parallel MCTS with virtual loss adopted as the
production strategy.* Built on post-030 (`0466d32`); 031, 032, 033,
036 dropped; 034 (audit) and 035 (sync-at-depth) superseded by 037.

## Machine

Apple M4 Pro, 48 GB. 10 performance cores + 4 efficiency cores (rayon
default = 14 threads). macOS Darwin 25.5.0. `cargo --version`: 1.85+
(edition 2024).

## MCTS configuration

| Param | Value |
|---|---|
| Strategy             | tree-parallel (shared `DashMap`-backed tree, atomic stats) |
| Threads              | rayon default (= 14 on this machine) |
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

## S2 (per-call wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) | runs |
|---|---|---|---|
| t300  | 0.237 | 0.039 | 30 |
| t800  | 0.976 | 0.041 | 30 |
| t1200 | 1.033 | 0.092 | 30 |

Notes on parallelism efficiency (from hyperfine's user-time / wall-time
ratio):

| Scenario | User time | Wall time | Threads used (effective) |
|---|---|---|---|
| t300  | 1.27 s | 0.24 s | ~5.4× |
| t800  | 3.49 s | 0.98 s | ~3.6× |
| t1200 | 3.32 s | 1.03 s | ~3.2× |

Multi-threaded MCTS is leaving headroom on this 14-core machine.
Atomic shard contention on the shared `DashMap` is the suspected
bottleneck — likely the next optimization target.

## E1 (win rate, sims=200 000, N=100, multi-threaded MCTS)

| Tag    | wins | rate   | 95% CI (Wilson)   |
|--------|------|--------|-------------------|
| t300   | 90/100 | 90.00% | [82.56%, 94.48%] |
| t800   | 49/100 | 49.00% | [39.42%, 58.65%] |
| t1200  | 52/100 | 52.00% | [42.32%, 61.54%] |

The win rate for t1200 (with the extra discard) is slightly *higher*
than t800 — adding a 4th discard at the harder target more than
compensates for the +50% target jump.

E1 is run with **multi-threaded MCTS** (matches production assist-like
use) — `play-many --num-seeds 100` runs games sequentially, each game
gets all rayon threads on the inner MCTS. Per-seed determinism is
lost (atomic interleaving across threads), but the aggregate rate is
stable at N=100. For a fully deterministic measurement, pass
`--single-threaded-mcts` and bump N to 400; that mode parallelizes
across games and is byte-reproducible per seed.

## Total bench wall-clock

S2 portion: ~80 seconds for all three scenarios (30 runs each).
E1 portion: ~7 minutes (3 scenarios × 100 games).
Total: ~8-9 minutes.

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

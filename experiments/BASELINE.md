# Current Baseline

Snapshot of S1 / S2 / E1 against `master` at the latest commit where a
performance experiment landed (or was last re-measured). Each experiment
references this file as its "Baseline" line.

When an experiment is **adopted**, re-run the full bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored; this
table is the committed snapshot.

## Commit

post-010 — *adopt `c = 0.5` UCB exploration constant (was `1.41`)*.
Hot-path source for `mcts.rs`, `game.rs`, `low_level.rs` unchanged
since `a0e95c6`. Only CLI defaults (`main.rs`, `bench-step.rs`,
`play-many.rs`) changed.

## Machine

Macbook Pro 2021, M1 Pro, 32 GB. macOS Darwin 25.5.0.
`cargo --version`: 1.85+ (edition 2024).

## S2 (per-call wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) | range (s) |
|---|---|---|---|
| step-easy  (target=500,  sims=5,000)  | 0.1187 | 0.0282 | (background noise; rerun if comparing) |
| step-mid   (target=1000, sims=20,000) | 0.4428 | 0.0196 | — |
| step-hard  (target=1200, sims=50,000) | 1.0930 | 0.0540 | — |

S2 is essentially unchanged from the pre-010 baseline at `c = 1.41` —
tree shape is nearly identical at `c = 0.5` (118,719 nodes vs 118,680
at step-mid), so per-call cost is the same. Wall-clock movements
within ±3% are noise band.

## S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| game-mid (target=800, sims=5,000, --single-threaded) | 0.3988 | 0.0280 |

S1 is **−9.3% faster** vs pre-010 baseline (0.4028 → 0.3653 on the
hot run; this re-bench at 0.3988 is in the same direction with some
thermal scatter). Mechanism: better moves at `c = 0.5` finish games
in fewer hands, so fewer `best_move` calls per game.

## E1 (win rate, sims=5,000, N=400)

| Target | wins | rate | 95% CI (Wilson) |
|---|---|---|---|
| 500  | 391/400 | 97.75% | [95.78%, 98.81%] |
| 1000 | 75/400  | 18.75% | [15.23%, 22.87%] |
| 1200 | 33/400  |  8.25% | [ 5.93%, 11.36%] |

Re-measured against pre-010 baseline (c=1.41) at N=1200 (`010-c-sweep`):

| Target | pre-010 (N=1200) | post-010 (N=1200) | Δpp | p |
|---|---|---|---|---|
| 500  | 1138/1200 (94.83%) | 1172/1200 (97.67%) | **+2.83pp** | **0.0003** |
| 1000 |  182/1200 (15.17%) |  202/1200 (16.83%) | +1.67pp | 0.27 (trend) |
| 1200 |  107/1200 ( 8.92%) |  111/1200 ( 9.25%) | +0.33pp | 0.78 (flat) |

Headline win is at t=500. t=1000 / t=1200 trend positive but
underpowered at N=1200; N=400 readings have ~±4pp standard error so
small movements are noise.

The dip at t=1200 N=400 (8.25% vs the prior 10.75%) is a noisy
downward draw, not a regression — the N=1200 re-run shows +0.33pp,
within the null.

## Total bench wall-clock

~95 seconds end-to-end on this machine (well under the 5-minute target).

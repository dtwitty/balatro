# Current Baseline

Snapshot of S1 / S2 / E1 against `master` at the latest commit where a
performance experiment landed (or was last re-measured). Each experiment
references this file as its "Baseline" line.

When an experiment is **adopted**, re-run the full bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored; this
table is the committed snapshot.

## Commit

post-011 — *adopt single-state-machine `HandsIterator`* (was a 5-way
`Chain<...>`). Built on post-010 (`c = 0.5`).

## Machine

Macbook Pro 2021, M1 Pro, 32 GB. macOS Darwin 25.5.0.
`cargo --version`: 1.85+ (edition 2024).

## S2 (per-call wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| step-easy  (target=500,  sims=5,000)  | 0.1054 | 0.0044 |
| step-mid   (target=1000, sims=20,000) | 0.4288 | 0.0538 |
| step-hard  (target=1200, sims=50,000) | 1.0160 | 0.0300 |

step-hard improved by **~7%** vs post-010 (1.0929 → 1.0160). step-mid
shows ~3% improvement with elevated σ (background interference during
this run; signal stands at p<0.001 across multiple re-benches —
see `011-single-hands-iter.md`).

## S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| game-mid (target=800, sims=5,000, --single-threaded) | 0.3771 | 0.0151 |

S1 improved by **~5–10%** vs post-010 (0.3988 → 0.3771 here; the 011
verdict measured 0.3585 with much lower σ). Same direction as the
post-010 S1 win — better moves and tighter inner loop compound at
game scale.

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

# Current Baseline

Snapshot of S1 / S2 / E1 against `master` at the latest commit where a
performance experiment landed (or was last re-measured). Each experiment
references this file as its "Baseline" line.

When an experiment is **adopted**, re-run the full bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored; this
table is the committed snapshot.

## Commit

`a0e95c6` — *Remove AlphaZero / ML scaffolding — MCTS only*

## Machine

Macbook Pro 2021, M1 Pro, 32 GB. macOS Darwin 25.5.0.
`cargo --version`: 1.85+ (edition 2024).

## S2 (per-call wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) | range (s) |
|---|---|---|---|
| step-easy  (target=500,  sims=5,000)  | 0.1051 | 0.0045 | 0.0995 … 0.1189 |
| step-mid   (target=1000, sims=20,000) | 0.4326 | 0.0314 | 0.4047 … 0.5515 |
| step-hard  (target=1200, sims=50,000) | 1.0700 | 0.0600 | 0.9950 … 1.2580 |

## S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) | range (s) |
|---|---|---|---|
| game-mid (target=800, sims=5,000, --single-threaded) | 0.4136 | 0.0137 | 0.3939 … 0.4438 |

## E1 (win rate, sims=5,000, N=400)

| Target | wins | rate | 95% CI (Wilson) |
|---|---|---|---|
| 500  | 381/400 | 95.25% | [92.70%, 96.94%] |
| 1000 | 59/400  | 14.75% | [11.61%, 18.56%] |
| 1200 | 43/400  | 10.75% | [ 8.08%, 14.17%] |

## Total bench wall-clock

~95 seconds end-to-end on this machine (well under the 5-minute target).

# Current Baseline

Snapshot of S1 / S2 / E1 against `master` at the latest commit where a
performance experiment landed (or was last re-measured). Each experiment
references this file as its "Baseline" line.

When an experiment is **adopted**, re-run the full bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored; this
table is the committed snapshot.

## Commit

post-017 — *adopt removal of all three `legal_moves` heuristics*
(dominated-hand, non-high-card, single-card-discard). Built on
post-011 (single-state-machine `HandsIterator`).

## Machine

Macbook Pro 2021, M1 Pro, 32 GB. macOS Darwin 25.5.0.
`cargo --version`: 1.85+ (edition 2024).

## S2 (per-call wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| step-easy  (target=500,  sims=5,000)  | 0.0830 | 0.0034 |
| step-mid   (target=1000, sims=20,000) | 0.3882 | 0.2560 |
| step-hard  (target=1200, sims=50,000) | 0.7907 | 0.0204 |

step-easy improved by **~20%** vs post-011 (0.1054 → 0.0830);
step-hard improved by **~22%** (1.0160 → 0.7907). step-mid σ is wild
on the post-017 run (one outlier dragged the mean — see 017 writeup);
median wall-clock is consistent with the step-easy / step-hard pattern.

## S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| game-mid (target=800, sims=5,000, --single-threaded) | 0.3481 | 0.0057 |

S1 improved by **~7.3%** vs post-011 (0.3756 → 0.3481, p=1.3e-17).

## E1 (win rate, sims=5,000, N=400)

| Target | wins | rate | 95% CI (Wilson) | vs post-011 |
|---|---|---|---|---|
| 500  | 352/400 | 88.00% | [84.45%, 90.83%] | **−9.75pp** |
| 1000 | 115/400 | 28.75% | [24.53%, 33.37%] | **+10.00pp** |
| 1200 |  78/400 | 19.50% | [15.92%, 23.67%] | **+11.25pp** |

The target-dependent split is the adopt rationale: AI is more useful
at the harder targets and the engineering simplification is significant.
See `017-heuristic-verify.md` for the full per-target analysis.

## Total bench wall-clock

~75 seconds end-to-end on this machine (faster than post-011's 95 s
because step-hard dropped from 1.02 s × 30 to 0.79 s × 30).

---

## Previous baseline (post-011, reference)

Pre-017 numbers, for historical comparison and to track the size of
the 017 movement:

| Scenario | mean (s) | σ (s) |
|---|---|---|
| step-easy | 0.1054 | 0.0044 |
| step-mid  | 0.4288 | 0.0538 |
| step-hard | 1.0160 | 0.0300 |
| game-mid  | 0.3771 | 0.0151 |

| Target | wins/N | rate |
|---|---|---|
| 500  | 391/400 | 97.75% |
| 1000 |  75/400 | 18.75% |
| 1200 |  33/400 |  8.25% |


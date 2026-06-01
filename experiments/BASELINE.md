# Current Baseline

Snapshot of S1 / S2 / E1 against `master` at the latest commit where a
performance experiment landed (or was last re-measured). Each experiment
references this file as its "Baseline" line.

When an experiment is **adopted**, re-run the full bench against the new
master and update this file in the same commit.

The raw `experiments/results/baseline-<sha>-*` files are gitignored; this
table is the committed snapshot.

## Commit

post-028 — *adopt size-gated instant-win check*. Built on
post-027 (`911e18f`).

## Machine

Apple M4 Pro, 48 GB. 10 performance cores + 4 efficiency cores
(rayon default = 14 threads → 14 root-parallel MCTS trees).
macOS Darwin 25.5.0. `cargo --version`: 1.85+ (edition 2024).

(This file's `## Machine` line previously read "M1 Pro, 32 GB" — that
was a stale template, not a different machine. All historical post-011 /
post-010 / older numbers in this repo were also recorded on the M4 Pro
listed above. The post-011 → post-017 deltas below are valid
same-machine comparisons.)

## S2 (per-call wall-clock, hyperfine n=30, step-easy n=61)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| step-easy  (target=500,  sims=5,000)  | 0.0455 | 0.0023 |
| step-mid   (target=1000, sims=20,000) | 0.1561 | 0.0023 |
| step-hard  (target=1200, sims=50,000) | 0.3851 | 0.0070 |

vs post-027 (post-028 deltas, same-machine):
- step-easy: **−7.7%** wall-clock (p = 7.0e-14)
- step-mid:  **−13.1%** (p = 9.9e-28)
- step-hard: **−12.1%** (p = 1.2e-13)

vs post-011 (cumulative: 014 leaf-shortcut + 017 heuristics removal +
018 score_hand specialization + 020 first-visit fast path + 021A
hand-rolled iterator + 027 fast-path legal_moves bypass + 028 size-
gated instant-win):
- step-easy: **−57%** wall-clock
- step-mid:  **−64%**
- step-hard: **−62%**

## S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | mean (s) | σ (s) |
|---|---|---|
| game-mid (target=800, sims=5,000, --single-threaded) | 0.1688 | 0.0025 |

vs post-027: **−12.0%** (p = 6.7e-12).
vs post-011: **−55%** cumulative.

## E1 (win rate, sims=5,000, N=400)

| Target | wins | rate | 95% CI (Wilson) | vs post-011 |
|---|---|---|---|---|
| 500  | 352/400 | 88.00% | [84.45%, 90.83%] | **−9.75pp** |
| 1000 | 115/400 | 28.75% | [24.53%, 33.37%] | **+10.00pp** |
| 1200 |  78/400 | 19.50% | [15.92%, 23.67%] | **+11.25pp** |

Byte-identical to post-018; 020, 021A, 027, and 028 are all pure performance refactors. The
target-dependent split (vs post-011) is from 017: AI is more useful
at the harder targets and the engineering simplification is significant.
See `017-heuristic-verify.md` for the full per-target analysis.

## Total bench wall-clock

~60 seconds end-to-end on this machine.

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


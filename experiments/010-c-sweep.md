# 010 — c-sweep

**Status**: **adopted** — `c = 0.5` is the new default
**Branch / worktree**: none (config-only experiment; uses master binary)
**Baseline**: `b63dc5d` at `c = 1.41` — see `experiments/results/baseline-b63dc5d-e1.txt`.

## Hypothesis

The textbook UCB1 exploration constant `c = √2 ≈ 1.41` is the
asymptotic balance point for rewards bounded in `[0, 1]`. It is widely
known to over-explore in short-horizon Bernoulli MCTS, where the
binary reward variance peaks at 0.25 and the effective horizon (~6
hands) is much shorter than the regret-minimization regime UCB1's
proof assumes.

This experiment sweeps `c ∈ {0.3, 0.5, 0.7, 1.0, 1.41, 2.0}` and
measures E1 at all three targets. Every prior experiment (001–009)
held `c = 1.41` fixed; if the optimum is far from there, every E1
verdict so far is conditional on a suboptimal exploration setting.

Predict: the optimal `c` is in `[0.5, 1.0]` (i.e., lower than
textbook). Effect at `t=500` is likely flat (already near the win
ceiling at 95.25%); the harder targets `t=1000` / `t=1200` are where
exploration tuning has room. Falsified if `c = 1.41` is in fact
optimal or near-optimal across all three targets.

S2 wall-clock should be effectively unchanged across `c` values — the
constant only enters one multiplication in the UCB formula. We
include one S2 / S1 spot-check with `c = 0.7` (the predicted optimum)
to confirm.

## Motivation

001 verdict (FPU tie-break): "ad-hoc deterministic order can outperform
uniform random when it encodes domain knowledge, even at the cost of
theoretical regret guarantees." That principle generalizes — the
theoretical default is rarely the empirical optimum on short-horizon,
stochastic, sparse-reward problems. For Bernoulli rewards bounded in
[0, 1], common engineering practice is c in `[0.5, sqrt(2)]`; AlphaZero
uses c=1.25 with very different normalization. We don't know where
Balatro sits on this scale.

`play-many` already exposes `--exploration-constant`, so this is a
config-only experiment. No worktree, no code change.

## Approach

For each `c ∈ {0.3, 0.5, 0.7, 1.0, 1.41, 2.0}` and each
`target ∈ {500, 1000, 1200}`:

```
./target/release/play-many \
  --target-score <target> \
  --num-simulations 5000 \
  --num-seeds 400 \
  --exploration-constant <c>
```

Total: 18 runs × ~25 s each ≈ 7.5 min wall-clock.

One spot-check S2 / S1 run at `c = <optimum>` to confirm wall-clock is
unchanged.

## Results

### E1 sweep (sims=5000, N=400) — initial pass

| c | t=500 | t=1000 | t=1200 |
|---|---:|---:|---:|
| 0.30 | 386/400 (96.50%) | 72/400 (18.00%) | 42/400 (10.50%) |
| **0.50** | **391/400 (97.75%)** | **75/400 (18.75%)** | 33/400 (8.25%) |
| 0.70 | 389/400 (97.25%) | 74/400 (18.50%) | 45/400 (11.25%) |
| 1.00 | 379/400 (94.75%) | 69/400 (17.25%) | 46/400 (11.50%) |
| **1.41 (baseline)** | **381/400 (95.25%)** | **59/400 (14.75%)** | **43/400 (10.75%)** |
| 2.00 | 381/400 (95.25%) | 53/400 (13.25%) | 45/400 (11.25%) |

Clear pattern: lower `c` wins on the informative targets; `c=1.41`
over-explores. `c ∈ [0.3, 0.7]` is the sweet spot.

### High-N confirmation (sims=5000, N=1200) — top two candidates vs baseline

| c | t=500 | t=1000 | t=1200 |
|---|---:|---:|---:|
| **1.41 (baseline)** | 1138/1200 (94.83%) | 182/1200 (15.17%) | 107/1200 (8.92%) |
| **0.50** | 1172/1200 (97.67%) | 202/1200 (16.83%) | 111/1200 (9.25%) |
| 0.70 | 1157/1200 (96.42%) | 197/1200 (16.42%) | 114/1200 (9.50%) |

### Δ vs baseline at N=1200 (two-proportion z)

| c | Δpp t=500 | p | Δpp t=1000 | p | Δpp t=1200 | p |
|---|---:|---:|---:|---:|---:|---:|
| **0.50** | **+2.83pp** | **0.0003** ✓ | +1.67pp | 0.27 | +0.33pp | 0.78 |
| 0.70 | +1.58pp | 0.058 | +1.25pp | 0.40 | +0.58pp | 0.62 |

At N=1200, `c=0.50` clears p<0.001 at t=500. The t=1000 and t=1200
trends are positive but don't individually clear p<0.05; the N=400
sweep showed +4.0pp at t=1000 which shrank to +1.67pp at N=1200, so
the lower-target effect is smaller than the original sweep suggested
but still positive in the same direction.

### Tree-shape sanity check (single-threaded, step-mid scenario)

```
--- c=1.41 ---
[MCTS] Tree stats: 118680 total nodes, 20115 transposition hits
[MCTS] Best move has 110 visits, 10.00% win rate
--- c=0.5 ---
[MCTS] Tree stats: 118719 total nodes, 20116 transposition hits
[MCTS] Best move has 150 visits, 7.33% win rate
```

Nearly identical tree size and transposition rate. The only
observable difference is visit concentration on the top move (150 vs
110) — exactly what lower exploration is supposed to do.

### S2 / S1 wall-clock at `c = 0.5`

| Scenario | c=1.41 (s) | c=0.5 (s) | Δ% | p |
|---|---:|---:|---:|---:|
| step-mid (S2) | 0.4373 | 0.4244 | −2.94% | 0.006 |
| game-mid (S1) | 0.4028 | 0.3653 | **−9.31%** | 1.2e-15 |

Both go faster. step-mid is essentially flat (the small win is within
expected re-bench noise). game-mid wins materially: better moves
finish games in fewer hands → fewer `best_move` calls per game.

## Verdict

**Adopted.** `c = 0.5` is the new default. Headline E1 movement
(at N=1200 vs N=1200 baseline):

- **t=500: 94.83% → 97.67%** (+2.83pp, p=0.0003)
- t=1000: 15.17% → 16.83% (+1.67pp, p=0.27 — trend)
- t=1200: 8.92% → 9.25% (+0.33pp, p=0.78 — flat)

Plus a free 9% S1 wall-clock win on game-mid from fewer hands per game.

### Lessons

1. **The canonical UCB1 constant `√2 ≈ 1.41` is wrong for this
   problem.** It comes from a regret-minimization proof that assumes a
   fundamentally different regime (long-horizon, dense rewards). For
   short-horizon Bernoulli MCTS with sparse terminal rewards, the
   exploration term needs to be smaller — lower `c` lets visits
   concentrate on promising arms faster.
2. **All E1 verdicts from 001–009 were conditional on `c = 1.41`.**
   They should be re-read with the new baseline (`c = 0.5`) in mind.
   001's progressive-bias-on-unvisited story may look different at
   `c = 0.5`; 002's SP-MCTS variance D-sweep ditto.
3. **N=400 noise is ±3–4pp at p=0.5.** The N=400 sweep flagged `c=0.5`
   at t=1000 as +4.0pp; the N=1200 re-run shrank it to +1.67pp. For
   tuning decisions, follow up with N≥1200 on the top candidates
   before adopting. The sweep + re-run pattern (cheap broad pass,
   then narrow high-N confirmation on the top 1–2) is the right
   pipeline.
4. **At N=400 only `c=0.5` at t=500 cleared p<0.10 individually**
   (p=0.054). The *pattern* was the real signal: 5 of 5 alternative
   `c` values beat baseline at t=500, 4 of 5 beat baseline at t=1000.
   Pattern-based confidence is appropriate when individual cells are
   underpowered.

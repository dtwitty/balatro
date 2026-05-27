# 002 — spmcts-variance

**Status**: inconclusive
**Branch / worktree**: `exp/002-spmcts-variance` at `experiments/wt/002-spmcts-variance`
**Baseline**: `a0e95c6` — see `experiments/results/baseline-a0e95c6-*` for the exact numbers being compared against.

## Hypothesis

Adding the SP-MCTS variance term to UCB1 should improve E1, especially at the harder targets (1000, 1200) where the win-rate signal is sparse. The term gives a child whose binary returns are highly variable a small extra exploration bonus, and pushes search toward arms whose value is genuinely uncertain rather than ones whose mean alone happens to be middling.

Expected: small E1 improvement at the harder targets; S1/S2 wall-clock essentially unchanged (one extra f64 add per backprop, one extra sqrt per UCB selection).

## Motivation

Schadd, Winands, van den Herik, Chaslot, Uiterwijk (2008), *Single-Player Monte-Carlo Tree Search* (SP-MCTS, the SameGame paper). The canonical formula:

```
UCB1_SP(s,a) = Q/N + c * sqrt(ln(N(s))/N(s,a))
             + sqrt((Σr² - N·μ² + D) / N)
```

The third term is a sample standard deviation, with `D` a small constant guaranteeing exploration even at zero variance. Schadd uses `D = 10000` for SameGame (where rewards are large integers). For binary rewards in {0, 1}, Σr² = Σr = N·μ, so the variance term collapses to `sqrt(μ(1-μ) + D/N)` — naturally bounded by 0.5 (max variance for a Bernoulli) plus a `1/√N` decay. We'll pick D so that the term is comparable in scale to the UCB1 exploration term at moderate visit counts.

## Approach

- Add `total_squared_reward: f64` to `NodeStats`.
- Increment it in backprop alongside `total_reward`.
- Add a tunable `sp_variance_d: f64` to `MonteCarloTreeSearch` (default `D = 10000` for parity with Schadd; we'll likely tune).
- In `Worker::simulate`'s UCB calculation, add the variance term for any child with `visits > 0`.
- Threshold for "variance term applies": same as UCB1 (skip for unvisited children, since they already score +∞).

Rollback plan: `git worktree remove experiments/wt/002-spmcts-variance && git branch -D exp/002-spmcts-variance`.

## Results

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1051 | 0.1052 | +0.11% | 0.90 |
| step-mid  | 0.4326 | 0.4361 | +0.80% | 0.814 |
| step-hard | 1.0701 | 1.0163 | -5.03% | 3.44e-05 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4136 | 0.3930 | -4.98% | 5.45e-09 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 367/400 (91.75%) | **-3.50pp** | 0.045 |
| 1000 | 59/400 (14.75%)  | 70/400 (17.50%)  | +2.75pp | 0.29 |
| 1200 | 43/400 (10.75%)  | 41/400 (10.25%)  | -0.50pp | 0.818 |

## Verdict

**Inconclusive.** The variance term is a wash overall: small significant regression at t=500 (-3.5pp), insignificant movement at the harder targets. Wall-clock improves a little at step-hard / game-mid (≈5%) — probably noise from a 3rd term shifting tree topology in a slightly tree-cache-friendlier direction; not an interesting perf win on its own.

The t=500 regression is the most concerning signal. With binary rewards, the variance term collapses to `sqrt(μ(1-μ) + D/N)` — at μ=0 or μ=1 it's `sqrt(D/N)`. A child that has converged to all-wins keeps getting a non-zero exploration bonus from D, causing the search to re-visit it. At sims=5000 this comes out of the budget for genuinely uncertain children, which is presumably why easy targets (where many subtrees converge fast) take the hit.

t=1000 had a +2.75pp nominal gain but didn't clear two-proportion z (p≈0.29). At N=400 we don't have the power to separate +3pp from noise; the gain would need to be re-measured at higher N.

D=1.0 was a guess; could be tuned. Worth a sweep over D ∈ {0.1, 0.3, 1.0, 3.0} only if there's a strong reason to revisit. Not adopting in the current form.

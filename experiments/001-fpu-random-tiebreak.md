# 001 — fpu-random-tiebreak

**Status**: dropped
**Branch / worktree**: `exp/001-fpu-random-tiebreak` at `experiments/wt/001-fpu-random-tiebreak`
**Baseline**: `a0e95c6` — see `experiments/results/baseline-a0e95c6-*` for the exact numbers being compared against.

## Hypothesis

Replacing strict-`>` tie-breaking on UCB1 scores with uniform-random tie-breaking among the max-scoring moves removes a systematic exploration bias. The bias matters most on unvisited children (FPU = +∞), where every legal move ties — the current code always picks whatever `legal_moves()` yields first, which is the smallest-bitmask move at the smallest hand size. After this change every fresh subtree should be sampled by a less biased default policy.

Expected: E1 win rate at target=1000 / target=1200 improves by a few percentage points. S1/S2 wall-clock unchanged (one extra rng call per child per selection — negligible). Possibly a small slowdown is acceptable in exchange for E1 gain.

## Motivation

Canonical UCB1 + FPU (Gelly & Wang 2006; Browne et al. 2012) defines unvisited children as having +∞ value, with ties broken by either fixed order **or** uniform random. Most published implementations and AlphaZero break ties randomly. In this code:

```rust
if best_move.map_or(true, |(_, best_score)| score > best_score) {
    best_move = Some((m, score));
}
```

uses strict `>`, so on every fresh subtree the first move in `legal_moves()` always wins. `legal_moves()` iterates `combinations<1>` → `<5>` in Gosper bit order — a fixed structured order that systematically favors low-index plays/discards. This biases the value samples MCTS draws from unexplored regions.

## Approach

Reservoir sampling for ties: track best score + a count of moves tied at that score. When a new move ties the best, replace it with probability `1/k` (where `k` is the current tie count). This selects uniformly at random from the argmax set in one pass without allocating.

- Apply to both `best_move` (overall) and `best_non_hopeless` selection in `Worker::simulate`.
- Use the worker's existing `self.rng` so the change stays reproducible under `--seed`.

Rollback plan: if dropped, `git worktree remove experiments/wt/001-fpu-random-tiebreak && git branch -D exp/001-fpu-random-tiebreak`.

## Results

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1051 | 0.1131 | **+7.58%** | 4.88e-11 |
| step-mid  | 0.4326 | 0.4333 | +0.14% | 0.926 |
| step-hard | 1.0701 | 1.0482 | -2.05% | 0.0592 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4136 | 0.3796 | -8.23% | 1.44e-15 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 379/400 (94.75%) | -0.50pp | 0.746 |
| 1000 | 59/400 (14.75%)  | 25/400 (6.25%)   | **-8.50pp** | 8.81e-05 |
| 1200 | 43/400 (10.75%)  | 24/400 (6.00%)   | **-4.75pp** | 0.0153 |

## Verdict

**Dropped.** Hypothesis was wrong about which direction the change would move E1. Random tie-breaking strictly hurts at the harder targets (-8.50pp at t=1000, p≈10⁻⁴; -4.75pp at t=1200, p≈0.015). T=500 is flat (already saturated at 95%).

The "bias" we set out to fix is actually a useful **structured prior**: `legal_moves()` yields singles first (filtered to small plays by the dominated-by-straight heuristic) then small discards. Picking the first +∞-scoring move means new subtrees are explored along "play the small good hand / discard small useless cards" — a sensible default policy. Uniform-random tie-breaking destroys this prior and instead samples bad moves (e.g., discarding aces) with equal probability, which at sims=5000 is unaffordable.

The canonical literature does say uniform-random is the more defensible default, but only because the canonical setup also has a **random rollout** policy. With no rollouts and short-horizon search, the descent through unvisited children IS the default policy — so the legal_moves order acts as a hand-crafted heuristic that happens to be better than uniform.

Lesson: ad-hoc deterministic order can outperform uniform random when it encodes domain knowledge, even at the cost of theoretical regret guarantees. If we want to revisit this, the right framing is **progressive bias** (Coulom / Chaslot): keep a heuristic prior on unvisited children that decays as visits accumulate, rather than choosing between fixed-order vs uniform.

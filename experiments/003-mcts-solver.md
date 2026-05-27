# 003 — mcts-solver

**Status**: dropped
**Branch / worktree**: `exp/003-mcts-solver` at `experiments/wt/003-mcts-solver`
**Baseline**: `a0e95c6` — see `experiments/results/baseline-a0e95c6-*` for the exact numbers being compared against.

## Hypothesis

Propagating proven-win bits through the tree (canonical MCTS-Solver) should reduce wasted simulation budget on solved subtrees and shift compute toward unresolved regions. For a sims-bound run at sims=5000, this should translate to a small E1 gain — strongest at target=500 (where guaranteed wins surface frequently late in the round) and weakest at target=1200 (where guaranteed wins are rare). S1/S2 wall-clock should be neutral-to-slightly-faster (proven subtrees short-circuit).

## Motivation

Winands, Björnsson, Saito (2008), *Monte-Carlo Tree Search Solver*. The current code only short-circuits guaranteed wins **locally** in `Worker::simulate` (line 228) — it returns reward `1.0` but doesn't mark the parent move as proven. The parent re-visits the proven state on every subsequent simulation, re-runs the winning-move scan, re-returns `1.0`. With proper solver propagation, a proven subtree is touched at most once per visit through a non-proven parent edge; the parent's move stats become proven and that arm's UCB1 is replaced by the proven value (+∞ or −∞).

User explicitly tagged this as an accepted inefficiency in correctness review C6 ("I have no preference for the shape of that instant win besides preferring to win in fewer moves") — this experiment quantifies the cost.

## Approach

Minimal solver: track `proven: Option<Outcome>` per (state, move) and per state.

- Extend `NodeStats` with `proven: Option<f64>` (Some(1.0) = proven win, Some(0.0) = proven loss, None = unknown).
- Extend `TreeNode` with `proven: Option<f64>`.
- In `Worker::simulate`:
  - At entry, if the state has a guaranteed winning play, set the state's `proven = Some(1.0)` and return 1.0 directly (matches current behavior plus marks the node).
  - During selection, ignore proven-loss children (filter them out before UCB scoring) and pick any proven-win child immediately.
  - In backprop, if the recursive return came from a state whose `proven` is set, propagate that into the child stats: `stats.proven = Some(reward)`.
  - After backprop, check if all the parent's children are proven: if any proven win → state proven win; if all proven loss → state proven loss.
- In root merging: when picking the best move, prefer proven-win children over high-visit unproven ones. If a proven win exists in merged stats, pick it directly.

Single-player only — no min/max negation needed. This is the symmetric single-player analog: a "proven win" propagates the same direction at every level.

Rollback plan: `git worktree remove experiments/wt/003-mcts-solver && git branch -D exp/003-mcts-solver`.

## Results

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1051 | 0.0057 | **-94.58%** | 9.87e-44 |
| step-mid  | 0.4326 | 0.0071 | **-98.35%** | 1.06e-34 |
| step-hard | 1.0701 | 0.0066 | **-99.39%** | 4.23e-38 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4136 | 0.0061 | **-98.52%** | 1.99e-46 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 191/400 (47.75%) | **-47.50pp** | 4.38e-50 |
| 1000 | 59/400 (14.75%)  | 15/400 (3.75%)   | **-11.00pp** | 7.91e-08 |
| 1200 | 43/400 (10.75%)  | 7/400 (1.75%)    | **-9.00pp**  | 1.46e-07 |

## Verdict

**Dropped — and the failure is interesting.**

The implementation works as designed. The bug is in the **design** itself: MCTS-Solver is unsound under stochastic transitions, and every non-terminal transition in Balatro is stochastic (deck draws).

### What actually happens

A debug run shows the failure mode clearly:

```
[MCTS] Search complete: 5000 simulations in 0.00s (4,479,115 sims/sec)
[MCTS] Tree stats: 7 total nodes across 1 workers, 4999 transposition hits
[MCTS] Pruning stats: 0 hopeless branches skipped, 1 instant wins
[MCTS] Best move has 1 visits, 100.00% win rate
```

Simulation 1 descends, finds an in-tree instant-win at some depth `k`, marks that node `proven=Some(1)`, and returns reward `1.0`. Backprop cascades the proven-win bit up through every ancestor edge to the root. Sims 2–5000 hit the root's early-exit (`if node.proven { return val }`) and contribute zero search work. The root chooses a move on the basis of a single one-visit sample.

### Why this is unsound, even though the math looks right

The propagation rule "if any child is proven_win, this node is proven_win" is exactly correct for **deterministic** games. In Balatro, the transition `(state, move) → next_state` is stochastic: the next_state's drawn cards depend on `rng`. The same `(state, move)` edge can sample many different next_states across simulations.

We store `stats.proven` per `(state, move)` edge. When we set it from one observed next_state, we're claiming "this edge **always** leads to a winning state." But on the next sample, the edge can land in a non-winning state. The proven bit is a lie about the future under different randomness.

The terminal Win/Loss case is the one exception: `next_state.outcome()` is determined by `(score + score_hand(play), hands_left - 1)`, all deterministic from the move. So proving via `next_state.outcome() == Win` is sound — but as soon as the cascade lifts that bit through an Undecided next_state, soundness breaks.

### The conservative fix that would work

Only propagate `stats.proven` from **terminal** next_states; never read it from non-terminal in-tree nodes. Implementation:

```rust
let next_proven = match next_state.outcome() {
    Outcome::Win  => Some(1),
    Outcome::Loss => Some(0),
    Outcome::Undecided => None,   // was: self.tree.get(&next_state).and_then(|n| n.proven)
};
```

Under this rule, proven status only marks edges whose move directly produces a terminal outcome. It speeds up the local "re-detect instant win on every visit" pattern from `O(legal_moves)` to `O(1)`, but doesn't help the parent skip already-resolved subtrees (because the parent edge is stochastic). E1 unchanged; small wall-clock win — would help in a time-bound but not a sims-bound setting like ours.

### The structural fix

Full MCTS-Solver in a stochastic environment requires **explicit chance nodes** (expectimax-style) or **open-loop MCTS** (key the tree by action sequence, re-sample chance on each descent). Both are large refactors of the current state-keyed tree. Not justified by the expected gain.

### Lesson

The user's C6 decision — "don't propagate solver bits, just shortcut instant wins locally" — was the right call given the stochasticity, even though I initially treated it as an "accepted inefficiency." The inefficiency is the price of soundness.

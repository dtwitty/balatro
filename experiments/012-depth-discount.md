# 012 — depth-discount (E-C)

**Status**: dropped
**Branch / worktree**: `exp/012-depth-discount` at `experiments/wt/012-depth-discount`
**Baseline**: `f7d874e` (post-011 master, c=0.5, single HandsIterator) —
see `experiments/BASELINE.md`.

## Hypothesis

Today's terminal reward is binary `{0, 1}` regardless of how many
hands were used to achieve the outcome. Two root moves that both win
with probability 0.5 — one in 2 hands, one in 4 hands — currently
look indistinguishable. Multiply terminal reward by `γ^depth` (where
`depth` = number of moves from root to terminal) and the search will
prefer the shorter winning path when E1 ties.

This is aligned with the "best move now" assistant framing: a path
that wins in fewer hands gives the human player more slack (more
discards/hands left if the real game plays out differently from any
single Monte Carlo sample).

Predict: a small E1 lift at t=500 and t=1000 (where many root moves
have ties broken on shorter-wins-better). t=1200 likely flat (rewards
are too sparse for tie-breaking to matter much). S2 wall-clock
essentially unchanged (one extra multiply per simulation). Falsified
if E1 doesn't move, or if a regression appears at the easy target
(meaning the discount is over-penalizing genuinely-winning paths
the algorithm previously found).

Sweep `γ ∈ {0.99, 0.95, 0.9}` against the `γ = 1.0` (current) baseline.

## Motivation

Standard MDP / RL discount: `V(s) = γ · E[V(s')]`. The Bellman equation
encodes "future rewards are worth less than present ones." For an
MCTS that's *finding* a value rather than learning one, the same
discount serves as a tie-breaker among trajectories of equal terminal
outcome — penalizing depth gives the search a soft preference for
shorter wins.

The c-sweep (010) is the only prior knob-tuning we've done; this is
the second algorithmic knob to test now that the baseline operating
point has shifted under `c = 0.5`.

## Approach

- `mcts.rs`:
  - Add field `discount: f64` to `MonteCarloTreeSearch` and `Worker`
    (default `1.0` = current behavior).
  - Add `pub fn set_discount(&mut self, γ: f64)` on
    `MonteCarloTreeSearch`.
  - In `Worker::simulate`, pass an additional `depth: u32` parameter
    (starting at 0 from `run_simulation`).
  - At terminal: return `state.terminal_reward() * discount.powi(depth as i32)`.
  - At instant-win shortcut: return `discount.powi((depth + 1) as i32)`
    (the winning move *takes* the algorithm to depth+1).
  - Propagate `discount` and `depth + 1` on recursion.
  - Backprop unchanged — same `reward` value at every level.
- `bench-step.rs`, `play-many.rs`: add `--discount` CLI flag, default
  `1.0`.
- `main.rs`: add `--discount` to the interactive game runner too, for
  parity.

Rollback plan: `git worktree remove experiments/wt/012-depth-discount
&& git branch -D exp/012-depth-discount`.

## Results

### E1 sweep (sims=5000, N=400) — initial pass

| γ | t=500 | t=1000 | t=1200 |
|---|---:|---:|---:|
| **1.00 (baseline)** | **391/400 (97.75%)** | **75/400 (18.75%)** | **33/400 (8.25%)** |
| 0.99 | 386/400 (96.50%) | **90/400 (22.50%)** | **49/400 (12.25%)** |
| 0.95 | 389/400 (97.25%) | 75/400 (18.75%) | 33/400 ( 8.25%) |
| 0.90 | 377/400 (94.25%) | 67/400 (16.75%) | 42/400 (10.50%) |

The N=400 sweep nominally pointed at γ=0.99 as the optimum:
- t=1000: +3.75pp (p=0.19, trend)
- t=1200: +4.00pp (p=0.06, borderline)
- t=500:  −1.25pp (p=0.29, noise)

γ=0.90 is clearly over-discounting (−3.5pp at t=500, p=0.012).
γ=0.95 produced identical outcome to baseline at t=1000/t=1200
(75/33), consistent with the discount being small enough that no
tie-breaks flipped.

### High-N confirmation (sims=5000, N=1200) — γ=0.99 vs γ=1.00

| Target | γ=1.00 (baseline) | γ=0.99 (candidate) | Δpp | p |
|---|---:|---:|---:|---:|
| 500  | 1172/1200 (97.67%) | 1155/1200 (96.25%) | **−1.42pp** | **0.043** |
| 1000 |  202/1200 (16.83%) |  216/1200 (18.00%) | +1.17pp | 0.45 |
| 1200 |  111/1200 ( 9.25%) |  118/1200 ( 9.83%) | +0.58pp | 0.63 |

At N=1200 the N=400 wins **mostly evaporate**:
- t=1000: +3.75pp → +1.17pp (no longer significant)
- t=1200: +4.00pp → +0.58pp (no longer significant)

…and the N=400 noise at t=500 resolves into a **real regression**:
−1.42pp with p=0.043. γ=0.99 is statistically worse at t=500 with
high confidence.

### S2 spot-check

Skipped — the per-sim cost is one extra `f64::powi` on terminal
reward, ~30 ns × 20,000 sims = ~600 µs per `best_move` call. Far
below noise band on the 400 ms step-mid scenario. Verdict doesn't
hinge on it.

## Verdict

**Dropped.** Same 010 lesson re-learned: **N=400 is too underpowered
for tuning decisions and noisily flatters the candidate that won.**
At N=1200, γ=0.99:

- Significantly regresses t=500 (−1.42pp, p=0.043). The discount
  pushes the search to take riskier shorter paths when the safer
  longer paths would have won.
- Trends positive at t=1000 / t=1200 but doesn't clear significance.

Even taking the positive trends at face value, the t=500 regression
is the larger absolute effect (1.42pp on a 97.67% baseline is more
costly than +1.17pp on a 16.83% baseline, because t=500 is much closer
to the win ceiling where every dropped game is real avoidable loss).

### Why it doesn't help

The hypothesis was: discount provides a soft preference for shorter
winning paths when E1 *ties*. At sims=5000 there are very few genuine
ties — the search either finds enough win-paths to estimate a child's
value robustly, or it doesn't. Adding any depth penalty:

- Subtracts win-probability information from paths that genuinely take
  longer to win (γ^5 = 0.95, γ^7 = 0.93 — those are real probability
  signal being thrown away).
- Doesn't add tie-breaking power because there are no ties to break.

Net: a clear loss at the saturated easy target where every game counts,
no net gain at the hard targets.

### Lessons

1. **The 010 → 012 pipeline lesson is now confirmed twice.** N=400
   sweeps are good for *finding candidates*, not for *picking
   winners*. Always confirm at N≥1200 before adopting.
2. **Reward-shape changes need a stronger hypothesis than tie-breaking.**
   The depth-discount intuition (prefer shorter wins) is reasonable
   *for the human player's slack* but doesn't match how UCB1 explores
   — UCB1 already gravitates to high-confidence subtrees, and at
   sims=5000 the tree's transposition rate is ~14% so each candidate
   move sees mostly distinct paths. Tie-breaking has nothing to
   tie-break.
3. **The infrastructure is reusable.** `discount` is now a real
   knob on `MonteCarloTreeSearch`, plumbed through both bench
   binaries. If a future experiment wants reward shaping for a
   different reason (e.g. "prefer paths that preserve discards"),
   the plumbing is there. The default remains `1.0` so master
   behavior is unchanged.

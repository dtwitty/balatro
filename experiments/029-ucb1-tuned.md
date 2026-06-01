# 029 — UCB1-tuned selection

**Status**: dropped
**Branch / worktree**: none — small change in `src/mcts.rs::ucb_score`.
**Baseline**: `ba87ab0` master (post-028).

## Hypothesis

Standard UCB1 uses a worst-case-variance bonus
`c · sqrt(ln(N) / n)`. UCB1-tuned (Auer, Cesa-Bianchi, Fischer
2002) replaces the worst-case 1/4 variance with an empirical
upper bound:

    V_j = σ²(rewards_j) + sqrt(2 · ln(N) / n_j)
    bonus_j = c · sqrt(4 · min(1/4, V_j) · ln(N) / n_j)

For our setting, every leaf reward is Bernoulli ∈ {0, 1} (from
`terminal_reward` or the instant-win shortcut), so the sample
variance has the closed form

    σ²(rewards_j) = m_j · (1 − m_j)

where `m_j = total_reward_j / visits_j`. No new `NodeStats` field
is needed.

The `4 ·` scaling inside the sqrt is chosen so that at maximum
variance (V_j = 1/4 — fully uncertain children) the bonus
collapses to `c · sqrt(ln(N) / n_j)`, matching the standard UCB1
formula with the *same* `c`. So our calibrated `c = 0.5` (from
experiment 010) carries over directly.

For low-variance children (`m_j` near 0 or 1 — converged-losing
or converged-winning), V_j < 1/4 and the bonus shrinks. This is
the efficiency win: once a child has "decided" we stop exploring
it.

Pre-bench predictions:

- **E1 win rate**: this is the primary metric. UCB1-tuned should
  reach higher decision quality per simulation. Predicted:
  +1pp to +5pp at the harder targets (1000, 1200) at sims=5000;
  similar or smaller at target=500 (the AI is already near
  saturation there at 88%).
- **S2 wall-clock**: small regression. `ucb_score` post-028 is
  ~3.5% of step-mid self time and only runs on the slow path
  (~15% of visits). UCB1-tuned adds ~2× the math per call. Worst
  case ~3.5% × 2 = ~7pp bonus surface → 1–2% wall-clock added.
  Predicted: +1% to +3% on step-mid/step-hard, less on step-easy
  (less slow-path).
- **S1 game-mid**: similar to S2 step-mid.

Net expected: better decisions per sim at a small wall-clock cost.
The efficiency story is "same E1 with fewer sims" — quantified by
the E1 delta at the fixed `sims=5000` budget.

Falsifiable two ways:

1. E1 doesn't move (or regresses). Then UCB1-tuned isn't gaining
   anything in this domain. Possibilities: rewards are *too*
   Bernoulli (all children quickly converge to 0 or 1, so
   variance-awareness doesn't help differentiate), or our hopeless
   pruning already does the work UCB1-tuned would.
2. Wall-clock regresses by >5%. The extra math dominates the
   gain.

## Approach

### Code change

`src/mcts.rs::ucb_score`:

```rust
fn ucb_score(stats: Option<&NodeStats>, ln_total: f64, c: f64) -> OrderedFloat<f64> {
    match stats {
        None => OrderedFloat(f64::INFINITY),
        Some(s) if s.visits == 0 => OrderedFloat(f64::INFINITY),
        Some(s) => {
            let visits = s.visits as f64;
            let avg_reward = s.total_reward / visits;
            // Bernoulli variance: σ² = m(1-m).
            let variance = avg_reward * (1.0 - avg_reward);
            // V_j = σ² + sqrt(2 ln(N) / n_j). Clamp to 1/4 (Bernoulli max).
            let v_j = variance + (2.0 * ln_total / visits).sqrt();
            let v_j_clamped = v_j.min(0.25);
            // 4× scaling so the bonus matches standard UCB1 at max variance.
            let exploration_bonus =
                c * (4.0 * v_j_clamped * ln_total / visits).sqrt();
            OrderedFloat(avg_reward + exploration_bonus)
        }
    }
}
```

Compared to standard UCB1, the extra cost per call is:
- 1 multiplication (`m * (1-m)`)
- 1 subtraction
- 1 sqrt (the inner variance-bound sqrt)
- 1 addition
- 1 min
- 1 multiplication (by 4)

vs the existing 1 div + 1 sqrt + 1 mul. Roughly ~2× the math per
call. The function is `#[inline(never)]` for profile clarity.

### What does not change

- `c = 0.5` exploration constant.
- Fast-path behavior (it returns +∞ for unvisited children, no
  UCB math).
- `NodeStats` layout.
- Hopeless pruning (independent mechanism).
- Move selection at root (max-by-visits).
- E1 win-rate measurement methodology.

### Correctness

UCB1-tuned is a sound upper-confidence-bound algorithm with
established regret bounds. The variance term is a closed-form for
Bernoulli rewards. The 4× scaling preserves the existing
exploration scale at max variance.

E1 *will* change. The exploration trajectory differs from
standard UCB1. Direction (positive or negative) is empirical.

### Rollback

`git checkout -- src/mcts.rs`. Single-function scope.

### What's deliberately NOT in this experiment

- Sweeping `c`. We use the existing calibrated `c = 0.5`. If
  UCB1-tuned wins, a follow-up c sweep is worth doing because the
  optimal c for tuned vs vanilla can differ.
- Adding `total_reward_sq` to NodeStats. Bernoulli closed form
  makes this unnecessary.
- Changing the root move-selection criterion (still `max-by-visits`).

## Results

### Bench tags

- `exp028` — baseline at `ba87ab0` (post-028).
- `exp029` — this change.

### E1 (win rate, sims=5000, N=400) — PRIMARY METRIC

| Target | exp028 wins/N | exp029 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 |

**Byte-identical** at every target. Not "approximately the same"
— literally the same wins on every seed.

### S2 (per-call wall-clock, hyperfine n=30, step-easy n=50/61)

| Scenario | exp028 mean ± σ (s) | exp029 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0455 ± 0.0023 | 0.0490 ± 0.0017 | **+7.7%**  | 8.3e-15 |
| step-mid  | 0.1561 ± 0.0023 | 0.1684 ± 0.0094 | **+7.9%**  | 6.4e-08 |
| step-hard | 0.3851 ± 0.0070 | 0.4259 ± 0.0202 | **+10.6%** | 2.1e-12 |

Significant regressions everywhere — the extra variance + sqrt
math per ucb_score call costs about what was predicted (~2× the
old math). ucb_score frame was 3–4% post-028 and doubled it.

### S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | exp028 mean ± σ (s) | exp029 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.1688 ± 0.0025 | 0.1921 ± 0.0346 | **+13.8%** | 9.6e-04 |

game-mid σ is noisy (long tail to 372ms) but the regression
direction is clear and matches the per-call S2 numbers.

## Verdict

**Dropped.** Decision criterion "Drop if wall-clock regresses by
>5% AND E1 doesn't improve by ≥1pp" was met decisively: every
wall-clock scenario regressed 7–14% (p < 1e-3 everywhere), and
E1 didn't move a single seed at any target.

### Decision criteria (as written pre-bench)

- **Adopt** if E1 improves by ≥1pp at ≥2 of 3 targets AND
  wall-clock regresses by ≤5% at step-mid.  → Not met (E1 flat,
  wall-clock +7.9%).
- **Drop** if wall-clock regresses by >5% AND E1 doesn't improve
  by ≥1pp.  → **Met.**

### Post-mortem: why E1 didn't move

E1 being **byte-identical** is a much stronger signal than "the
search trajectories diverge but converge to similar answers."
The exact same wins on every seed means the most-visited root
move was the same at every turn of every game. Two factors
likely combine:

1. **The post-search root selection is robust.** After 5000
   simulations spread over ~50–250 root moves, the visit
   distribution is concentrated. Whichever move UCB picked
   most often early gets a huge head-start and stays the most-
   visited regardless of the exploration formula in the tail.
2. **The children that survive into the tail are mid-variance.**
   UCB1-tuned only diverges from standard UCB1 at *low* variance
   children (`m` near 0 or 1). Our hopeless pruning already kills
   children with `m` near 0 at 10 visits; children with `m` near
   1 are rare because most plays don't outright win and the ones
   that do hit the instant-win shortcut before they accumulate
   any visits. So the surviving children sit at intermediate
   win rates where V ≈ 1/4 (clamped) and UCB1-tuned ≈ standard
   UCB1.

The 2× math per call hits the wall-clock; the variance-aware
tightening never gets to influence selection. Net loss.

This is a useful negative result. The hopeless prune is already
doing the work UCB1-tuned would do, so any future "smarter
exploration" experiment should either (a) replace hopeless
pruning rather than stack with it, or (b) operate on the
mid-variance children where standard UCB1 has the most room to
improve.

### Follow-up directions ruled out by this result

- A `c` sweep for UCB1-tuned would only help if UCB1-tuned was
  changing exploration *direction*, not just exploration *cost*.
  Since E1 didn't move, the directional information is the same.
  c sweep is dead.
- The general principle "smarter UCB" is unlikely to help while
  hopeless pruning dominates the converged regime. The next
  algorithmic experiment should look elsewhere — tree reuse
  (B1), better terminal handling, or progressive widening on the
  *expansion* side rather than the *selection* side.

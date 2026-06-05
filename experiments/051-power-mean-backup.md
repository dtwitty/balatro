# 051 — Power-mean (max-aware) value backup

**Status**: **DROPPED** (run 2026-06-05) — max-aware backup (`p>1`) degrades E1
monotonically and severely at the deep targets (t1200 −14.75pp at p=10,
p=1e-5). The mean backup is already the right operator for a highly stochastic
search; tilting toward `max` chases lucky draws. See Verdict.
**Branch / worktree**: `exp/051-power-mean-backup` at `experiments/wt/051-power-mean-backup`
**Baseline**: `cc7014f` master. **Algorithmic — judged by E1, NOT
byte-identical.** `p = 1` is the in-binary control (mean backup ≈ master);
verified by matching the 20K E1 reference within noise.

> **Evidence-first.** Derived from `RESEARCH-value-learning.md`, finding Q5
> (HIGH, verified 3-0): "the weighted sum **underestimates** the optimal value,
> while the maximum valuation **overestimates** it" (Coulom 2006, via
> Stochastic-Power-UCT 2024). This is about the **estimator's bias**, a *different*
> axis from 050's variance probe — so 050's null does not refute it. The
> **power mean** `M_p(x) = (Σ wᵢ xᵢ^p / Σ wᵢ)^{1/p}` interpolates: `p=1` =
> arithmetic mean (today's underestimating backup), `p→∞` = max (overestimate).
> A moderate `p>1` is the principled correction.

## Hypothesis

Our backup propagates the raw rollout return up the path, so a node's value as
seen by its parent is the visit-weighted **mean** of returns through it — the
quantity Coulom identifies as a systematic **under**estimate of the node's value
under optimal continuation (it averages in the bad actions the search is still
exploring). If that bias mis-ranks root moves — e.g. undervaluing a line whose
*best* continuation is strong but whose average continuation is dragged down by
exploration — replacing the mean backup with a **power mean** (`p>1`, weighting
toward the best child) should re-rank toward the truly-best move and raise E1.
Predict **E1 up at t800/t1200** (deep trees, most room for the bias to compound)
for some moderate `p`, then regressing as `p→∞` (max backup overestimates). No
prediction of variance change — this is a bias correction.

This also **builds the fractional-reward infrastructure** the value head (047)
needs, and exercises it on the cheapest consumer (a backup formula, no model).

## Approach

`src/mcts.rs`. The single semantic change is the **backup operator**; everything
else is the fractional-stat plumbing it forces.

- **Fractional stats.** `AtomicStats.wins: AtomicU32` (Bernoulli count) →
  `value: AtomicU64`, a **fixed-point** sum of backed-up values (scale
  `SCALE = 1<<20`). `Q(s,a) = value / SCALE / visits ∈ [0,1]`. Integer
  `fetch_add` is preserved (we add `round(v·SCALE)`), so no CAS-on-f64 loop.
- **Backup returns the power mean.** `simulate` returns `f64` (the node value).
  Leaves (terminal / last-hand / instant-win) return exact `0.0/1.0`. An internal
  node, after recording the child's returned value into the selected edge,
  computes `V(s) = M_p` over its **visited** children (`weight = visits_b`,
  `value = Q_b`) and returns *that* to its parent. `p=1` ⇒ `V(s)` = weighted
  mean of returns = standard backup.
- **Reads updated** for the new stat type: `ucb_score`, `is_hopeless_atomic`
  (Wilson formula kept **identical across all `p` arms** so the only swept
  variable is `p` — not statistically exact on a fractional mean, but a constant
  across the comparison, and re-derived to Hoeffding only if 051 is adopted),
  `top_moves`, `estimated_value`, `last_root_stats`.
- New `MonteCarloTreeSearch::backup_power: f64` (default `1.0`) + setter;
  `--backup-power` flag on `play-many` / `bench-step`.
- Determinism preserved (pure function of state + threaded rng).

Cost: one extra children-scan per node per sim (the power mean) plus a `powf`
per node for non-integer `p`. Measured via wall-clock per run; the honest gate
is fixed-wall-clock.

Rollback: `git worktree remove experiments/wt/051-power-mean-backup &&
git branch -D exp/051-power-mean-backup`.

## Correctness / risk

- **`p=1` must reproduce master within noise.** Mean backup is mathematically
  the standard average in the limit (it differs only transiently — it averages
  running-averages rather than raw returns). Verified against the 20K reference
  (t300≈0.88, t800≈0.43, t1200≈0.43). If `p=1` diverges, the infra is buggy —
  stop before trusting the sweep.
- **Fixed-point overflow**: `visits ≤ ~few M`, per-visit `value ≤ SCALE=2²⁰`
  ⇒ sum `< 2⁴³ ≪ 2⁶⁴`. Safe in `u64`.
- **Hopeless pruning validity**: Wilson assumes Bernoulli; on a fractional mean
  it is a heuristic bound. Held constant across `p` arms so it does not confound
  the `p` comparison; would be swapped to Hoeffding (`RESEARCH` Q7) only on adopt.
- **`powf` cost** could dominate the backup; watch wall-clock.

## Decision criteria (set pre-bench)

- **Adopt / iterate** if some `p>1` improves E1 at **t800 and t1200**
  (`compare-e1.py` z-test, N≥400) with **no t300 regression**, surviving a
  fixed-wall-clock check.
- **Drop** if no `p ∈ {2,3,5,10}` beats `p=1` at fixed sims at any target — a
  strong signal the mean-backup bias is not what limits move ranking here, which
  (with 050) would point to the structural-ceiling reading.

## Bench plan

Fast E1 recipe: N=400, 20K sims, `--single-threaded-mcts`. Sweep
`--backup-power ∈ {1, 2, 3, 5, 10}` × {t300, t800, t1200}. `compare-e1.py` each
`p>1` vs `p=1`. Record wall-clock. Unit tests incl. seed reproducibility.

## Results — run 2026-06-05

119 lib tests pass (incl. seed reproducibility). **`p=1` control** reproduces the
master 20K reference within noise (t300 0.8850 vs 0.8825, +0.25pp; t800 0.4000 vs
0.4250, −2.5pp n.s.; t1200 0.4100 vs 0.4300, −2.0pp n.s.) — the fractional-stat
infra is sound. The small (n.s.) deficit at hard targets is the expected
transient cost of propagating a node's *running mean* rather than the raw return.

**E1, N=400, 20K sims, `--single-threaded-mcts`.** Rates, with z vs this binary's
`p=1` control:

| Target | p=1 | p=2 | p=3 | p=5 | p=10 |
|---|---|---|---|---|---|
| t300  | 0.8850 | 0.8800 (−0.5) | 0.8850 (0.0) | 0.8725 (−1.25) | 0.8775 (−0.75) |
| t800  | **0.4000** | 0.4125 (+1.25, p=.72) | 0.3475 (−5.25) | 0.3125 (−8.75, p=.010) | 0.2875 (−11.25, p=.0008) |
| t1200 | **0.4100** | 0.3525 (−5.75, p=.094) | 0.3050 (−10.5, **p=.002**) | 0.2875 (−12.25, p=.0003) | 0.2625 (−14.75, **p=1e-5**) |

- **t300 flat** (shallow trees — one hand, nothing for the backup to compound).
- **t800/t1200 degrade monotonically and severely with `p`**, significantly so
  from `p=3` up, worst at the deepest target. The lone non-negative cell
  (p=2/t800, +1.25pp) is noise and is flatly contradicted by the same config's
  t1200 −5.75pp. **No `p>1` improves both t800 and t1200.** Against *master* the
  best candidate (p=2) is −7.75pp at t1200 (p=.025).
- **Wall-clock**: `p>1` adds a `powf` per node-backup → t1200 ~37–39s vs ~30s for
  the mean backup, so it is negative at fixed wall-clock too.

## Verdict — DROP

The pre-registered drop criterion ("no `p ∈ {2,3,5,10}` beats `p=1` at fixed sims
at any target") is met decisively, in the *opposite* direction: max-aware backup
is **actively, significantly harmful**, monotonically worse with `p` and with tree
depth.

**Mechanism — this is the classic max-backup overestimation failure, amplified by
stochasticity.** Coulom's result is that the mean *under*estimates and the max
*over*estimates; the power mean tilts toward max for `p>1`. In our game **every
action is a chance node** (fresh card draw), so a node's "best child" is very often
just the **luckiest draw**, not a genuinely stronger line. Tilting the backup
toward that best child makes the search believe subtrees are as good as their
luckiest outcome and commit to lines that merely got a lucky rollout. The damage
compounds with the number of chance nodes on a path — exactly matching the
severity order t1200 ≫ t800 ≫ t300 (≈0). For a highly stochastic search the
*expectation* (the mean, `p=1`) is the correct chance-node value, and moving off it
toward `max` is wrong by construction.

This directly answers an open question the research flagged
(`RESEARCH-value-learning.md`): *"does power-mean backup actually improve a
value-only, single-player, short-horizon chance-node search, or are its 2024 gains
specific to the studied benchmarks?"* — **For this profile, no; it is harmful.**
The Coulom underestimate is not what limits move ranking here.

**Combined with 050, both pure-search leaf-estimate levers have now failed:**
050 (reduce chance-outcome *variance*) gave no gain; 051 (correct the estimator
*bias* toward max) was significantly negative. Mean backup over full rollouts is
already at or near the right operator for this search. This is strong, convergent
evidence for the **structural-ceiling** reading of t800/t1200
([[mt-ceiling-structural-chance-nodes]]): win rate is not bottlenecked by
leaf-estimate quality (neither its variance nor its central tendency). A learned
value head (047) is a *different* intervention (replace the rollout, not retune the
backup), so it is not directly refuted — but it must now clear a bar that three
cheaper interventions (046 random policy, 050 variance, 051 bias) all failed to
clear, which materially lowers its prior.

Minor corollary: `p=1`'s ~2pp (n.s.) deficit vs master suggests the existing
raw-return backup is marginally better than any running-mean reformulation —
another small vote for leaving the backup as it is.

Rolled back: worktree + `exp/051-power-mean-backup` branch removed after the run.

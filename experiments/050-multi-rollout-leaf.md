# 050 — Multi-rollout (sparse-sampled) leaf evaluation at the terminal frontier

**Status**: **DROPPED** (run 2026-06-05) — no `c` improves E1 at any target; 9 of
9 cells regress, monotonically worse with `c` and with target difficulty. Frontier
draw-variance is not the binding constraint. See Verdict.
**Branch / worktree**: `exp/050-multi-rollout-leaf` at `experiments/wt/050-multi-rollout-leaf`
**Baseline**: `2518253` master. **Algorithmic — judged by E1, NOT
byte-identical** for `c > 1`. The `c = 1` arm IS byte-identical to master (the
multi-sample block is gated on `c > 1`) and serves as the in-binary control.

> **Evidence-first, not conception-first.** This experiment is derived purely
> from the external literature pass (`RESEARCH-value-learning.md`), independent
> of the prior 046/047 framing. The single highest-confidence, most on-profile
> finding was about **chance-node sampling**: our transposition table keyed on
> the drawn `next_state` is *single-outcome-per-descent sampling* ("common
> practice, general performance unknown" — Lanctot IJCAI-13), and averaging one
> sampled successor is a known **underestimate** of the post-action value
> (Coulom 2006). The remedy — **sparse sampling** (average `c` chance outcomes)
> — has cost independent of `|S|` but exponential in horizon `d`, and **our
> `d ≤ 8` is exactly what makes it cheap**. Closest published analogue: Sparse
> UCT on Klondike Solitaire (Bjarnason et al.), a single-player stochastic card
> game.

## Hypothesis

In our low-transposition tree, a freshly-created near-terminal node is evaluated
from a **single** drawn successor — one sample of the draw distribution that
never averages (nothing revisits the node). Replacing that with the **mean of
`c` independent draws** at the *terminal-resolving frontier* (the chance node
one step above a terminal/last-hand state, where the successor is evaluated
*exactly*, so we are sampling **only** the draw and nothing else) should lower
the variance of every value estimate the search backs up, improving move
ranking at fixed simulation budget. Predict **E1 up at t300 and t800** (where
the final-draw variance is a large share of the decision) with **no t1200
regression**, and the gain growing then plateauing in `c`.

This is also the **cheapest possible decisive test of the variance hypothesis
that underlies the value-head line (047)**: if averaging more *exact* leaf
samples doesn't move E1, a learned value (a smarter, lower-variance version of
the same estimate) almost certainly won't either — and we have spent one
parameter sweep instead of a training pipeline. If it does move E1, the value
head is justified as the way to get the same variance reduction **without** the
`c×` rollout cost.

## Motivation

`RESEARCH-value-learning.md`, finding Q5/Q5b (HIGH, verified 3-0):
- Single-outcome-per-descent sampling: "common practice in MCTS … general
  performance unknown" (Lanctot IJCAI-13).
- Sparse sampling `V̂_d(s,a) = (1/c) Σ V̂_{d-1}(s_i)`: sample complexity
  **independent of `|S|`**, exponential in horizon `d`; "surprisingly small `c`
  perform well in practice." Our `d ≤ 8` makes the exponential-in-`d` term
  tolerable.
- Average backup **underestimates** the optimal post-action value (Coulom 2006);
  more samples tighten the estimate.

This targets the frontier where the remedy is **exact and confound-free**: at a
terminal-resolving transition the successor's value is computed exactly (terminal
reward or the last-hand short-circuit, `mcts.rs:333-350`), so multi-sampling
measures *only* the draw distribution, with zero rollout-policy or
value-approximation noise mixed in.

## Approach

All changes in `src/mcts.rs`, plus a CLI flag on the two bench binaries.

- `simulate` returns `(wins: u32, samples: u32)` instead of `f64`. Terminal and
  last-hand short-circuits return `(0|1, 1)`; the instant-win cache returns
  `(1, 1)`. Each edge backs up `visits += samples`, `wins += wins`. **Integer
  stats preserved — no fractional-reward plumbing, no Wilson→Hoeffding change.**
- After selecting an action and drawing the first successor `s'`, if
  `c > 1 && resolves_immediately(s')` — i.e. `s'.outcome() != Undecided` **or**
  (`s'.hands_left == 1 && s'.discards_left == 0`), a property that depends only
  on `(state, action)`, not on the draw — draw `c − 1` more successors of the
  **same action from the same parent**, resolve each exactly, and sum:
  `(Σ wins, c)`. Otherwise behave exactly as today (single draw).
- The summed `(Σ wins, c)` propagates up the descent path: every traversed edge
  gets `+c` visits and `+Σ wins` wins this sim, so the variance reduction
  reaches the root-action statistics that determine the move. No `c^depth`
  explosion — fan-out happens **only** at the resolving frontier, which is a
  leaf (no recursion below it).
- New `MonteCarloTreeSearch::chance_samples: u32` (default `1`) + setter;
  threaded into `simulate`. New `--chance-samples` flag on `play-many` and
  `bench-step`.
- `c = 1` ⇒ the `c > 1` block never runs ⇒ identical work and stats to master
  (verified by a unit test asserting `c=1` reproduces a known search and by the
  baseline E1 matching master's 20K reference: t300≈0.88, t800≈0.43, t1200≈0.43).

Determinism preserved: extra draws consume the same threaded `WyRand`, so
`--single-threaded-mcts` stays reproducible per seed (the search changes, but
deterministically). `test_mcts_seed_makes_search_reproducible` must still pass.

Rollback: `git worktree remove experiments/wt/050-multi-rollout-leaf &&
git branch -D exp/050-multi-rollout-leaf`.

## Correctness / risk

- **`c = 1` must equal master.** Gated block + return-type refactor only; the
  unit suite (esp. seed reproducibility) must pass and the c=1 E1 must match the
  20K reference.
- **Cost is `~c×` at the resolving frontier only**, not globally — but it is
  real. The honest gate is **E1 at fixed wall-clock**, not just fixed sims:
  c>1 must beat c=1 by more than its added cost. Report both.
- **Narrowness (false-negative risk).** This only de-noises the *final* draw
  before an exact resolution, not the deeper single-visit nodes. A flat result
  bounds, but does not fully refute, the broader "leaf variance is the lever"
  claim — it refutes it *at the cheapest-to-fix frontier*. Stated pre-bench so a
  null result is interpreted correctly.

## Decision criteria (set pre-bench)

- **Adopt** if E1 improves at **t300 and t800** (two-proportion z-test,
  `compare-e1.py`, N ≥ 400) for some `c`, **no t1200 regression**, and the gain
  survives a **fixed-wall-clock** check (re-run c=1 at the matched wall-clock).
- **Greenlight the value head (047)** if E1 improves at fixed *sims* even if it
  does **not** survive fixed wall-clock — that is exactly the cost a learned
  value removes.
- **Drop / down-rank the variance line** if no `c ∈ {2,4,8}` moves E1 at fixed
  sims at any target. That is a cheap, strong signal the value head won't help
  either.

## Bench plan

Fast E1 recipe (per `default-policy-random-is-worse` memory): N=400, **20K
sims**, `--single-threaded-mcts` (deterministic), whole 3-target suite in ~2 min
per `c`. Low budget weights the leaf estimate more, making this a *more*
sensitive test of exactly what 050 changes.

1. From the single candidate binary, sweep `--chance-samples ∈ {1,2,4,8}` ×
   {t300, t800, t1200}. `c=1` is the control.
2. `compare-e1.py` each `c>1` vs `c=1`.
3. Record wall-clock (sims/sec) per run for the fixed-wall-clock interpretation.
4. Unit tests incl. seed reproducibility.

## Results — run 2026-06-05

All 119 lib tests pass (incl. `test_mcts_seed_makes_search_reproducible`). The
`c=1` control reproduces the master 20K reference **to the digit** (t300 0.8825,
t800 0.4250, t1200 0.4300 — exactly the `default-policy-random-is-worse` memory
values), confirming `c=1` is byte-identical to master.

**E1, N=400, 20K sims, `--single-threaded-mcts`** (`compare-e1.py`, two-proportion
z vs the `c=1` control):

| Target | c=1 | c=2 | c=4 | c=8 |
|---|---|---|---|---|
| t300  | **0.8825** | 0.8725 (−1.0pp, p=.67) | 0.8775 (−0.5pp, p=.83) | 0.8550 (−2.75pp, p=.25) |
| t800  | **0.4250** | 0.4225 (−0.25pp, p=.94) | 0.4050 (−2.0pp, p=.57) | 0.3850 (−4.0pp, p=.25) |
| t1200 | **0.4300** | 0.4200 (−1.0pp, p=.78) | 0.3925 (−3.75pp, p=.28) | 0.3725 (−5.75pp, p=.097) |

**Every one of the 9 candidate cells regresses.** No single cell clears p<0.05,
but the joint signal is unambiguous: monotonically worse as `c` grows, and worse
at the harder, deeper targets (t800/t1200) than at t300 — the same "11-of-12
cells in one direction" pattern that sank 033. The largest effect (c=8/t1200,
−5.75pp) is the most significant.

**Wall-clock** (400 games, parallel): the frontier-only fan-out keeps the cost
modest (not `c×`) — t1200 went 32.3s (c=2) → 33.5s (c=4) → 39.9s (c=8). So this
is **negative at *fixed sims*** (c>1 gets strictly *more* frontier samples yet
loses) and therefore even more negative at fixed wall-clock.

## Verdict — DROP

The pre-registered drop criterion — "no `c ∈ {2,4,8}` moves E1 at fixed sims at
any target" — is met decisively. De-noising the final draw before an exact
resolution does **not** improve move ranking; it flat-to-hurts everywhere.

**Two compounding reasons, both informative:**

1. **Frontier draw-variance is not the binding constraint.** At fixed sims, c>1
   averages 2–8× more *exact* leaf samples and the win-rate estimates (`Q =
   wins/visits`, with `wins` and `visits` both scaled by `c`, so the ratio — the
   value — is unbiased) get genuinely lower-variance. It didn't help. The search
   was not being limited by noise in the last-draw evaluation.
2. **Integer `c`-weighting biases visit-based move selection.** The summed
   `(Σwins, c)` inflates visit counts by `c` along *every path that bottoms out at
   a resolving frontier*, while deeper paths that are still `Undecided` after the
   draw accrue only `+1`. Since the root move is `argmax visits`, this systematically
   tilts selection toward terminal-proximate lines — a distortion that grows with
   `c` and with tree depth, matching the observed monotonic, depth-correlated
   degradation. A bias-free version would back up the *mean* with weight 1, which
   requires exactly the fractional-reward plumbing this experiment was designed to
   avoid.

**Implication for the value-head line (047).** This is the cheap, decisive gate
it was meant to be, and it down-ranks the value head's core premise: the bet that
"lower-variance leaf estimates in a low-transposition tree" is the lever just
failed at its cheapest, cleanest test — *exact* leaf samples, the best possible
case, at the most variance-dominated frontier. A learned value is a lower-variance
*and* biased version of the same estimate; if unbiased exact averaging doesn't
help, a learned approximation is unlikely to. Caveats, stated honestly: (a) this
only de-noised the **terminal-resolving frontier**, not the deeper single-visit
nodes a value head would also touch; (b) the integer-weighting confound means the
result is "no gain, plus a selection-bias headwind," not a clean isolation. A
fully clean test of the variance premise would need fractional rewards — i.e. it
*is* the value-head plumbing, so the next probe of this premise is no longer cheap.

The lever is therefore **not leaf-variance reduction**. Re-reading the research
through this result, the better-supported direction is the one finding 050 did
*not* touch: the **average-backup underestimate** (Coulom 2006) is about the
*estimator*, not its variance — a **power-mean / max-aware backup**
(Stochastic-Power-UCT) changes which move the search prefers, not how noisy the
estimate is. That, or accepting that the win-rate ceiling here is structural (cf.
[[mt-ceiling-structural-chance-nodes]]).

Rolled back: worktree + `exp/050-multi-rollout-leaf` branch removed after the run.

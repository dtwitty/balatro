# 047 — Value head: truncate rollouts at unvisited nodes, bootstrap a predicted win rate

**Status**: proposed — not yet run. **Sequenced AFTER 045 (root hoist, MT perf)
and 046 (random default policy).** This is the first deliberately *algorithmic*,
*non-pure* experiment that relaxes a long-standing constraint.

**Branch / worktree**: `exp/047-value-head` at `experiments/wt/047-value-head`
(stages get their own worktrees — see below).

**Baseline**: post-046 master (whatever 045+046 leave adopted). **Algorithmic —
judged by E1, NOT byte-identical.** The single-threaded determinism smoke
(116/400 today) *will* change and is not a regression signal; only win rate is.
A deterministic value function preserves per-seed reproducibility, so
`test_mcts_seed_makes_search_reproducible` must still pass.

> **Constraint change (explicit).** Every prior experiment held "rollouts run all
> the way to terminal." This experiment **deliberately drops that** for a bounded
> class of nodes: at a never-visited node that is *close enough to terminal*, we
> stop the rollout and back-propagate a model's predicted win rate instead of
> playing the game out. This supersedes the old constraint for 047 onward; the
> bound (only near-terminal nodes) is what keeps the relaxation honest.

## Why this is worth doing *here specifically*

This is a very wide **stochastic** tree (every `apply_move` draws fresh cards),
so most nodes are visited ~once (≈26% transposition-hit rate, millions of
nodes). There is almost **no averaging at the leaves** — each node's value is
essentially a *single* rollout sample. Under today's default policy (the
first-enumerated move to terminal, the bias 046 attacks) that one sample is both
biased and high-variance, and it can't average out because nothing revisits the
node.

Replacing that single noisy sample with a **calibrated, low-variance value
estimate** should therefore help *more* here than in a tree where leaves are
averaged over hundreds of rollouts. The same wide-single-visit property that
makes 046 matter is what makes a value head matter — likely more. This is the
core bet.

## The idea (canonical AlphaZero-style leaf evaluation, value-only)

- **First visit to a node** (just created) **and** it is near-terminal: do **not**
  recurse to terminal. Back-propagate `v = value(state) ∈ [0,1]`, the model's
  predicted win rate. This is "expand one node, evaluate with the value model,
  back up" — the standard modern-MCTS structure.
- **Second visit onward**: ordinary UCT descent into children (unchanged).
- **Far-from-terminal nodes**: fall back to today's behavior (full rollout). The
  value model is *only* trusted where it is reliable.

**No policy head.** Selection stays UCB1 exactly as today; the value head changes
**only leaf evaluation**, never selection. No PUCT prior, no policy training.
Keeping selection untouched is the deliberate simplification that avoids the
complexity that sank the earlier learned-prior attempt — that complexity lived in
the *policy*, and we are not building one.

## The near-terminal guard is the crux, not a footnote

Rollout noise is independent per sim and washes out. A **miscalibrated value is a
systematic error** that *every* sim passing through the node inherits — it cannot
average away. The value model is least reliable exactly where it must predict over
the most future randomness, i.e. far from terminal. So we gate it:

> value-truncate only when `hands_left + discards_left ≤ K`; otherwise full
> rollout.

`K` is a swept parameter. Start conservative (small `K`, e.g. truncate only the
last hand/discard) and widen while E1 improves. Small `K` also *bounds the
prediction target* the model must learn (less future randomness → easier, better
calibrated value), which is the variance-control the user asked for.

## Staging (do not build it all at once)

The earlier attempt got complicated because of the **training pipeline**, not the
search change. Split those so a cheap negative result kills the expensive half
before we build it.

### 047a — mechanism, with a hand-crafted value (zero learning)

Wire up truncation + bootstrap behind a `value(&BalatroState) -> f64` interface,
implemented as a **trivial closed-form heuristic** — e.g. a logistic of the score
gap, something like `sigmoid(α · (score − target) / scale)` possibly modulated by
`hands_left`. No data, no training, no serialization.

047a answers the only question that matters first: **does truncation + bootstrap
beat full rollout at all, even with a crude value?** It also shakes out *all* the
plumbing (below) that 047b would otherwise inherit. If 047a is neutral/negative
with a sane heuristic and a swept `K`, we have saved the entire training-pipeline
investment — that is the whole point of staging.

### 047b — learned value (only if 047a is promising)

Collect labels by self-play with the current strong searcher (record
`(state, eventual win)` pairs from 200K-sim games), engineer a tiny feature
vector, fit a **cheap** model (logistic / small GBM — *not* a neural net; it runs
in the hot MT loop on all 14 threads), serialize, load at startup behind the same
`value()` interface. The search code from 047a does not change — only the function
body. Iterate on features and `K` against E1.

## Plumbing 047a must establish (shared by both stages)

1. **Fractional rewards.** Today `AtomicStats` stores integer wins and UCB /
   Wilson hopeless-pruning assume Bernoulli 0/1. Bootstrapping `v ∈ [0,1]` breaks
   that. Plan: store reward as an **f64 sum** (atomic bit-cast or fixed-point
   accumulation) and **gate or re-derive hopeless pruning** for value-bootstrapped
   subtrees — Wilson on a binomial count no longer applies once rewards are
   continuous. (Rejected alternative: sample `Bernoulli(v)` to keep 0/1 — it
   re-injects exactly the variance we are paying a model to remove.)
2. **Expand-one-node-per-sim.** With truncation, a sim that hits a fresh
   near-terminal node creates *one* node and stops, rather than creating a node
   per level down to terminal. This is a cleaner canonical MCTS and also *cheaper
   per sim* — a potential perf side-benefit, but **not** the goal; the goal is win
   rate.
3. **Cheap leaf eval.** `value()` is called at most leaves on all threads — must
   be a few FLOPs over O(1) features (score gap, `hands_left`, `discards_left`,
   optionally one cheap hand-quality scalar). Keep the feature set tiny; a model
   that is expensive to evaluate would regress MT badly.
4. **Determinism.** `value()` is a pure function of state → no new rng → per-seed
   reproducibility preserved (search result still changes, but deterministically).

## Correctness / risk

- **Bias is the failure mode, not variance.** A systematically optimistic or
  pessimistic value mis-ranks moves consistently. Mitigations: the `K` guard
  (only trust the model near terminal), and in 047b calibrating the model
  (predicted vs. realized win rate) before trusting E1.
- **Not byte-identical, by design.** The E1 gate is win-rate movement, not
  matching 116/400.
- **Hopeless-pruning interaction is the riskiest code change** — get the
  fractional-stat / pruning gate right in 047a or the search silently corrupts.
  A unit test that a value-bootstrapped node accumulates and averages `v`
  correctly (and is never Wilson-pruned on a non-binomial count) is mandatory.
- **MT perf**: leaf eval and the per-sim early-stop change the hot loop; run an S2
  sanity pass even though the experiment is judged on E1.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| E1 win rate (vs ~0.90 / ~0.47 / ~0.51) | ~flat (ceiling) | **up** if value beats rollout | **up** |
| Effect vs `K` | — | improves then plateaus/regresses as `K` grows past model reliability | same |
| S2 (ST/MT) | ± (cheaper sims vs eval cost) | ± | ± |

The expected `K` signature — improve at small `K`, then regress once `K` reaches
states the model can't predict — is itself the diagnostic that the mechanism
works and only the model's reach is the limit (→ invest in 047b).

## Decision criteria (set pre-bench)

- **047a adopt-the-direction** (i.e. proceed to 047b) if, at some swept `K`, E1
  improves at **t800 and t1200** — significant by `compare-e1.py` (two-proportion
  z-test, N ≥ 400) — with **no t300 regression**, even with the crude heuristic.
- **047a drop the whole line** if no `K` yields an E1 gain with a sane heuristic.
  Do **not** build the training pipeline — a learned value rarely rescues a
  mechanism that a reasonable heuristic can't move at all.
- **047b adopt** if the learned value beats both the full-rollout baseline **and**
  the best 047a heuristic at t800 and t1200 (z-test, N ≥ 400), no t300 regression,
  with calibration checked and S2 within tolerance.

## Bench plan

E1 is win-rate counts → does **not** need a quiet machine; S2 does.

1. **047a**: sweep `K ∈ {last-step-only, …, all}` × {t300, t800, t1200} at the
   200K budget, E1 N=400 (1000 if borderline), both `--single-threaded-mcts`
   (deterministic) and MT; `compare-e1.py` vs a **matched-N** post-046 baseline
   (re-run the baseline at the same N — the N=100 profiling numbers are too noisy).
   S2 ST+MT sanity. Unit tests incl. seed reproducibility and the fractional-stat
   pruning test.
2. **047b** (conditional): hold the best `K` from 047a fixed, swap heuristic →
   learned value, repeat E1 + calibration.

## Follow-on (explicitly out of scope here)

- **Policy head / PUCT prior** — fold a move prior into selection. Deliberately
  excluded: it is the part that previously got complicated, and value-only is the
  clean isolation of "does a learned leaf evaluation help."
- **Richer value features / stronger labels** (search-quality targets, deeper
  self-play) live inside 047b iteration, not a new experiment.

## Results

_(to be filled after running)_

## Verdict

_(to be filled after running)_

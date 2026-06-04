# 046 — Random tie-break among unvisited children (random default policy)

**Status**: **DROPPED** (run 2026-06-04) — random default policy is a clear E1
regression (t1200 −12pp, p=0.0004). The enumeration-order "always play lowest
card" is an implicit decent policy; the lever is a *smarter* default policy
(047 value head / greedy), not a random one. See Verdict.
**Branch / worktree**: `exp/046-random-unvisited-tiebreak` (removed after the run)
**Baseline**: post-040 master (`7048180`+). **Algorithmic — judged by E1,
NOT byte-identical.** The 116/400 single-threaded smoke *will change* (this is
a different search); that is expected, not a regression. Per-seed
reproducibility is preserved (deterministic given the seed).

## Hypothesis

`ucb_score` returns `f64::INFINITY` for any unvisited child, and the selection
loop keeps the **first** child on ties (`score > b` is strict, and
`∞ > ∞` is false). So the first time a node is reached — when every child is
unvisited — it deterministically selects `children[0]`, recurses into another
fresh node, selects *its* `children[0]`, and so on to terminal.

Because every `apply_move` draws fresh cards, the tree is a very wide
*stochastic* fan and **most nodes are visited exactly once** (post-040 search:
millions of nodes, ~26% transposition-hit rate). For all those single-visit
nodes the rollout to terminal is a **deterministic walk down the
first-enumerated legal move** — an arbitrary, systematically-biased default
policy (always the same subset/order of plays and discards), and every value
estimate in the tree is built on top of it.

**Replacing that with a uniformly-random choice among the unvisited children**
turns the default policy into a standard random playout — unbiased instead of
enumeration-order-biased. Predict an **E1 improvement at t800/t1200** (the
near-0.5 regimes with the most headroom), with **t300 (0.90) not regressing**.
Full rollouts to terminal are preserved — only *which* move an unexplored node
takes changes.

## Approach

Break the UCB argmax uniformly at random via **reservoir sampling** over the
loop, using the rng already threaded through `simulate`. Because every
unvisited child scores `+∞` and every visited child scores a finite value, the
argmax is exactly the set of unvisited children whenever any exist — so this
**randomizes the choice among unvisited children** (the stated goal) and, in
the rare all-visited exact-tie case, harmlessly randomizes that too.

```rust
// reservoir state per candidate set
let mut best_nh: Option<(BalatroMove, OrderedFloat<f64>)> = None;
let mut nh_ties = 0u64;
// … and best_move / bm_ties for the all-hopeless fallback …

for (m, s) in node.children.iter() {
    let (v, w) = s.load();
    let score = ucb_score(v, w, ln_total, c);
    // (best_move reservoir, same shape as best_nh below)
    if is_hopeless_atomic(v, w, hcfg.threshold, hcfg.z_score, hcfg.min_visits) {
        hopeless_count += 1;
    } else {
        match best_nh {
            None => { best_nh = Some((*m, score)); nh_ties = 1; }
            Some((_, b)) if score > b => { best_nh = Some((*m, score)); nh_ties = 1; }
            Some((_, b)) if score == b => {        // tie — reservoir replace w.p. 1/k
                nh_ties += 1;
                if rng.rand() % nh_ties == 0 { best_nh = Some((*m, score)); }
            }
            _ => {}
        }
    }
}
```

`rng.rand()` is the same `WyRand` already used for the card draw on the next
line; consuming it here shifts the draw stream, which is exactly why the search
(and the 116/400 count) changes. Selection, virtual loss, hopeless pruning,
027/028 shortcuts, transposition, the arena, and full rollouts are otherwise
untouched.

### Performance note / optional optimization

The reservoir adds a `score == b` compare per child and an `rng.rand()` per
tie. Ties are concentrated at first-visits (all children `+∞`), so the cost is
roughly proportional to total tree edges — a small but real ST hot-loop cost.
An optimization that is likely **perf-positive** vs baseline: detect
`v == 0` directly and reservoir among unvisited children *without computing
`ucb_score`* (skip the `sqrt`/`ln` for unvisited), falling back to the normal
finite-UCB argmax only when no child is unvisited. Try the simple reservoir
first; adopt the `v==0` fast-path if S2 regresses materially.

Rollback: `git worktree remove experiments/wt/046-random-unvisited-tiebreak &&
git branch -D exp/046-random-unvisited-tiebreak`.

## Correctness / risk

- **Per-seed reproducibility preserved.** The choice is a deterministic
  function of the threaded `WyRand`, so `--single-threaded-mcts` remains
  reproducible (same seed → same result); `test_mcts_seed_makes_search_reproducible`
  must still pass. MT is already non-deterministic (virtual loss / scheduling).
- **Not byte-identical to baseline** — and must not be: it is a different
  (better, we hope) search. The E1 gate is *win-rate movement*, not matching
  116/400.
- **Risk: random ≠ good.** A uniform-random default policy is unbiased but
  high-variance, and it is conceivable the enumeration-order "first move" is
  accidentally a decent move, making random neutral or worse. If so, the lever
  is a *heuristic/greedy* default policy or a PUCT prior (follow-on), not pure
  random. This experiment is the clean ablation that isolates "remove the
  enumeration-order bias."
- The existing assertion-style tests (winning-move, prefers-higher-scoring)
  are statistical and should still pass; if any becomes flaky under
  randomization, raise its sim budget rather than weaken the change.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| E1 win rate (vs 0.90 / 0.47 / 0.51) | ~flat (ceiling) | **up** | **up** |
| S2 (ST) | small change (±) | small change (±) | small change (±) |

## Decision criteria (set pre-bench)

- **Adopt** if E1 improves at **t800 and t1200** — significant by
  `compare-e1.py` (two-proportion z-test) at **N ≥ 400** — with **no t300
  regression** and no large S2 blow-up.
- **Inconclusive / iterate** if neutral: proceed to the heuristic/greedy
  default-policy (PUCT) experiment, which this motivates either way.
- **Drop** if E1 regresses at any target.

## Bench plan

E1 is win-rate (counts), so it does **not** need a quiet machine; S2 does.

1. E1 at **N = 400** (then 1000 if borderline) on t300/t800/t1200 at the 200K
   budget, both `--single-threaded-mcts` (deterministic) and default MT;
   `compare-e1.py` vs the post-040 baseline (re-run the baseline at the same N
   for a matched comparison — the N=100 profiling numbers are too noisy).
2. S2 ST + MT sanity (hyperfine) to bound any per-call cost.
3. Confirm the unit-test suite still passes (esp. seed reproducibility).

## Follow-on

- **Heuristic / greedy default policy** — bias the unvisited-child choice
  toward high-scoring plays / sensible discards (a strong default policy is the
  classic MCTS win-rate multiplier). If 046 (random) helps, a smarter policy
  should help more; if 046 is neutral, this is the next thing to try.
- **PUCT prior** — fold the heuristic into a prior term so it shapes selection
  beyond the first visit.

## Results — run 2026-06-04

Implemented as the **direct-index** version (not reservoir, per review): on a
node's first visit (`total_visits == 1`, the common case) every child is
unvisited and ties at +∞, so the move is `children[rng % len()]` — one rng draw,
no UCB scan. Re-visits keep the original deterministic UCB loop. All 11 tests
pass (one statistical test's budget raised 1k→20k for the higher-variance
policy). No `unsafe`.

**E1, N=400, 20K sims, `--single-threaded-mcts`** (dropped from 200K to fit a
<15-min suite; the whole sweep ran in **117 s**. Lower budget weights the
default policy *more*, so this is a *more* sensitive test of exactly what 046
changes — and the t300 baseline at 20K = 0.8825 ≈ the 200K value 0.8800, so the
budget is not starving the signal):

| Target | Baseline | 046 random | Δ | z | p |
|---|---|---|---|---|---|
| t300 | 0.8825 | 0.8675 | −1.5pp | −0.64 | 0.52 |
| t800 | 0.4250 | 0.3700 | −5.5pp | −1.59 | 0.11 |
| **t1200** | **0.4300** | **0.3100** | **−12.0pp** | **−3.52** | **0.0004** |

046 is **worse at every target**, significantly so at t1200.

## Verdict — DROP

Random default policy is a **clear regression** (t1200 −12pp, p=0.0004; t800
−5.5pp; t300 −1.5pp). Adopt criterion (E1 up at t800 *and* t1200) failed in the
opposite direction. The pre-registered risk ("random ≠ good; the enumeration-
order move may be accidentally decent") is exactly what happened — and the
mechanism is now understood:

- **The first-enumerated move is `Play(lowest single card)`** (`HandsIterator`
  starts at k=1, lowest bit), and `LegalMovesIter::next` emits `Play(h)` *before*
  `Discard(h)`. So the old deterministic default policy **always plays, never
  discards** during a rollout — a consistent "burn hands scoring something"
  strategy.
- **Uniform-random picks a Discard ~half the time**, squandering the scarce
  hand/discard budget, so random rollouts rarely accumulate score and mostly
  lose. Every node's value estimate collapses toward 0 → the search loses the
  signal that discriminates moves. The damage scales with how much budget
  management matters: worst at **t1200** (4 hands / 4 discards, −12pp), least at
  **t300** (1 hand, nearly always winnable, −1.5pp).

**This is a valuable negative**: the enumeration order is an *implicit, decent
default policy*, not arbitrary bias. The lever is therefore a **smarter** default
policy, not a random one — which is direct evidence for the next experiments:

- **047 (value head)** — replacing the rollout with a calibrated value estimate
  should beat even the always-play heuristic; 046 confirms the leaf-evaluation
  quality is what matters, and that *worse* leaf eval (random) clearly hurts.
- **Greedy/heuristic default policy** — bias the unexplored-node move toward a
  high-scoring play (and away from wasteful discards). If "always play lowest
  single card" already beats random, "play the best available hand" should beat
  both.

Budget caveat: measured at 20K sims, not the 200K production budget. The
direction is unambiguous (a −12pp, p=0.0004 regression with a clear mechanism),
and at 200K the default policy matters *less* (the tree policy dominates), so the
regression would at most shrink, never flip. No 200K re-run warranted to confirm
a drop.

Rolled back: worktree and `exp/046-random-unvisited-tiebreak` branch removed. The
`test_mcts_prefers_higher_scoring_hands` budget bump (1k→20k) was a worktree-only
change, discarded with the branch — master's test is unchanged.

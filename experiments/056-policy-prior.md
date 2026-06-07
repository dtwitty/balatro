# 056 — Policy prior (PUCT): does focusing the search help at fixed sims?

**Status**: **MERGED TO MASTER for posterity** (2026-06-06). Branch
`exp/056-policy-prior` → master. The PUCT path is gated behind `set_prior` /
`set_root_prior` / `set_uniform_root`; the default UCB1 path is byte-identical to
master (11 `mcts` lib tests pass; α=0 reproduces the D1 baseline). D4 (teacher-visit
oracle) answers the open question: a good policy prior **does** move strength
(+9.8pp t1200, p<2e-4) — split into a structural PUCT+FPU selection win (+5.4pp)
and a learned-prior ceiling (+4.4pp). The selection win is **low-budget only** (gone
by 60K), so it ships as an **opt-in flag, not a default**. No search behavior
changes by default; the durable takeaway is that **ExIt (a learned policy prior) is
justified** — the next strength experiment.

## Motivation

055 retired the **value leaf** for strength (§0 structural headwind: move ranking
is not bottlenecked by leaf-estimate quality — 046/050/051/055 all agree). The
user pushed back: *if leaf quality isn't the bottleneck, what is?* This experiment
runs a diagnostic ladder to localize where a **learning component could still move
strength**, and isolates the one remaining selection-side lever: a **policy
prior** (the AlphaZero/ExIt mechanism for high branching).

The engine has ~436 legal moves per node (218 plays + 218 discards). UCB1 gives
every unvisited child `+∞`, so at low budget the search force-visits all ~400
moves once before it can exploit. A policy prior `P(a)` would instead let the
search ignore obvious junk and go deep on the few plausible moves. The question:
**does concentrating the sim budget actually convert to win rate here, or is the
breadth load-bearing?**

All runs: half power (7 threads), single-thread MCTS + parallel games (per-seed
deterministic), greedy rollout on (production default).

## D1 — sims → win rate (is the engine sim-limited?)

`play-many` sweep at fixed config, N≈400.

| sims | t800 | t1200 |
|---|---|---|
| 2K | 0.427 | 0.107 |
| 8K | 0.763 | 0.233 |
| 20K | 0.770 | 0.287 |
| 60K | 0.363 | 0.363 |
| 180K | 0.800 | 0.377 |

- **t800 saturates by ~8K** (0.763 → 0.800 over a 22× budget increase): it is
  **ceiling-bound** — ~20% of deals are just unwinnable, and the search already
  finds the rest.
- **t1200 is strongly sim-limited**: still climbing at 180K (+9pp from 20K→180K).
  More sims directly buy win rate. **Raw search throughput is the
  highest-confidence strength lever at the hard target.**

## D2 — visit concentration (is the search breadth-limited?)

`search-stats` (new), N=100 games @ 20K sims, every decision.

| target | legal | visited ≥1 | top-1 share | top-5 share | eff. branching (perplexity) |
|---|---|---|---|---|---|
| t800 | ~360 | ~100% | 26.7% | ~55% | ~153 |
| t1200 | ~400 | ~100% | 1.4–7.6% | ~15% | ~328 |

At t1200 the search visits **every** legal move and the eventual best move holds
only **1.4–7.6%** of the sims — a near-uniform breadth scan over ~330 effective
moves. This is exactly the profile a policy prior is designed to fix: enormous
apparent headroom to concentrate. **D2 alone says "a prior should help."**

## D3 — oracle-prior gate (does concentrating actually help?)

PUCT (`Q + c_puct·P(a)·√N/(1+N_a)`, FPU=0) with a crude oracle prior: mass `α` on
the discard-aware **greedy** move, the rest uniform. `α=0` = plain UCB1. N≈400 @
20K sims.

| α (mass on greedy move) | t800 | t1200 |
|---|---|---|
| 0 (UCB1) | 0.780 | 0.275 |
| 0.5 | 0.575 | 0.208 |
| 0.8 | 0.538 | 0.118 |
| 0.95 | 0.508 | 0.083 |

Concentrating toward the greedy move **monotonically destroys win rate** — even a
moderate α=0.5 loses ~16pp (t1200) / ~20pp (t800). **D3 flips D2's
interpretation: the wide search is not waste — it is finding the non-obvious good
moves that the myopic greedy heuristic misses.**

## Synthesis — where learning can (and cannot) move strength

1. **Not the value leaf** (§0, 055) and **not a myopic/heuristic selection
   prior** (D3). Both fail for the same reason: the search's *ranking* is already
   good; what it lacks at t1200 is *depth*, not a better leaf or a cruder focus.
2. **Highest-confidence lever is compute** (D1): more sims ⇒ more win rate at
   t1200. Anything that raises sims/sec (or a prior that buys effective depth
   *without* sacrificing the load-bearing breadth) is the target.
3. **The open ML question is a *good, non-myopic* policy prior.** D3 only refutes
   a *bad* (single-greedy-move) prior. It does **not** rule out a prior that
   concentrates on the moves the *search itself* prefers (which are demonstrably
   not the greedy move — that's why greedy-concentration hurts). But D3 proves the
   bar is high: the prior must be accurate, and breadth is load-bearing, so the
   upside is capped and the risk is real.

**Decisive next test — the teacher-visit oracle** (below): use a strong search's
own visit distribution as the prior for a weak search at fixed sims. If even *that*
(the best prior we can construct) doesn't beat plain UCB1, breadth is irreducible
and policy priors are dead for this game (H1). If it transfers the strong search's
strength to the cheap search, ExIt is viable and a learned policy is justified (H2).

## D4 — the teacher-visit oracle (the H1-vs-H2 answer: **H2**)

Three full-game arms over identical seeds (paired on the deck deal), t1200,
weak=20K, teacher=80K, half power. `B` = weak search whose **root** PUCT prior is
the 80K teacher's visit distribution (FPU = parent-Q; deeper nodes stay UCB1).

**Headline (N=500, c_puct=8, prior_temp=2):**

| arm | selection | prior | rate | vs A | McNemar |
|---|---|---|---|---|---|
| A `weak` | UCB1 c=0.5 | none | **0.268** | — | — |
| B `weak+teacher` | PUCT c=8, FPU=pQ | 80K teacher visits | **0.366** | **+9.8pp** | χ²=13.96 (p<2e-4) |
| C `teacher` | UCB1 c=0.5, 80K sims | none | 0.338 | +7.0pp | — |

A *good* root prior lifts the cheap 20K search by **+9.8pp — past the 80K teacher
itself** (B−C=+2.8pp): the prior focuses the breadth, and 20K of fresh Q then
refines the focused set better than the teacher's raw argmax. This is the exact
opposite of D3 (myopic prior, monotone *hurt*). **Prior quality flips the sign →
H2: a good, non-myopic policy prior converts to strength at fixed sims.**

**Dose-response (N=160 sweep) — both knobs monotone:**

| c_puct (temp=1) | B−A | | prior_temp (c=4) | B−A |
|---|---|---|---|---|
| 1.0 | +2.5pp | | 0.5 | +3.75pp |
| 2.0 | +3.75pp | | 1.0 | +6.25pp |
| 4.0 | +6.25pp | | 2.0 | +10.0pp |
| 8.0 | +9.4pp | | | |

Leaning harder on the teacher's preferences (higher c_puct OR sharper prior) helps
monotonically — the move *preferences* carry real signal. Peak at c_puct≈8;
**c_puct=16 over-commits** (N=300: B−A=+6.0pp, B−C=−0.3pp — B collapses back to C,
the pure-replay limit where PUCT just plays the prior's argmax).

**Decomposition — two independent controls split the +9.8pp:**

1. **Selection rule (+5.4pp, structural).** Uniform-prior control (PUCT c=8,
   FPU=pQ, `prior_temp=0` ⇒ flat prior, *no* teacher info), N=500: **0.322 vs A
   0.268, +5.4pp, χ²=4.00 (p<0.05).** And it is **not** UCB1 mis-tuning: a plain
   UCB1 exploration-constant sweep tops out at A's level for every c —
   {0.5:0.268, 1.0:0.242, 2.0:0.268, 4.0:0.218, 8.0:0.232}. UCB1's "+∞ ⇒ every one
   of ~400 moves must be visited once" forces breadth at this branching factor;
   PUCT with FPU=parent-Q treats an unvisited move as *average* and lets Q drive,
   so the budget concentrates without a learned prior at all. **Free, no learning.**
2. **Teacher information (+4.4pp, the ExIt headroom).** Matched-seed increment
   B_teacher − B_uniform = 0.366 − 0.322. This is the part only a *learned policy*
   could supply.

**Deployment caveat (critical).** Arm B's prior is an **80K teacher search per
decision** (cost = 80K + 20K = 100K sims). So +4.4pp is the **ceiling** a *perfect*
learned net — one that reproduces the 80K-search root visit distribution — would
add with a cheap 20K search. A real ExIt net captures some fraction; 033's earlier
policy-*target* attempt struggled, so target learnability is the open risk. The
+5.4pp selection-rule win, by contrast, needs no model and is available now.

### What moves the needle on strength (revised)

1. **PUCT + FPU=parent-Q selection (no learning, ~+5pp at 20K t1200, structural —
   but LOW-BUDGET ONLY).** Validated: no t300/t800 regression, but the win decays
   to neutral by 60K and is neutral at production budgets (see Productionization).
   Wired as an opt-in, not defaulted. Useful only for fast/low-budget modes.
2. **Learned policy prior / ExIt (~+4pp ceiling on top).** The value-leaf avenue
   (§0, 055) stays dead, but the **policy-prior avenue is revived** — the mechanism
   demonstrably pays off here. Train a net on strong-search root visit
   distributions; serve as the PUCT prior (c_puct≈8, sharp temp, FPU=pQ).
3. **Compute/sims (D1).** Still the highest-confidence lever; composes with both.

## Productionizing the "free win" — it is **low-budget only**

The +5.4pp selection win was measured at 20K sims. The win is UCB1's forced
root sweep (`+∞` ⇒ all ~436 moves visited once = ~2% of a 20K budget); a uniform
PUCT+FPU root skips it. That overhead shrinks as the budget grows, so the win
should decay — and it does. Teacher-LESS `set_uniform_root(c_puct)` (uniform `1/M`
over all legal moves, no teacher pass), `play-many`, N as noted:

**Cross-target (20K, N=500) — reproduces the win, no regression:**

| target | OFF (UCB1) | uniform-root c=8 | Δ |
|---|---|---|---|
| t300 | 0.996 | 1.000 | +0.4pp (ceiling) |
| t800 | 0.772 | 0.766 | −0.6pp (ns) |
| t1200 | 0.268 | 0.322 | **+5.4pp** |

(c-sweep at t1200: c4=0.320, c8=0.322, c16=0.310 — optimum ≈ c8.)

**Budget sweep (t1200, N=300) — the win decays to neutral:**

| sims | OFF | uniform-root c=8 | Δ |
|---|---|---|---|
| 20K | 0.268 | 0.322 | +5.4pp |
| 60K | 0.363 | 0.367 | +0.3pp |
| 200K | 0.393 | 0.403 | +1.0pp (ns) |

**Production runs time-based (~5 s ≈ millions of sims, ~900K sims/s — 054), far
past the 60K where the win is already gone.** So uniform-root is neutral in real
play. It is therefore **wired as an opt-in (`--uniform-root-cpuct`, default 0 =
off)** in `assist`/`play-many`, NOT flipped on — flipping it would only inflate
the 20K E1 *benchmark* (a confound for every future low-budget comparison) while
doing nothing at the production budget. Use it only for genuinely low-budget/fast
modes. *The teacher-information component (+4.4pp) may behave differently — it
focuses on better moves, not just forced-breadth — so whether ExIt's gain survives
at production budgets is the open question for that work (untested here).*

## Verdict

H2 confirmed: a good (non-myopic) policy prior converts to strength at fixed sims
(+9.8pp at t1200, p<2e-4), unlike D3's myopic prior. The lift splits into a
**structural selection win** (PUCT+FPU=parent-Q vs UCB1, +5.4pp) and a
**learned-prior ceiling** (+4.4pp, ExIt headroom). The value-leaf avenue (055)
stays dead; the **policy-prior avenue is revived**.

But the selection win is **low-budget only** (decays to neutral by 60K, neutral at
production budgets), so it is wired as an opt-in, not defaulted — it would only
inflate the 20K benchmark. The durable result is the **learned-prior ceiling**:
ExIt is justified. Next: (1) build the ExIt loop — learn a net for the strong-search
root visit distribution, serve as the PUCT prior (c_puct≈8, FPU=pQ); (2) test
whether the teacher-info component survives at production budgets (untested — it
focuses on better moves, not just forced-breadth, so it may, unlike the selection
win). Risk: target learnability (033 policy-target struggled).

## Tooling (this branch)

- `mcts.rs`: PUCT selection path. `Node.priors: Option<&[f32]>` (None ⇒ UCB1,
  byte-identical to master). `PriorMode` (Off/Greedy/Teacher/UniformRoot) +
  `is_root` thread through `simulate`; FPU = parent-Q. `set_prior(c_puct, alpha)` =
  D3 greedy oracle (all nodes); `set_root_prior(Some((c_puct, dist)))` = D4 explicit
  root prior; `set_uniform_root(Some(c_puct))` = the opt-in uniform-root "free win".
- `teacher-oracle.rs`: D4 three-arm (A/B/C) paired runner, streaming McNemar.
  Scripts: `056_teacher_sweep.sh` / `_confirm.sh` / `_control.sh` /
  `056_ucb_c_sweep.sh` / `056_uniform_validate.sh` / `056_uniform_budget.sh`.
- `search-stats.rs`: D2 visit-concentration probe (perplexity, visit shares).
- `play-many.rs`: `--prior-alpha` / `--c-puct` (D3), `--uniform-root` (D4 opt-in).
- `assist.rs` (production): `--uniform-root-cpuct` (default 0 = off, low-budget only).

# 056 — Policy prior (PUCT): does focusing the search help at fixed sims?

**Status**: **OPEN / diagnostic** — branch `exp/056-policy-prior` (from master,
which contains all of 055). Pure instrumentation + a PUCT selection path gated
behind `set_prior` / `set_root_prior`; the default UCB1 path is byte-identical to
master (11 `mcts` lib tests pass; α=0 reproduces the D1 baseline).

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

## Tooling (this branch)

- `mcts.rs`: PUCT selection path. `Node.priors: Option<&[f32]>` (None ⇒ UCB1,
  byte-identical to master). `set_prior(c_puct, alpha)` = D3 greedy oracle (all
  nodes). Selection: `node.priors.zip(prior)` → PUCT, else UCB1.
- `search-stats.rs`: D2 visit-concentration probe (perplexity, visit shares,
  bucketed by hands_left).
- `play-many.rs`: `--prior-alpha` / `--c-puct` flags for D3.
</content>
</invoke>

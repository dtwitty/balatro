# 054 — Separate rollout from tree expansion (memory fix)

**Status**: **ADOPTED** (2026-06-05, master `3e6a6cc`). Structural change to
`mcts.rs`, prompted by **>50 GB RSS during a real game**. ~1.9× faster, ~45%
memory at fixed wall-clock, strength-neutral.
**Branch / worktree**: `exp/054-rollout-tree-split` at
`experiments/wt/054-rollout-tree-split` (from master `568a950`).
**Baseline**: master `92fb7bc` (greedy-on default): t300=1.0000, t800=0.7550
(200K 0.8025), t1200=0.2825. **Algorithmic — judged by E1 (greedy-on) + memory.**

## Problem

Production search is time-based (`best_move_timed`, default 5 s, no cap). The
MCTS **fused expansion and rollout**: `simulate` inserted a full tree node — with
a children slice sized to all ~436 legal moves (~10 KB) — for *every* state it
touched, including every step of the greedy rollout. So node count ≈ sims ×
nodes-per-rollout, and 053's longer/higher-entropy rollouts pushed nodes/sim to
~4.8. Measured (single 200K search, t800, bench-step):

| | greedy off | greedy on (053) |
|---|---|---|
| tree_nodes | 698K | 965K |
| nodes/sim | 3.49 | 4.83 |
| peak RSS | 7.4 GB | 8.8 GB |

At 5 s ≈ ~1M sims that is ~5M nodes ≈ **~50 GB** — the observed blow-up. Fat node
× unbounded time-based tree; 053 raised the fever.

## Change

Split selection/expansion from the playout, the standard MCTS structure:

- **Selection**: descend *existing* tree nodes via UCB (no node creation).
- **Expansion**: the first state not in the tree creates **exactly one** node,
  then returns a **node-free playout** estimate. Rollout states are no longer
  inserted.
- **Playout** (`playout`): plays the discard-aware greedy policy (053) — or, with
  greedy off, any immediate win else the first legal move (pre-052 rollout) — to
  terminal *without allocating nodes*, and returns the terminal reward. The
  reward is backed up by the caller onto the edge that led to the expanded leaf.

053's *return* (the greedy playout) is preserved — that's the source of its win —
but it no longer materializes as tree nodes. `Node` drops the precomputed
`rollout_move` field (greedy is recomputed node-free in the playout); the
discard-aware logic moves to a free fn `discard_aware_greedy_move` shared by the
(removed) first-visit path and the playout.

Net: **one new node per simulation** (the expanded leaf) instead of one per
rollout step → node count ≈ sims, independent of rollout length.

### Correctness / risk

- **Semantic change** (not byte-identical): the old fused rollout recorded stats
  along the whole greedy path; the clean playout records only the selection path
  + the expanded leaf's edge. The greedy-OFF arm therefore shifts; greedy-ON
  (production) must be E1-neutral-or-better. Expansion is index-order among
  unvisited children (no greedy tie-break) — watch for a low-budget regression;
  add a greedy expansion bias only if E1 shows one.
- Concurrency invariants preserved: read fast-path then write-locked `entry()`;
  only the worker that wins the Vacant slot expands; guards drop before playout.
- **Must also confirm sims/sec** didn't regress (production is time-based).

## Decision criteria

- **Adopt** if greedy-on E1 holds at t300/t800/t1200 (no regression vs master)
  *and* memory drops materially *and* sims/sec is neutral-or-better.

## Results — run 2026-06-05

**Memory (single 200K search, t800, greedy on):** 965K → **199,992 nodes**
(nodes/sim 4.83 → **1.00**); peak RSS **8.8 GB → 2.1 GB (−76%)**. Projected
production (5 s/~1M sims): ~50 GB → **~12 GB**. 119 lib tests pass.

**Strength (E1, greedy-on, N=400, vs master greedy-on) — STRENGTH-NEUTRAL:**

| target | master 92fb7bc | 054 | Δ |
|---|---|---|---|
| t300 20K | 1.0000 | 0.9950 | −0.5pp (2 ceiling seeds) |
| t800 20K | 0.7550 | 0.7800 | +2.5pp (ns) |
| t1200 20K | 0.2825 | 0.2750 | −0.75pp (ns) |
| t800 200K | 0.8025 | 0.8000 | −0.25pp (ns) |

**Throughput — ~1.9× faster** (500K sims, multi-threaded: master ~1.0 s → 054
~0.53 s). Fewer allocations + DashMap inserts per sim.

**Memory at fixed sims:** −76% (8.8 → 2.1 GB at 200K). **Memory at fixed
wall-clock (~0.5 s, the production-relevant comparison):** master does 250K
sims @ 11.0 GB; 054 does 470K sims @ **5.0 GB (45%)** — *and* 1.9× more sims.
Projected production 5 s: ~50 GB → **~22 GB** while doubling search depth.

## Verdict — ADOPTED (master `3e6a6cc`, default on)

Strictly better on all three axes — ~1.9× faster, ~45% memory at fixed
wall-clock, strength-neutral (every E1 delta is noise; only 2 t300 ceiling seeds
flip). Memory fix confirmed: nodes/sim 4.83 → 1.00. The greedy-off control arm
shifts (0.425 → 0.398 at t800) because the clean playout no longer records stats
along the rollout path — irrelevant, production is greedy-on.

**Caveat / follow-up:** ~22 GB at a 5 s time budget is much safer than ~50 GB but
not tiny. Remaining levers if needed: (1) a node/sim **cap** on the timed search
(cheap hard bound); (2) since 054 is ~1.9× faster, **lower `thinking_time`** for
old-master quality at less memory; (3) **progressive widening** on the ~436-entry
children slice (~9 KB/node) — the next structural lever, and a natural fit with
the high-branching property and the eventual value head.

# 063 — Progressive widening on the move dimension

**Status**: DESIGNED — not yet implemented. (Context will be compacted before
implementation; this doc is the complete spec so the build is mechanical.)
**Branch**: `exp/063-progressive-widening` (to be cut from `master`).
**Baseline**: in-binary control arm (`--widening off`), byte-identical to master.
**Learning posture**: 🚫 / 🔧 — no learning. The "heuristic" arm uses a fixed
ordering (and reuses 060's smart-discard scorer); no model, no training loop.

---

## Hypothesis

The engine fans out **~436 moves × draw fan-out** at *every* node. Progressive
widening caps the expandable children at `m(N) = ⌈k·N^α⌉` of parent visits `N`, so
the search **goes deeper for the same sim budget** instead of re-paying a 436-wide
sweep at every interior node.

**Why this can be a *production-budget* lever (unlike 055–062).** Everything we've
killed recently (leaf value, rollout policy) washes out by ~20K sims. **Depth does
not** — a deeper tree is strictly more search. The §0 finding (outcome dominated
by the draw; good moves within 0.002) says the way to spend a fixed budget well is
*more draw samples averaged per move that matters*, which is exactly what a
narrower, deeper tree gives.

**The win is at interior nodes, not the root (corrected mechanism).** With α≈0.5,
the root at 200K visits has `√200000 ≈ 447 > 436`, so it expands all moves anyway
(consistent with 057 touching ~all moves at 200K). Widening bites at **low-visit
interior nodes**, where the 436×436×… compounding actually lives. So the predicted
effect is **greater tree depth / fewer nodes-per-effective-move**, measurable
directly — and any strength change rides on that.

---

## The three arms

All three share the schedule `m(N) = clamp(⌈k·N^α⌉, 1, num_children)`; they differ
only in the **per-node child order** that defines which children are "eligible"
(the first `m(N)` in that order):

1. **`off` (control).** `m(N) ≡ num_children`; every child always eligible.
   Byte-identical to master (the selection loop sees all children, same order the
   move iterator produces). This is the in-batch baseline.
2. **`random`.** Children emitted in a **per-node seeded-random** order
   (deterministic: seed = hash of the node's `BalatroState`, so reproducible and
   stable across a node's lifetime). Never systematically excludes a good move —
   the §0-correct default given thin move-ordering signal.
3. **`heuristic` (class-balanced).** Children emitted **interleaved by class** so
   any prefix contains both plays and discards: rank 0 = best play, rank 1 = best
   discard, rank 2 = 2nd-best play, … Within a class:
   - **plays** sorted by `score_hand` (desc) — "k greediest plays";
   - **discards** sorted by a reasonableness score = **reuse 060's smart-discard
     logic** (prefer discards that keep flush(suit≥3)/pair(rank≥2) draws and throw
     isolated chaff). This is the one role 060's scorer is actually suited for:
     *choosing which discards to consider*, not how to play them out.

---

## Schedule sweep

`m(N) = ⌈k·N^α⌉`. Reference points for α=0.5:

| N | k=1 | k=2 | k=4 |
|---|---|---|---|
| 4 | 2 | 4 | 8 |
| 100 | 10 | 20 | 40 |
| 1,000 | 32 | 64 | 127 |
| 10,000 | 100 | 200 | 400 |
| ~190,000 | 436 (all) | all | all |

Start with **k=2, α=0.5** (a moderate cap that still reaches "all" near the root at
200K). Secondary sweep: k∈{1,4}, α∈{0.4,0.5}. Smaller k/α ⇒ deeper but riskier
(may starve a good move at interior nodes); the random arm tells us how much the
cap *itself* costs independent of ordering quality.

---

## Implementation design (exact hooks)

All in `src/mcts.rs`; flag plumbed through `play-many`.

**1. Config.**
```rust
#[derive(Clone, Copy)]
enum WideningMode { Off, Random, Heuristic }
#[derive(Clone, Copy)]
pub struct WideningConfig { mode: WideningMode, k: f64, alpha: f64 }
impl Default // { Off, k: 2.0, alpha: 0.5 } — Off ⇒ byte-identical master
```
Add a `widening: WideningConfig` field on `MonteCarloTreeSearch` + `set_widening`;
read it in `best_move_impl` and thread it into `simulate` (like `hcfg`), which
passes it to `new_node`.

**2. Child order at creation (`new_node`, ~src/mcts.rs:286).** Today children are
built straight from the move iterator with no intermediate Vec. For
`Random`/`Heuristic`, collect `(move, AtomicStats)` into a Vec, reorder, then
`alloc_slice_fill_iter`. `Off` keeps the existing zero-Vec fast path unchanged.
- `Random`: seed `WyRand` from a stable hash of `state`; Fisher–Yates on indices.
- `Heuristic`: split into plays/discards, sort each by its key, interleave.
- If `priors` (056) are ever combined later, build them in the **same** order so
  index alignment holds; for 063 priors are off, so no interaction.
- The 028 `has_instant_win` scan (src/mcts.rs:291) stays over **all** children —
  unchanged, so a winning play is always caught regardless of eligibility.

**3. Eligibility at selection (`simulate`, the loop at ~src/mcts.rs:823).**
Compute once per descent:
```rust
let m = match widening.mode {
    Off => node.children.len(),
    _ => ((widening.k * (total_visits as f64).powf(widening.alpha)).ceil() as usize)
            .clamp(1, node.children.len()),
};
```
then iterate `node.children.iter().enumerate().take(m)` instead of the full slice.
Everything else (UCB/PUCT score, hopeless test, best/best-non-hopeless, virtual
loss, recursion) is unchanged — newly-eligible unvisited children still score
`+∞` and get tried once. `find(&node, &selected)` is unaffected (searches by move
equality over the full slice).

**4. CLI (`play-many`).** `--widening <off|random|heuristic>` (default off),
`--widening-k <f64>` (default 2.0), `--widening-alpha <f64>` (default 0.5). Off +
defaults ⇒ unchanged behavior.

**Byte-identity of control:** `Off` makes `m = children.len()`, so `.take(m)` is
the full slice in the original iterator order — the selection loop is identical to
master. No Vec is allocated on the Off path. Verify with the existing 134 tests +
a fixed-seed `play-many` parity check (`--widening off` vs master binary, same
rate).

---

## Measurement protocol

The change has **no added per-sim model cost** — if anything the UCB loop scores
*fewer* children, so a fixed-sims neutral is a wall-clock win. Report both.

- **E1 at the production budget (200K sims)** — the budget that matters; this is
  where 055–062 died. t800 and t1200, single-threaded MCTS, **N=400** (byte-repro
  per seed), control vs random vs heuristic. This is the decisive table.
- **E1 at 20K sims** — a low-budget point to see if widening (like everything
  else) is only a low-budget effect or actually holds at 200K.
- **Mechanism check** — log nodes-per-sim and/or mean tree depth (the existing
  `tree_nodes`/`SearchStats` plumbing) to confirm the tree got deeper. If strength
  moves but depth doesn't, the causal story is wrong.
- **Throughput** — sims/sec for each arm at fixed wall-clock; widening should be
  ≥ control. A fixed-sims-neutral + faster arm is still a (small) production win.

Schedule sweep (k,α) run only on the arm/target that shows signal, to bound cost.

**Gate / interpretation.**
- **Win** = strength ≥ control at 200K *and* not slower → adopt (it's also a perf
  win). Even strength-neutral-but-faster is adoptable (free depth headroom).
- **Random ≈ control, heuristic > control** ⇒ ordering quality matters and the
  heuristic is the lever (and 060's scorer found a real use).
- **Random < control** ⇒ the cap itself costs us (the tail isn't junk; good moves
  live in it) — which would also retroactively justify *not* doing dominance/
  elimination. That is itself a clean, informative result.

---

## Risks

1. **Starving a good move at an interior node.** Mitigated by re-widening as N
   grows + the all-children instant-win scan + hopeless-pruning on the eligible
   set. The random arm quantifies the residual cost of the cap alone.
2. **Concurrency fuzz.** Workers read slightly different `total_visits` → a fuzzy
   `m` boundary. Benign (PW tolerates it); note it, don't fight it.
3. **Schedule overfit.** Don't tune (k,α) to one scenario; pick by the joint
   t800+t1200 200K result, and prefer the simplest (largest k that still helps).
4. **Heuristic mis-ordering = "sharper worse".** Why random runs *first* — if even
   random helps, the cap is the win and ordering is upside, not load-bearing.

## Reuse

- 060's smart-discard scorer (`pick_discard_smart` logic) → the discard key in the
  heuristic arm.
- `SearchStats` / `tree_nodes` plumbing → the depth/nodes-per-sim mechanism check.
- `--single-threaded-mcts` byte-repro harness → the parity check + E1.

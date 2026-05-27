# 007 — cache-legal-moves

**Status**: dropped (cache works; collection cost dominates)
**Branch / worktree**: `exp/007-cache-legal-moves` at `experiments/wt/007-cache-legal-moves`
**Baseline**: `30ff2c9` — see `experiments/results/baseline-30ff2c9-*` for
S1/S2/E1 numbers and `experiments/PROFILE.md` for the hotspot snapshot.

## Hypothesis

`legal_moves` is a deterministic function of `BalatroState`, and the
tree is keyed by state. Once we compute the legal-moves list for a
state on its first visit, every subsequent visit can iterate the
cached list instead of re-running the LUT-driven Gosper enumeration.
The profile attributes ~53% self-time to `legal_moves`; at sims=5000
the tree-hit rate is ~100% (per `SearchStats.tree_hits`), so most of
that recomputation is redundant.

Predict: −30% to −45% on S2 step-mid / step-hard / S1 game-mid (where
revisits dominate), smaller −10% to −20% on step-easy (where many
nodes get one visit each). E1 flat (algorithm unchanged). Falsified
if no movement on step-mid/step-hard, or any regression.

## Motivation

`experiments/PROFILE.md`: `legal_moves` is 52.6%–54.4% self time across
all four scenarios. Inside that, the LUT-table reads + `mask_to_index`
bit loop + `CombinationIterator::next` (Gosper) state machine are all
inlined. The only way to cut this is to **not call it as often.**

The function is pure with respect to `state.hand`, which is a field of
`BalatroState` (the hashmap key). So caching the result on the
`TreeNode` is sound — no staleness possible — without any of the
soundness traps that broke MCTS-Solver (003).

This is independent of 006 (LUT-merge). 006 cuts per-call cost; 007
cuts call count. Either can ship alone; combined → 008.

## Approach

- `mcts.rs`:
  - Add `moves: Option<Vec<BalatroMove>>` to `TreeNode` (lazy:
    `None` until first visit).
  - In `Worker::simulate`'s descent block, after `node.visits += 1`:
    - If `node.moves` is `None`, materialize it: `node.moves =
      Some(state.legal_moves().collect())`.
    - Then iterate over `node.moves.as_ref().unwrap()` instead of
      `state.legal_moves()`.
  - Everything else (`children: FxHashMap<BalatroMove, NodeStats>`,
    UCB scan, instant-win check, hopeless filter, backprop) stays the
    same. `score_hand` still gets called per Play move (007 doesn't
    target that — 006 does).

Memory cost: ~50 moves × 16 B per `BalatroMove` × tree size. At ~10k
nodes per worker that's ~8 MB per worker. Acceptable.

Rollback plan: `git worktree remove experiments/wt/007-cache-legal-moves
&& git branch -D exp/007-cache-legal-moves`.

## Results

Baseline JSONs in tables below are `baseline-b63dc5d-*`.

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1071 | 0.1332 | **+24.32%** | 2.0e-20 |
| step-mid  | 0.4373 | 0.5479 | **+25.31%** | 1.53e-25 |
| step-hard | 1.0896 | 1.2573 | **+15.39%** | 1.98e-16 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4028 | 0.4048 | +0.51% | 0.615 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

### Profile, step-mid self-time

| Frame | baseline | candidate | Δ |
|---|---:|---:|---:|
| `legal_moves` | 52.6% | 40.8% | **−11.8pp ✓** |
| `simulate` (body) | 34.4% | 20.2% | **−14.2pp ✓** |
| `score_hand` | 8.1% | 6.1% | −2pp |
| `FlatMap::next` | inlined / 0% | **13.7%** | +13.7pp |
| `Vec::from_iter` | n/a | 1.4% | +1.4pp |
| `_platform_memmove` | n/a | 1.3% | +1.3pp |
| allocator total (`libsystem_malloc`) | 0.7% | 6.5% | **+5.8pp** |
| `hashbrown::*` | 1.6% | 1.4% | flat |

## Verdict

**Dropped — but the cache itself worked.** The optimization target hit:
`legal_moves` dropped from 52.6% → 40.8% (−11.8pp) and `simulate`'s body
dropped from 34.4% → 20.2% (−14.2pp). E1 is byte-identical (381/59/43).
However, the cost of **populating** the cache via
`state.legal_moves().collect()` introduced two new dominant frames:

- `FlatMap::next` at 13.7% — the LLVM inlining that fused
  `legal_moves`'s `flat_map`/`array.into_iter().flatten()` chain into the
  consumption loop **does not happen** when the chain is consumed by
  `collect::<Vec<_>>()`. Every emitted item walks the full adapter state
  machine.
- Allocator overhead jumped 0.7% → 6.5% — `collect` reallocates as the
  Vec grows (the `flat_map` iterator has no usable `size_hint`), plus
  one Vec allocation per first-visited `TreeNode`.

### Absolute time accounting (step-mid)

Baseline 437 ms vs candidate 548 ms = +111 ms regression.

| Component | baseline ms | 007 ms | Δ ms |
|---|---:|---:|---:|
| `legal_moves` work | 230 | 224 | −6 (cache hits on revisits) |
| `simulate` body | 150 | 111 | **−39** (UCB loop skips legal-moves call) |
| `score_hand` (instant-win) | 35 | 33 | −2 |
| `FlatMap::next` + `Vec::from_iter` + memmove | 0 | **86** | **+86** |
| Allocator | 3 | 36 | **+33** |
| total accounted | 418 | 490 | +72 |

The cache **saved 47 ms** of real work but **paid 119 ms** of
collection / allocator overhead. The hypothesis was directionally
correct on the savings but mis-estimated the materialization cost by
~10×.

### Why game-mid is flat (+0.5%, p=0.61)

game-mid runs ~10 `best_move` calls per game, each constructing fresh
`Worker`s with fresh `tree` hashmaps. The cache only pays off on
**within-call** revisits; across calls there's nothing to amortize.
At 5,000 sims per call vs 20,000 for step-mid, fewer revisits per node
→ lower first-visit-to-revisit ratio → smaller cache win, smaller
collection penalty. They cancel.

### Lessons

1. **`legal_moves().collect()` is the wrong materialization
   strategy.** Iterator-style emission via `flat_map` of small
   `Option<...>` arrays composes well when CONSUMED inline (LLVM
   inlines and SROAs the adapter state) but composes terribly when
   COLLECTED.
2. The cache itself is the right architecture — the in-loop savings
   are exactly what we predicted (legal_moves work falls off, simulate
   tightens). The error is in the **producer** API: it should write
   directly into a caller-provided `Vec` instead of returning an
   iterator that gets collected.
3. **Follow-up to try**: change `legal_moves` to
   `fn legal_moves_into(&self, out: &mut Vec<BalatroMove>)` and have
   `TreeNode` own the `Vec` directly. First visit: `state.legal_moves_into(&mut node.moves)`. No `FlatMap::next` cost, no double-buffering, no extra allocator hit. The
   underlying optimization (skip `legal_moves` on revisits) stays the
   same. See proposed experiment 009.

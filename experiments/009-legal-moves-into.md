# 009 — legal-moves-into

**Status**: dropped (transposition rate too low; ceiling ~8%)
**Branch / worktree**: `exp/009-legal-moves-into` at `experiments/wt/009-legal-moves-into`
**Baseline**: `b63dc5d` — see `experiments/results/baseline-b63dc5d-*` for
S1/S2/E1 numbers and `experiments/PROFILE.md` for the hotspot snapshot.

## Hypothesis

The fix-up to 007. 007 proved the **cache architecture is correct**
(it cut `legal_moves` self-time by 11.8 pp and `simulate` self-time by
14.2 pp at step-mid). What killed 007 was the **materialization
strategy**: `state.legal_moves().collect::<Vec<_>>()` paid 13.7%
self-time in `FlatMap::next` and another 5+ pp in allocator
reallocation — combined ~119 ms of new cost against ~47 ms of cache
savings at step-mid.

This experiment changes the producer to a "push into caller-owned
buffer" API: `fn legal_moves_into(&self, out: &mut Vec<BalatroMove>)`.
`TreeNode` owns the `Vec` directly and reuses it across the lifetime
of the node. No `flat_map`, no `collect`, no Vec/iterator adapter
overhead. The in-loop savings 007 demonstrated should land with the
collection cost removed.

Predict: −15% to −25% on S2 step-mid / step-hard, smaller on
step-easy (where revisits are fewer), modest on game-mid (since
TreeNodes don't persist across `best_move` calls). E1 byte-identical
(algorithm unchanged). Falsified if `FlatMap::next` doesn't disappear
from the profile or if any scenario regresses.

## Motivation

`007-cache-legal-moves.md` absolute-time table for step-mid:

| Component | baseline ms | 007 ms |
|---|---:|---:|
| `legal_moves` work | 230 | 224 |
| `simulate` body | 150 | 111 |
| `FlatMap::next` + `Vec::from_iter` + memmove | 0 | 86 |
| Allocator | 3 | 36 |
| total | 437 | 548 |

The cache savings are 39 ms (simulate) + 6 ms (legal_moves) + 2 ms
(score_hand) ≈ 47 ms. The collection overhead is 86 + 33 = 119 ms.

Eliminate the 119 ms of collection overhead and the same architecture
should win.

## Approach

- `game.rs`:
  - Add `pub fn legal_moves_into(&self, out: &mut Vec<BalatroMove>)`.
    Same two-pass logic as today, but pass 2 pushes directly into the
    caller's `out` instead of returning an iterator. Caller is
    responsible for `out.clear()` first.
  - Keep `legal_moves()` returning an iterator for the two test
    callers — implemented as `let mut v = Vec::new();
    self.legal_moves_into(&mut v); v.into_iter()`. Slow, but only used
    in tests.
- `mcts.rs`:
  - `TreeNode` gains `moves: Vec<BalatroMove>`, initialized empty in
    `TreeNode::new()`. `is_empty()` is the "needs population"
    sentinel; we have an existing assert that any undecided state has
    at least one legal move, so a populated cache is never empty.
  - In `Worker::simulate`'s descent block, after `node.visits += 1`:
    ```rust
    if node.moves.is_empty() {
        state.legal_moves_into(&mut node.moves);
    }
    ```
    then iterate `for &m in &node.moves`.

Memory cost: each `TreeNode` owns a `Vec<BalatroMove>` (~24 B header
plus a heap allocation of ~50 × 16 B = ~800 B). At ~5 k nodes per
worker that's ~4 MB. Acceptable.

Rollback plan: `git worktree remove
experiments/wt/009-legal-moves-into && git branch -D
exp/009-legal-moves-into`.

## Results

Baseline JSONs in tables below are `baseline-b63dc5d-*`.

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1071 | 0.1223 | **+14.12%** | 1.26e-09 |
| step-mid  | 0.4373 | 0.4623 | **+5.73%** | 1.72e-09 |
| step-hard | 1.0896 | 1.1055 | +1.46% | 0.221 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4028 | 0.3803 | **−5.57%** ✓ | 0.00217 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

### Profile, step-mid self-time

| Frame | baseline | 007 | 009 | Notes |
|---|---:|---:|---:|---|
| `legal_moves` / `legal_moves_into` | 52.6% | 40.8% | 50.7% | back near baseline |
| `simulate` (body) | 34.4% | 20.2% | 23.0% | cache hits still help |
| `score_hand` | 8.1% | 6.1% | 6.9% | unchanged (006 territory) |
| `FlatMap::next` | 0% | **13.7%** | **0%** ✓ | producer API kills it |
| `Vec::from_iter` | 0% | 1.4% | 0% ✓ | |
| `_platform_memmove` | 0% | 1.3% | 1.1% | per-Vec growth on first visit |
| allocator total | 0.7% | 6.5% | ~6.5% | per-TreeNode-Vec heap pressure |
| `hashbrown::*` | 1.6% | 1.4% | 1.5% | flat |

## Verdict

**Dropped — but for a reason that reshapes the whole performance
backlog.** The producer-into-buffer API delivered exactly what was
predicted at the *implementation* level (`FlatMap::next` and
`Vec::from_iter` are gone from the profile), but the **wall-clock
savings ceiling is much lower than the profile snapshot suggested.**

### The discovery: the cache hit rate is 14.5%

Running with `--verbose` on the step-mid scenario:

```
[MCTS] Search complete: 20000 simulations in 0.47s (42543 sims/sec)
[MCTS] Tree stats: 118680 total nodes across 1 workers, 20115 transposition hits
[MCTS] Pruning stats: 0 hopeless branches skipped, 525 instant wins
```

- 118,680 unique tree nodes for 20,000 sims at ~6 levels deep ≈ 138,795 state visits total.
- Only 20,115 of those (**14.5%**) are revisits ("transposition hits");
  the other 85.5% are first visits that need to **populate** the cache.

The stochastic transition (deck draw on every `apply_move`) makes the
state space enormous. Most descents end up in a state the worker has
never seen. The cache only helps the 14.5% that revisit, so its
**maximum theoretical wall-clock saving is**:

```
14.5% × 52.6% (legal_moves self-time) ≈ 7.6% of total
```

That's the absolute ceiling, before subtracting the per-first-visit
overhead of populating the cache (a Vec heap alloc + ~6 geometric
growth memcpys per first-visited node × 118 k nodes).

### Why game-mid (S1) actually won (−5.57%, p=0.002)

game-mid runs a full game where hand sizes shrink as the deck is
consumed. Shorter hands → smaller branching factor → fewer unique
states per visit → higher transposition rate. The S1 scenario is
sampling from a different regime than S2.

### Why step-easy / step-mid still regress

Population overhead per first-visited TreeNode:
- One `Vec<BalatroMove>` heap allocation (~50–100 ns under M1's allocator)
- 5–6 `realloc + memmove` calls as the Vec grows from cap=0 to ~50 entries
- That's ~300–500 ns per node × 118 k nodes = ~50 ms extra on step-mid

Savings on revisits:
- ~2.3 µs/call × 20 k revisits = ~46 ms saved on step-mid

Net: the population overhead and the revisit savings roughly cancel,
and we're left with the cache-line cost of touching one more pointer
per visit. Hence +5.7% at step-mid.

### Lessons that reshape the perf backlog

1. **`PROFILE.md` mis-led the strategy.** Self-time of `legal_moves`
   was 52.6% but ~85% of that comes from first-visit work that the
   cache *cannot* eliminate. The 8% ceiling is much smaller than the
   53% the headline number implied.
2. **Step-easy → step-hard cost profile is misleading the other way.**
   They all show the same self-time breakdown only because the **per-
   visit cost** is similar; the underlying tree size (and hence the
   first/revisit ratio) varies a lot between scenarios.
3. **Stochastic transitions cap memoization-style wins to whatever
   fraction of visits actually revisit a known state.** This is the
   same structural lesson as MCTS-Solver (003): the chance node *is*
   the bottleneck.
4. **The real opportunities are now:**
   - **Make `legal_moves_into` itself cheaper** (~85% of its 53% self
     time is first-visit work that we'll always pay). LUT consolidation
     (P9/006) at the producer level, custom hand iterator (P8)
     replacing the 5-way `Chain<combinations<N>>`, or tighter
     dominance pre-filter (P12).
   - **Reduce the tree's first-visit rate** — open-loop / determinized
     MCTS (P? — new), which reuses the same `(state, action)` →
     `next_state` mapping across sims, drastically shrinking the tree
     and raising the transposition rate.

The cache architecture isn't wrong; it's just bounded. The path
forward goes through cutting first-visit cost, not amortizing
revisits.

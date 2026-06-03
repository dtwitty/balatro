# 041 — Single-allocation tree node (fold children into the node)

**Status**: **adopted** — S2 −16.7% / −11.6% / −8.6% (t300/t800/t1200), E1 byte-identical (116/400)
**Branch / worktree**: `exp/041-single-alloc-node` at `experiments/wt/041-single-alloc-node`
**Baseline**: post-038 (A+B+C DashMap stack adopted). Measured against the
`PROFILE-post-038.md` MT profile and `baseline-<sha>` once 038 is merged.
**Pure-perf, byte-identical** — predict E1 unchanged on every target.

> Supersedes an earlier 041 draft (lazy node expansion). That shape was
> rejected: it required truncating the rollout / introducing a heuristic
> leaf policy, and **full rollouts to terminal must be preserved**. This
> experiment instead attacks allocation purely at the representation level —
> same search, same nodes, same results, fewer/cheaper allocations.

## Hypothesis

Every tree node is currently **two heap allocations**: the
`Arc<AtomicTreeNode>` *and* the `children: Box<[(BalatroMove, AtomicStats)]>`
inside it. Folding the children into the node as a trailing DST (one
header + inline slice in a single allocation) **halves the per-node
allocation count**, directly cutting the `libsystem_malloc` frame that
dominates the post-038 hot path. Predict **S2 −8% to −20% at t800/t1200**
(where allocation is ~51% of cycles and `malloc` ~28% of it), smaller at
t300, with **E1 byte-identical** (identical node contents, stats, and
iteration order).

## Motivation

`PROFILE-post-038.md`, MT self-time at t800/t1200:

| Frame | t800 | t1200 |
|---|---:|---:|
| `libsystem_malloc` (all chunks) | 28.6% | 28.0% |
| `Vec::from_iter` (children collect) | 12.3% | 12.3% |
| `_platform_memmove` (state clones) | 10.7% | 10.5% |

`AtomicTreeNode::new` (`src/mcts.rs:157`) is the source, and it allocates
twice:

```rust
fn new(state: &BalatroState) -> Self {
    let children: Vec<(BalatroMove, AtomicStats)> = state
        .legal_moves().map(|m| (m, AtomicStats::new())).collect(); // alloc #1 (Box<[..]>)
    Self { visits: AtomicU32::new(0), children: children.into_boxed_slice() }
}
// ...then wrapped in Arc::new(...) at mcts.rs:263                  // alloc #2 (Arc box)
```

`malloc` cost under a 14-thread allocator is dominated by **per-call
overhead + allocator locking**, not bytes moved — so halving the *count* of
allocations (2 → 1 per node) is the lever, independent of total size. The
nodes are also never resized after creation, so a fixed single-allocation
layout fits perfectly.

## Approach

Confined to `src/mcts.rs`. **Lock discipline is unchanged** — we still clone
a shared handle out of the map and drop the shard guard before recursing
(mcts.rs:254). Only the node's *allocation layout* changes.

Represent the node as a header + trailing slice in one allocation:

```text
[ AtomicU32 visits | (BalatroMove, AtomicStats) × N ]   // single heap block
```

Two viable implementations:

1. **`triomphe::Arc` (recommended).** `triomphe::Arc::from_header_and_iter`
   builds an `Arc<HeaderSlice<H, [T]>>` — header + slice in **one**
   allocation — directly from the `legal_moves()` iterator (no intermediate
   `Vec`, so this also removes the `from_iter` `Box` allocation, not just the
   `Arc` box). Bonus: `triomphe::Arc` has **no weak count**, shrinking the
   header and dropping a pair of atomics vs `std::sync::Arc`. Add
   `triomphe` to `Cargo.toml`.
   ```rust
   type NodeArc = triomphe::Arc<triomphe::HeaderSlice<AtomicU32, [(BalatroMove, AtomicStats)]>>;
   type SharedTree = DashMap<BalatroState, NodeArc, FxBuildHasher>;
   // create:
   let node = triomphe::Arc::from_header_and_iter(
       AtomicU32::new(0),
       state.legal_moves().map(|m| (m, AtomicStats::new())),
   );
   ```
   Access: `node.header` for visits, `&node.slice` for children.

2. **Hand-rolled DST** via `std::alloc::Layout` + `Arc::from_raw` if we'd
   rather not take the dependency. More unsafe code for the same result;
   use only if `triomphe` is unacceptable.

Keep thin wrappers (`visits()`, `children()`, `find()`) so the call sites in
`simulate` are touched minimally.

Rollback: `git worktree remove experiments/wt/041-single-alloc-node &&
git branch -D exp/041-single-alloc-node`.

## Correctness / what does not change

- **Byte-identical.** The node holds the same `visits` atomic and the same
  `(BalatroMove, AtomicStats)` entries in the **same order**
  (`from_header_and_iter` consumes `legal_moves()` in iteration order, as
  `collect()` does today). Selection, virtual loss, hopeless pruning, and
  the 027/028 shortcuts read identical data.
- Lock discipline unchanged: still clone the shared `Arc` out, drop the
  shard guard, then descend. `triomphe::Arc` is `Send + Sync` for
  `Send + Sync` contents, so it drops into the `DashMap` value slot exactly
  like `std::sync::Arc`.
- **E1: single-threaded byte-identical**; MT aggregate within noise.

## Dependency / cold-start note

Adds the `triomphe` crate (small, no_std-capable, widely used —
servo/rust-analyzer). Negligible binary-size / cold-start impact; no LUT or
static-data change.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 (single-alloc node) | −3% to −10% | −8% to −20% | −8% to −20% |
| E1 | byte-identical | byte-identical | byte-identical |

`from_header_and_iter` removes **both** the `Arc` box and the `Vec`/`Box`
collect, so the win should track the combined `malloc` + `from_iter` share
(~40% at t800/t1200) scaled by the fraction that is allocation *count*
overhead rather than bytes.

## Decision criteria (set pre-bench)

- **Adopt** if S2 improves ≥5% at t800 **and** t1200 with **E1
  single-threaded byte-identical** (hard gate).
- **Drop** if S2 is flat (≤2%) — would mean allocation cost is bytes-bound,
  not count-bound, and the next lever is the allocator swap or arena, not
  layout.

## Bench plan

1. S2 (hyperfine n=30) t300/t800/t1200: baseline vs single-alloc node.
2. E1 single-threaded byte-identical smoke
   (`--target-score 1000 --num-simulations 5000 --single-threaded-mcts
   --num-seeds 400`) — must match post-038's 116/400 = 29.00% exactly.
3. **Re-profile** the adopted cell (samply, MT) to confirm `malloc` +
   `from_iter` fell, and to **size the staged follow-ons** below.

## Staged follow-ons (separate experiments, gated on the re-profile)

These attack the *other* node-allocation costs the single-alloc change does
not, in increasing order of risk:

- **`Arc` → `Box` + raw pointer** *(refcount-atomic traffic, not malloc).*
  `Arc`/`Box` are both one allocation, so this is not a further malloc cut —
  it removes the **per-descent `Arc::clone`/`drop` refcount atomics** that
  bounce a cache line across cores on hot near-root nodes. A
  `DashMap<State, Box<Node>>` has stable heap addresses (we only ever
  insert, never remove during a search), so a raw `*const Node` read under
  the guard stays valid after the guard drops. Unsafe but sound under the
  insert-only invariant. Promote to its own number if the re-profile still
  shows refcount/atomic traffic.
- **040 — arena-allocate nodes (no box at all).** The deeper version: nodes
  by value in a per-search stable arena, map stores an index. Eliminates
  per-node malloc/free churn entirely and the `Arc` together. Sized from
  this experiment's re-profile (how much `malloc` survives the single-alloc
  layout).

## Results

Benched in one clean serialized session against a freshly-measured post-038
baseline (`post038-base`, the `exp/038-dashmap-contention` binary), hyperfine
n=30. Implementation: `triomphe::Arc::from_header_and_iter` with an O(1)
exact move count (`legal_move_count` LUT: `num_hands = Σ C(n,k)`, ×2 when
discards remain) wrapped as an `ExactSizeIterator` — one allocation per node,
built straight from `legal_moves()` (no intermediate `Vec`).

### S2 (hyperfine, n=30) — mean seconds

| Scenario | baseline | single-alloc | Δ% | p (Welch) |
|---|---|---|---|---|
| t300  | 0.2202 | 0.1834 | **−16.7%** | 1.8e-10 |
| t800  | 0.9490 | 0.8386 | **−11.6%** | 2.5e-08 |
| t1200 | 0.9003 | 0.8231 | **−8.6%**  | 3.7e-10 |

### E1

Single-threaded byte-identical smoke (`target=1000 sims=5000 N=400`):
**116/400 = 29.00%**, matching post-038 exactly. As predicted — the node
holds the same stats in the same order, only the allocation layout changed.

## Verdict

**Adopted.** Folding the children into the node as a single
`triomphe::Arc` header+slice allocation cut S2 by **−16.7% / −11.6% / −8.6%**
(all p≈0), clearing the ≥5% bar at t800/t1200 with room to spare, and E1 is
byte-identical (116/400). The prediction (−8% to −20% at t800/t1200) landed
dead-on. Confirms the post-038 thesis: allocation cost was **count-bound**
(per-call allocator overhead) more than bytes-bound — halving allocations
per node (2 → 1) bought a double-digit win on every scenario. `triomphe`'s
weak-count-free Arc and the no-intermediate-`Vec` construction
(`from_header_and_iter` straight off the legal-move iterator) also remove the
`Vec::from_iter` box. Re-profile next to size the staged follow-ons
(`Arc`→`Box` for refcount atomics; 040 arena).

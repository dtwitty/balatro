# 040 — Arena-allocate the per-search tree (kill node teardown)

**Status**: proposed — not yet run
**Branch / worktree**: `exp/040-arena-nodes` at `experiments/wt/040-arena-nodes`
**Baseline**: post-043 master (`9e0b48c`+, = 038+041+043: single-allocation
`triomphe` node with cached instant-win). Measured against
`PROFILE-post-041-043.md` and a freshly-benched `baseline-<sha>`.
**Pure-perf, byte-identical** — predict E1 unchanged.

## Hypothesis

`PROFILE-post-041-043.md` shows that even after 041 halved the per-node
allocation *count*, the **allocation lifecycle is still ~50% of ST self-time
at t800/t1200** — and a newly-visible chunk is **node *teardown*
(`drop_slow`, up to 18.6% at t800)**: dropping the ~700K-node tree at the end
of every `best_move` is ~700K individual `free()`s. Allocating all nodes from
a **per-search arena** and freeing the whole arena in **O(1)** at search end
deletes that teardown frame outright and removes the per-node malloc from
construction. Predict **S2 −15% to −30% at t800/t1200**, plus a rise in
effective parallelism (per-thread arenas remove allocator-lock contention),
**E1 byte-identical**.

## Motivation

`PROFILE-post-041-043.md`, ST grouped self-time:

| Group | t300 | t800 | t1200 |
|---|---:|---:|---:|
| node construction (`from_header_and_iter`) | 22.3% | 27.7% | 30.9% |
| **node teardown (`drop_slow`)** | 3.9% | **18.6%** | 10.6% |
| direct `libsystem_malloc` | 5.3% | 7.5% | 8.0% |

The decisive enabling fact: **a tree node contains only POD** — `AtomicU32` /
`AtomicBool` (header) and `(BalatroMove, AtomicStats)` entries, all `Copy` /
trivially-droppable, **no nested heap**. So the only thing `drop_slow` is
doing is calling `free()` on each node's backing block; there are **no
destructors to run**. That is the textbook case for an arena: bump-allocate,
then release the backing chunks wholesale — zero per-node teardown.

## Approach

The tree is **built once and discarded once per `best_move()` call** — an
arena's ideal lifetime. Allocate nodes from a bump arena scoped to one
search; the `DashMap` stores a stable reference into it.

### Design — per-thread arenas (the efficiency-optimal form)

- Each rayon worker owns a `bumpalo::Bump` (single-threaded bump allocator,
  no internal locking). `new_node` allocates the node's header+slice in the
  worker's `Bump` via `alloc_layout`/`alloc_slice_fill_iter` → **no malloc,
  no allocator lock** on the hot create path.
- The `DashMap` value becomes a `*const Node` (wrapped `Send + Sync`) instead
  of `triomphe::Arc<Node>`. Nodes have **stable addresses** for the whole
  search (the arena only grows, never frees mid-search), so a raw pointer
  read under the shard guard stays valid after the guard drops — the same
  release-lock-before-descend discipline as today, now **without the
  per-descent `Arc::clone`/`drop` refcount atomics**.
- A node created in worker A's arena and inserted into the shared map is read
  by worker B through the raw pointer (atomic stats loads). Sound because
  every worker's `Bump` outlives the map: arenas are owned by the search
  driver and dropped only after all workers join and the map is gone.
- **Teardown** = drop the handful of `Bump`s → frees a few large chunks. No
  per-node `free()`. `drop_slow` → ~0.

Concurrency note: the shared map still synchronizes inserts (DashMap shards,
post-038). The arena change removes *allocator* contention, not map
contention — complementary to 038.

### Fallback — single shared atomic-bump arena

If per-thread arenas complicate the rayon plumbing, a single arena with a
lock-free atomic-offset bump (`fetch_add` on the cursor per node) still kills
teardown and per-node malloc, at the cost of one shared atomic per node
creation (far cheaper than today's malloc). Adopt per-thread if it lands
cleanly; fall back to shared-atomic if not.

### What does not change

- Transposition keying, 256-shard map (038), virtual loss, hopeless pruning,
  027/028 shortcuts, 043's cached flag, the node's header+slice layout.
- Full rollouts to terminal. Selection, results, E1.

Rollback: `git worktree remove experiments/wt/040-arena-nodes &&
git branch -D exp/040-arena-nodes`.

## Correctness / risk

- **Unsafe but scoped.** Raw `*const Node` into an arena replaces `Arc`.
  Soundness rests on one invariant: **no node is freed during a search**
  (arenas only grow; freed wholesale after the search). The map is dropped
  before the arenas. No node outlives its arena.
- `Send + Sync` wrapper around the raw pointer is sound because the pointee is
  all atomics (shared mutation already synchronized) and immutable in
  structure.
- **Byte-identical**: same nodes, same stats, same order — only *where* nodes
  live and *how* they're freed changes. Single-threaded E1 must stay
  116/400.
- Risk if per-thread arenas are awkward with rayon's work-stealing (a task
  may run on any worker): handle by binding arena to the worker via
  `rayon::current_thread_index()` or thread-local, or use the shared-atomic
  fallback.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 | −5% to −12% | −15% to −30% | −12% to −25% |
| Effective parallelism (user/wall) | up | up | up |
| E1 | byte-identical | byte-identical | byte-identical |

t800/t1200 carry the win (teardown is biggest there); t300's teardown is only
~4% so it gains less. The parallelism gain is the *efficiency* half — measure
the user/wall ratio (post-038 was ~3.7× of 14 cores) and peak RSS.

## Decision criteria (set pre-bench)

- **Adopt** if S2 improves ≥10% at t800 **and** t1200 with E1 byte-identical.
- **Adopt the shared-atomic fallback** if per-thread arenas don't land but the
  fallback still clears the bar.
- **Drop** if teardown doesn't fall in the re-profile (would mean `drop_slow`
  was misattributed and the cost is elsewhere).

## Bench plan

1. S2 (hyperfine n=30) t300/t800/t1200 vs fresh post-043 baseline, plus the
   **user/wall ratio** and **peak RSS** (the efficiency metrics).
2. E1 single-threaded byte-identical smoke (must match 116/400).
3. **MT re-profile** to confirm `drop_slow` collapsed and to size the last
   construction residue (the irreducible enumerate+init compute).

## Follow-on

- **`BalatroMove` → `u64` compaction** (separate experiment): with the arena
  in place, the remaining construction cost is enumerate + init + the bump
  itself; shrinking the child entry 24 B → 16 B cuts the bump size, the fill
  writes, and peak RSS. Stacks cleanly.

## Results

_(to be filled after running)_

| Scenario | baseline | arena | Δ% | user/wall (base→arena) | peak RSS |
|---|---|---|---|---|---|
| t300  | | | | | |
| t800  | | | | | |
| t1200 | | | | | |

## Verdict

_(to be filled after running)_

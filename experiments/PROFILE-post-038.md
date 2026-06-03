# MT Profile, Post-038 (cheap DashMap contention reduction)

Re-profile after adopting the 038 A+B+C stack (read fast path + FxHash +
256 shards / presized capacity). Purpose: confirm the 27–41% sync overhead
flagged in `PROFILE-post-037.md` actually fell, and re-aim the heavy
follow-on experiments (039/040/041) at whatever now dominates.

**Method.** samply self-time, 4 kHz, 10 iterations, M4 Pro, production
budget (`--num-simulations 200000`), **multi-threaded** (rayon default = 14).
`simulate` is *not* `#[inline(never)]`-split here — this is a round-1
top-frame profile to read the contention/allocation split, not the compute
decomposition (which 038 left byte-identical; the post-037 ST breakdown
still holds). Binaries: `experiments/wt/038-dashmap-contention/target/profiling`.

Raw: `experiments/results/profile-038-abc-{t300,t800,t1200}.json.gz`
(gitignored). Summarize with `samply_top.py`.

---

## Headline: 038 crushed the contention; allocation is the new wall

Grouped self-time, MT, post-038 vs post-037:

| Group | t300 | t800 | t1200 |
|---|---:|---:|---:|
| **Sync overhead** (swtch_pri + cvwait + ulock + semaphore) | **12.2%** | **13.1%** | **14.1%** |
| — *was, post-037* | *~41%* | *~31%* | *~27%* |
| **Allocation + copy** (malloc + `from_iter` + memmove) | **27.4%** | **51.6%** | **50.8%** |
| — of which `libsystem_malloc` | 13.4% | 28.6% | 28.0% |
| — of which `Vec::from_iter` (node children) | 7.4% | 12.3% | 12.3% |
| — of which `_platform_memmove` (state clones) | 6.6% | 10.7% | 10.5% |
| **`simulate`** (UCB + hopeless + instant-win, all inlined) | 40.5% | 20.5% | 20.3% |
| `score_hand` (028 instant-win scan, last-hand) | 9.0% | 4.8% | 4.5% |
| `DashMap::_get` (hash/probe; no lock slow paths visible) | 2.6% | 1.0% | 0.9% |

Top individual frames confirm it: `swtch_pri` fell 29.3% → 7.6% (t300),
18.0% → 9.0% (t800); `__psynch_cvwait` fell 11.0% → 3.6% (t300),
11.7% → 3.3% (t800). The DashMap lock slow paths that the post-037 profile
grouped into "sync" have **disappeared from the top 60 frames** — only the
bare `_get` hash/probe remains, at ~1–2.6%. The read fast path (A) and
256 shards (C) did exactly what they were predicted to.

So the contention lever is **spent** for now. What 038 left untouched is now
exposed as the dominant cost.

---

## What dominates each regime now

### t800 / t1200 — ALLOCATION-bound (~51% of cycles)

Half of all self-time is `malloc` (~28%) + `Vec::from_iter` (~12%) +
`memmove` (~11%). This is node creation: every cache-miss
`AtomicTreeNode::new` enumerates `legal_moves()` and heap-allocates a
`Box<[(BalatroMove, AtomicStats)]>`, plus the `state.clone()` into the
DashMap key and `apply_move`'s child-state copies. `simulate` compute
(UCB/hopeless/instant-win) is only ~20%; sync is only ~13%.

### t300 — COMPUTE / instant-win-bound

`simulate` 40.5% + `score_hand` 9.0% ≈ half the cycles are the UCB selection
surface and the 028 instant-win scan (every descent re-scans all ~200–400
children for a winning play in this one-play/discard-bound tree).
Allocation is ~27%, sync only ~12%.

---

## Re-aimed recommendations (supersedes the post-037 ranking)

**Constraint set by the user:** full rollouts to terminal must be preserved.
That rules out lazy/expansion-threshold node creation (it needs a truncated
or heuristic leaf). So allocation is attacked purely at the **representation
level** — byte-identical, same search, fewer/cheaper allocations — not by
deleting nodes.

1. **041 — single-allocation node (fold children into the node) *(#1)*.**
   Each node is currently **two** allocations (`Arc` box + children `Box<[..]>`).
   A header+slice DST (e.g. `triomphe::Arc::from_header_and_iter`) makes it
   **one**, halving the allocation *count* that drives the ~28% `malloc` +
   ~12% `from_iter`. Byte-identical. Highest leverage that respects full
   rollouts.
2. **042 — fuse UCB + hopeless into one per-child pass** (+ delete the
   redundant post-loop `node.find` O(n) scan). Attacks `simulate`'s ~20%
   selection surface (~40% at t300). Byte-identical, low risk — bank it
   independently. Also moots the binary-search/`Ord` idea (it removes the
   only hot `find`).
3. **043 — cheaper 028 instant-win scan, Variant A: cache the result on the
   node.** The scan runs every descent over all children; "has a winning
   play" is a pure function of the node's state → compute once at creation,
   read a bool on revisits. Byte-identical; dominates on revisit-heavy hot
   nodes; folds into 041's header rebuild. (Variant B, Play-prefix grouping
   via `BalatroMove: Ord`, is *not* byte-identical — it reorders selection —
   so it's a fallback needing E1 re-validation.)
4. **Staged allocation follow-ons, gated on the post-041 re-profile:**
   `Arc → Box` + raw pointer (removes per-descent refcount *atomics*, not
   malloc; same alloc count), then **040 — arena-allocate nodes** (no box at
   all; eliminates per-node malloc/free churn). Sized from whatever `malloc`
   survives 041.
5. **Allocator swap (mimalloc / jemalloc)** — orthogonal, near-free
   `#[global_allocator]` test; macOS `libsystem_malloc` is the frame eating
   ~28% and is weak under 14-thread churn. Cheap to try alongside 041; could
   capture a chunk of `malloc` with zero structural risk.

### Demoted / dead

- **039 — lock-free-read map (papaya / scc): demoted hard.** Total sync is
  now ~12–14%, and DashMap's own lock slow paths no longer even appear —
  most residual park churn is rayon's, not the map's. A map swap would
  chase <13% with structural risk. Park it unless a future profile shows
  read-lock contention returning.
- **R3 (Gosper division → shift): dead.** Already tested and dropped as
  experiment 031 (LLVM emits the shift). The post-037 profile's "free #1"
  was stale.
- **P3 (subtree reuse): won't do** — not a "pure" perf change (moves E1,
  invisible to S2). Permanently struck from the backlog.

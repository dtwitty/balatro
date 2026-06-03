# 040 — Arena-allocate the per-search tree (kill node teardown)

**Status**: **adopted** — S2 (single-threaded, load-robust) −7.1% / −17.5% /
−16.8% (t300/t800/t1200); MT 2.4–2.6× under load with −69% System time;
peak RSS −20%; E1 byte-identical (116/400). No `unsafe`.
**Branch / worktree**: `exp/040-arena-nodes` at `experiments/wt/040-arena-nodes` (commit `1c879f3`)
**Baseline**: post-043 master (`9e0b48c`+, = 038+041+043: single-allocation
`triomphe` node with cached instant-win). Measured against
`PROFILE-post-041-043.md` and a freshly-benched `baseline-<sha>`.
**Pure-perf, byte-identical** — predict E1 unchanged. Implemented with **no
`unsafe`**, via `bumpalo-herd` (see Approach).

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
arena's ideal lifetime. Allocate every node from a **`bumpalo-herd` `Herd`**
scoped to one search; the `DashMap` stores a **safe borrowed reference**
(`&'herd Node`) into it. No `triomphe::Arc`, no refcount atomics, **no
`unsafe`** — the herd's lifetime, not raw pointers, is what keeps the
references valid. Dependency: `bumpalo-herd = "0.1"` (pulls `bumpalo`).

### Why `bumpalo-herd` (concurrency + safety)

A plain per-thread `bumpalo::Bump` forces us to (a) hand-plumb one `Bump` per
rayon worker (awkward under work-stealing) and (b) store raw `*const Node`
behind an `unsafe impl Send + Sync`, because a `Bump` allocation borrows
*that* `Bump`. `bumpalo-herd` eliminates both problems:

- A `Herd` is a thread-safe **pool of `Bump`s**. A worker calls `herd.get()`
  to borrow a `Member`, which owns one `Bump` pulled from the pool (created on
  demand, returned to the pool when the `Member` drops). So every thread
  bump-allocates into its own `Bump` with **no lock on the alloc fast path and
  no cross-thread allocator contention** — and without `current_thread_index()`
  or thread-local plumbing.
- **`get()` is not free — call it once per worker, not per node.** `get()`
  locks the herd's internal pool to check a `Bump` in/out, so it must be
  **amortized over all of that worker's simulations**, exactly as the crate's
  own examples do (`rayon`'s `map_init(|| herd.get(), |bump, i| …)`, or one
  `herd.get()` per `s.spawn`). For our MCTS that means grabbing the `Member`
  **once at the top of each worker** and threading `&member` into every
  `new_node` it does — never `herd.get()` inside the per-node create path.
- Crucially, a `Member`'s allocators return references with the **herd's**
  lifetime, not the member's: `member.alloc(node) -> &'herd mut Node`. That is
  the property that makes the shared map **safe**: a node allocated on worker
  A lives as long as the `Herd`, so worker B can hold a compiler-checked
  `&'herd Node` to it — no raw pointers, no `unsafe`.

### Design (safe, no `unsafe`)

- The node loses its `triomphe` `HeaderSlice` and becomes a plain struct whose
  children live in the same arena:

  ```rust
  struct Node<'h> {
      visits: AtomicU32,
      has_instant_win: AtomicBool,                 // 043's cached flag
      children: &'h [(BalatroMove, AtomicStats)],  // bump-allocated slice
  }
  ```

- `new_node` takes the worker's `Member<'h>` and does two bump allocations
  (both free, both freed wholesale):

  ```rust
  fn new_node<'h>(m: &Member<'h>, state: &State) -> &'h Node<'h> {
      let children = m.alloc_slice_fill_iter(ExactMoves::new(state)); // &'h mut [..]
      m.alloc(Node {                                                  // &'h mut Node
          visits: AtomicU32::new(0),
          has_instant_win: AtomicBool::new(state.instant_win()),
          children,
      })
  }
  ```

  `alloc_slice_fill_iter` needs an `ExactSizeIterator` — the existing
  `ExactMoves` wrapper + `legal_move_count()` LUT already satisfy that (the
  same machinery 041 built for `triomphe::from_header_and_iter`).

- The map becomes `DashMap<u64, &'h Node<'h>>`. A read under the shard guard
  copies out the `&'h Node` (a trivial pointer copy, **no `Arc::clone`**) and
  stays valid after the guard drops — the same release-lock-before-descend
  discipline as today, now with **zero per-descent refcount atomics**.

- **Lifetime threading.** `best_move` owns the `Herd`, declared *before* the
  map so the map (which borrows `'herd`) drops first:

  ```rust
  let herd = Herd::new();
  let tree: DashMap<u64, &Node> = DashMap::new();   // borrows &herd
  // ONE Member per worker (map_init's init runs once per rayon thread),
  // reused across every simulation that thread runs:
  (0..n_sims).into_par_iter().for_each_init(
      || herd.get(),                                // once per worker
      |member, _| simulate(member, &tree, …),       // new_node(member, …) inside
  );
  // pick best child, return; `tree` drops, then `herd` frees every Bump
  ```

  `&herd` is `Send` (`Herd: Sync`), so it threads through the rayon closures
  unchanged. `&'h Node` is `Send + Sync` **for free** because `Node` is all
  atomics — no `unsafe impl` (unlike the raw-pointer design).

- **Teardown** = drop the `Herd` → frees a handful of large `Bump` chunks in
  O(1). No per-node `free()`; `drop_slow` → ~0.

Concurrency note: the shared map still synchronizes inserts (DashMap shards,
post-038). The herd removes *allocator* contention, not map contention —
complementary to 038.

### What does not change

- Transposition keying, 256-shard map (038), virtual loss, hopeless pruning,
  027/028 shortcuts, 043's cached flag, full rollouts to terminal, selection,
  results, E1.
- The node's *logical* contents (header fields + child entries) are identical;
  only their storage (arena vs `triomphe` single block) and freeing (wholesale
  vs per-node) change. 041's single-allocation locality micro-win is traded
  for the arena's wholesale-free + contiguous packing — net positive given
  teardown is up to 18.6% (t800).

Rollback: `git worktree remove experiments/wt/040-arena-nodes &&
git branch -D exp/040-arena-nodes`.

## Correctness / risk

- **No `unsafe`.** Soundness is compiler-checked: `bumpalo-herd` hands out
  `&'herd` references, the `Herd` outlives the map (drop order: herd declared
  first → dropped last), and `Node` being all-atomics makes `&Node`
  `Send + Sync` automatically. No raw pointer and no `unsafe impl` anywhere in
  the change.
- The real cost is **plumbing the `'h` lifetime** through the search
  signature (the `DashMap` type, the worker closures, any helper that takes a
  node). Mechanical but it touches several signatures — the main
  implementation risk is churn, not soundness.
- **Byte-identical**: same nodes, same stats, same visit order — only *where*
  nodes live and *how* they're freed changes. Single-threaded E1 must stay
  **116/400**.
- If the `'herd` lifetime plumbing proves too invasive to land cleanly, the
  safe fallback is **044 (allocator swap)** — it attacks the same
  `malloc`/`free` frames with a one-line change and zero structural churn.
  (The earlier unsafe shared-atomic-bump fallback is dropped: it would require
  `unsafe`, which this experiment now forbids.)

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
- **Fall back to 044 (allocator swap)** if the `'herd` lifetime plumbing
  proves too invasive to land — it is unconditionally safe and hits the same
  `malloc`/`free` frames.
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

Implemented exactly as designed (`exp/040-arena-nodes`, commit `1c879f3`): a
`bumpalo-herd::Herd`, one `Member` per worker, `DashMap<.., &'h Node>`,
node = `{visits, has_instant_win, children: &'h [..]}`. **No `unsafe`,
compiled first try, no warnings, 119 lib tests pass.**

**Machine caveat.** The bench ran on the active workstation (IntelliJ/Teams/
Chrome holding load ~5); it would not go idle. Under that load **MT timing is
distorted — MT was *slower* than ST for the baseline** (the 14-thread search
starves). So the **single-threaded S2 is the load-robust primary**, and MT is
reported as the *interleaved ratio* (all three binaries measured back-to-back
in one `hyperfine` call, so the relative comparison is fair even though the
absolute MT wall is load-inflated). hyperfine n=15, warmup 2.

### S2 single-threaded (load-robust — primary)

| Scenario | baseline | 040 arena | Δ% |
|---|---:|---:|---:|
| t300  | 624.5 ± 35.2 ms | 580.1 ± 80.6 ms | **−7.1%** |
| t800  | 2.412 ± 0.130 s | 1.989 ± 0.042 s | **−17.5%** |
| t1200 | 2.361 ± 0.076 s | 1.964 ± 0.042 s | **−16.8%** |

Clears the **≥10% at t800 and t1200** adopt bar outright. Note 040's σ is
~2% vs the baseline's 3–13% — the arena is *also* steadier (no allocator-lock
jitter). t300 gains least (~7%), as predicted (its teardown was only ~4%).

### S2 multi-threaded (interleaved ratio — load-distorted absolute)

| Scenario | baseline | 040 arena | speedup | Δ% |
|---|---:|---:|---:|---:|
| t300  | 171.2 ± 12.6 ms | 120.4 ± 5.0 ms | 1.42× | −29.7% |
| t800  | 836.5 ± 43.3 ms | 348.3 ± 8.8 ms | 2.40× | −58.4% |
| t1200 | 877.3 ± 146.5 ms | 338.4 ± 6.2 ms | 2.59× | −61.4% |

The MT win is far larger than ST because the arena also removes **allocator-
lock contention** — each worker bump-allocates in its own `Member`, so 14
threads no longer serialize on the global `malloc`/`free`. Part of the 2.4–
2.6× is load amplification (idle baseline MT would be faster, narrowing the
gap), but the structural cause is confirmed independently by **System time**:

| MT System time | baseline | 040 arena | Δ |
|---|---:|---:|---:|
| t800  | 2748 ms | 840 ms | **−69%** |
| t1200 | 2793 ms | 854 ms | **−69%** |

Baseline spent as much time in the *kernel* (malloc syscalls, page faults,
lock waits) as in userspace; the arena collapses that. This is the
`drop_slow` teardown + per-node `malloc` disappearing, exactly as hypothesized.

### Efficiency — peak RSS (t1200, single call)

| | baseline | 040 arena | Δ |
|---|---:|---:|---:|
| Max resident set | 9.26 GB | 7.39 GB | **−20.3%** |

Contiguous bump packing + no per-allocation malloc header/fragmentation.

### Correctness

E1 single-threaded byte-identical smoke (`target=1000 sims=5000 N=400`):
**116/400 = 29.00%**, matching baseline exactly. The arena changes only
*where* nodes live and *how* they are freed, never the search.

## Verdict

**Adopted.** The clean single-threaded S2 (**−17.5% t800, −16.8% t1200**)
clears the pre-registered ≥10% bar on its own, with E1 byte-identical
(116/400) and lower variance. The multi-threaded picture is even stronger —
a **2.4–2.6× wall-clock speedup** and a **−69% System-time** collapse from
killing allocator-lock contention, plus a **−20% peak-RSS** efficiency win —
though the exact idle MT multiple is bracketed by the ST −17% (lower) and the
loaded-MT −58% (upper) and wants a clean idle re-bench to pin down. The
teardown frame (`drop_slow`, up to 18.6% of ST self-time at t800) and the
per-node `malloc` are gone, freed wholesale in O(1) when the `Herd` drops.
Achieved with **zero `unsafe`** via `bumpalo-herd`'s herd-lifetime
allocations. This is the biggest single per-call win since 037.

Supersedes **044 (allocator swap)**: with the arena removing essentially all
node `malloc`/`free` traffic, a faster global allocator has almost nothing
left to accelerate.

Follow-on still open: a clean **idle MT re-bench** to pin the exact MT
multiple, an **MT re-profile** to confirm `drop_slow` → ~0, and
**`BalatroMove` → `u64`** compaction (smaller child entry → smaller bump,
fewer fill writes, less RSS — stacks cleanly).

# Recursive Profile, Post-037 (tree-parallel MCTS)

First recursive `#[inline(never)]` decomposition since the post-037
tree-parallel rewrite. The prior profile (`PROFILE-post-030.md`) measured
the root-parallel `Worker::simulate`; that hot path no longer exists. This
re-runs the decomposition against the shared-`DashMap` / virtual-loss
`simulate` to (a) confirm whether DashMap shard contention is the parallel
bottleneck the BASELINE flagged, and (b) get a clean compute breakdown.

All numbers are **samply self-time, 4 kHz, 10 iterations** per scenario, on
the M4 Pro, at the production budget (`--num-simulations 200000`). Scenarios
are the canonical `t300` / `t800` / `t1200` from `scenarios.sh`.

**Two measurement modes:**
- **MT** = multi-threaded (rayon default = 14 threads) — the production
  strategy. Self-time is summed across all worker threads.
- **ST** = single-threaded (`--single-threaded`) — isolates the *compute*
  decomposition without synchronization noise. This is where the recursive
  block split is legible.

> Inflation caveat (same as post-030): `#[inline(never)]` on inner-loop
> functions inflates their share by ~call overhead per invocation.
> Production inlines all of these. Relative ordering is correct for
> prioritization; absolute percentages are biased upward for marked frames.
> **All markers were reverted after measurement** — `mcts.rs` /
> `low_level.rs` are unchanged from the post-037 working tree.

---

## Headline: in production (MT), a third of all cycles are synchronization

Round-1 MT decomposition (top self-time frames):

| Frame | t300 | t800 | t1200 |
|---|---:|---:|---:|
| `swtch_pri` (kernel thread-switch) | 29.3% | 18.0% | 15.7% |
| `__psynch_cvwait` (lock / condvar wait) | 11.0% | 11.7% | 10.5% |
| `libsystem_malloc` (all chunks) | ~7% | ~18% | ~17% |
| `Vec::from_iter` (node creation) | 5.3% | 9.3% | 10.1% |
| `_platform_memmove` (state clones) | 4.7% | 9.1% | 9.1% |
| `sim_ucb_select` (UCB + hopeless loop) | 13.0% | 10.2% | 11.5% |
| `sim_instant_win` | 8.7% | 4.5% | 4.9% |
| `score_hand` | 6.6% | 4.2% | 4.1% |
| `DashMap::_entry` + lock slow paths | ~1.6% | ~0.9% | ~1.0% |

**Synchronization overhead** (`swtch_pri` + `__psynch_cvwait` +
`__psynch_cvsignal` + `__ulock_wait` + DashMap lock slow paths):

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| Sync overhead | **~41%** | **~31%** | **~27%** |

This is the direct profile-level confirmation of the BASELINE's
parallel-efficiency note (effective thread utilization was only ~3.2–5.4×
on 14 cores). The cost is **not** primarily in `DashMap::_entry` itself
(~1%) — it's in the **park/unpark churn** (`swtch_pri` + `cvwait`) that the
DashMap shard `RwLock`s and rayon generate under contention. t300 is worst
(41%): one play / three discards means a small, hot transposition tree that
every thread hammers the same shards on. Allocation (malloc + `from_iter`)
adds another ~25–28% at t800/t1200, and `memmove` (state clones into
`tree.entry(state.clone())` + `apply_move`) another ~9%.

So in production, well under half the cycles are MCTS arithmetic. The rest
is contention, allocation, and copying.

---

## Clean compute breakdown (ST), fully decomposed

Round-2 ST decomposition — `simulate` split into `#[inline(never)]` blocks,
and the two biggest blocks recursively split (UCB loop → `ucb_score` /
`is_hopeless_atomic`; node creation → `HandsIterator::next` / `to_cardset`):

| Frame | t300 | t800 | t1200 | Concern |
|---|---:|---:|---:|---|
| `sim_ucb_select` shell (loop + atomic loads) | 13.2% | 12.0% | 12.5% | Selection |
| `is_hopeless_atomic` (Wilson-UB sqrt) | 9.0% | 12.0% | 11.8% | Selection |
| `ucb_score` (avg + sqrt bonus) | 6.7% | 6.6% | 6.7% | Selection |
| `sim_instant_win` shell (028 scan) | 18.1% | 8.5% | 8.4% | Instant-win |
| `score_hand` | 13.5% | 6.5% | 6.4% | Instant-win / last-hand |
| `Vec::from_iter` (collect + AtomicStats::new + alloc) | 5.3% | 8.0% | 8.0% | Node creation |
| `HandsIterator::to_cardset` | 4.2% | 7.0% | 6.8% | Node creation |
| `HandsIterator::next` (Gosper shell) | 3.2% | 5.3% | 5.2% | Node creation |
| `libsystem_malloc` (all chunks) | ~7% | ~11% | ~10% | Node creation / clones |
| `_platform_memmove` (state clones) | 6.0% | 8.2% | 8.4% | State copy |
| `DashMap::_entry` + hasher | ~2.8% | ~1.6% | ~1.7% | Tree lookup |
| `simulate` shell | 2.4% | 0.9% | 0.9% | — |

### Grouped by concern (ST, t800 — the production-representative case)

| Concern | Share | What it is |
|---|---:|---|
| **Selection surface** (`sim_ucb_select` + `is_hopeless` + `ucb_score`) | **~30.6%** | Per-child UCB1 + Wilson-UB hopeless prune. Two independent `sqrt`s per child. |
| **Node creation** (`from_iter` + `to_cardset` + `next` + most malloc) | **~30%** | Every new state allocates a `Box<[(BalatroMove, AtomicStats)]>` by enumerating `legal_moves()`. |
| **Instant-win scan** (`sim_instant_win` + `score_hand`) | **~15%** | 028's size-gated winning-play check over all children each descent. |
| **State clones** (`memmove`) | **~8%** | `state.clone()` into the DashMap key + `apply_move` building child states. |
| **Tree lookup** (`DashMap::_entry` + hasher) | **~1.6%** | Shard hash + probe. Cheap when uncontended (cf. MT). |

The two dominant concerns — **selection (~31%)** and **node
creation/allocation (~30%)** — are co-equal. t300 is the exception: with
one play and a large discard-bound tree, the **instant-win scan dominates
at ~32%** (`sim_instant_win` 18% + `score_hand` 14%), because every descent
re-scans all ~200–400 children for a winning play.

---

## Key sub-findings from the recursive split

### 1. `is_hopeless_atomic` is as expensive as the entire UCB loop body

Splitting `sim_ucb_select` (24.8% in round 1) revealed it's roughly thirds:
loop shell + atomic loads (12%), `is_hopeless_atomic` (12%), `ucb_score`
(6.6%). The hopeless check costs **as much as the UCB math plus the loop
shell**, and it does its own `sqrt` on a Wilson interval — entirely
separate from `ucb_score`'s `sqrt`. Both run for every child every descent.
This is the strongest case yet for **fusing UCB + hopeless** (old Q4): they
read the same `(visits, wins)` atomic pair and could share one snapshot and
combine the math, halving the per-child sqrt/divide count.

### 2. Node creation is ~30% and it's pure overhead per *new* state

`AtomicTreeNode::new` enumerates `legal_moves()` (= `HandsIterator`,
~12–13% across `to_cardset` + `next`) and collects into a heap `Box<[...]>`
(`from_iter` + malloc, ~16–19%). This fires on every cache miss
(`Vacant` entry). The iterator cost is the same Gosper-walk surface
post-030 chased on the old hot path — and it **still contains the 64-bit
division** post-030's Q1 proposed eliminating:

```rust
// low_level.rs HandsIterator::next — STILL PRESENT post-037
let ones = (ones >> 2) / smallest;   // smallest is always a power of two
```

`smallest = combination & -combination` is always a single bit, so this
`udiv` (~7–22 cycles on M4) can be `ones >> (2 + smallest.trailing_zeros())`
(1 cycle). **Q1 was never adopted** — it's still a free, byte-identical win,
now sitting inside the node-creation path at ~12% of ST self-time.

### 3. DashMap entry is cheap uncontended, expensive contended

`DashMap::_entry` is only ~1.6% of ST self-time, but under MT the
park/unpark churn around its shard locks (`swtch_pri` + `cvwait`) balloons
to ~27–41%. The bottleneck is **lock contention on hot shards**, not the
hash/probe work itself. t300's tiny hot tree is the pathological case.

---

## Proposals (ranked by leverage on the post-037 hot path)

### R1 — Reduce shard contention / park churn  *(HIGH, parallel scaling)*
The 27–41% sync overhead is the single biggest lever and the reason the
machine sits at ~3–5× on 14 cores. Options, cheapest first:
- Raise DashMap shard count well above the default (more shards → less
  collision on hot states). One-line `DashMap::with_capacity_and_shard_amount`.
- Replace the shard `RwLock` park behavior with a spin-then-yield, or move
  to a sharded lock-free map for the `(state → node)` index.
- Batch virtual-loss/backprop atomics to cut cross-core traffic on hot nodes.
Expected: the only change that improves *throughput per core*; everything
below only helps single-thread cost.

### R2 — Fuse UCB + hopeless into one per-child pass  *(MEDIUM, ~10–15% ST)*
`is_hopeless_atomic` (12%) + `ucb_score` (6.6%) both `sqrt` the same
`(visits, wins)`. Combine into one function returning `(score, hopeless)`
from a single snapshot. Halves sqrt/divide count in the selection loop.
Byte-identical to E1.

### R3 — Kill the 64-bit division in the Gosper step  *(MEDIUM, simple, ~3–6%)*
`(ones >> 2) / smallest` → `ones >> (2 + smallest.trailing_zeros())` in
both `HandsIterator::next` and `CombinationIterator::next`. Post-030's Q1,
never adopted; now ~12% of ST self-time lives in this iterator. 1-line,
byte-identical. Lowest-risk item available.

### R4 — Shrink / pool node allocation  *(MEDIUM, ~15% ST)*
Every `Vacant` node heap-allocates a `Box<[(BalatroMove, AtomicStats)]>`.
Consider a slab/arena for node children, or storing `BalatroMove` more
compactly so the slice is smaller (less malloc + less memmove). Pairs with
R1 since fewer/cheaper allocations also reduce allocator lock traffic.

### R5 — Cheaper instant-win scan at t300-like states  *(LOW–MEDIUM, scenario)*
At one-play / discard-bound states `sim_instant_win` re-scans all children
every descent (~32% of t300). Cache the "has a winning play" result on the
node, or precompute it at node creation. Helps the t300 regime specifically.

## Recommended order
1. **R3** (1-line shift) — free, do it without ceremony.
2. **R1** (shard count first, then lock strategy) — the only throughput lever.
3. **R2** (fuse selection math) — clean single-thread win.
4. **R4** / **R5** — background-tier.

E1 stays byte-identical for R2, R3. R1/R4 may reorder atomic interleaving
(aggregate rate unchanged; per-seed determinism already lost under MT).

---

## Raw data
`experiments/results/profile-round{1,2}{,st}-{t300,t800,t1200}.json.gz`
(gitignored). Round 1 = `simulate` block split; round 2 = selection loop and
node-creation iterator additionally split. MT files omit the `st` suffix.
Summarize with `experiments/scripts/samply_top.py <file>`.

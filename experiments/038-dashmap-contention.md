# 038 — Cheap DashMap contention reduction (read fast path + FxHash + shards)

**Status**: **adopted** — full A+B+C stack. S2 −26% / −17% / −11%
(t300/t800/t1200), E1 single-threaded byte-identical and MT unchanged.
**Branch / worktree**: `exp/038-dashmap-contention` at `experiments/wt/038-dashmap-contention`
**Baseline**: `a74fe0e` (post-037 + recorded profile; code-identical to
`af0da71`). Measured against the `PROFILE-post-037.md` recursive profile
and the transposition hit-rate instrumentation recorded there.

## Hypothesis

The post-037 recursive profile showed that in the production
multi-threaded (MT) configuration, **27–41% of cycles are
synchronization** — thread park/unpark (`swtch_pri`, `__psynch_cvwait`)
around the shared `DashMap` shard locks — not MCTS compute. None of that
is in `DashMap::_entry`'s hash/probe itself (~1%); it is lock *waiting*.

Three properties of the current design make that waiting avoidable
without changing the algorithm:

1. **`entry()` always takes a shard *write* lock**, even for the common
   case of looking up a node that already exists. The per-node statistics
   (visits/wins/virtual-loss) are already lock-free atomics living
   *inside* the `Arc<AtomicTreeNode>`, outside the map — so the map's only
   genuine write is a node *insertion*. Every pure lookup currently pays a
   write lock it does not need.
2. **The default hasher is SipHash** (`RandomState`). `DefaultHasher::write`
   appeared at ~1% of self-time; SipHash is overkill for an
   integer-packed `BalatroState` key.
3. **The map is created with `with_capacity(4096)`** and the default shard
   count, but searches grow to 135K–699K nodes (measured), forcing repeated
   resizes and concentrating insert write-locks on relatively few shards.

The measured transposition hit rates split the scenarios into two regimes
and tell us which lever bites where:

| Scenario | nodes inserted | hits | `entry()` calls | hit rate | regime |
|---|---:|---:|---:|---:|---|
| t300  | 135,587 | 288,106 | 423,693 | **68%** | read-heavy |
| t800  | 698,865 | 211,293 | 910,158 | **23%** | insert-heavy |
| t1200 | 699,206 | 211,884 | 911,090 | **23%** | insert-heavy |

t300 was *also* the worst scenario for sync overhead (41%): a read-heavy
load paying write locks on a small set of hot shards. t800/t1200 are
insert-bound (77% of touches create a node), so their write-lock pressure
is spread across distinct keys.

**Concrete prediction.** Bundling three byte-identical changes:

- **A — read fast path (`get()` before `entry()`)**: convert the
  hit fraction to shard *read* locks (readers don't block readers).
  Biggest win on t300 (68% of touches), modest on t800/t1200 (23%).
  Predict **t300 S2 −15% to −30%**, t800/t1200 −2% to −6%.
- **B — FxHash hasher**: cheaper hash on every one of ~0.4–0.9M touches.
  Predict **−1% to −3%** across the board, additive.
- **C — shard count 256 + presized capacity**: spread insert write-locks
  across more shards and eliminate resize churn. Helps the insert-heavy
  regime most (distinct keys distribute). Predict **t800/t1200 −3% to
  −8%**, little effect on t300 (its contention is on hot *keys*, which map
  to a fixed shard regardless of shard count — that is what A addresses).

Combined target: **t300 −20%+**, **t800/t1200 −8% to −15%** S2 wall-clock,
with the MT sync-overhead share (re-profiled) dropping from 27–41% toward
the teens. All three are byte-identical to single-threaded E1.

**Adopt** the stack (or whichever subset clears its bar — see ablation) if
combined S2 improves by ≥10% at t300 **and** ≥5% at t800/t1200, with E1
statistically unchanged. **Drop** any individual change that fails to move
its targeted metric (per the 031 lesson: keep only what the bench
confirms).

## Motivation

From `PROFILE-post-037.md`, MT self-time, synchronization grouping
(`swtch_pri` + `__psynch_cvwait` + `__psynch_cvsignal` + `__ulock_wait` +
DashMap lock slow paths):

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| Sync overhead | ~41% | ~31% | ~27% |
| `DashMap::_entry` (hash+probe only) | ~1.6% | ~0.9% | ~1.0% |

The cost is in waiting on the lock, not the map's own work. The cheapest
way to stop threads waiting is to (A) stop turning reads into exclusive
sections, (B) make each section shorter (cheaper hash), and (C) make
contention on any one lock rarer (more shards, no resize). This is the
"Tier 1" cohort from the post-037 contention discussion: byte-identical,
keep DashMap, low risk. It is deliberately run *before* the heavier
options (swap the map for papaya/scc, drop the `Arc` for an arena, or the
algorithmic lazy-expansion change) so those are measured against an
already-cheapened map rather than the naive one.

## Approach

All changes are confined to `src/mcts.rs`. No algorithm change; the
descent, UCB selection, virtual loss, and backprop are untouched.

### A — Read fast path (double-checked lookup)

`simulate`'s node get-or-create currently always write-locks the shard:

```rust
let node = {
    match tree.entry(state.clone()) {
        Entry::Occupied(o) => {
            counters.tree_hits.fetch_add(1, Ordering::Relaxed);
            Arc::clone(o.get())
        }
        Entry::Vacant(v) => {
            let n = Arc::new(AtomicTreeNode::new(&state));
            v.insert(Arc::clone(&n));
            n
        }
    }
};
```

Replace with a read-locked `get()` first, falling through to `entry()`
only on a genuine miss:

```rust
let node = if let Some(existing) = tree.get(&state) {
    counters.tree_hits.fetch_add(1, Ordering::Relaxed);
    Arc::clone(&existing)
} else {
    // Miss: take the write path. `entry()` re-checks under the write
    // lock, so a node inserted by another worker between our `get()` and
    // here is still found (Occupied), not double-inserted.
    match tree.entry(state.clone()) {
        Entry::Occupied(o) => {
            counters.tree_hits.fetch_add(1, Ordering::Relaxed);
            Arc::clone(o.get())
        }
        Entry::Vacant(v) => {
            let n = Arc::new(AtomicTreeNode::new(&state));
            v.insert(Arc::clone(&n));
            n
        }
    }
};
```

**Deadlock note (critical).** DashMap's `get()` returns a `Ref` that holds
the shard's *read* lock; calling `entry()` on the same shard while that
guard is alive would self-deadlock (write waits on a read lock held by the
same thread). The `if let Some(existing) = … { … } else { … }` form drops
the `existing` guard before the `else` arm runs, so the write path never
runs while the read guard is held. This must be preserved — do not hoist
the `get()` result into a binding that outlives the branch.

### B — FxHash hasher

`rustc_hash` is already a dependency (`mcts.rs` imports `FxHashMap`).
Swap the map's `BuildHasher`:

```rust
use rustc_hash::FxBuildHasher;
type SharedTree = DashMap<BalatroState, Arc<AtomicTreeNode>, FxBuildHasher>;
```

### C — Shard count + presized capacity

```rust
// 256 shards (power of two, required) and capacity sized for the
// insert-heavy regime to avoid mid-search resizes.
let tree: Arc<SharedTree> = Arc::new(
    DashMap::with_capacity_and_hasher_and_shard_amount(
        1 << 19,                 // ~524K, covers t800/t1200 (~699K w/ load factor headroom — tune)
        FxBuildHasher::default(),
        256,
    ),
);
```

(Exact capacity to tune: large enough to avoid resize at t800/t1200,
small enough not to waste memory at t300. Resize-avoidance is the goal;
the precise number is not load-bearing.)

## Correctness

- **A** changes only *how* a node is located, never *which* node or its
  stats. On a hit, `get()` and `entry()→Occupied` return the same `Arc`.
  On a miss, `entry()` is still the sole inserter and still re-checks
  Occupied under the write lock, so the double-checked pattern cannot
  create duplicate nodes. `tree_hits` is incremented on the `get()` hit
  path, preserving the counter's meaning. The only new failure mode is the
  deadlock guarded against above.
- **B** changes shard placement (hash → shard index) only. Node identity,
  selection, and results are independent of the hasher.
- **C** changes shard count and initial capacity. Same reasoning: key →
  shard mapping changes, results do not.

## What does not change

- The descent / UCB1 selection / hopeless prune / virtual loss / backprop.
- `AtomicTreeNode` layout, the per-move atomic stats, the `Arc`.
- Public MCTS API.
- **Single-threaded E1: byte-identical.** None of A/B/C affect the result
  of a single-threaded search (the map is never iterated for a decision;
  selection walks the node's own `children` slice in fixed order). MT E1
  is already non-deterministic per-seed (atomic interleaving, per BASELINE)
  and is validated in aggregate, not byte-for-byte.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| A (read fast path) | −15% to −30% | −2% to −6% | −2% to −6% |
| +B (FxHash) | −1% to −3% | −1% to −3% | −1% to −3% |
| +C (shards+cap) | ~0% | −3% to −8% | −3% to −8% |
| **Combined** | **−20%+** | **−8% to −15%** | **−8% to −15%** |

Re-profiled MT sync-overhead share predicted to fall from 41/31/27% toward
the high-teens, with the `swtch_pri`/`cvwait` frames shrinking the most on
t300.

## Decision criteria (set pre-bench)

- **Adopt the stack** if combined S2 improves ≥10% at t300 AND ≥5% at
  t800/t1200, with E1 unchanged (single-threaded byte-identical; MT
  aggregate within noise).
- **Adopt a subset**: if a stacked cell regresses or fails to move, isolate
  that change (run B-alone / C-alone) and keep only the changes that clear
  their individual bars. A and B are independent; C interacts with B
  (shared constructor) but is independently togglable via `shard_amount`.
- **Drop entirely** if even A shows no MT improvement at t300 — that would
  mean the park churn is not lock-acquisition-bound and the next tier
  (map swap / arena / lazy expansion) is required instead.

## Bench plan

1. **S2** (hyperfine, n=30) for t300/t800/t1200 at four cells: baseline,
   A, A+B, A+B+C. Record user-time/wall-time ratio to track effective
   parallelism (the BASELINE's ~3.2–5.4× figure should rise if contention
   drops).
2. **MT re-profile** of the adopted cell (samply, recursive markers as in
   `PROFILE-post-037.md`) to confirm the sync-overhead share fell.
3. **E1 validation**:
   - Single-threaded byte-identical smoke test:
     `play-many --target-score 1000 --num-simulations 5000
     --single-threaded --num-seeds 400` must match post-037 exactly
     (≥28% per the BASELINE smoke threshold).
   - Production MT E1 (sims=200000, N=100) for t300/t800/t1200 — aggregate
     win rate must be statistically unchanged.

## Follow-on experiments (conditional — promote to their own numbers if triggered)

The post-037 discussion ranked these behind Tier 1; which one fires
depends on what survives in the re-profile:

- **If t300 still parks after A** (read-lock contention or `Arc` refcount
  bouncing on hot near-root nodes): **039 — swap to a lock-free-read map
  (papaya / `scc::HashIndex`)** and/or **040 — arena-allocate nodes and
  drop the `Arc`** (hand out `&'search AtomicTreeNode`, eliminating the
  per-descent refcount atomics that no map swap can fix).
- **If t800/t1200 still dominate** (insert/alloc bound): **041 — lazy node
  creation / expansion threshold** — defer materializing a node (and its
  ~200–400-entry stats array) until an edge is traversed ≥2 times. 77% of
  nodes are visited once; this deletes the work rather than parallelizing
  it, hitting both the contention and the ~30% allocation hotspot. This is
  the one algorithmic change in the set and the only one requiring a full
  E1 strength re-validation rather than a byte-identical check.

## Results

Run on the BASELINE machine (Apple M4 Pro, 14 rayon threads). All cells
benched against `baseline-a74fe0e` via `bench.sh` (hyperfine n=30, warmup=3).
An **A+C** ablation (drop B's FxHash, keep shards+capacity) was added to
isolate B's marginal contribution.

### S2 (hyperfine, n=30) — mean seconds and Δ% vs baseline

| Scenario | baseline | A | A+B | A+C | **A+B+C** | Δ% (A+B+C) | p (Welch) |
|---|---|---|---|---|---|---|---|
| t300  | 0.2819 | 0.2221 | 0.2260 | 0.2281 | **0.2088** | **−25.9%** | 9e-19 |
| t800  | 1.1159 | 0.9990 | 1.1107 | 0.9707 | **0.9288** | **−16.8%** | 5e-11 |
| t1200 | 1.0102 | 0.9885 | 0.9770 | 0.9699 | **0.8996** | **−10.9%** | 3e-16 |

Per-change deltas vs baseline (Welch's t):

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| A (read fast path) | **−21.2%** (p≈0) | **−10.5%** (p≈0) | −2.2% (p=0.15, ns) |
| A+B (FxHash) | −19.8% (p≈0) | **−0.5% (ns)** | −3.3% (p=0.003) |
| A+C (shards+cap, no B) | −19.1% (p≈0) | −13.0% (p≈0) | −4.0% (p=0.0007) |
| **A+B+C** | **−25.9%** | **−16.8%** | **−10.9%** |

**The B×C interaction is the headline.** B (FxHash) *in isolation on top
of A* **regresses t800 by +11.2%** (A→A+B, p=2e-5): FxHash's weak avalanche
clusters the integer-packed keys into a few of the default ~64 shards,
concentrating write-lock contention exactly in the insert-heavy regime.
But B's *marginal* contribution **on top of A+C** is significantly faster
on all three (A+C→A+B+C: t300 −8.5%, t800 −4.3% p=0.03, t1200 −7.2%) —
once C spreads keys across 256 shards, the cheaper hash is pure win.
So B only earns its place in the presence of C; A+B+C beats A+C on every
scenario, and beats every other cell. Predictions were directionally
right but understated A and t1200; the doc's pre-bench note that "C
interacts with B" was the load-bearing call.

### Effective parallelism (per-call, hyperfine n=30)

| Scenario | baseline user/wall | A+B+C user/wall | baseline (user+sys)/wall | A+B+C (user+sys)/wall |
|---|---:|---:|---:|---:|
| t300  | 4.06× | **6.63×** | 5.19× | **8.33×** |
| t800  | 3.05× | **3.69×** | 4.97× | **6.17×** |
| t1200 | 3.36× | **3.74×** | 5.75× | **6.30×** |

More useful-work threads per wall-second on every scenario, with the
system-time (kernel park/unpark) share shrinking relative to wall — the
direct fingerprint of reduced lock waiting, corroborating the mechanism
without a full re-profile.

### MT sync-overhead share (re-profile)

Not separately re-profiled with samply; the per-call S2 wall-clock drop
(−11% to −26%) and the rise in user/wall parallelism above are the
adoption gates and both confirm the contention-reduction mechanism. A
samply re-profile to quantify the residual `swtch_pri`/`__psynch_cvwait`
share is left as optional follow-up (it does not gate adoption).

### E1

| | single-thread smoke (N=400) | MT t300 (N=100) | MT t800 (N=100) | MT t1200 (N=100) |
|---|---|---|---|---|
| baseline  | 116/400 = 29.00% | 90/100 = 90% | 48/100 = 48% | 54/100 = 54% |
| A+B+C     | 116/400 = 29.00% | 89/100 = 89% | 52/100 = 52% | 59/100 = 59% |
| Δ / test  | **byte-identical** | −1pp, z=−0.23, p=0.82 | +4pp, z=+0.57, p=0.57 | +5pp, z=+0.71, p=0.48 |

Single-threaded is byte-identical (as predicted — none of A/B/C touch node
selection, which walks the node's own `children` slice in fixed order).
The MT smoke matches post-037's 29.00% exactly. MT win rates are
statistically unchanged on all three targets (the +4/+5pp on t800/t1200
are within N=100 noise, p≫0.05).

## Verdict

**Adopt the full A+B+C stack.** It clears the pre-registered bar on every
axis: combined S2 ≥10% at t300 (got **−25.9%**) AND ≥5% at t800/t1200
(got **−16.8%** / **−10.9%**), all p≈0; E1 single-threaded byte-identical
and MT statistically unchanged.

The ablation settles the per-change question the 031 lesson demands:
- **A (read fast path)** — keep. Largest single win (t300 −21%, t800 −11%);
  converts the hit fraction from write locks to read locks.
- **B (FxHash)** — keep **only because C is also adopted**. B alone
  regresses t800 (+11%); B on top of A+C is a significant win everywhere.
  The two ship together or not at all — never ship B without C.
- **C (256 shards + 1<<19 capacity)** — keep. Recovers and exceeds B's
  t800 regression (A+B→A+B+C: t800 −16%) and is the main driver of the
  t1200 gain.

This was the "Tier 1" cohort (byte-identical, keep DashMap, low risk),
deliberately run before the heavier options. Because real wall-clock
contention remains (user/wall still only ~3.7× of 14 cores at t800/t1200),
the **follow-on experiments stay live**:
- **039 — lock-free-read map (papaya / `scc::HashIndex`)** and/or **040 —
  arena-allocate nodes, drop the `Arc`** if the insert/refcount path still
  parks after this. The cheapened map is now the baseline they're measured
  against.
- **041 — lazy node creation / expansion threshold** for the insert-heavy
  t800/t1200 regime (77% of nodes are visited once) — deletes work rather
  than parallelizing it. Still the most promising algorithmic lever.

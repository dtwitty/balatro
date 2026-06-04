# 045 — Hoist the root node out of the per-sim map lookup

**Status**: **DROPPED** (run 2026-06-04) — byte-identical and ST-neutral, but no
measurable MT speedup; the root was not the contention hotspot. See Verdict.
**Branch / worktree**: `exp/045-hoist-root-node` (removed after the run)
**Baseline**: post-040 master (`7048180`+, = 038+041+043+040: arena-allocated
tree). Measured against `PROFILE-post-040.md`. **Pure-perf, byte-identical** —
predict E1 unchanged. No `unsafe`.

## Hypothesis

`PROFILE-post-040.md` (MT) showed that, with 040 having removed allocator-lock
contention, the **new MT ceiling is DashMap shard read-lock contention**, and
the inclusive tree at t1200 pins it to one chain:

```
DashMap::_get                 19.4%  (inclusive)
└ RawRwLock::lock_shared_slow  18.6%
  └ cthread_yield / swtch_pri  17.0%
```

The cause is structural: **every one of the 200K sims, on all 14 threads,
begins by `tree.get(root)` — the same hot shard.** When any thread is
mid-insert on that shard, the shared-lock fast path fails and readers yield
the core (`swtch_pri`). The overhead scales with tree size (t300 7% → t800
13% → t1200 17%).

The root node is **created once and visited by every sim**. There is no reason
to re-look-it-up from the shared map 2.8M times. **Resolve the root node once
per `best_move`, before the parallel loop, and pass `&Node` into the descent**
so the hottest per-sim `tree.get()` disappears entirely. Predict a material
drop in the `swtch_pri`/`lock_shared_slow` chain and a corresponding **MT S2
improvement at t800/t1200**, ST ~flat (slightly down at t300), **E1
byte-identical**.

## Why this is sound (the root is never a transposition target)

The transposition map dedupes states reached by different move orders. The
root is the *initial* search state, with the maximum `hands_left` /
`discards_left`. Both counters are **monotonically non-increasing** along any
line of play — no descendant can ever recover the root's counts, so **no
deeper state is ever equal to the root.** The root key is therefore never
looked up by any descent; the only per-sim access to it is the descent's own
*first* step. Removing the root from the per-sim lookup path loses **zero**
transposition sharing.

## Approach

### Resolve the root once, pass it in as a hint

In `best_move_impl`, before the simulation loop, create the root node in an
arena and insert it once (single-threaded, uncontended) so the end-of-search
aggregation and the `tree_nodes` stat stay exact:

```rust
let herd = Herd::new();
let tree: SharedTree<'_> = DashMap::with_...();
// ... counters, c, hcfg, vloss ...

// 045: resolve the root node ONCE. It is never a transposition target
// (hands/discards only decrease), so no worker ever get()s this key —
// they receive it directly. The single insert keeps the map's node count
// and the final root-distribution read consistent.
let setup = herd.get();
let root_node = new_node(&setup, state);
tree.insert(state.clone(), root_node);
```

Thread `root_node` into each worker and hand it to the *first* `simulate`
call of every sim; recursion passes `None`:

```rust
simulate(&tree, &member, &counters, state.clone(), Some(root_node), c, hcfg, vloss, &mut sim_rng);
```

`simulate` gains a `node_hint: Option<&'h Node>` parameter. The terminal and
last-hand (027) short-circuits run **first, unchanged** (they must still apply
to the root — they are exact evaluations, not approximations). Only the
get-or-create is replaced by:

```rust
let node: &'h Node = match node_hint {
    Some(n) => n,                                   // root: no map touch
    None => resolve_node(tree, member, counters, &state),   // existing get/entry path
};
```

where `resolve_node` is the current `if let Some … else entry { … }` block
factored into a helper. The recursive call becomes
`simulate(tree, member, counters, next_state, None, …)`.

The end-of-search root-distribution read uses the hoisted `root_node`
directly (or the unchanged `tree.get(state)` — both reference the same node):

```rust
for (m, s) in root_node.children.iter() { self.last_root_stats.insert(*m, s.load()); }
```

### What does not change

- Transposition keying, 256-shard map (038), virtual loss, hopeless pruning,
  027/028 shortcuts, 043's cached flag, the arena (040), full rollouts.
- Every non-root level still resolves via `resolve_node` (get-or-create).
- The root node's contents, child order, `has_instant_win`, and per-sim visit
  increment sequence are identical — only the *source* of the root pointer
  changes (passed-in vs map-get).

Rollback: `git worktree remove experiments/wt/045-hoist-root-node &&
git branch -D exp/045-hoist-root-node`.

## Correctness / risk

- **Byte-identical.** The root node is pre-created by the same `new_node` the
  first sim would have called (same `legal_moves` order, same stats, same
  cached instant-win). Each sim still does exactly one root `visits.fetch_add`,
  in the same order, so `total_visits` / `ln_total` / UCB selection are
  unchanged. Single-threaded E1 must stay **116/400**.
- **No `unsafe`.** `root_node: &'h Node` is the same herd-lifetime reference
  already used everywhere; it is `Copy + Send + Sync`. The added parameter is a
  plain `Option<&Node>`.
- **The `Option` branch** adds one predictable test per descent level (`None`
  for all but the root). Negligible, and only on the cold non-root path that
  also does a hashmap lookup.
- Risk: low. The only behavioral change is *where* the root pointer comes
  from. If the re-profile shows no contention drop, the root was not the hot
  key after all (unlikely given the inclusive attribution) → drop.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 MT | −3% to −8% | −5% to −12% | −6% to −15% |
| S2 ST | −1% to −4% | ~0% | ~0% |
| MT `swtch_pri`+`lock_shared_slow` | down | down | **down most** |
| E1 | byte-identical | byte-identical | byte-identical |

The win is MT and grows with difficulty (the contention it targets was 7 /
13 / 17%). ST barely moves — it has no lock contention; removing the root
`_get` only saves the lookup itself (ST `_get` was 3.8% at t300, ≤0.5%
elsewhere). Near-root (depth-1) shards still contend, capping the win below
the full 17% — see follow-on.

## Decision criteria (set pre-bench)

- **Adopt** if MT S2 improves **≥5% at t800 and t1200** with E1 byte-identical
  **and** the MT re-profile shows the `_get → lock_shared_slow → swtch_pri`
  chain materially shrink.
- **Drop** if MT S2 is flat (≤2%) and the contention chain does not move —
  would mean the contention is spread across near-root levels, not the root,
  and the lever is depth-1 caching (046), not the root alone.

## Bench plan (machine must be quiet — MT timing is load-sensitive)

1. S2 ST + MT (hyperfine, interleaved baseline-vs-045) t300/t800/t1200.
2. E1 single-threaded byte-identical smoke (must match 116/400).
3. MT re-profile to confirm `swtch_pri`/`lock_shared_slow` fell and to size
   any residual near-root contention.

## Follow-on

- **Cache the near-root prefix** (a later experiment). If the root hoist leaves residual
  `lock_shared_slow` at depth 1–2 (the top UCB children are also hit by a
  large fraction of sims), cache those node pointers per-search too (e.g. the
  root's children array of `Option<&Node>`, filled lazily on first descent).
  Sequenced after 045 so its bench isolates the incremental gain.
- **`BalatroMove` → `u64`** remains the orthogonal ST compute/RSS lever.

## Results

Implemented on `exp/045-hoist-root-node` (worktree). `simulate` gained
`node_hint: Option<&'h Node>`; the root is built once via a single `herd.get()`
in `best_move_impl`, inserted once, and passed as `Some(root_node)` to each
sim's first `simulate` (recursion passes `None`). The end-of-search root-stats
read now uses the hoisted `root_node` directly. No `unsafe`.

### Load-robust results (machine NOT quiet, load ~5–7) — run 2026-06-04

| Check | Baseline | 045 | Verdict |
|---|---|---|---|
| **E1 byte-identical smoke** (`--target-score 1000 --num-simulations 5000 --single-threaded-mcts -N 400`) | 116/400 = 0.2900 | **116/400 = 0.2900** | ✅ exact match — search preserved per-seed |
| `cargo test` (incl. `test_mcts_seed_makes_search_reproducible`) | — | 11/11 pass | ✅ |
| **S2 ST t300** (hyperfine, -m20, interleaved) | 580.1 ± 17.4 ms | 574.8 ± 10.8 ms | 045 **1.01×** (−0.9%) |
| **S2 ST t800** | 1.970 ± 0.034 s | 1.931 ± 0.023 s | 045 **1.02×** (−2.0%) |
| **S2 ST t1200** | 1.954 ± 0.023 s | 1.960 ± 0.032 s | flat (1.00×, within σ) |

The **correctness gate passes**: 045 is byte-identical to baseline (116/400),
confirming the root pointer's *source* changed but nothing about the search did.
**ST S2 matches the prediction exactly** — a hair faster at t300/t800 (removing
the root `_get`, which ST-profiled at 3.8% t300 / ≤0.5% elsewhere) and flat at
t1200. No ST regression.

### MT S2 — run 2026-06-04 (quiet machine, load ~4, interleaved -m30)

| Scenario | Baseline | 045 | Δ |
|---|---|---|---|
| MT t300 | 118.9 ± 7.7 ms | 120.9 ± 3.0 ms | **+1.7%** (045 slower) |
| MT t800 | 346.5 ± 11.9 ms | 340.6 ± 15.8 ms | −1.7% |
| MT t1200 | 347.0 ± 21.0 ms | 342.8 ± 7.9 ms | −1.2% |

Machine confirmed quiet by the sanity check (MT t800 346 ms vs ST t800 1970 ms =
5.7× — no load inversion). **All three are within σ (≤2%).** The predicted
−5 to −15% MT win **did not materialize.**

### MT re-profile (045, profiling build, 12 iters, 4 kHz) vs PROFILE-post-040

| Frame | post-040 t800 | 045 t800 | post-040 t1200 | 045 t1200 |
|---|---:|---:|---:|---:|
| `simulate` (+ `new_node`, un-inlined in this build) | 73.5% | 72.7% | 71.3% | 74.5% |
| **`swtch_pri`** (lock-yield) | **13.0%** | **13.1%** | **17.0%** | **12.5%** |
| `score_hand` | 6.8% | 6.0% | 6.1% | 6.2% |
| `_get` (self) | 0.8% | 1.5% | 0.8% | 1.5% |
| `lock_shared_slow` (self) | 0.2% | 0.1% | 0.1% | 0.1% |

At t800 `swtch_pri` is **unchanged** (13.1 vs 13.0). At t1200 it reads lower
(12.5 vs 17.0), but `swtch_pri` is the noisiest frame and the two profiles were
recorded days apart under different conditions — the **interleaved S2 wall-clock
is the apples-to-apples decider, and it is flat.** Removing the root `_get` did
not produce a wall-clock win.

## Verdict — DROP

**Pre-registered Drop branch, exactly as written**: "MT S2 flat (≤2%) and the
contention chain does not move → the contention is spread across near-root
levels, not the root, and the lever is depth-1 caching, not the root alone."
That is what we measured. The change is correct (byte-identical 116/400), safe,
and ST-neutral, but it delivers **no measurable MT speedup**, so it does not
clear the bar.

**Two findings worth carrying forward:**

1. **The root was not the contention hotspot.** Every sim also does get-or-create
   on the root's *children* (depth-1 nodes), which concentrate on a handful of
   shards just as the root did. Hoisting one key out of a hot frontier of ~hundreds
   doesn't move the aggregate. The real lever, if any, is caching the **near-root
   prefix** (root's children pointers, filled lazily), not the root alone.

2. **Lock-yield self-time overstates wall-clock cost.** Even where `swtch_pri` is
   13%, eliminating it barely moves wall-clock: in a saturated 14-thread pool a
   thread that yields on a contended shard just lets another *pending* sim run on
   that core — the yield overlaps useful work rather than wasting it. This casts
   doubt on **DashMap shard contention being the true MT ceiling at all.** MT
   efficiency is ~5.7×/14 ≈ 41%; the missing ~59% is only ~13% `swtch_pri`. The
   rest likely hides in **cache-line ping-pong**: the shared `SimCounters` atomics
   (`sims`/`tree_hits`/… `fetch_add` every sim) and the per-node `visits`/`wins`
   atomics bounce cache lines across all cores. **A stronger MT candidate than any
   lock change: make `SimCounters` per-thread (aggregate once at the end)** to kill
   that false-sharing — a new experiment this round motivates.

Rolled back: worktree and `exp/045-hoist-root-node` branch removed. No master
change. Profiles kept at `experiments/results/profile-045-mt-{t800,t1200}.json.gz`.

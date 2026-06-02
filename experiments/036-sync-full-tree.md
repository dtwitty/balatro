# 036 — Sync-full-tree parallelism

**Status**: dropped — no E1 advantage over 035, higher wall-clock cost
**Branch / worktree**: `exp/036-sync-full-tree` at `experiments/wt/036-sync-full-tree`
**Baseline**: `0466d32` (post-030).
**Run after**: 035, only if 035's best (D=3 or 4) cell suggests deeper
sharing would help further.

## Hypothesis

Same scaffolding as 035 (per-worker trees + shared overlay synced
every N sims) but the overlay holds **the entire tree** instead of
just depth ≤ D. Every `(state, action)` pair seen by any worker is
pooled. The upper bound on strength gain matches a single tree of
total_sims size.

**Concrete prediction**: at 4 × 1 250 sims, E1 lands in [28%, 31%]
(vs 4-root 21.0% / 1-thread 29.5%). Deep nodes have low visit counts
per worker so pooling them adds modest signal, but full pooling
removes any residual tree-overlap waste — workers no longer
re-explore the same deep lines independently. Sync overhead is much
higher than 035 (whole tree merge instead of top-D slice), so
wall-clock should regress 1.5-3× per move depending on sync cadence.

If 036 beats 035 by ≥2pp E1 *and* wall-clock penalty is ≤2× vs root
parallelism, the extra engineering is justified. Otherwise prefer
035.

## Motivation

The 034 audit puts a theoretical ceiling of ~8-10pp E1 above pure
4-worker root parallelism (extrapolating the 1-thread curve to 5 000
sims). Experiment 035 should recover most of that via top-D pooling.

This experiment exists to answer the *secondary* question 035 leaves
open: **how much of the remaining gap is in the deep tree?** If 035
hits 27% (D=3) and 036 hits 29%, the extra 2pp lives at depth >3 and
is worth the engineering. If 036 only hits 27.5%, the deep tree
sharing is buying nothing and 035 is the right answer.

Beyond the empirical question, 036 also establishes the
*synchronization* upper bound for 035-style designs. Both share the
"per-worker trees + barrier merge" architecture; 036 is the maximum
useful merge scope. If even 036 can't catch a true shared tree (037),
that motivates tree parallelism's per-sim contention model.

## Approach

### Code changes

Inherit the `SyncedMcts` scaffolding from 035. Differences:

- **Overlay holds every visited `(state, action)`**, not just depth ≤ D.
  Drop the depth field on `TreeNode`.
- **Delta map is per-worker, append-only during sims**, just like 035.
  Backprop adds `(state, mv, +1 visit, +reward)` to delta unconditionally.
- **Per-sync merge cost** is now O(workers × delta_size). For
  num_workers=4 and sync_interval=2000 (sims per worker), delta_size
  per worker is at most 2000 entries. Total merge work: 8000 inserts
  per sync into the overlay's `FxHashMap<(BalatroState, BalatroMove), ...>`.
  Likely 1-5ms per sync — bigger than 035 but not catastrophic.
- **Adopt-overlay step**: each worker walks its local tree and
  replaces stats for any node it shares with the overlay. Worker
  tree may be a subset of overlay; the overlay may have keys this
  worker hasn't seen yet (other workers explored them).

  Question: should missing-locally keys be ADDED to the worker's
  tree at sync? Two options:

  - **Eager add** — each worker absorbs the full overlay. After
    sync, every worker has the same top-of-tree state. Wastes memory
    (4× the tree) but means workers benefit immediately from peers'
    discoveries.
  - **Lazy** — overlay only updates keys the worker already has;
    new keys appear naturally when the worker descends there.
    Cheaper per sync but slower convergence.

  We'll test eager first (matches the "shared tree" mental model);
  drop to lazy if memory pressure shows up.

- **Sync cadence**: same `sync_interval` parameter, expressed in
  sims per worker. Test {250, 1 000, 10 000, 100 000}; the last two
  effectively never sync during a 1 250-sim-per-worker search and
  serve as controls (should match the pure root-parallel rate).

### Sweep grid

- `total_sims = 5 000`, `num_workers = 4` (sims/worker = 1 250)
- `total_sims = 20 000`, `num_workers = 4` (sims/worker = 5 000)
- `sync_interval ∈ {250, 1 000, 10 000, 100 000}` (sims per worker)
- `adopt_mode ∈ {eager, lazy}`

16 cells × 2 budgets = 32 measurements. Add target=1200 if 5K target=1000
shows promise.

### Wall-clock budget

The overlay merge is the main risk. With 8K worker delta entries per
sync at 5K total/4 workers and sync_interval=250 (so 5 syncs), total
merge work per move is 40K HashMap inserts ≈ 4-10ms — small relative
to the ~117ms per move for 4 × 1 250 root parallelism. Reasonable.

At sync_interval=125 (so 10 syncs at 5K total), merge work doubles to
~80K inserts ≈ 10-20ms per move ≈ 10-20% overhead. Acceptable.

### Measurement

Same harness as 035: extend `measure-parallelism` with
`--strategy sync-full-tree --sync-interval N --adopt-mode {eager,lazy}`.
N=200 seeds.

### Rollback

`git worktree remove experiments/wt/036-sync-full-tree && git branch
-D exp/036-sync-full-tree`.

## Pre-bench predictions

- **sync_interval=250, eager**: closest to single-thread upper bound,
  ~28-30%. Wall-clock 1.2-1.5× root parallelism due to merge cost.
- **sync_interval=1 000, eager**: similar strength to 250 (1-2 syncs
  during a 1 250-sim-per-worker search); cheaper per move. Predict
  26-29%.
- **sync_interval ∈ {10 000, 100 000}**: at 1 250 sims/worker these
  never fire — workers run the entire search independently and the
  final overlay merge happens once at the end. Should match pure
  root parallelism (21.0%) within noise — a control that catches any
  scaffolding bug.
- **eager vs lazy**: eager should beat lazy by 1-3pp because workers
  can use newly-discovered branches immediately.

## Decision criteria (set pre-bench)

Decision is **relative to 035**, not the raw baseline:

- **Adopt 036 over 035** if best cell improves E1 by ≥3pp over 035's
  best cell **and** wall-clock penalty is ≤2× root parallelism.
- **Drop in favor of 035** if 036 doesn't improve E1 by ≥2pp over
  035's best cell — the extra complexity isn't paying for itself.
- **Drop, prefer 037** if 036 still can't approach the single-thread
  upper bound (i.e. >3pp gap remains) — that implies the residual
  loss is *per-sim* information starvation that only a truly shared
  tree (037) can fix.

## Results

Full sweep: `experiments/results/par-sweep-t1000.log`.
Confirmation: `experiments/results/par-confirm.log`.

### E1 at target=1000, total_sims=5000, num_workers=4, N=200

References:
- 1-thread × 5 000 = 29.5% (22.4s)
- 4-thread root × 5 000 = 21.0% (5.8s)
- **035 best (D=1, int=1000) = 30.0% (7.2s)** — the bar to clear

| adopt_eager | sync_interval | Wins/200 | Rate | Wall | Δ vs 035 |
|---|---|---|---|---|---|
| true  | 250     | 47 | 23.5% | 11.7s | −6.5pp |
| true  | 1 000   | 60 | **30.0%** | 9.2s | 0.0 |
| true  | 10 000  | 42 | 21.0% | 8.6s | (control) |
| true  | 100 000 | 42 | 21.0% | 8.5s | (control) |
| false | 250     | 48 | 24.0% | 12.6s | −6.0pp |
| false | 1 000   | 60 | **30.0%** | 8.8s | 0.0 |
| false | 10 000  | 42 | 21.0% | 8.4s | (control) |
| false | 100 000 | 42 | 21.0% | 7.6s | (control) |

036's best matches 035's best **exactly** (60/200 wins in both). The
"deep tree pooling adds info" hypothesis from the writeup fails:
sharing depth ≥ 2 stats does nothing on top of sharing depth ≤ 1.
Same finding as 035's depth-independence.

Wall-clock is 1.2-1.6× root parallelism — worse than 035's 1.24×
because the full delta map is 5-20× larger and the merge cost scales
with delta size.

### E1 at target=1200, total_sims=5000, num_workers=4, N=200

| adopt_eager | sync_interval | Wins/200 | Rate | Δ vs 035 |
|---|---|---|---|---|
| true | 1 000 | 43 | 21.5% | +0.5pp (within CI) |

Marginal +0.5pp over 035 — well within the N=200 noise floor
(σ ≈ 2.9pp at p=0.2).

### E1 at target=1000, total_sims=20000, num_workers=4, N=200

| adopt_eager | sync_interval | Wins/200 | Rate | Wall | Δ vs 035 |
|---|---|---|---|---|---|
| true | 1 000 | 73 | 36.5% | 51.7s | +0.5pp (within CI) |

Same story: matches 035 in E1, costs more wall-clock.

### Lazy vs eager

No meaningful difference at any interval — the eager-mode benefit
(workers immediately benefit from peers' deep discoveries) doesn't
materialize because, as found in 035, deeper-than-1 stats don't move
the needle on root selection at this game's depth/budget.

## Verdict

**Dropped in favor of 035 (and 037 for high-budget).** 036 matches
035's E1 to the single seed at every comparable cell while costing
30-60% more wall-clock from the larger delta map. The "deeper pooling
recovers more gap" hypothesis didn't hold.

The negative result is useful, though: it confirms 035's
depth-independence finding. The residual gap to single-thread (and
the larger gap that 037 closes at 20K sims) is **not** in the deep
tree — it's in the per-sim information staleness between barriers.
Only a strategy that shares info **per sim** (not per barrier) can
close it, which is exactly what 037 does.

The prediction that *eager* would beat *lazy* by 1-3pp also failed:
they're indistinguishable here. Future hybrid designs should default
to lazy mode for the smaller memory footprint.

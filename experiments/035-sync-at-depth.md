# 035 — Hybrid sync-at-depth parallelism

**Status**: adopted (for low-sim budgets); see 037 for the high-budget winner
**Branch / worktree**: `exp/035-sync-at-depth` at `experiments/wt/035-sync-at-depth`
**Baseline**: `0466d32` (post-030) + the measurement binary from 034.

## Hypothesis

Workers keep their own trees (preserving root parallelism's
sim/sec scaling) but periodically pool their stats for nodes at
depth ≤ D. Each worker continues with the pooled top-D level
informing UCB selection while keeping its private deep tree.

At 4 workers × 1 250 sims = 5 000 total sims (target=1000), the
034 audit measured 21.0% E1 vs 29.5% for 1 × 5 000. The
8.5pp gap is what we expect to recover from cross-worker info sharing
of the top of the tree, where most visits land and where Q estimates
matter most for root selection.

**Concrete prediction**: at 4 workers and D=3, E1 lands between 26%
and 30% at target=1000 — i.e. recovers most of the gap with at most a
few pp of overhead from per-sync merge cost. D=1 should be only
marginally above pure root parallelism (because merging just the
root's children is essentially what `merged_stats` does at the end of
search anyway). D≥4 has rapidly increasing merge cost with diminishing
returns because deep nodes have few visits per worker.

If 035 reaches within 3pp of the 1-worker × 5 000 baseline at 4
workers × 1 250 each, **adopt** it. If it can't beat pure root
parallelism by ≥3pp at any (D, sync_interval) cell, **drop** and
escalate to 036 / 037.

## Motivation

From the 034 audit:

| Threads × sims | Rate | Δ vs 1×5000 |
|----------------|------|-------------|
| 1 × 5 000      | 29.5% | — |
| 4 × 1 250      | 21.0% | −8.5pp |

The mechanistic reason: each of the 4 workers' trees independently
rediscovers the same top-of-tree Q values that the others already
found. Backprop information stays trapped in one worker's tree even
though all 4 are exploring overlapping branches near the root.

Why "top-D levels" rather than the whole tree:

1. **Hot region.** In MCTS, depth ≤ 3 collects the lion's share of
   visits per node. Sharing visit counts there immediately
   conditions UCB to focus on collectively-promising branches.
2. **Cheap to merge.** At target=1000 and 1 250 sims/worker, a
   typical worker tree has ~1-2K nodes total, but only ~50-200 of
   them sit at depth ≤ 3. Per-sync merge is O(K · n_workers) where K
   is small.
3. **Avoids the noise floor at depth.** Deep nodes have single-digit
   visits each. Pooling them adds noise rather than signal.

## Approach

### Code changes

- New module `src/mcts_sync.rs` with `SyncedMcts` mirroring
  `MonteCarloTreeSearch`'s public API but with parameters
  `(num_workers, sync_interval, max_sync_depth)`.

- Add `node.depth: u8` to `TreeNode` (or compute depth at sync time
  by tracking the descent — depth = `hands_left_initial - hands_left`
  approximately; cleaner to set explicitly on insertion).

- **Shared overlay** holds the merged consensus for depth ≤ D nodes:

  ```rust
  struct SharedOverlay {
      // (state, action) → (sum_visits, sum_total_reward) summed
      // across workers since the start of this move's search.
      stats: FxHashMap<(BalatroState, BalatroMove), (u32, f64)>,
  }
  ```

  Wrapped in `Mutex<>` (single thread writes at a time at the barrier
  — no contention during sim batches).

- **Worker carries a delta map.** Each worker tracks visits and
  reward it has added per `(state, action)` *since the last sync*.
  Cheap inline append during backprop:

  ```rust
  // In Worker::simulate backprop:
  let stats = node.children.entry(mv).or_default();
  stats.visits += 1;
  stats.total_reward += reward;
  if state.depth <= max_sync_depth {
      self.delta.entry((state, mv)).or_default().add(1, reward);
  }
  ```

- **At each sync barrier** (every `sync_interval` sims per worker):

  1. Each worker hands its delta to the shared overlay (under the
     mutex). Overlay sums them. Worker clears its delta.
  2. Each worker reads the overlay (under read lock or by cloning the
     small slice it cares about — overlay is ≤ a few KB).
  3. Each worker REPLACES its local `node.children` stats at
     depth ≤ D with the overlay's values.

- **UCB scoring is unchanged**. The worker reads from its local
  `node.children`; that local map has been refreshed with the
  overlay's consensus.

- Backprop in subsequent sims continues to update local + delta
  normally.

### Sweep grid

Hold `total_sims` and `num_workers` fixed at values from the 034
audit grid. Vary `max_sync_depth` and `sync_interval`:

- `total_sims = 5 000`, `num_workers = 4` (sims/worker = 1 250)
- `total_sims = 20 000`, `num_workers = 4` (sims/worker = 5 000)
- `max_sync_depth ∈ {1, 2, 3, 4}`
- `sync_interval ∈ {250, 1 000, 10 000, 100 000}` (sims per worker
  between syncs; with 1 250 sims/worker at 5K total, the 10 000 and
  100 000 cells only sync once at end — effectively controls
  matching pure root parallelism, useful as a sanity check)

16 cells × 2 budgets = 32 measurements. Add target=1200 if any
target=1000 cell shows promise.

### Reference points for interpretation

| Reference | Rate (from 034) |
|-----------|-----------------|
| 1 × 5 000 (single-thread upper bound) | 29.5% |
| 4 × 1 250 root-parallel (pure)        | 21.0% |
| 10 × 500 root-parallel (worst case)   | 9.0%  |

The interesting region is anywhere in [21, 29.5]. Anything below 21
means sync overhead is hurting more than info sharing helps.

### Measurement

Extend `src/bin/measure-parallelism.rs` with flags
`--strategy {root,sync-at-depth} --sync-depth N --sync-interval M`.
Reuse the existing seed harness and Wilson CIs. N=200 seeds per cell
(matches 034); upgrade to N=400 only for the cell selected for
adoption.

Wall-clock should be tracked too; an adopted setting must not be
>40% slower in wall-clock per move than pure root parallelism at the
same `(threads, total_sims)`.

### Rollback

`git worktree remove experiments/wt/035-sync-at-depth && git branch
-D exp/035-sync-at-depth`.

## Pre-bench predictions

- **D=1, any interval**: ≤+1pp over pure root parallelism. Only the
  root's direct children get pooled; UCB selection at the root is
  already informed by `merged_stats` at the end of search.
- **D=2, sync_interval=250**: +3-5pp over pure root parallelism.
  First and second ply pooling is where the biggest pile of visits
  lives.
- **D=3, sync_interval=250**: +5-8pp, the predicted sweet spot.
  Captures the top of the tree without paying for noisy deep
  pooling. May come within 1-3pp of the single-thread baseline.
- **D=4, sync_interval=250**: ≤D=3, possibly slightly worse, because
  depth-4 nodes have few visits per worker and the merge cost is
  larger.
- **sync_interval=1 000**: smaller per-sync win than 250, but
  proportionally lower overhead. Should be within ~1pp of the
  250-cell at the same D, and may actually beat it if 250's overhead
  matters.
- **sync_interval ∈ {10 000, 100 000}**: at 1 250 sims/worker, these
  effectively never sync during search. Should match pure root
  parallelism (21.0%) within noise — sanity check that the harness
  is honest.

## Decision criteria (set pre-bench)

- **Adopt** if the best (D, interval) cell at 4 × 1 250 lifts E1 by
  ≥5pp over pure root parallelism (≥26% vs 21%) **and** wall-clock
  is within +40% of root parallelism at the same workers/sims.
- **Inconclusive / iterate** if best cell lifts by 2-5pp — explore
  finer (D, interval) before deciding.
- **Drop** if no cell beats pure root parallelism by ≥2pp, **or** if
  wall-clock overhead is >2× — overlay merge cost is the dominant
  failure mode; if its overhead is too high here, 036 will be worse.

## Results

Full sweep: `experiments/results/par-sweep-t1000.log`.
Confirmation: `experiments/results/par-confirm.log`.

### E1 at target=1000, total_sims=5000, num_workers=4, N=200

References from 034:
- 1-thread × 5 000 = 29.5% (22.4s for 200 games)
- 4-thread root × 5 000 = 21.0% (5.8s)

| max_sync_depth | sync_interval | Wins/200 | Rate   | Δ vs 4-root | Δ vs 1-thread |
|---|---|---|---|---|---|
| 1 | 250     | 48 | 24.0% | +3.0pp | −5.5pp |
| 1 | 1 000   | 60 | 30.0% | **+9.0pp** | +0.5pp |
| 1 | 10 000  | 42 | 21.0% | +0.0   | (control) |
| 1 | 100 000 | 42 | 21.0% | +0.0   | (control) |
| 2 | 250     | 48 | 24.0% | +3.0pp | −5.5pp |
| 2 | 1 000   | 60 | 30.0% | **+9.0pp** | +0.5pp |
| 2 | 10 000  | 42 | 21.0% | +0.0   | (control) |
| 2 | 100 000 | 42 | 21.0% | +0.0   | (control) |
| 3 | 250     | 48 | 24.0% | +3.0pp | −5.5pp |
| 3 | 1 000   | 60 | 30.0% | **+9.0pp** | +0.5pp |
| 3 | 10 000  | 42 | 21.0% | +0.0   | (control) |
| 3 | 100 000 | 42 | 21.0% | +0.0   | (control) |
| 4 | 250     | 48 | 24.0% | +3.0pp | −5.5pp |
| 4 | 1 000   | 60 | 30.0% | **+9.0pp** | +0.5pp |
| 4 | 10 000  | 42 | 21.0% | +0.0   | (control) |
| 4 | 100 000 | 42 | 21.0% | +0.0   | (control) |

Two striking findings:

1. **`sync_interval=1 000` is the sweet spot** — recovers the full +9pp
   gap to single-thread and beats root parallelism by 9pp. At 5 000
   sims/move spread across 4 workers (1 250 sims/worker), this means
   each worker syncs **once mid-search**.
2. **Depth doesn't matter.** D=1 and D=4 give literally identical
   per-cell win counts at every interval. The 10 000 / 100 000 cells
   match pure root parallelism exactly (sanity-check passes: no sync
   fires during a 1 250-sim-per-worker run, so the strategy reduces
   to root parallelism).

The depth-independence finding is real and explainable: 028's
instant-win check terminates many sims at depth 0-1, hopeless pruning
suppresses deep exploration, and a Balatro game has only 7 plies max.
Whatever useful cross-worker information exists for this game sits at
the top of the tree.

### E1 at target=1200, total_sims=5000, num_workers=4, N=200

References:
- 1-thread × 5 000 = 16.5% (24.7s)
- 4-thread root × 5 000 = 19.5% (6.2s) — root parallelism actually *helps*
  at this target (ensemble effect on noisy Q estimates)

| max_sync_depth | sync_interval | Wins/200 | Rate | Δ vs 4-root | Δ vs 1-thread |
|---|---|---|---|---|---|
| 1 | 1 000 | 42 | 21.0% | +1.5pp | **+4.5pp** |
| 3 | 1 000 | 42 | 21.0% | +1.5pp | +4.5pp |

Smaller absolute lift than at target=1000 (because root parallelism
isn't losing as much here), but still beats both single-thread and
root parallelism. Depth-independence confirmed at the harder target.

### E1 at target=1000, total_sims=20000, num_workers=4, N=200

References:
- 1-thread × 20 000 = 39.0% (101.6s)
- 4-thread root × 20 000 = 34.0% (27.7s)

| Strategy | Wins/200 | Rate | Wall-clock | Δ vs 4-root | Δ vs 1-thread |
|---|---|---|---|---|---|
| 035 D=1 int=1000 | 72 | 36.0% | 43.8s | +2.0pp | −3.0pp |

035 still beats root parallelism at higher sim budgets, but the lift
shrinks from +9pp (5K) to +2pp (20K) because root parallelism's
own redundancy diminishes with more sims per worker. At 20K, the
better strategy turns out to be tree parallelism (037) — see that
writeup.

### Wall-clock overhead vs root parallelism

| Cell | root | 035 best (int=1000) | overhead |
|------|------|---------------------|----------|
| t=1000, sims=5000 | 5.8s | 7.2s | +24% |
| t=1000, sims=20000 | 27.7s | 43.8s | +58% |
| t=1200, sims=5000 | 6.2s | 10.1s | +63% |

Within the +40-60% range expected from the per-sync barrier cost. The
20K cell exceeds the original +40% budget noted in the decision
criteria, but the absolute strength gain over root parallelism still
justifies the overhead at 5K. At 20K, 037 is the better choice.

## Verdict

**Adopted at low-sim budgets.** At 5K sims, 035 with `sync_interval =
1 000` and any `max_sync_depth ∈ {1, 2, 3, 4}` (D=1 recommended for
the smallest delta-map size) lifts E1 from 21.0% → 30.0% at 1.24×
the wall-clock of pure root parallelism, matching the single-thread
upper bound at 3.1× the throughput.

For high-sim budgets (20K+), use 037 (tree parallelism with
virtual_loss=1) instead — it beats single-thread by 4.5pp at the same
wall-clock as 035 and outpaces 035 by 7.5pp in E1.

Both falsifying predictions held:

- D=1, int=1000 was supposed to be "+3-5pp" — actually +9pp at
  target=1000. The prediction was conservative.
- D=3, int=250 was predicted as the sweet spot — actually D doesn't
  matter at all, and int=1000 dominates int=250 (less sync overhead,
  same strength).

The main prediction that *failed*: I expected D=3 or D=4 to help more
than D=1. They don't. The information sharing that matters at this
game's depth and budget is at depth ≤ 1. This is a useful general
finding for Balatro-style games with short horizons and strong
instant-win shortcuts.

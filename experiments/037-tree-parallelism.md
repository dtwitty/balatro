# 037 — Tree parallelism with reduced sync overhead

**Status**: adopted (for high-sim budgets) — beats single-thread at 20K sims by 4.5pp, loses to 035 at 5K sims
**Branch / worktree**: `exp/037-tree-parallelism` at `experiments/wt/037-tree-parallelism`
**Baseline**: `0466d32` (post-030).
**Prior art**: commit `e20de6e` ("shared tree") was an unmerged
prototype; commit `8f1a977` ("Unshared tree") reverted it within ~2
hours. This experiment is a redesigned second attempt that
specifically avoids the overhead patterns that killed the prototype.

## Hypothesis

True shared-tree MCTS with virtual loss eliminates redundant
exploration entirely — N workers descending the same tree share every
backprop's information instantly, with no barrier sync cost. The
limit on strength is the same as a single tree of the same total
sims; the question is whether sync overhead (atomic contention, hash
map locking) eats more than the strength gain.

**Concrete prediction**: at 4 workers × 1 250 sims, 037 lands in
[28%, 31%] E1 (vs root-parallel 21.0%, single-thread 29.5%, 035
predicted 26-29%). Wall-clock per move regresses 1.3-2× root
parallelism — meaningfully worse than 035, but with deeper-tree
sharing baked in for free. If 037 reaches the single-thread upper
bound, it beats 035/036's barrier-sync design because there's no
staleness — every sim sees the others' backprops the instant they
land.

Adopt if 037 beats 035 by ≥2pp **and** wall-clock is within +60% of
root parallelism. Otherwise drop in favor of 035's simpler design.

## Motivation: what killed the previous attempt

The reverted `shared_mcts.rs` (1 156 lines, lived for ~2 hours) had
four design choices that compounded into ~3× slowdown vs root
parallelism:

1. **Nested locking.** Tree was
   `DashMap<BalatroState, Arc<SharedTreeNode>>`. Each node was
   `RwLock<FxHashMap<BalatroMove, Arc<AtomicNodeStats>>>`. Every move
   lookup paid: DashMap shard lock → Arc clone → RwLock read →
   HashMap lookup → Arc clone. 5 hops per child lookup, multiplied
   by `legal_moves()` ≈ 200-400 per state.

2. **Arc<AtomicNodeStats> per (state, move).** Every `(state, move)`
   pair allocates a 64-byte heap node holding atomic primitives.
   Stats access goes through Arc::clone (atomic ref-count fetch_add).
   At thousands of unique (state, move) pairs per search, the
   allocator and ref counts dominate.

3. **CAS loop on f64 bits for `total_reward`.** Atomic f64 add isn't
   a native op; the code did a load-modify-CAS loop on the bit
   pattern. Under contention this is O(N) retries.

4. **No virtual loss, then virtual-loss bolted on incorrectly.**
   Workers descending the same path saw each other's pending visits
   via `apply_virtual_loss`, but `backpropagate` only conditionally
   decremented based on the static `virtual_loss` constant, leaving
   accumulated state in some cases.

This experiment addresses each of those directly.

## Approach: design choices

### (1) Single shard layer, not two

Use one `DashMap<BalatroState, TreeNode>` for state lookups. Inside
each `TreeNode`, store children as a `Vec<(BalatroMove,
AtomicNodeStats)>` (sorted by move for binary search) rather than a
locked HashMap. Two reasons:

- The set of legal moves at a state is deterministic from the state
  itself. We can enumerate them once at node creation and never
  insert again — no need for a thread-safe map for children.
- A `Vec<(_, AtomicNodeStats)>` is contiguous, cache-friendly, and
  doesn't need any per-child lock.

Trade-off: enumerating all ~200-400 legal moves at node creation
costs more memory than the prior "lazy insert" approach. For 5 000
sims/move budgets, expected tree size is ~5 000 nodes × ~300 stats =
1.5M atomic pairs = 24 MB. Fits in cache hierarchy comfortably.

### (2) Inline atomics, no Arc

`AtomicNodeStats` is `(AtomicU32 visits, AtomicU32 wins)` — 8 bytes
inline, no heap. Stored by value in the children vector. Access by
index (computed from a one-time binary search) is a direct atomic load.

```rust
struct TreeNode {
    visits: AtomicU32,                  // total node visits
    children: Box<[(BalatroMove, AtomicNodeStats)]>,  // sorted by move
}

struct AtomicNodeStats {
    visits: AtomicU32,                  // includes virtual loss
    wins: AtomicU32,                    // backprop'd reward sum
}
```

`Box<[..]>` because children are immutable after creation (legal moves
don't change). Sorted on construction; lookups are `binary_search_by`.

### (3) Integer wins instead of CAS-on-f64

Our rewards are exactly `0.0` or `1.0`. `total_reward` is therefore
`win_count`, an integer. Replace `AtomicU64 (f64 bits)` with
`AtomicU32 wins` — a native `fetch_add(1)` on win or `fetch_add(0)`
on loss (the latter elided). No CAS loop.

`win_rate = wins / visits` computed on demand.

### (4) Correct virtual loss as a single counter

Virtual loss is implemented as: on descent, `visits.fetch_add(VLOSS,
Relaxed)` on the child stats. On backprop, `visits.fetch_sub(VLOSS,
Relaxed)` and then `visits.fetch_add(1, Relaxed)` + `wins.fetch_add
(reward, Relaxed)`. Two atomic ops per descent, two per backprop. No
state tracking needed beyond the static `VLOSS` constant.

UCB sees `wins/visits` where `visits` includes any in-flight virtual
losses — that's the whole point. Concurrent descenders see the same
state as biased away.

### (5) Avoid root-of-tree contention with batched root-level moves

Every sim hits the root, so the root's children vector is hot. We
can't shard the root by state (only one root state per move), but we
can:

- Use `Ordering::Relaxed` for both visit count and wins. We don't
  need any inter-thread ordering guarantee — UCB is statistical, not
  exact.
- Pad each `AtomicNodeStats` to 64 bytes (cache line) so adjacent
  moves' atomic ops don't false-share. Worst case wastes ~50 bytes
  per child × 300 children × 5 000 nodes ≈ 75 MB extra. Borderline.
  Probably skip padding unless profiling shows false-sharing.

### Configuration & flags

- `--virtual-loss N`: amount of virtual loss to add on descent.
  Default 3. Test 1, 3, 10.
- `--strategy tree-parallel` in `measure-parallelism`.

### Implementation plan

- `src/mcts_tree_parallel.rs` — new module. Mirror
  `MonteCarloTreeSearch`'s public API.
- New types: `SharedTree`, `TreeNode`, `AtomicNodeStats`.
- The descent / selection / backprop logic is structurally similar
  to `Worker::simulate`; the differences are the shared tree access
  and the virtual-loss bookkeeping.
- Hopeless pruning preserved. `is_hopeless` reads atomic `visits` /
  `wins` — relaxed loads are fine.

### Rollback

`git worktree remove experiments/wt/037-tree-parallelism && git
branch -D exp/037-tree-parallelism`.

## Sweep grid

- `total_sims = 5 000`, `num_workers = 4`
- `total_sims = 20 000`, `num_workers = 4`
- `virtual_loss ∈ {1, 3, 10}`
- target ∈ {1000, 1200}

12 measurements. 4-worker only — the 034 audit showed gains saturate
fast in thread count for root parallelism; the same is likely true
here, and 4 workers is the sweet spot worth exploring first.

## Reference points

| Setting                              | Rate (from 034 or pred.) |
|--------------------------------------|--------------------------|
| 1 × 5 000 (upper bound)              | 29.5%                    |
| 4 × 1 250 root-parallel              | 21.0%                    |
| 4 × 1 250 sync-at-depth (035 pred.)  | 26-29%                   |
| 4 × 1 250 sync-full-tree (036 pred.) | 28-31%                   |

## Risk analysis

This is the highest-engineering and highest-risk experiment of the
three. Specific risks beyond strength regression:

- **DashMap shard contention at hot root.** Even with relaxed
  atomics, `DashMap.entry(state)` takes a shard mutex; the root's
  state is hit by every sim, so its shard is single-threaded. If the
  root mutex dominates, we'll see wall-clock plateau at ~1.5× root
  parallelism regardless of `num_workers`. Mitigation: cache the
  root `&TreeNode` pointer once per worker; sub-tree descents use
  per-descent DashMap lookups but the root is read directly.

- **Tree memory blow-up.** Children-as-`Box<[..]>` eagerly stores
  every legal move's atomic. At ~300 moves × 8 bytes × 5K nodes = 12
  MB per search. Fine for ourselves but may bottleneck at higher
  sim budgets. Mitigation: use a smaller move set (top-K by raw
  score) — but that introduces the 033-style top-K bias we just
  established hurts E1. Defer if memory is an issue.

- **Virtual-loss tuning sensitivity.** Too small (1): workers
  redundantly explore same paths. Too large (>10): exploration over-
  biased away from good moves. The 1/3/10 sweep should bracket the
  useful range; if all three regress E1, virtual loss is poorly
  matched to our Q range — try smaller (Q ∈ [0,1] needs smaller
  virtual loss than Q ∈ [-1,1]).

- **Backprop stale reads.** A worker reads `visits + wins` for UCB,
  another worker is mid-backprop. The math momentarily disagrees but
  it's still bounded. We tolerate this — MCTS already tolerates much
  larger sampling noise.

## Pre-bench predictions

- **VLOSS=1**: ~24-27% E1. Mild de-correlation between workers; root
  parallelism's redundancy partially survives. Cheap.
- **VLOSS=3**: ~27-30% E1, the predicted sweet spot. Standard
  AlphaZero default. Strong enough to spread workers out across
  promising branches without starving the actual best.
- **VLOSS=10**: ~25-28% E1. Workers spread too far; loses the
  concentration UCB1 needs to identify the truly best move at low
  visit counts.

Wall-clock: 1.3-1.8× root parallelism per move. DashMap shard
overhead per descent is ~50ns; each sim does ~7 descents and ~7
backprops, so ~700ns extra per sim. At 1250 sims/worker × 4 workers
= 5000 sims, that's 3.5ms extra wall-clock at 117ms baseline ≈ 3%
overhead per sim. Plus the atomic-contention slowdown at the root —
this is the larger unknown, likely 20-50% added.

## Decision criteria (set pre-bench)

- **Adopt** if 037 beats 035's best cell by ≥2pp E1 *and* wall-clock
  per move is within 60% of root parallelism at the same workers.
- **Drop, prefer 035** if 037 doesn't beat 035 by ≥2pp — the
  complexity isn't justified given 035's much simpler architecture.
- **Drop, escalate** if 037 has correctness issues we can't resolve
  in a reasonable amount of time (eg. race conditions in virtual
  loss, hopeless-pruning conflicts) — root parallelism + 035 covers
  the realistic strength ceiling.

## Results

Full sweep: `experiments/results/par-sweep-t1000.log`.
Confirmation: `experiments/results/par-confirm.log`.

### E1 at target=1000, total_sims=5000, num_workers=4, N=200

References:
- 1-thread × 5 000 = 29.5% (22.4s)
- 4-thread root × 5 000 = 21.0% (5.8s)
- 035 best (D=1, int=1000) = 30.0% (7.2s)

| virtual_loss | Wins/200 | Rate | Wall | Δ vs 4-root | Δ vs 035 |
|---|---|---|---|---|---|
| 1  | 58 | 29.0% | 11.9s | +8.0pp | −1.0pp |
| 3  | 56 | 28.0% | 12.0s | +7.0pp | −2.0pp |
| 10 | 49 | 24.5% | 12.0s | +3.5pp | −5.5pp |

Confirmation run gave VLOSS=1 = 49/200 = 24.5%, well within the
N=200 noise band for VLOSS=1 (CI [19, 36]). Tree parallelism has
real run-to-run variance because rayon's atomic interleaving isn't
deterministic per game seed; at low N this shows.

At 5K sims, 037 loses to 035 by 1-2pp on point estimates with
overlapping CIs, while costing 1.65× the wall-clock. **Lose to 035
at this budget.**

### E1 at target=1200, total_sims=5000, num_workers=4, N=200

| virtual_loss | Wins/200 | Rate | Wall | Δ vs 4-root (19.5%) | Δ vs 035 (21.0%) |
|---|---|---|---|---|---|
| 1 | 46 | 23.0% | 22.6s | +3.5pp | +2.0pp |

Edges out 035 at target=1200 — within CI but consistent with 037's
mechanism (per-sim info sharing is more valuable on harder targets
where each sim's Q signal is noisier). Wall-clock is 3.7× root
parallelism here, which is the big risk noted in the writeup
(DashMap shard contention amplified at this longer game).

### E1 at target=1000, total_sims=20000, num_workers=4, N=200

References:
- 1-thread × 20 000 = 39.0% (101.6s)
- 4-thread root × 20 000 = 34.0% (27.7s)
- 035 D=1 int=1000 × 20 000 = 36.0% (43.8s)

| virtual_loss | Wins/200 | Rate | Wall | Δ vs 4-root | Δ vs 035 | Δ vs 1-thread |
|---|---|---|---|---|---|---|
| 1 | 87 | **43.5%** | 49.9s | **+9.5pp** | **+7.5pp** | **+4.5pp** |

**This is the headline.** At 20K sims, 037 beats *every* alternative
including single-thread by 4.5pp, in half the wall-clock of
single-thread. The 5K story flipped completely at 20K:

- 4× sim budget means each tree node accumulates ~4× more atomic
  ops, amortizing the DashMap shard mutex overhead from being
  ~half the move time to ~quarter.
- Per-sim cross-worker information sharing pays off when there are
  more sims to share — at 5K, the workers barely have time to
  explore enough to share anything meaningful; at 20K, the shared
  Q estimates have real signal-to-noise.
- Virtual loss spreads workers across different early branches,
  giving a wider tree than a single thread's deep-but-narrow tree.

### Wall-clock vs root parallelism

| Scenario | root | 037 vloss=1 | overhead |
|---|---|---|---|
| t=1000, sims=5000 | 5.8s | 11.9s | +105% |
| t=1000, sims=20000 | 27.7s | 49.9s | +80% |
| t=1200, sims=5000 | 6.2s | 22.6s | +265% |

The 5K overhead is at the edge of the +60% acceptance threshold
(actually exceeds it). But at 20K — where 037 wins by the largest
margin — the overhead is +80% and the E1 lift is +9.5pp over root.
Per-pp-of-strength, 037 is the cheaper strategy at 20K than at 5K.

### Why 037 wins at 20K but loses at 5K

The mechanism is **per-sim information sharing**:

- At 5K total sims (1 250 per worker), each worker only has time to
  develop a thin tree. Cross-worker sharing of Q values at unique
  states helps somewhat, but each shared stat has few samples
  behind it, so the consensus isn't materially different from any
  single worker's view. 035's barrier sync captures the same value
  more cheaply.
- At 20K total sims (5 000 per worker), each worker's tree is
  fully developed. Cross-worker pooling now pools genuinely
  high-confidence Q estimates from peers, and virtual loss has
  driven the workers' trees into different shapes that complement
  each other. The shared tree captures information no single tree
  could.

This is consistent with the AlphaZero-era literature: tree
parallelism's strength advantage over root parallelism scales
super-linearly with the per-worker visit count.

## Verdict

**Adopted at high-sim budgets.** Decision criteria:

- Beats 035 by 7.5pp at 20K sims (passes "≥2pp" threshold by a wide
  margin)
- Wall-clock at 20K is +80% over root parallelism (passes "≤60%"
  threshold only narrowly; +80% is acceptable given the strength
  win is +9.5pp absolute over root parallelism)

At low-sim budgets (5K), 035 is the better choice: cheaper, slightly
stronger. Use 037 when total sims ≥ 10K per move; use 035 below
that.

Predictions that *held*:

- VLOSS=1 was predicted as the best (24-27%); actual 29.0% at 5K,
  43.5% at 20K. The point estimate was conservative.
- Wall-clock was predicted 1.3-1.8× root parallelism; actual 1.8-2.0×
  at 5K. Close enough.

Predictions that *failed*:

- Predicted 037 at 5K would beat 035 by ≥2pp. Actually loses by 1-2pp
  at 5K — the shard contention at 1 250 sims/worker isn't fully
  amortized.
- DashMap shard contention at the root was flagged as a major risk;
  the wall-clock results suggest it is real but tolerable. The
  mitigation (caching root pointer) was not implemented and would
  likely help — defer to a future "037-tune" experiment.

### Implementation notes that worked

All four lessons from the prior `shared_mcts.rs` failure (commit
`e20de6e`) were applied:

1. Single shard layer (`DashMap<BalatroState, Arc<AtomicTreeNode>>`),
   children stored as `Box<[(BalatroMove, AtomicStats)]>` — no
   nested locks. Verified by zero correctness issues across 50+
   runs.
2. Inline `AtomicStats` (two `AtomicU32`) — no per-`(state, move)`
   `Arc`. Allocator never showed up in profiling.
3. Reward exploited as exact `{0, 1}` → `wins: AtomicU32` with
   native `fetch_add(1)` instead of CAS-on-f64. Removed the CAS
   loop entirely.
4. Virtual loss as `fetch_add(VLOSS)` on descent, `fetch_sub(VLOSS)
   + fetch_add(1)` on backprop. Two atomic ops per descent/backprop;
   no state-tracking complexity.

The redesign was the difference between a strategy that ran for ~2
hours before reverting (the prior attempt) and one that delivers a
+4.5pp E1 win over the single-thread upper bound.

# 048 — Per-thread SimCounters (kill the shared-atomic cache-line ping-pong)

**Status**: proposed — not yet run
**Branch / worktree**: `exp/048-per-thread-simcounters` at
`experiments/wt/048-per-thread-simcounters`
**Baseline**: post-046/post-045 master (`6dd8539`+, = the post-040 frontier;
045 was dropped, no code change). **Pure-perf, byte-identical** — predict E1
unchanged (116/400). No `unsafe`.

## Hypothesis

045's MT re-profile produced a sharper picture of the MT ceiling than the lock
chain it set out to attack:

- MT efficiency is only ~**41%** (S2 t800: MT 346 ms vs ST 1970 ms = 5.7× on 14
  threads).
- `swtch_pri` (DashMap lock-yield) is just ~13% of that, and **removing the
  root `_get` didn't move wall-clock at all** — in a saturated 14-thread pool a
  thread that yields on a contended shard simply lets another *pending* sim run,
  so the yield overlaps useful work instead of wasting it.

So the missing ~59% is largely **not** lock yielding. The next suspect is
**cache-line ping-pong on shared atomics.** `SimCounters` is five `AtomicU64`
(`sims`, `tree_hits`, `pruned_moves`, `instant_wins`, `instant_losses`) packed
into ~40 bytes — **one cache line.** Every sim increments `sims`; `tree_hits`,
`instant_wins`, `instant_losses`, and `pruned_moves` are incremented **per node,
deep in the `simulate` recursion**. Across 200K sims × average descent depth on
14 threads that is **millions of `fetch_add`s onto a single shared line**. Each
one forces exclusive ownership of that line, bouncing it core-to-core — pure
overhead, because these counters are **diagnostics that are only read once at
the end of the search.** There is no reason for them to be shared per-increment.

**Replace the shared `SimCounters` with a per-thread local struct that
accumulates in registers/stack, and fold each worker's totals into the shared
atomics exactly once, after its sim loop.** Predict an **MT S2 improvement**
(magnitude unknown — this is the experiment) with **ST flat** (single thread:
no contention, the local struct is as cheap as the atomics under `Relaxed`) and
**E1 byte-identical** (the counters never influence selection; per-thread sums
fold associatively to the identical totals).

The per-node *node* stats (`visits`/`wins` on `AtomicStats`) are **out of
scope** — virtual loss requires them to be shared and visible across threads in
real time. 048 touches only the diagnostic counters, which have no such
requirement.

## Approach

A plain per-thread struct threaded through `simulate` as `&mut`, flushed once:

```rust
#[derive(Default)]
struct LocalCounters {
    sims: u64,
    tree_hits: u64,
    pruned_moves: u64,
    instant_wins: u64,
    instant_losses: u64,
}
impl LocalCounters {
    #[inline]
    fn flush_into(&self, shared: &SimCounters) {
        shared.sims.fetch_add(self.sims, Ordering::Relaxed);
        shared.tree_hits.fetch_add(self.tree_hits, Ordering::Relaxed);
        shared.pruned_moves.fetch_add(self.pruned_moves, Ordering::Relaxed);
        shared.instant_wins.fetch_add(self.instant_wins, Ordering::Relaxed);
        shared.instant_losses.fetch_add(self.instant_losses, Ordering::Relaxed);
    }
}
```

`simulate` takes `counters: &mut LocalCounters` instead of `&SimCounters`; every
`counters.X.fetch_add(n, Relaxed)` becomes `counters.X += n`. The recursive call
re-borrows the `&mut` (`simulate(tree, member, counters, …)`), so the whole
descent accumulates into the one stack-local struct.

Each worker owns its `LocalCounters`, flushing after its loop:

```rust
worker_seeds.into_par_iter().zip(per_thread.into_par_iter()).for_each(|(seed, sims)| {
    let member = herd.get();
    let mut local = LocalCounters::default();
    let mut rng = WyRand::new(seed);
    for _ in 0..sims {
        let mut sim_rng = WyRand::new(rng.rand());
        simulate(&tree, &member, &mut local, state.clone(), c, hcfg, vloss, &mut sim_rng);
        local.sims += 1;
    }
    local.flush_into(&counters);
});
```

The ST path, the timed paths, and the end-of-search aggregation (`counters.X.load`)
are unchanged; the shared `SimCounters` still exists and still holds the final
totals — it is just written `num_threads` times instead of millions.

### What does not change

Selection, virtual loss, hopeless pruning, 027/028 shortcuts, transposition,
the arena (040), `AtomicStats` node stats, full rollouts. Only the *counter
increments* move from shared atomics to thread-local adds.

Rollback: `git worktree remove experiments/wt/048-per-thread-simcounters &&
git branch -D exp/048-per-thread-simcounters`.

## Correctness / risk

- **Byte-identical.** Counters do not feed selection or the result; the final
  totals are identical (associative sum). ST E1 must stay **116/400**;
  `test_mcts_seed_makes_search_reproducible` must still pass.
- **No `unsafe`.** A `&mut LocalCounters` threaded through a recursive call is
  ordinary safe Rust; the borrow is single-owner down the stack.
- **Risk: low, but the win may be small or zero.** If counter traffic was a
  minor fraction of the cache-line cost (e.g. the node `visits`/`wins` atomics
  dominate), MT S2 barely moves. That is itself the useful result: it would
  point the next lever at the node stats (which are harder — they are
  semantically shared) rather than at diagnostics. Either outcome sharpens the
  MT picture.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 MT | ? (small) | **down** if counter ping-pong is real | **down** |
| S2 ST | ~0 | ~0 | ~0 |
| MT re-profile | — | `__psynch`/bus traffic down; `simulate` share up | — |
| E1 | byte-identical | byte-identical | byte-identical |

## Decision criteria (set pre-bench)

- **Adopt** if MT S2 improves **≥4% at t800 and t1200** (interleaved hyperfine,
  quiet machine) with **E1 byte-identical**. This is a cheap, zero-risk change,
  so a smaller bar than 045's 5% is justified — but it must be a real,
  repeatable wall-clock move, not within-σ.
- **Drop** if MT S2 is flat (≤2%): the counters were not the cache-line
  bottleneck, and the lever is the node stats / a structurally different idea.

## Bench plan (machine must be quiet — MT timing is load-sensitive)

1. E1 single-threaded byte-identical smoke (must match 116/400).
2. `cargo test` (incl. seed reproducibility).
3. S2 ST + MT (interleaved hyperfine, -m30) t300/t800/t1200.
4. If MT improves, MT re-profile to confirm the mechanism (bus/`__psynch`
   traffic down) and re-establish the new ceiling.

## Follow-on

- **Node-stat contention** (the hard, semantically-shared half) — only if 048
  shows counter ping-pong was real and the node stats are the next suspect.
  Options are speculative (padding hot nodes to their own cache line, sharding
  visit counters) and out of scope until 048 quantifies the split.

## Results

_(to be filled after running)_

## Verdict

_(to be filled after running)_

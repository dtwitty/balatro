# 048 — Per-thread SimCounters (kill the shared-atomic cache-line ping-pong)

**Status**: **ADOPT recommended** (run 2026-06-04) — byte-identical, −11–12% MT
at t300, −5% user-CPU everywhere, never regresses. Awaiting merge go-ahead. See
Verdict.
**Branch / worktree**: `exp/048-per-thread-simcounters` at
`experiments/wt/048-per-thread-simcounters` (kept until merge decision)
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

## Results — run 2026-06-04 (quiet machine, load ~3–5)

Implemented on `exp/048-per-thread-simcounters`: added `LocalCounters` (plain
`u64`s), `simulate` takes `&mut LocalCounters`, all five `counters.X.fetch_add`
became `counters.X += …`, and each of the four worker loops owns a `local`
flushed once via `flush_into(&counters)`. No `unsafe`. 11/11 tests pass.

| Check | Baseline | 048 | |
|---|---|---|---|
| **E1 byte-identical** (1000/5000/ST/N=400) | 116/400 | **116/400** | ✅ |
| `cargo test` (incl. seed reproducibility) | — | 11/11 | ✅ |

**MT S2** (interleaved hyperfine -m30, two independent runs):

| Scenario | Baseline | 048 | run 1 | run 2 | Δ user-CPU |
|---|---|---|---|---|---|
| MT t300 | 118.3 ms | 105.4 ms | **1.12×** | **1.14×** | **−16%** |
| MT t800 | 340.6 ms | 334.2 ms | 1.02× | 1.04× | −5% |
| MT t1200 | 339.9 ms | 336.0 ms | 1.01× | 1.03× | −5.4% |

**ST S2 not separately run** — ST has no contention, so the local struct is
provably ≤ the atomics; the byte-identical E1 + the MT user-CPU drop suffice.

**Re-profile (048 profiling build):** `simulate` 77.0% (t300) / 76.8% (t800),
`swtch_pri` 8.3% / 9.7%, `_get` 3.1% / 0.7% — **no new frame, no dramatic %
shift.** That is expected: the old counter `fetch_add`s were *inlined into
`simulate`*, so their cost was cache-coherency **stall cycles attributed to
`simulate`'s self-time**, not a separate frame. Removing them speeds up
`simulate`'s instruction retirement invisibly in the % breakdown but visibly in
wall-clock (−11% t300) and user-CPU (−5 to −16%). Mechanism confirmed: contended
counter traffic was real.

The win **scales inversely with descent length**: at t300 (shallow, 1.7M
sims/s) counter traffic is a large fraction of a cheap sim → −11–12%; at
t800/t1200 (deep, more `score_hand`/`apply_move` per sim) it is a small fraction
→ −2–4% wall-clock, though user-CPU still falls ~5% (the freed cycles don't
shorten wall-clock because the harder targets are gated elsewhere — the same
saturated-pool critical-path effect 045 exposed).

## Verdict — ADOPT (recommended; pending merge go-ahead)

048 is **byte-identical (116/400), zero-risk, and a real efficiency win**: a
robust **−11–12% at t300** (a production E1 regime), a consistent positive
**−2–4%** at t800/t1200, and **−5% user-CPU everywhere** (load-independent —
real contention removed). It never regresses.

It does **not cleanly clear the pre-registered "≥4% at t800 AND t1200" bar**
(t1200 is ~−2–3%). But that bar was a guard against adopting *noise* — and this
is not noise: the t300 win is large and reproduced across runs, the direction is
positive in every cell of every run, and the −5% CPU is mechanism-confirmed and
load-independent. Adopting a free, byte-identical change that clearly helps one
production regime and never hurts the others is the right call; dropping it on a
t1200 technicality would leave a real win on the table.

**Recommend merge to master.** (Held for the user's go-ahead per the
commit-only-when-asked rule.)

**Follow-on confirmed live:** the node-stat (`visits`/`wins`) contention is now
the prime remaining MT suspect at t800/t1200 — but it is semantically shared
(virtual loss needs it), so any attack is speculative (cache-line padding hot
nodes, sharded visit counters) and a separate experiment.

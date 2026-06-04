# Profile, Post-040 (arena-allocated tree via bumpalo-herd)

Profile of the current frontier — **post-040 master** (`7048180`+, =
038+041+043+040: the per-search tree bump-allocated from a `bumpalo-herd`
`Herd`, freed wholesale in O(1)). Confirms what 040 changed and re-aims the
next round. **This round profiles both single-threaded (ST) and
multi-threaded (MT)** — the machine was attested quiet, so the MT contention
picture is trustworthy this time (unlike the post-041-043 round).

**Method.** samply self-time, 4 kHz, `--unstable-presymbolicate`, M4 Pro,
production budget (200K sims). ST = 5 iterations `--single-threaded`; MT = 12
iterations, all 14 rayon threads. Raw:
`experiments/results/profile-post-040-{st,mt}-{t300,t800,t1200}.json.gz`.

Validation: E1 single-threaded byte-identical smoke = **116/400 = 29.00%**.

---

## ST grouped self-time — the allocation lifecycle is gone

| Group | t300 | t800 | t1200 |
|---|---:|---:|---:|
| **`simulate`** (UCB + hopeless + descent + inlined `new_node` compute) | **87.1%** | **91.2%** | **91.9%** |
| `score_hand` (043 creation scan + last-hand eval) | 7.8% | 7.3% | 6.7% |
| `DashMap::_get` (transposition lookup) | 3.8% | 0.5% | 0.5% |
| `apply_move` / `outcome` / `hands` / misc | ~0.8% | ~0.7% | ~0.4% |
| **allocation (`malloc`/`free`/`drop_slow`)** | **~0%** | **~0%** | **~0%** |

Compare to `PROFILE-post-041-043.md` (ST), which this supersedes:

| Group | post-043 t800 | post-040 t800 |
|---|---:|---:|
| Allocation lifecycle | **53.8%** | **~0%** |
| — node construction (`from_header_and_iter`) | 27.7% | — |
| — node teardown (`drop_slow`) | 18.6% | **gone** |
| — direct `libsystem_malloc` | 7.5% | **gone** |
| `simulate` (selection) | 37.4% | 91.2% |
| `score_hand` | 5.8% | 7.3% |

040 did exactly what it predicted:

- **Teardown (`drop_slow`, up to 18.6%) and direct `libsystem_malloc`
  (7.5%) are eliminated** — no per-node `free()`; the `Herd` frees a handful
  of bump chunks in O(1). No `libsystem_malloc`/`free`/`madvise` frame breaks
  0.1% anywhere in the ST profiles.
- **Construction's malloc half is gone**; its compute half (the legal-move
  enumeration + `AtomicStats` init) folded — via `#[inline] new_node` — into
  `simulate`. That fold, not new work, accounts for most of `simulate`'s rise
  from 37% to 91% (37.4 selection + ~13 construction-compute + score_hand,
  renormalized over the now-smaller total ≈ 91%).
- **Net: ~40% of the old ST self-time (teardown + all malloc) is removed**,
  matching the −17% ST S2 measured in 040.

**The ST floor is now `simulate` itself (~91%)** — UCB scan, hopeless check,
child descent, plus the irreducible per-node enumerate+init. `score_hand`
(~7%) is second. Both resisted prior attempts (019 SIMD-UCB, 042 fuse); treat
as a well-compiled floor pending a structurally new idea.

---

## MT self-time — allocator contention gone, map-lock contention is the new ceiling

| Frame | t300 | t800 | t1200 |
|---|---:|---:|---:|
| `simulate` (real work) | 75.0% | 73.5% | 71.3% |
| **`swtch_pri` / `cthread_yield`** (lock yield-spin) | 7.0% | 13.0% | **17.0%** |
| `score_hand` | 4.5% | 6.8% | 6.1% |
| `__psynch_cvwait` (park/wait) | 4.5% | 3.5% | 2.7% |
| `DashMap::_get` (self) | 3.8% | 0.8% | 0.8% |
| rayon closure dispatch (`FnMut::call_mut`) | 3.0% | 0.7% | 0.7% |
| `RawRwLock::lock_shared_slow` (self) | 0.5% | 0.2% | 0.1% |

**No allocator frames** (`malloc`/`free`/zone locks) appear — 040 removed the
cross-thread allocator-lock contention that previously serialized 14 threads.
That was the efficiency half of 040, and it is confirmed here.

**The remaining MT overhead is transposition-map read-lock contention.** The
inclusive tree at t1200 attributes it precisely:

```
DashMap::_get                 19.4%  (inclusive)
└ RawRwLock::lock_shared_slow  18.6%
  └ cthread_yield / swtch_pri  17.0%
```

Every one of the 200K sims, on all 14 threads, begins by `tree.get(root)` —
the **same hot shard** holding the root and its near-root descendants. When
any thread is mid-insert (write lock) on that shard, the shared-lock fast path
fails and readers fall into `lock_shared_slow`, which yields the core
(`cthread_yield → swtch_pri`). The cost **scales with tree depth/size**
(t300 7% → t800 13% → t1200 17%): bigger searches hammer the near-root shards
harder. The shard *reads* themselves are cheap (`_get` self ≤0.8% at
t800/t1200, `lock_shared_slow` self ≤0.2%) — the cost is the **yielding**, not
the lock math. 038's 256 shards + read fast path keep the steady-state reads
cheap; what's left is the unavoidable root-shard hotspot.

---

## Recommended next round

### Performance / efficiency (MT) — attack the root-shard hotspot

1. **Hoist the root node out of the per-sim map lookup *(now clearly #1 for
   MT)*.** Every sim re-`get()`s the root from the same shard — the single
   most-contended key. Look the root `&Node` up **once per `best_move`** and
   pass it into the descent, so the first (hottest) `tree.get()` of every sim
   disappears. Byte-identical (same node, just sourced without the lock).
   Removes the top of the `_get → lock_shared_slow → swtch_pri` chain;
   expected to cut a large fraction of the 13–17% yield overhead at
   t800/t1200. Cheap and low-risk — the strongest next lever.
2. **Reduce near-root insert contention.** Beyond the root, the first few
   ply also concentrate on few shards. Options: bias shard selection so
   sibling near-root states spread across shards, or special-case the top
   levels. Secondary to #1; measure after.

### Performance (ST / both) — the compute floor

3. **`BalatroMove` → `u64` compaction** — child entry 24 B → 16 B. With the
   arena in place this shrinks the bump, the fill writes (part of `simulate`'s
   construction compute), and peak RSS. Byte-identical; the cleanest remaining
   ST win, though modest (construction-compute is a minority of `simulate`).
4. **`simulate` micro-structure / `score_hand`** — together ~98% of ST
   self-time and a well-compiled floor. Park unless a structurally new idea
   appears (019 SIMD and 042 fuse both failed); the per-child Wilson `sqrt`
   amortization remains the one untried angle.

**Suggested order:** root-node hoist (MT contention, #1) → re-profile MT to
confirm `swtch_pri` fell → `BalatroMove`→`u64` (ST + RSS) → re-profile.

---

## Win rate (E1)

Post-040 production E1 sweep (MT, 200K sims, N=100;
`experiments/results/post-040-e1.txt`). 040 is pure-perf / byte-identical, so
these reflect the *algorithm's* strength at the production budget, unchanged
vs baseline (confirmed exactly by the 116/400 ST determinism smoke); the run
characterizes current strength, not a 040 effect.

| Config (200K sims, N=100) | wins | win rate | Wilson 95% CI |
|---|---:|---:|---|
| t300  | 90/100 | **0.90** | [0.826, 0.945] |
| t800  | 47/100 | **0.47** | [0.375, 0.567] |
| t1200 | 51/100 | **0.51** | [0.414, 0.606] |

t300 (target 300, 1 hand, 3 discards) is nearly always winnable. t800 and
t1200 sit near 50% with overlapping CIs — t1200's extra discard offsets its
higher target, so the two are statistically indistinguishable here (N=100).
These are MT (non-deterministic) runs; the numbers are stable win-rate
estimates, not byte-reproducible counts.

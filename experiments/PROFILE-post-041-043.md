# ST Profile, Post-041+043 (single-alloc node + cached instant-win)

Profile of the current frontier — the **041+043 stacked** binary
(`exp/041-043-stack`: single-allocation `triomphe` node with the 028
instant-win verdict cached in its header). Confirms what 041/043 changed and
re-aims the next round.

**Method — single-threaded.** samply self-time, 4 kHz, 5 iterations, M4 Pro,
production budget (200K sims), `--single-threaded`. **MT was deliberately not
re-profiled this round: the machine was under heavy external load (a parallel
`cargo build` of an unrelated repo, load avg ~7–11), which corrupts MT timing
and the stack's MT S2 numbers.** ST self-time is robust to that load (samply
profiles only this process; external load steals wall-time, not the
proportional breakdown) **and** is the right tool for the allocation/compute
question 041/043 actually touch — they do not change the locking, so the MT
sync picture is unchanged from `PROFILE-post-038.md` (~12–14%).

Validation: stack E1 smoke = **116/400 = 29.00%**, byte-identical (so 043's
cached flag and 041's layout preserve results exactly).

Raw: `experiments/results/profile-stack-st-{t300,t800,t1200}.json.gz`.

---

## Grouped ST self-time

| Group | t300 | t800 | t1200 |
|---|---:|---:|---:|
| **Allocation lifecycle** | **31.5%** | **53.8%** | **49.5%** |
| — node *construction* (`from_header_and_iter`: malloc + enumerate + init) | 22.3% | 27.7% | 30.9% |
| — node *teardown* (`drop_slow`: mass dealloc at search end) | 3.9% | **18.6%** | 10.6% |
| — direct `libsystem_malloc` | 5.3% | 7.5% | 8.0% |
| **Selection** (`simulate`: UCB + hopeless + descent, inlined) | 55.2% | 37.4% | 40.5% |
| `score_hand` (043's one-time creation scan + last-hand eval) | 6.5% | 5.8% | 6.6% |
| hand enumeration (now inlined into construction) | 0.1% | 0.1% | 0.1% |

## What 041/043 did, and what's left

- **043 worked:** the per-descent instant-win scan is gone — `score_hand`
  fell from ~13.5% (post-037 ST t300) to ~6.5%, now just the one-time
  creation scan plus last-hand evaluation.
- **041 worked but allocation is still ~half the cost at t800/t1200.**
  Halving the *count* (2 allocs → 1) bought the −8 to −17% S2 win, but the
  profile reveals the cost was never only *creation* — it's the **full
  create-and-destroy lifecycle of ~700K short-lived nodes per search**:
  - **Construction (~28–31%)** is now one frame: malloc + the legal-move
    enumeration (Gosper/`to_cardset`, previously a separate ~12%, now inlined)
    + `AtomicStats` init. Most of this is *compute to fill the slice*, not
    malloc — an allocator can't touch it.
  - **Teardown (`drop_slow`, up to 18.6% at t800)** is newly visible and
    large: dropping the ~700K-node tree at the end of every `best_move` is
    ~700K individual `free()`s. **041 did nothing for this**, and it is the
    single most attackable remaining frame.
- **Selection (`simulate`, 37–55%)** is the other half — and the largest
  single frame at t300. 042 (fuse) and 019 (SIMD-UCB) both failed to move it;
  treat it as a well-compiled floor pending a genuinely new idea.

The headline: **node *teardown* is the new, unaddressed cost**, and it points
straight at an arena.

---

## Recommended next round

### Performance (wall-clock)

1. **040 — arena-allocate the per-search tree *(now clearly #1)*.** Bump-
   allocate nodes from a per-search arena; **drop the whole arena in O(1) at
   search end.** This *deletes the ~10–19% teardown frame outright* (no
   per-node `free()`) **and** removes the per-node malloc from construction.
   Byte-identical. The teardown cost — invisible until this profile — makes
   the arena a bigger win than the post-038 estimate. Map stores an arena
   index instead of the `triomphe::Arc` (also drops the per-descent refcount
   atomics). Highest-leverage remaining item.
2. **Allocator swap (mimalloc / jemalloc)** — one-line `#[global_allocator]`,
   byte-identical. Speeds up *both* the construction malloc **and** the
   teardown `free()` (mimalloc's free is far cheaper than macOS's under
   churn). Cheap to try first; arena supersedes it but is much more work.
3. **Compact `BalatroMove` → `u64`** — `CardSet` is a 52-bit mask in a `u64`,
   so a Play/Discard tag fits in a free high bit. Child entry 24 B → 16 B
   (−33%): a smaller slice to allocate, fill, free, and copy. Byte-identical;
   stacks with the arena.

### Efficiency (parallelism + memory)

4. **Per-thread (thread-local) node arena** — the efficiency-shaped version of
   #1. Each worker bump-allocates from its own arena ⇒ **zero cross-thread
   allocator-lock contention** on the create/free path, which is exactly what
   keeps MT at ~3.7× of 14 cores (post-038). Folds into 040's design as the
   *how*; profiling target is the user/wall ratio, not just per-call S2.
5. **Memory footprint** — at ~700K nodes × hundreds of children, the children
   slices dominate RAM. #3 (`BalatroMove`→`u64`) cuts that a third; an arena
   also packs nodes contiguously (better cache locality, less fragmentation).
   Worth measuring peak RSS as an explicit efficiency metric alongside S2.
6. **Selection compute** — `simulate` is 37–55% but has resisted two attempts
   (019 SIMD, 042 fuse). Park unless a structurally new idea appears
   (e.g. amortizing the per-child Wilson `sqrt` across visits without changing
   results). Not recommended next.

**Suggested order:** allocator swap (near-free probe) → **040 arena /
per-thread arena** (the main event; kills teardown + cuts construction +
improves parallel efficiency) → re-profile → `BalatroMove`→`u64` compaction.

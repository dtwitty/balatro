# 064 — Per-sim cost reduction (byte-identical micro-architecture)

**Status: DONE.** Branch `064-per-sim-cost` off master `e092b1f`. Adopted #1+#2
(≈1.10× t800 / 1.08× t1200, byte-identical); rejected #3 (SoA) and #4
(move-packing). See the batch summary at the bottom.

## Motivation

After 5 sub-lines, the only live strength lever is throughput (R6): more
effective sims. The per-sim cost is dominated by the greedy rollout (~65%) and
the children selection scan. This experiment batches **four byte-identical**
micro-architecture changes — none alters search behavior (no heuristic risk,
consistent with the "heuristics hurt" finding) — and measures each at fixed
sims for wall-clock / sims-per-second.

The padding experiment (this session) established that the **children-scan cache
density** is the dominant cache axis: `#[repr(align(64))]` on `AtomicStats` *hurt*
(1T −18.9%, 10T −44.8%) by bloating the read-scanned children array. Three of the
four changes push density the right way (denser).

## The four changes (in implementation order)

1. **`wins` → `AtomicU32` integer count, drop `REWARD_SCALE`.** The fixed-point
   `1<<20` scale existed only so the (closed, 055) value head could accumulate
   *fractional* rewards in an integer atomic. The live engine has no value model
   ⇒ every reward is `0.0`/`1.0` ⇒ `wins` is just a win count. Storing the count
   directly (a) removes the per-child float division `/ REWARD_SCALE_F` from the
   hot selection scan and (b) shrinks `AtomicStats` 16 → 8 bytes. Byte-identical
   for 0/1 rewards (`win_count/visits == (win_count·S)/S/visits`). Tradeoff: gives
   up fractional accumulation (value head would need its own f32-bits atomic).
2. **Skip `mask_to_index` in the rollout (raw_score path).** The rollout's
   218-subset greedy scan recomputes the combinatorial rank per subset; if the
   `HandsIterator` enumeration order matches the LUT rank order, a running counter
   replaces the ranking compute on the single hottest loop.
3. **Pack `BalatroMove` into a `u64`** (MSB of `CardSet` as Play/Discard
   discriminant). 16 → 8 bytes; with #1 makes `(BalatroMove, AtomicStats)` =
   16 bytes → 4 children/cacheline (vs 2).
4. **SoA node layout** — split `moves` (cold) from packed `visits`/`wins` (hot,
   scanned in full) → ~8 stats/cacheline.

## Verification protocol

Each change is byte-identical, so correctness = the deterministic single-threaded
win counts must match master EXACTLY (not just within CI). Timing = `bench-step`
at 200K sims, 1T (clean per-sim cost) + 7T (production config), hyperfine n=20.

---

## #1 — wins → AtomicU32 — ✅ ADOPTED (byte-identical, real free win)

### Byte-identity (single-threaded MCTS, per-seed deterministic, N=150)

All four configs match master to the exact win count:

| config | master | 064 #1 |
|---|---|---|
| t800 / 20K   | 118/150 | 118/150 ✅ |
| t800 / 200K  | 122/150 | 122/150 ✅ |
| t1200 / 20K  | 48/150  | 48/150 ✅ |
| t1200 / 200K | 60/150  | 60/150 ✅ |

142 unit tests pass. Guaranteed by algebra (`win_count/visits ==
(win_count·S)/S/visits` for power-of-two S); confirmed empirically.

### Timing (bench-step, 200K sims, hyperfine n=20)

| config | 1T master→064 | 1T Δ | 7T master→064 | 7T Δ |
|---|---|---|---|---|
| t300  | 1.094→1.045 s | **−4.5%** | 0.204→0.204 s | tied (σ high) |
| t800  | 1.855→1.836 s | −1.0%     | 0.319→0.305 s | **−4.0%** |
| t1200 | 2.097→2.124 s | noise     | 0.350→0.341 s | **−3.0%** |

The win lands where the model predicts: at **1T** in the scan-dominated config
(t300, shallow rollout), at **7T** in the contention-dominated configs
(t800/t1200). Two corroborating contention signatures at 7T t800: σ collapsed
8.9 ms → 1.9 ms and system time fell ~177 → 135 ms — the fingerprint of reduced
false-sharing from halving `AtomicStats` (16 → 8 bytes). Consistent with this
session's padding refutation (density is the dominant cache axis).

**Verdict: adopt.** Free (~3–4% at the production 7-core t800/t1200 budget), no
behavior change, no risk.

---

## #2 — fused mask + score in the rollout scan — ✅ ADOPTED (the big one)

**Note on the original framing.** The "skip `mask_to_index` with a running
counter" idea is **invalid**: the `SCORES_k` LUT is indexed by the *global*
C(52,k) combinatorial rank, which is non-contiguous across `HandsIterator`
steps (the hand's ≤8 cards sit at sparse global positions), so there is no
`rank++`. What IS byte-identical: the rollout's hot greedy scan walked each
subset's bits **twice** — once in `HandsIterator::to_cardset` (build the mask)
and again in `lookup_score`→`raw_score_k` (re-derive positions for the rank) —
plus a `count_ones()` size-dispatch. `mask_and_score` (hand_lut.rs) folds both
walks into one and drops the dispatch (the iterator already knows `k`). Exposed
via `HandsIterator::next_with_score`; wired into all three hot scan sites in
mcts.rs (greedy move + the two last-hand short-circuits).

### Byte-identity

`next_with_score` unit test: identical `(CardSet, score)` sequence to
`next()` + `score_hand()` for every hand size 1..=8. Deterministic
single-threaded win counts match master exactly on all four configs (t800/t1200
× 20K/200K). 142 + 1 tests pass.

### Timing (cumulative #1+#2 vs master; incremental = #2 over the #1 binary)

| config | 1T vs master | 1T incr. #2 | 7T vs master | 7T incr. #2 |
|---|---|---|---|---|
| t300  | 1.04× | 1.02× | ~tied | — |
| t800  | **1.14×** | **1.09×** | **1.10×** | 1.05× |
| t1200 | 1.04× | (noisy) | **1.08×** | — |

The fusion pays off in the **rollout-dominated** configs (t800/t1200), the
mirror image of #1 (scan-dominated t300) — they stack. At 7T t800 user-time
dropped 1873 → 1781 ms: real compute removed, not just contention. The #1 arm
was noisy at t1200 (σ up to 49 ms) so its incremental there is unreliable, but
#2-vs-master is clean (1.08×).

**Verdict: adopt.** Largest single contributor; **cumulative #1+#2 ≈ 1.10× at
t800 / 1.08× at t1200** on the production 7-core budget, byte-identical.

---

## #3 — SoA node layout — ❌ REJECTED (reverted; the scan is not the bottleneck)

Split `children: &[(BalatroMove, AtomicStats)]` into parallel `moves: &[…]` and
`stats: &[AtomicStats]`, so the selection scan reads only the 8-byte stats
(≈8/cacheline, no interleaved move bytes) and the winning move is located by
index (no second `find` scan). Built byte-identical (all four configs match
master to the win; 143 tests pass).

### Timing (7T, three-way master / #2 / #3-SoA)

| config | #3 vs #2 (SoA incremental) | #3 vs master | #2 user (ms) | #3 user (ms) |
|---|---|---|---|---|
| t800  | **1.00× (tied)** | 1.06× | 1805 | 1809 |
| t1200 | **0.99× (#2 faster)** | 1.06× | 2021 | 2045 |
| t300  | **0.94× (#2 faster)** | 1.10× | 1055 | 1146 |

**SoA buys nothing over #2 at the production config (t800 dead tied), and
regresses t1200/t300.** Two facts pin the cause:

1. **The selection scan is not bandwidth-bound.** Cutting the scanned bytes per
   child from 24 (#2's AoS tuple) to 8 (SoA) produced zero speedup. The per-sim
   bottleneck is the rollout, not the child scan — exactly the 063 finding.
2. **SoA adds a cost it can't repay:** the selected child's move now lives in a
   *separate* array, so `moves[sel_idx]` is a cold-line read every descent. At
   t300 (wide root, shallow tree, re-selects nearly every sim) this shows up as
   +9% user time. Density helped #1 (write false-sharing) but SoA's read-side
   density is moot here.

**Verdict: reject, revert.** No gain for added layout complexity. Reverted to
the AoS node; tree is back to #1+#2 (re-verified byte-identical to master and to
the saved #2 binary).

---

## #4 — pack BalatroMove → u64 — ❌ NOT PURSUED (killed by the #3 result)

#4's entire hot-path rationale was a denser children array (24 → 16 B/tuple,
4/cacheline). But #3 proved the scan isn't bandwidth-bound: going all the way to
8 B/child (SoA) gave nothing, so 16 B/child (packing) will give nothing either.
The only residual benefit — a smaller rarely-touched moves array — does not
justify a 47-site `Play`/`Discard` refactor across 8 files. **Both remaining
changes die for the same measured reason; the rollout, not the scan, is the
floor.** (Decision taken with the user after the #3 result.)

---

## Batch summary

| # | change | byte-identical | 7T t800 | 7T t1200 | verdict |
|---|---|---|---|---|---|
| 1 | wins → AtomicU32, drop REWARD_SCALE | ✅ | −4% | −3% | **adopt** |
| 2 | fused mask+score in rollout scan      | ✅ | −5% (incr.) | — | **adopt** |
| 3 | SoA node layout                       | ✅ | tied | +1% | reject |
| 4 | pack BalatroMove → u64                 | — | — | — | not pursued |

**Net adopted (#1+#2): ≈1.10× at t800, ≈1.08× at t1200** (production 7-core /
200K), fully byte-identical — no strength change, pure throughput. Per the
shallow sim-curve (10× sims ≈ +1.7pp at t800), a ~1.1× throughput gain is
sub-noise on win rate; the value is faster experiment turnaround, not strength.
The deeper finding: **after #2 fixes the rollout redundancy, the per-sim floor
is the rollout itself — neither tree-layout lever (SoA, move-packing) touches
it.** Confirms 063 from the per-sim-cost side.

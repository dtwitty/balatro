# 049 — Fold the virtual-loss undo into a single atomic on backprop

**Status**: **DROPPED** (run 2026-06-04) — byte-identical and strictly fewer
atomic ops, but **no measurable incremental MT win** over 048. Informative
negative on the node-stat contention ceiling. See Verdict.
**Branch / worktree**: `exp/049-fold-vloss-undo` (stacked on 048; removed after
the run).
**Baseline**: 048 (per-thread SimCounters). **Pure-perf, ST-byte-identical.**

## Hypothesis

After 048, the node stats (`AtomicStats { visits, wins }`) are the prime
remaining MT suspect at t800/t1200 — the near-root child lines are touched by
all 14 threads every sim. Per node per descent the *selected* child's `visits`
line takes **three** atomic RMWs: `+vloss` on descent, then `−vloss` and `+1`
on backprop. The two backprop ops fold into one:

```rust
// was: fetch_sub(vloss); fetch_add(1);
sel_stats.visits.fetch_add(1u32.wrapping_sub(vloss), Ordering::Relaxed);
```

`wrapping_sub` is correct for any `vloss` (vloss=1 → +0; vloss=2 → −1 via wrap);
net over descent+backprop is exactly +1. **ST-byte-identical** (a single thread
never observes the old intermediate value between the sub and the add); MT
visibility shifts slightly, which is fine (MT is already non-deterministic).
Predict an MT win at t800/t1200 if child-line traffic is the bottleneck.

## Results — run 2026-06-04

| Check | | |
|---|---|---|
| E1 byte-identical (1000/5000/ST/N=400) | **116/400** | ✅ |
| `cargo test` (incl. seed reproducibility) | 11/11 | ✅ |

**MT S2, 3-way interleaved (baseline / 048 / 049), -m30, two runs:**

| | 049 vs 048 (incremental) | 049 vs base (combined) |
|---|---|---|
| t300 | 1.02–1.05× (σ 0.04–0.14, noisy) | 1.15–1.16× |
| t800 | 1.02× (within σ) | 1.03–1.04× |
| t1200 | **1.00×** (flat) | 1.01× |

049's **incremental effect over 048 is nil** at t800/t1200 (1.00–1.02×, within
σ) and noisy/small at t300. The combined number is almost entirely 048's.

## Verdict — DROP

The atomic-op reduction is real (3→2 RMWs on the hot child line) and
byte-identical, but it **buys no measurable wall-clock**. Per the project's
adopt-only-clear-wins rule (cf. 045), DROP.

**The informative lesson — reducing op *count* on a contended line doesn't help:**
the cost is the **cache-line coherency transfer** (the line ping-ponging between
cores), not the per-op ALU work. Once a line is contended, doing 2 RMWs instead
of 3 while you hold it saves almost nothing — and ownership is lost across the
recursion anyway, so each remaining op (`node.visits`, the descent `+vloss`, the
backprop) still pays a full coherency miss. To move the node-stat ceiling you
must touch the hot lines **less often** or **spread them**, not just do fewer
ops per touch:

- **Lazily caching child `&Node` pointers on the parent** (the "near-root
  prefix" follow-on flagged in 045) **is NOT viable here** — and this is the key
  structural finding. `apply_move` is *stochastic* (draws fresh cards via rng),
  so a `(state, move)` edge has **no fixed child**: each traversal lands on a
  different `next_state` per draw. These are **chance nodes**. The per-level
  `tree.get(next_state)` keyed by the full drawn state is exactly what resolves
  the chance outcome — there is nothing to cache. So the DashMap read-lock
  traffic (the `swtch_pri` chain) is **structurally required**, not removable.
- **Therefore t800/t1200 MT is structurally bound** (chance-node lookups +
  memory bandwidth + critical path), not micro-optimizable. 045 (root hoist),
  048 (at the hard targets), and 049 all failed to move t800/t1200 wall-clock —
  three independent confirmations of a structural ceiling, not a hot line.

Net: 048 remains the MT win; the node-stat micro-opt line is exhausted.

Rolled back: worktree and `exp/049-fold-vloss-undo` branch removed.

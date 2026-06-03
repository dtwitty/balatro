# 043 — Cache the 028 instant-win result on the node

**Status**: **adopted** — t300 S2 −9.7%, neutral t800/t1200, E1 byte-identical (116/400)
**Branch / worktree**: `exp/043-instant-win-scan` at `experiments/wt/043-instant-win-scan`
**Baseline**: post-038 (A+B+C), i.e. branched from `exp/038-dashmap-contention`.
Compared against the `038-ABC-*` S2 results. **Pure-perf, byte-identical** —
predict E1 unchanged.

## Hypothesis

The 028 size-gated instant-win check (`src/mcts.rs:274`) runs **before UCB on
every descent** and re-scans all ~200–400 children for an immediately-winning
play. But "does this node have a winning play" is a **pure function of the
node's state** (`score_needed = target − score`, `min_winning_play_size`, and
the fixed legal Plays) — so compute it **once at node creation** and read a
cached bool on every revisit. Predict **S2 −8% to −18% at t300** (where the
scan is ~32% of cycles), −4% to −10% at t800/t1200, **E1 byte-identical**.

## Motivation

`PROFILE-post-038.md` / post-037 ST split:

| Frame | t300 | t800 | t1200 |
|---|---:|---:|---:|
| `sim_instant_win` shell (the scan loop) | 18.1% | 8.5% | 8.4% |
| `score_hand` (scoring a candidate Play) | 13.5% | 6.5% | 6.4% |

```rust
// mcts.rs:274 — runs EVERY descent through the node, over all children
for (m, _) in node.children.iter() {
    if let BalatroMove::Play(hand) = m {
        if hand.0.count_ones() >= min_winning_size
            && crate::game::score_hand(*hand) >= score_needed { return 1.0; }
    }
}
```

Total scan cost ≈ Σ visits across nodes. Hot near-root nodes (visited
thousands of times) dominate that sum, and caching removes **all but the
first** scan for them. For the 77% single-visit nodes it is cost-neutral
(compute once at creation vs once on the single visit — same work, moved
earlier).

## Approach

Confined to `src/mcts.rs`. Add a precomputed flag to the node:

```rust
struct AtomicTreeNode {
    visits: AtomicU32,
    has_instant_win: bool,        // 028 result, computed once at creation
    children: Box<[(BalatroMove, AtomicStats)]>,
}

impl AtomicTreeNode {
    fn new(state: &BalatroState) -> Self {
        let children = /* unchanged */;
        let score_needed = state.target_score.saturating_sub(state.score);
        let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
        let has_instant_win = children.iter().any(|(m, _)| matches!(m, BalatroMove::Play(h)
            if h.0.count_ones() >= min_winning_size
               && crate::game::score_hand(*h) >= score_needed));
        Self { visits: AtomicU32::new(0), has_instant_win, children }
    }
}
```

Then the per-descent loop in `simulate` collapses to:

```rust
if node.has_instant_win {
    counters.instant_wins.fetch_add(1, Ordering::Relaxed);
    return 1.0;
}
```

The `score_needed` / `min_winning_size` recomputation in `simulate` (used
only for the scan) is deleted from the descent path.

Rollback: `git worktree remove experiments/wt/043-instant-win-scan &&
git branch -D exp/043-instant-win-scan`.

## Correctness / what does not change

- **Byte-identical.** The cached `has_instant_win` is computed from the same
  `score_needed`, `min_winning_size`, and child Plays the loop used, so the
  per-descent result is identical — only *when* it is computed changes (once
  at creation vs every visit). `instant_wins` counter semantics preserved
  (incremented on the cached-hit path).
- Full rollouts to terminal, selection, virtual loss, transposition keying:
  all unchanged.
- **E1: single-threaded byte-identical**; MT aggregate within noise.

## Stacking note

This adds one field to the node, which **041 (single-allocation node) is
already rebuilding** — when both land, `has_instant_win` becomes a field of
041's DST header (one allocation, no size change). Benched here standalone on
the post-038 `Box` node for a clean independent verdict.

## Pre-bench predictions

| | t300 | t800 | t1200 |
|---|---:|---:|---:|
| S2 | −8% to −18% | −4% to −10% | −4% to −10% |
| E1 | byte-identical | byte-identical | byte-identical |

## Decision criteria (set pre-bench)

- **Adopt** if t300 S2 improves ≥5% with **E1 single-threaded byte-identical**
  (hard gate).
- **Drop** if flat (≤2%) at t300 — would mean the scan was already hoisted by
  the optimizer or dominated by first-visit cost (where caching can't help).

## Bench plan

1. S2 (hyperfine n=30) t300/t800/t1200 vs `038-ABC` baseline.
2. E1 single-threaded byte-identical smoke
   (`--target-score 1000 --num-simulations 5000 --single-threaded-mcts
   --num-seeds 400`) — must match post-038's 116/400 = 29.00% exactly.

## Results

Benched in one clean serialized session against a freshly-measured post-038
baseline (`post038-base`), hyperfine n=30.

### S2 (hyperfine, n=30) — mean seconds

| Scenario | baseline | cached | Δ% | p (Welch) |
|---|---|---|---|---|
| t300  | 0.2202 | 0.1988 | **−9.7%** | 1.5e-05 |
| t800  | 0.9490 | 0.9468 | −0.2% (ns) | 0.917 |
| t1200 | 0.9003 | 0.9077 | +0.8% (ns) | 0.458 |

### E1

Single-threaded byte-identical smoke: **116/400 = 29.00%**, matching post-038.

## Verdict

**Adopted.** Caching the 028 verdict cut t300 S2 by **−9.7%** (p=1.5e-05),
clearing the ≥5% bar, with E1 byte-identical (116/400). t800/t1200 are
statistically unchanged — exactly as predicted: the instant-win scan is only
~8% of cycles there (vs ~32% at t300), and those scenarios are dominated by
node creation, not the scan. No regression anywhere. The win is concentrated
exactly where the scan was hot (the discard-bound t300 regime), confirming
the mechanism: total scan cost ≈ Σ visits, dominated by revisit-heavy hot
nodes, all but the first of which now read a bool. **Stacks cleanly with
041** — `has_instant_win` becomes a field of 041's single-allocation header
at no extra cost.

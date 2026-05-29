# Current Hotspot Profile

samply self-time / inclusive-time snapshot for the four bench
scenarios, recorded against the baseline binary. The raw
`experiments/results/profile-*.json.gz` files are gitignored;
this file is the committed table.

When an experiment changes the per-call cost profile, re-record and
update this file in the same commit (alongside `BASELINE.md`).

## Commit

`e3dc935` — post-017 (heuristics removed) + diagnostic `#[inline(never)]`
hints on four hot-path entry points (`outcome`, `legal_moves`,
`NodeStats::is_hopeless`, the extracted `mcts::ucb_score`). The hints
cost ≤0.5% wall-clock (within noise across all S2 scenarios) and
make the profile much more interpretable. Recorded with `cargo build
--profile profiling` (release codegen + line-tables-only DWARF).

## Machine

Apple M4 Pro, 48 GB (10 perf + 4 efficiency cores). macOS Darwin 25.5.0. samply 0.13.1.
Default `profile.sh` settings: 4000 Hz sampling, 10 iterations per
scenario.

## Top self-time frames (step-mid, total samples = 11,318 post-018)

Pre-017 numbers (from `30ff2c9` baseline) shown for cumulative delta.

| Frame | post-018 self | post-017 self | pre-017 (post-011) self |
| --- | ---: | ---: | ---: |
| `Worker::simulate` (body) | **69.5%** | 67.6% | 34.9% |
| `game::score_hand` | **16.5%** | 17.8% | 8.4% |
| `mcts::ucb_score` (extracted post-017) | 8.3% | 9.2% | n/a |
| `NodeStats::is_hopeless` | 2.5% | 2.7% | n/a (folded in) |
| `hashbrown::*` (all entries combined) | ~1% | ~1% | 1.6% |
| `BalatroState::apply_move` | 0.2% | 0.2% | 0.2% |
| `BalatroState::legal_moves` (construction only) | 0.1% | 0.1% | 51.1% |
| `BalatroState::outcome` | 0.0% | 0.0% | n/a (folded in) |
| `libsystem_malloc.dylib` (allocator total) | ~0.5% | ~0.5% | 0.7% |

The post-018 → post-017 percentage shifts are small but **total samples
dropped from 11,907 → 11,318 (≈ 5%)**. score_hand's absolute time
inside the same workload shrank ~12% (-1.3pp self + the 5% scale shift),
matching the −6–8% wall-clock S2 wins. simulate's *share* grew because
the rest of the profile shrank; its absolute time is roughly flat.

## What 017 did to the profile

The cost structure flipped. Pre-017, `legal_moves` dominated at 51%
because it ran the LUT scan (`lookup_hand_type` + conditional
`score_hand`), allocated a 220-element Vec, and tracked dominance /
high-card analysis. All of that is gone. The replacement is a
stateless flat-map over `hand.hands()` — construction cost dropped
to a rounding error (0.1%).

The cost moved into two places:

1. **`Worker::simulate` body (+33pp).** The selection loop now walks
   a ~2× larger move set. Inside the loop: HashMap probe per child
   (still inlined into `simulate`), the now-extracted `ucb_score`
   call, and the `legal_moves` iterator's `next()` (the `HandsIterator`
   Gosper state machine, still inlined). Most of the 67.6% is the
   iteration + HashMap probes + best-move tracking control flow.
2. **`score_hand` (+9pp).** The instant-win check inside `simulate`
   runs `score_hand` per `Play` move. With a wider move set, that
   call rate roughly doubled. Pure LUT work (the `mask_to_index`
   bit-scan dominates this frame).

## Key inlining notes

- `hand_lut::lookup_hand_type` / `lookup_score` / `mask_to_index` show
  **zero self time** — all inlined into their callers
  (`legal_moves` — basically gone — and `score_hand`).
- `HandsIterator::next` (the Gosper bit-step state machine) is
  **inlined into `simulate`'s for-loop body**. It contributes to
  the 67.6% `simulate` self-time. Marking it `#[inline(never)]` would
  expose its share but at substantial perf cost (called per child per
  visit) — explicitly *not* done.
- `node.children.get(&m)` (the inner-children FxHashMap probe inside
  the selection loop) is also inlined into `simulate`. The 1%
  `hashbrown::*` total only counts the outer-tree `entry` / `get_mut`
  / `reserve_rehash` calls plus drops.
- `BalatroState::apply_move`, `BalatroState::outcome`,
  `BalatroState::legal_moves`, `NodeStats::is_hopeless`, and
  `mcts::ucb_score` all carry `#[inline(never)]` for diagnostic
  clarity. Comments at each site explain the rationale.

## Headline takeaways

1. **`score_hand` is now the highest-yield single target.** 17.8% of
   total samples in a function whose body is just `mask_to_index` +
   LUT load. Any optimization that reduces its call rate (e.g.,
   cheaper pre-filter for "could this play win?") or its per-call
   cost (e.g., tighter `mask_to_index`) goes straight to wall-clock.
2. **`ucb_score` math is meaningful (9.2%).** sqrt + two divisions
   per child per visit. Candidates: rsqrt approximation, hoist
   `c * sqrt(ln_total)` out of the per-child loop, or SIMD across
   children (the path 016 was reaching for).
3. **HashMap is still not the bottleneck.** ~1% combined for the
   surviving frames; the inlined `node.children.get` inside
   `simulate` is folded into the 67.6% but bounded above by the rest
   of the selection-loop work. Structural slab tree (proposed 015)
   would shave ≤a few percent.
4. **`legal_moves` simplification was a clean win.** From 51% self
   to 0.1% self. The simpler structure is exactly what 016's SIMD
   attempt wanted as input — a future 016-style retry can now target
   `ucb_score` or the selection-loop body where the work actually is.
5. **`is_hopeless` is small (2.7%).** Wilson-bound math is cheap
   relative to the LUT and UCB work. Worth keeping for the pruning
   it enables; not a tuning target.

## Tree topology (from `--verbose`, step-mid)

```
[MCTS] Search complete: 20000 simulations in 0.29s (~70k sims/sec)
```

Step-mid wall-clock dropped from 0.422s (post-011 worktree) to 0.286s
(master post-017) — a ~32% per-call speedup, of which ~20pp comes
from `legal_moves` simplification and the rest from the wider-but-
flatter inner loop being more amenable to the branch predictor
(despite the 2× move-set growth).

## Where to look next

Priority order, weighted by expected wall-clock win × confidence:

1. **Reduce `score_hand` calls or speed up `mask_to_index`.** 17.8%
   surface, structural reduction possible. Cheap-to-compute upper
   bound on hand score (sum of ranks, or popcount + max-rank trick)
   that pre-filters "definitely losing" plays out of the instant-win
   check would directly shrink this.
2. **Vectorize / approximate `ucb_score`.** 9.2% surface, math-heavy.
   `rsqrt` Newton iteration is a single instruction on Apple Silicon
   and good to ~10 bits of precision — fine for UCB tie-break
   resolution. Alternatively, batch UCB across all children in a
   node-local Vec and SIMD-reduce (the path 016 wanted).
3. **Selection-loop body refactor.** Most of `simulate`'s 67.6% is
   the per-child control flow + HashMap probe + iterator step. A
   structural rewrite (e.g., materialize the move set into a
   `SmallVec<[(Move, NodeStats); 32]>` once per visit, then run UCB
   selection over the materialized vec) might expose more SIMD
   opportunity and reduce per-child indirection.
4. **`is_hopeless` only if combined with (1) or (2).** 2.7% surface
   isn't worth a standalone experiment, but if pruning lets us skip
   `ucb_score` for more children, the combined win could be larger.

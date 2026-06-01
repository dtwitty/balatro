# Current Hotspot Profile

samply self-time / inclusive-time snapshot for the four bench
scenarios, recorded against the baseline binary. The raw
`experiments/results/profile-*.json.gz` files are gitignored;
this file is the committed table.

When an experiment changes the per-call cost profile, re-record and
update this file in the same commit (alongside `BASELINE.md`).

## Commit

post-021A — hand-rolled card-major `LegalMovesIter`, built on
`28edf69` (post-020). Diagnostic `#[inline(never)]` hints from
post-017 still in place on the four hot-path entry points
(`outcome`, `legal_moves`, `NodeStats::is_hopeless`, the extracted
`mcts::ucb_score`). The hints cost ≤0.5% wall-clock (within noise
across all S2 scenarios) and make the profile much more
interpretable. Recorded with `cargo build --profile profiling`
(release codegen + line-tables-only DWARF).

## Machine

Apple M4 Pro, 48 GB (10 perf + 4 efficiency cores). macOS Darwin 25.5.0. samply 0.13.1.
Default `profile.sh` settings: 4000 Hz sampling, 10 iterations per
scenario.

## Top self-time frames

### step-mid (total samples post-021A = 7,915; post-020 = 10,240)

| Frame | post-021A self | post-020 self | post-018 self |
| --- | ---: | ---: | ---: |
| `Worker::simulate` (body, w/ legal_moves inlined) | **58.3%** | 16.7% | 69.5% |
| `game::score_hand` | **29.2%** | 18.0% | 16.5% |
| `NodeStats::is_hopeless` | 4.5% | 3.4% | 2.5% |
| `mcts::ucb_score` | 3.7% | 2.2% | 8.3% |
| `FlattenCompat::next` | **gone** | 56.5% | (folded in) |
| `hashbrown::*` (all combined) | ~1.5% | ~1.5% | ~1% |
| `BalatroState::apply_move` | 0.4% | 0.3% | 0.2% |
| `BalatroState::legal_moves` (construction only) | 0.1% | 0.0% | 0.1% |

Total samples shrank 23% (10,240 → 7,915), in agreement with the
29% step-mid wall-clock improvement. The `FlattenCompat::next`
frame disappeared entirely: variant A's hand-rolled
`LegalMovesIter::next` is small enough that LLVM inlined it back
into `Worker::simulate`. The cost that used to live in
`FlattenCompat` is now charged to `simulate` and (to a smaller
extent) to `score_hand`, whose share grew because the total
shrank around it.

### Post-021A cross-scenario snapshot (fresh, low-noise run)

| Frame | step-easy | step-mid | step-hard | game-mid |
| --- | ---: | ---: | ---: | ---: |
| `Worker::simulate` (body) | 53.0% | 58.4% | 57.3% | 58.9% |
| `game::score_hand` | **37.7%** | 29.3% | 30.1% | 30.9% |
| `NodeStats::is_hopeless` | 2.4% | 4.2% | 4.9% | 3.4% |
| `mcts::ucb_score` | 2.7% | 3.5% | 3.1% | 4.1% |
| `apply_move` | 0.5% | 0.4% | 0.5% | 0.4% |
| hashbrown total | ~1.0% | ~1.5% | ~1.5% | ~0.6% |
| total samples | 1,955 | 7,691 | 20,659 | 8,389 |

step-easy shows the highest `score_hand` share (37.7%) because the
fast-path fraction is highest there (smaller sim budget = more
first-visit nodes per state). `is_hopeless` and `ucb_score` rise on
step-mid/step-hard where the slow path runs more often.

### 026 diagnostic split of `Worker::simulate` (step-mid, 8,792 samples)

Inserted `#[inline(never)]` on three extracted helpers
(`select_fast_path`, `select_slow_path`, `do_backprop`) — diagnostic
only, immediately reverted.

| Frame | self time | comments |
| --- | ---: | --- |
| `select_fast_path` | **33.8%** | first-visit selection loop (~85% of visits, ~100 iters/visit) |
| `game::score_hand` | 28.9% | LUT lookup (~50 calls/visit Play moves) |
| `select_slow_path` | **25.0%** | revisit selection loop (~15% of visits, full UCB + HashMap probes) |
| `is_hopeless` | 4.1% | per-child on slow path only |
| `ucb_score` | 2.8% | per-child on slow path only |
| `apply_move` | 0.6% |  |
| `Worker::simulate` shell | 0.5% | outcome, leaf shortcut, tree entry, recurse glue |
| `do_backprop` | 0.3% | children.entry + stats update |
| hashbrown total | ~1.5% | outer tree entry/get_mut + rehash + drops |

Sum check: 33.8 + 28.9 + 25.0 + 4.1 + 2.8 + 0.6 + 0.5 + 0.3 + 1.5 ≈
97.5% — the rest is malloc + system glue. Matches the original
58.4% `Worker::simulate` body (= 33.8 + 25.0 + 0.5 + 0.3 = 59.6%
post-decomposition).

**Per-call cost ratio**: fast-path uses 33.8% of total over 85% of
visits → ~0.40 / visit; slow-path uses 25.0% over 15% of visits →
~1.67 / visit. Slow-path is ~4× more expensive per call but called
~6× less often, so the two are roughly comparable in total budget.

### Post-020 cross-scenario snapshot (historical reference)

| Frame | step-easy | step-mid | step-hard | game-mid |
| --- | ---: | ---: | ---: | ---: |
| `FlattenCompat::next` | **59.9%** | **56.5%** | **57.3%** | **54.1%** |
| `game::score_hand` | 19.2% | 18.0% | 17.5% | 20.8% |
| `Worker::simulate` (body) | 14.0% | 16.7% | 16.4% | 17.9% |
| `NodeStats::is_hopeless` | 1.6% | 3.4% | 3.1% | 2.2% |
| `mcts::ucb_score` | 1.8% | 2.2% | 2.2% | 2.6% |
| `apply_move` | 0.4% | 0.3% | 0.3% | 0.3% |
| total samples | 2,431 | 10,240 | 25,016 | 10,258 |

Post-021A cross-scenario re-record deferred — only step-mid was
profiled this round. The structural shift (FlattenCompat gone,
simulate body grew) is expected to be uniform across scenarios
because variant A changes per-call iteration cost identically
everywhere.

## What 021A did to the profile

The `FlattenCompat::next` frame vanished entirely. Replacing the
nested `flat_map(|hand| [Some(Play), maybe Some(Discard)]
.into_iter().flatten())` with a hand-rolled state machine let LLVM
inline the whole iterator into `Worker::simulate`, fusing the
Play / Discard branching with the surrounding selection-loop work.
What was 56.5% in a separate frame became cost charged to
`simulate` and (smaller share) `score_hand`. Total samples
dropped 23%.

## What 020 did to the profile (historical)

Two big shifts, both expected:

1. **`Worker::simulate` body dropped from 69.5% → 16.7% (−53pp).**
   On ~85% of step-mid visits (first-visit nodes), the fast path now
   skips the per-child HashMap probe + `ucb_score` math + `is_hopeless`
   call + best-move tracking. Only ~15% of visits still hit the
   slow-path selection loop.
2. **`FlattenCompat::next` exposed at 56.5%.** The legal_moves
   iterator's overhead was previously hidden inside the larger
   `simulate` body. Once 020 shrank that body, the iterator
   surfaced as its own frame. 021A then eliminated it entirely.

## What 017 did to the profile (historical)

The cost structure flipped. Pre-017, `legal_moves` dominated at 51%
because it ran the LUT scan (`lookup_hand_type` + conditional
`score_hand`), allocated a 220-element Vec, and tracked dominance /
high-card analysis. All of that is gone. The replacement is a
stateless flat-map over `hand.hands()` — construction cost dropped
to a rounding error (0.1%). The cost moved into the selection loop
(`Worker::simulate` body grew to 67.6%) and `score_hand` instant-win
check.

## Key inlining notes

- `hand_lut::lookup_hand_type` / `lookup_score` / `mask_to_index` show
  **zero self time** — all inlined into their callers
  (`legal_moves` — basically gone — and `score_hand`).
- **`LegalMovesIter::next` is inlined into `Worker::simulate`.**
  Hand-rolled state machine = small enough body that LLVM folds it
  in. The Gosper bit-step inside `HandsIterator::next` is also
  inlined. There's no separate legal_moves frame post-021A.
- `node.children.get(&m)` (the inner-children FxHashMap probe inside
  the slow-path selection loop) is still inlined into `simulate`.
  Slow path is only ~15% of step-mid visits, so its contribution
  to the 58.3% `simulate` self-time is small.
- `BalatroState::apply_move`, `BalatroState::outcome`,
  `BalatroState::legal_moves`, `NodeStats::is_hopeless`, and
  `mcts::ucb_score` all carry `#[inline(never)]` for diagnostic
  clarity. Comments at each site explain the rationale.

## Headline takeaways

1. **`score_hand` is now the highest-yield single frame (29.2%).**
   Body is `mask_to_index` + LUT load. Most calls come from the
   per-Play instant-win check in `Worker::simulate`. Reducing call
   rate via a cheap rank-sum upper-bound pre-filter is the natural
   next experiment (proposal 022).
2. **`Worker::simulate` body is back to dominant (58.3%) but for a
   different reason.** Post-020 it was 16.7% because the slow-path
   loop was skipped 85% of the time. Post-021A it absorbs the
   inlined `LegalMovesIter::next` work. The body is now mostly
   *iteration* (legal_moves yielding) plus the instant-win
   `score_hand` call site plus the slow-path selection on ~15% of
   visits.
3. **HashMap is still not the bottleneck (~1.5%).** Slab-tree
   refactor remains a small win (1–3%), not a big one.
4. **`is_hopeless` (4.5%) and `ucb_score` (3.7%) are small.** Their
   share rose modestly because the total shrank around them, not
   because their absolute cost moved. Removing `#[inline(never)]`
   from these is a sub-1% wall-clock target.

## Tree topology

Step-mid wall-clock progression (M4 Pro, same machine throughout):
0.429s (post-011) → 0.314s (post-018) → 0.256s (post-020) →
**0.181s (post-021A)**. Post-021A is ~58% faster than post-011 and
~29% faster than post-020. The 021A win came from eliminating
adapter overhead in `legal_moves`; 020 from skipping the slow-path
selection loop on first-visits; cumulative cumulative reduction is
nearly 2.4× since 011.

## Where to look next

Updated priority order after the 026 diagnostic. Wall-clock
estimates are recalibrated against the per-frame breakdown.

1. **Bypass `legal_moves` in the fast path.** 33.8% surface. The
   first-visit fast path always selects `Play(first_hand)`. It
   iterates `legal_moves` only to run the instant-win check on
   each Play and to pick up `first_move`. If we iterate
   `state.hand.hands()` directly inside the fast path, we drop
   the Play/Discard branching, the `BalatroMove` enum wrapping,
   and the `first_move` Option tracking. The slow path keeps
   `legal_moves` (it needs Discards for UCB selection). Expected:
   −10% to −15%. E1 byte-identical. Effort: low (single function).
2. **`score_hand` instant-win pre-filter.** 28.9% surface, but
   tight upper bounds are rare (a single 4-of-a-kind or straight
   flush in the hand defeats most cheap bounds), and weak plays
   are still useful as pseudo-discards for MCTS exploration.
   Realistic bound triggers only at very-early game states where
   `score_needed` is high. Expected: 3–7% (revised down). Effort:
   medium.
3. **Specialize for `discards_left == 0`.** Fast/slow paths
   could lose the Play/Discard branching + Discard backprop arm.
   Bigger relative effect on game-mid (which spends half its time
   in no-discard regime). Expected: 2–5% on game-mid, marginal on
   step-mid. Effort: medium-high.
4. **Slab-indexed tree nodes** (one HashMap op per visit).
   ~1.5% surface. Expected: 0.5–1.5% (revised down). Effort:
   medium.
5. **Remove `#[inline(never)]` from `ucb_score` / `is_hopeless`.**
   Combined ~7% surface, but both only run on the slow path
   (~15% of visits). Per-call overhead is small. Expected:
   ~0.5–1% (revised down). Effort: trivial.

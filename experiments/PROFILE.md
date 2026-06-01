# Current Hotspot Profile

samply self-time / inclusive-time snapshot for the four bench
scenarios, recorded against the baseline binary. The raw
`experiments/results/profile-*.json.gz` files are gitignored;
this file is the committed table.

When an experiment changes the per-call cost profile, re-record and
update this file in the same commit (alongside `BASELINE.md`).

## Commit

`0ad0490` — post-020 (first-visit fast path). Diagnostic
`#[inline(never)]` hints from post-017 still in place on the four
hot-path entry points (`outcome`, `legal_moves`,
`NodeStats::is_hopeless`, the extracted `mcts::ucb_score`). The hints
cost ≤0.5% wall-clock (within noise across all S2 scenarios) and
make the profile much more interpretable. Recorded with `cargo build
--profile profiling` (release codegen + line-tables-only DWARF).

## Machine

Apple M4 Pro, 48 GB (10 perf + 4 efficiency cores). macOS Darwin 25.5.0. samply 0.13.1.
Default `profile.sh` settings: 4000 Hz sampling, 10 iterations per
scenario.

## Top self-time frames

All four scenarios recorded at `0ad0490` with the post-020 profile.

### step-mid (total samples post-020 = 10,240; post-018 = 11,318)

| Frame | post-020 self | post-018 self | post-017 self |
| --- | ---: | ---: | ---: |
| `FlattenCompat::next` (legal_moves' inner iter) | **56.5%** | folded in (≤0.1%) | folded in |
| `game::score_hand` | 18.0% | 16.5% | 17.8% |
| `Worker::simulate` (body) | **16.7%** | 69.5% | 67.6% |
| `NodeStats::is_hopeless` | 3.4% | 2.5% | 2.7% |
| `mcts::ucb_score` | 2.2% | 8.3% | 9.2% |
| `hashbrown::*` (all combined) | ~1.5% | ~1% | ~1% |
| `BalatroState::apply_move` | 0.3% | 0.2% | 0.2% |
| `BalatroState::legal_moves` (construction only) | 0.0% | 0.1% | 0.1% |

### All four scenarios (post-020 self time)

| Frame | step-easy | step-mid | step-hard | game-mid |
| --- | ---: | ---: | ---: | ---: |
| `FlattenCompat::next` | **59.9%** | **56.5%** | **57.3%** | **54.1%** |
| `game::score_hand` | 19.2% | 18.0% | 17.5% | 20.8% |
| `Worker::simulate` (body) | 14.0% | 16.7% | 16.4% | 17.9% |
| `NodeStats::is_hopeless` | 1.6% | 3.4% | 3.1% | 2.2% |
| `mcts::ucb_score` | 1.8% | 2.2% | 2.2% | 2.6% |
| `apply_move` | 0.4% | 0.3% | 0.3% | 0.3% |
| total samples | 2,431 | 10,240 | 25,016 | 10,258 |

`is_hopeless` and `ucb_score` grow relative share at step-mid /
step-hard vs step-easy as the slow-path fraction climbs with sim
budget (longer searches → more revisits per state). step-easy is
mostly fast-path; step-hard has the most slow-path visits in
absolute terms.

## What 020 did to the profile

Two big shifts, both expected:

1. **`Worker::simulate` body dropped from 69.5% → 16.7% (−53pp).**
   On ~85% of step-mid visits (first-visit nodes), the fast path now
   skips the per-child HashMap probe + `ucb_score` math + `is_hopeless`
   call + best-move tracking. Only ~15% of visits still hit the
   slow-path selection loop. `ucb_score` and `is_hopeless` shed
   proportional share (8.3% → 2.2%, 2.5% → 3.4%).
2. **`FlattenCompat::next` exposed at 56.5% (was folded into
   simulate at ≤0.1%).** The `legal_moves` iterator's nested
   `flat_map(|hand| [Some(Play), maybe Some(Discard)].into_iter().flatten())`
   pattern was previously inlined into the `simulate` selection
   loop and attributed there. With the slow-path body gone for most
   visits, the inner iterator's `next()` no longer inlines into a
   call site that consumes most of the time, and it surfaces as its
   own frame. Crucially, both fast and slow paths still call it
   100×/visit — the bytes haven't gone anywhere, they just have a
   different name.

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
- **`HandsIterator::next` no longer fully inlines into `simulate`.**
  Post-020, the dominant per-visit consumer of `legal_moves` items is
  inside the much-shorter fast-path loop body, and LLVM appears to
  break out the nested-flatten state machine into the standalone
  `FlattenCompat::next` frame (54–60% of self time). This frame
  *includes* the Gosper bit-step work plus the inner `[Some, Some|None]
  .into_iter().flatten()` plumbing.
- `node.children.get(&m)` (the inner-children FxHashMap probe inside
  the selection loop) is still inlined into the slow path of
  `simulate`. Slow path is only ~15% of step-mid visits, so its
  contribution to the 16.7% `simulate` self-time is small.
- `BalatroState::apply_move`, `BalatroState::outcome`,
  `BalatroState::legal_moves`, `NodeStats::is_hopeless`, and
  `mcts::ucb_score` all carry `#[inline(never)]` for diagnostic
  clarity. Comments at each site explain the rationale.

## Headline takeaways

1. **`legal_moves` iteration is the new dominant cost (54–60%).**
   The nested `flat_map(|hand| [Some(Play), maybe Some(Discard)]
   .into_iter().flatten())` pattern surfaces as `FlattenCompat::next`
   across every scenario. Roughly twice the share of any other
   frame. Highest-yield target. Either rewrite as a single hand-
   rolled state machine, or fuse the iterator inline at consumer
   sites in `simulate` (both fast and slow paths) so the Play/Discard
   branching happens in the loop body rather than inside an iterator
   `next()`.
2. **`score_hand` is still meaningful (17.5–20.8%).** Body is
   `mask_to_index` + LUT load. Reducing call rate (cheap upper-bound
   pre-filter for "could this play win?") goes straight to wall-clock.
   Per-call cost is already fairly tight after 018's per-size unroll.
3. **`Worker::simulate` body is no longer dominant (14–18%).** 020
   collapsed the selection-loop share by ~53pp. Further work on the
   slow path (e.g., remove `#[inline(never)]` from `ucb_score` /
   `is_hopeless`, hoist `c*sqrt(ln_total)`) is now sub-1% targets.
4. **HashMap is still not the bottleneck (~1–1.5%).** The structural
   slab-tree refactor remains a small win (1-3%), not a big one.
5. **`is_hopeless` (1.6–3.4%) and `ucb_score` (1.8–2.6%) are small.**
   Their share rose modestly at step-hard / step-mid because the
   slow-path fraction grows with sim budget; not tuning targets in
   isolation.

## Tree topology

Step-mid wall-clock progression (M4 Pro, same machine throughout):
0.429s (post-011) → 0.314s (post-018) → **0.256s (post-020)**. The
post-020 number is ~40% faster than post-011 and ~18% faster than
post-018. The 020 wall-clock gain came almost entirely from cutting
the slow-path selection loop on first-visits — `Worker::simulate`
body shrank 69.5% → 16.7% of self time. `FlattenCompat::next` did
not actually slow down in absolute terms; it just stopped being
masked by the larger body around it.

## Where to look next

Priority order, weighted by expected wall-clock win × confidence:

1. **Rewrite `legal_moves` as a hand-rolled state machine.** 54–60%
   surface across all scenarios. The current nested
   `flat_map(|hand| [Some(Play), maybe Some(Discard)].into_iter()
   .flatten())` defeats LLVM's iterator fusion. A single
   `LegalMovesIterator` struct holding a `HandsIterator` + a u8
   phase (0 = emit Play, 1 = emit Discard if allowed, advance hand)
   should drop this frame by 30–60%. Expected wall-clock win: 15-30%.
2. **Fuse `legal_moves` into the consumers.** Alternative to (1):
   both fast and slow paths in `simulate` are the only consumers.
   Drop `legal_moves()` entirely and inline `hand.hands()` + the
   Play/Discard branching into each path. Higher refactor risk but
   eliminates the iterator interface overhead entirely.
3. **`score_hand` instant-win pre-filter.** 17.5–20.8% surface. A
   cheap rank-sum upper bound (popcount + sum of card values, no
   chip/mult math) would let us skip the LUT call on plays that
   *cannot* meet `score_needed`. Tightness of the bound determines
   the win. Expected: 5-10%.
4. **Slow-path inlining cleanup.** Remove `#[inline(never)]` from
   `ucb_score` / `is_hopeless` now that we have a clean post-020
   profile to compare against. Expected: 1-2% on step-hard (more
   slow-path visits) and ~0.5-1% on step-mid.
5. **Slab-indexed tree nodes** (one HashMap op per visit instead of
   two). ~1.5% surface — small but structural. Expected: 1-3%.

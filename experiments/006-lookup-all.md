# 006 — lookup-all

**Status**: dropped
**Branch / worktree**: `exp/006-lookup-all` at `experiments/wt/006-lookup-all`
**Baseline**: `30ff2c9` — see `experiments/results/baseline-30ff2c9-*` for
S1/S2/E1 numbers and `experiments/PROFILE.md` for the hotspot snapshot
this experiment targets.

## Hypothesis

Replace `lookup_hand_type` + `lookup_score` (each computing
`mask_to_index` independently from `cards`) with a single
`lookup_all(cards) -> HandLookup { hand_type, score }` that computes
`mask_to_index` once and reads both LUT tables at the same index. Plumb
the result through `legal_moves` so it yields `(BalatroMove,
HandLookup)`, then use the threaded `score` in `simulate`'s instant-win
check — currently that check calls `score_hand(hand)` per Play move per
visit (~8% self time in the profile).

Predict: −10% to −20% on S2 step-mid / step-hard, S1 game-mid. E1 flat
(algorithm unchanged). Falsified if any scenario regresses or
movement is sub-noise across the board.

## Motivation

`experiments/PROFILE.md` shows three self-time hotspots: `legal_moves`
(~53%), `simulate` body (~34%), `score_hand` (~8%). The `score_hand`
column is almost entirely the instant-win check inside `simulate`'s UCB
loop, called for every Play move on every visit. It re-does the same
`mask_to_index` work that `legal_moves` did when emitting the move; we
already know the score at emit time.

Inside `legal_moves` itself the gain is smaller: pass 1 calls
`lookup_hand_type` per hand (220×) and `score_hand` only for hands of
type ≥ Straight (~10×). Merging saves the ≥-Straight subset only —
small. The big win is sharing across the `legal_moves` →
`simulate.instant_win` boundary.

## Approach

- `hand_lut.rs`: add `pub struct HandLookup { hand_type: HandType,
  score: u16 }` and `pub fn lookup_all(cards: CardSet) -> HandLookup`
  that calls `mask_to_index` once and reads `HAND_TYPES_N[i]` and
  `SCORES_N[i]` from the same index.
- `game.rs`:
  - Change `legal_moves` return to `impl Iterator<Item = (BalatroMove,
    HandLookup)>`.
  - Use `lookup_all` inside pass 1 (replaces the conditional
    `score_hand` call).
  - The closure / `flat_map` yields `(BalatroMove, HandLookup)`.
  - Update the two test callers in `game.rs` to destructure
    `(mv, _)`.
- `mcts.rs`: in `Worker::simulate`, the UCB loop iterates `(m, lookup)`
  pairs. The instant-win check uses `lookup.score >= score_needed`
  instead of `score_hand(hand) >= score_needed`. The hopelessness
  filter and `children.get(&m)` calls take the unwrapped `BalatroMove`
  (same as before).

Rollback plan: `git worktree remove experiments/wt/006-lookup-all && git
branch -D exp/006-lookup-all`.

## Results

Baseline JSONs in tables below are `baseline-b63dc5d-*` (re-benched
this pass for matched conditions; hot-path source unchanged from
`a0e95c6`).

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1071 | 0.1148 | **+7.20%** | 8.19e-08 |
| step-mid  | 0.4373 | 0.4765 | **+8.97%** | 9.62e-06 |
| step-hard | 1.0896 | 1.1714 | **+7.51%** | 1.21e-06 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4028 | 0.4328 | **+7.47%** | 2.64e-06 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

### Profile, step-mid self-time (samply, 4 kHz × 10 iter)

| Frame | baseline | candidate | Δ |
|---|---:|---:|---:|
| `legal_moves` | 52.6% | 55.3% | +2.7pp |
| `simulate` (body) | 34.4% | 39.9% | +5.5pp |
| `score_hand` (instant-win check) | 8.1% | **0%** | -8.1pp |
| `hashbrown::*` total | 1.6% | 1.6% | flat |

## Verdict

**Dropped.** The targeted optimization worked exactly as designed —
`score_hand` is gone from the profile (the threaded `lookup.score`
fully replaced the per-Play LUT call). But the cost of carrying
`HandLookup` as the iterator's `Item` type swamped the savings.

### Absolute time accounting (step-mid)

Baseline 437 ms vs candidate 477 ms = +40 ms regression. Where it went:

| Frame | baseline ms | 006 ms | Δ ms |
|---|---:|---:|---:|
| `legal_moves` | 230 | 264 | **+34** |
| `simulate` body | 150 | 190 | **+40** |
| `score_hand` | 35 | 0 | **−35** |
| total accounted | 415 | 454 | +39 |

The 8% saved on `score_hand` was real, but threading `HandLookup`
through the iterator made every per-move byte more expensive: 24-byte
`(BalatroMove, HandLookup)` pairs instead of 16-byte `BalatroMove`s
cost ~+34 ms in `legal_moves` (the internal buffer is now
`Vec<(CardSet, HandLookup)>`) and ~+40 ms in `simulate`'s UCB
scan loop. Net +39 ms.

### Lessons

1. **Sharing a small value across two hot loops via a wider iterator
   item is a net loss when the value itself is cheap to recompute and
   the iteration is bytes-bound.** The instant-win `score_hand` call
   was 8% only because it was called per Play move per visit; each
   individual call was a single LUT read, which is ~free in L1.
   Inflating every iteration by 50% of its payload size to skip a
   ~free call hurts.
2. **The right plumbing for shared state is the cache, not the
   iterator.** If you want both `legal_moves` and `simulate.instant_win`
   to share a precomputed score, store it on the `TreeNode` (i.e.,
   what 007/008 attempted). The iterator should stay narrow.
3. The `lookup_all` helper itself (one `mask_to_index` for two LUT
   reads) is fine and slightly cheaper than two separate `lookup_*`
   calls — but ~10 calls per `legal_moves` invocation (only the
   Straight+ subset uses both), so the saving is negligible. Keep
   `lookup_all` available; don't expose `HandLookup` through
   `legal_moves`.

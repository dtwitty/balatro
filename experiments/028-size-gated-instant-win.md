# 028 — size-gated instant-win check

**Status**: adopted
**Branch / worktree**: none — small change in `src/hand_lut.rs` +
`src/mcts.rs`.
**Baseline**: `911e18f` master (post-027). See
`experiments/BASELINE.md` and `experiments/PROFILE.md`.

## Hypothesis

The instant-win shortcut inside `Worker::simulate` runs
`score_hand(hand) >= score_needed` on every `Play` move in both
fast and slow paths. Per the post-027 profile, `score_hand` is
**23.9% of step-mid self time** and **23.8% of step-hard** — the
single biggest external frame still in scope after 027 stripped
the fast-path iterator overhead.

`score_hand`'s return is bounded by the played hand's *size*:
no k=1 (high-card) play can ever score more than 16 chips × 1
mult = 16; no k=2 (pair) play more than 64; no k=3 (three-of-a-kind)
more than 189; etc. These bounds depend only on Balatro's hand-type
chip / mult tables and the per-rank chip values, not on the
played hand's specific cards.

If we precompute `MAX_PLAY_SCORE[k]` for k=1..5 once at startup
(by scanning the `SCORES_1`..`SCORES_5` LUTs that already exist),
the instant-win check becomes:

```rust
if hand.0.count_ones() >= min_winning_size {
    if score_hand(hand) >= score_needed { return 1.0; }
}
```

where `min_winning_size = smallest k with MAX_PLAY_SCORE[k] >= score_needed`
(or 6 if no k can win). The size check is one `count_ones` (single
instruction on ARM64) + one compare. The `score_hand` LUT call
costs ~10–15 cycles. So skipping it on subsets that provably can't
win is pure savings.

Per-state expected savings:

| Scenario | target | score_needed at root | k's skipped | % of subsets skipped (8-card hand) |
|---|---:|---:|---|---:|
| step-easy | 500 | 500  | 1, 2, 3       | (8+28+56)/218 = **42%** |
| step-mid  | 1000 | 1000 | 1, 2, 3, 4    | (8+28+56+70)/218 = **74%** |
| step-hard | 1200 | 1200 | 1, 2, 3, 4, *maybe* 5 | (8+28+56+70+56)/218 = **100%**, less by edge |
| game-mid  | 800  | 800  | 1, 2, 3, 4    | ~74% root, dropping as score grows |

For step-hard (target=1200), `MAX[5] = 1208` (vanilla royal flush),
which is `>= 1200` — so k=5 is *not* skipped. Same for any score-
needed up to 1208. Above 1208 (impossible at the listed targets)
we'd skip everything.

Pre-bench predictions:

- **S2 step-mid: −10% to −18%.** `score_hand` is 23.9% of self
  time; skipping 74% of calls cuts ~17pp directly. Some of that
  savings gets reabsorbed by the surrounding loop body (now
  branching on size before the call). Realistic floor: 10%.
- **S2 step-easy: −5% to −10%.** Smaller savings because k=4
  and k=5 plays still pay. score_hand at 28.8% × 42% skipped = ~12pp,
  realistically half that delivered.
- **S2 step-hard: −12% to −20%.** score_hand at 23.8% × ~80% skipped
  (everything but k=5, and we still iterate to look at the few k=5
  hands). High-yield.
- **S1 game-mid: −5% to −12%.** Decays as the game progresses
  and `score_needed` drops; weighted average across turns.
- **E1 byte-identical** at every target. We only skip calls whose
  result we already know would be `false`.

Falsifiable two ways:

1. E1 isn't byte-identical → `MAX_PLAY_SCORE[k]` is understated
   for some k, causing the skip to swallow a real instant-win.
   To guard against this we compute `MAX_PLAY_SCORE` at runtime
   from the actual LUTs (no hand-coded values), so the bound is
   exact by construction.
2. Bench gate: step-mid Δ ≤ −5% with p < 0.01. Below that, the
   model of "score_hand call cost is what's being shaved" was
   wrong (e.g., LLVM was already branch-predicting and partially
   skipping the LUT load).

## Motivation

Per post-027 profile, step-mid samples:
- `Worker::simulate` body: 62.7% (contains iteration + Play/Discard
  match + the `score_hand` *call site* dispatch)
- `score_hand`: 23.9% (the LUT call body itself)

The instant-win check sits at the intersection of these two
frames. Every `Play` move's loop iteration does:

1. Match `BalatroMove::Play(hand)` (charged to simulate body).
2. Call `score_hand(hand)` (charged to score_hand).
3. Compare result to `score_needed` (charged to simulate body).
4. Conditional return.

For ~74% of k=1..4 subsets at step-mid, step 2 is guaranteed
useless. We pay for steps 1 + 3 + 4 today (a few cycles each)
plus the call to step 2 (~10–15 cycles). Skipping step 2 saves
the LUT load and the `mask_to_index` work inside it.

## Approach

### Code change

In `src/hand_lut.rs`, add a `OnceLock<[u16; 6]>` populated by
scanning `SCORES_1`..`SCORES_5`:

```rust
use std::sync::OnceLock;

static MAX_PLAY_SCORE_PER_SIZE: OnceLock<[u16; 6]> = OnceLock::new();

/// Maximum possible value of `score_hand(hand)` over all `k`-card
/// CardSets, for k=0..=5. Index 0 is 0 (no plays of size 0); the
/// rest are derived from the LUTs at first access so the bound is
/// exact by construction. Used by `min_winning_play_size` to gate
/// the instant-win check in `Worker::simulate`.
pub fn max_play_score_per_size() -> &'static [u16; 6] {
    MAX_PLAY_SCORE_PER_SIZE.get_or_init(|| {
        [
            0,
            SCORES_1.iter().copied().max().unwrap_or(0),
            SCORES_2.iter().copied().max().unwrap_or(0),
            SCORES_3.iter().copied().max().unwrap_or(0),
            SCORES_4.iter().copied().max().unwrap_or(0),
            SCORES_5.iter().copied().max().unwrap_or(0),
        ]
    })
}

/// Smallest k for which `MAX_PLAY_SCORE_PER_SIZE[k] >= score_needed`.
/// Returns 6 if no size can produce a winning play (in which case
/// the instant-win check should be skipped entirely).
#[inline]
pub fn min_winning_play_size(score_needed: u16) -> u32 {
    let maxes = max_play_score_per_size();
    for k in 1..=5 {
        if maxes[k] >= score_needed {
            return k as u32;
        }
    }
    6
}
```

In `src/mcts.rs`, both paths compute `min_winning_size` once at
the top of the `(hopeless_count, selected_move)` block and gate
the `score_hand` call:

Fast path:
```rust
let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
let mut first_hand: Option<CardSet> = None;
for hand in state.hand.hands() {
    if hand.0.count_ones() >= min_winning_size
        && crate::game::score_hand(hand) >= score_needed {
        self.instant_wins += 1;
        return 1.0;
    }
    if first_hand.is_none() { first_hand = Some(hand); }
}
let h = first_hand.expect("undecided state has legal moves");
(0u64, BalatroMove::Play(h))
```

Slow path:
```rust
let min_winning_size = crate::hand_lut::min_winning_play_size(score_needed);
// ... existing UCB setup ...
for m in state.legal_moves() {
    if let BalatroMove::Play(hand) = m {
        if hand.0.count_ones() >= min_winning_size
            && crate::game::score_hand(hand) >= score_needed {
            self.instant_wins += 1;
            return 1.0;
        }
    }
    // ... existing UCB selection ...
}
```

(The same size gate could be applied to the 014 leaf shortcut at
the top of `simulate`, but that loop only runs when `hands_left == 1
&& discards_left == 0` and is already small.)

### Correctness argument

- `MAX_PLAY_SCORE[k]` is computed by scanning the SCORES_k arrays
  end-to-end. Every CardSet of size k indexes into SCORES_k via
  `mask_to_index`; the max over all values is therefore the true
  maximum of `score_hand(h)` over all k-card CardSets.
- If `hand.count_ones() < min_winning_size`, then by definition
  `MAX_PLAY_SCORE[count_ones()] < score_needed`, which means
  `score_hand(hand) <= MAX_PLAY_SCORE[count_ones()] < score_needed`,
  i.e. `score_hand(hand) >= score_needed` is `false`. Skipping the
  call is identical to evaluating it to `false`.
- Both paths still iterate every legal move; first_hand tracking
  and UCB selection are unchanged. The MCTS exploration of weak
  plays as pseudo-discards is preserved.
- E1 must be byte-identical at every target.

### What does not change

- `legal_moves` (still card-major LegalMovesIter via 021A).
- Fast-path bypass (still iterates `hand.hands()` directly via 027).
- Slow-path UCB selection (still the post-027 body).
- 014 leaf shortcut (still inline; would be a separate experiment).
- The MCTS search trajectory: the same `Play(first_hand)` for
  first-visits, same UCB tiebreaks on revisits.

### Rollback

`git checkout -- src/hand_lut.rs src/mcts.rs`. Single-commit
scope.

### What's deliberately NOT in this experiment

- Applying the same size gate to the 014 leaf shortcut. Leaf
  shortcut is already cheap and runs only when discards_left ==
  hands_left - 1 == 0; surface is sub-1%.
- Per-hand upper bounds (using the actual cards available). The
  per-size constant bound is the tightest size-only bound; per-
  hand bounds would tighten further but at the cost of complexity
  the user explicitly flagged.
- Compile-time computation of `MAX_PLAY_SCORE`. const-fn scanning
  the SCORES_K arrays would work but the runtime OnceLock is
  simpler and pays a one-time ~13 µs at startup (negligible).

## Results

### Bench tags

- `exp027` — baseline at `911e18f` (post-027).
- `exp028` — this change.

### S2 (per-call wall-clock, hyperfine n=30, step-easy n=54/61)

| Scenario | exp027 mean ± σ (s) | exp028 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0493 ± 0.0024 | 0.0455 ± 0.0023 | **−7.7%**  | 7.0e-14 |
| step-mid  | 0.1795 ± 0.0045 | 0.1561 ± 0.0023 | **−13.1%** | 9.9e-28 |
| step-hard | 0.4382 ± 0.0235 | 0.3851 ± 0.0070 | **−12.1%** | 1.2e-13 |

Every scenario clears the adoption gate (step-mid ≤ −5% with p <
0.01). Sigma also dropped on step-hard (23.5 → 7.0 ms) — the
size-gate cuts off a long tail of LUT calls that contributed
microarchitectural variance.

### S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | exp027 mean ± σ (s) | exp028 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.1918 ± 0.0116 | 0.1688 ± 0.0025 | **−12.0%** | 6.7e-12 |

### E1 (win rate, sims=5000, N=400)

| Target | exp027 wins/N | exp028 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 |

Byte-identical at every target — the `MAX_PLAY_SCORE` bound is
exact by construction (computed by scanning SCORES_K), so no
instant-win was missed.

### `MAX_PLAY_SCORE` measured at runtime

| k | MAX[k] | Comment |
|---:|---:|---|
| 1 | 16   | high-card Ace |
| 2 | 64   | pair of Aces |
| 3 | 189  | three-of-a-kind Aces |
| 4 | 728  | four-of-a-kind Aces |
| 5 | 1208 | royal flush |

`min_winning_play_size` for the bench scenarios:

| Target | score_needed at root | min_winning_size | k's skipped |
|---:|---:|---:|---|
| 500  | 500  | 4 | 1, 2, 3 |
| 800  | 800  | 5 | 1, 2, 3, 4 |
| 1000 | 1000 | 5 | 1, 2, 3, 4 |
| 1200 | 1200 | 5 | 1, 2, 3, 4 (k=5 still pays because 1208 ≥ 1200) |

### Profile delta (step-mid)

Not re-recorded — the wall-clock movement (−13.1%) is decisive,
and the cost-shape change is predictable: `score_hand` frame
should shrink ~75% in absolute terms (we skip 74% of calls at
step-mid root, with the score_needed-decay shifting the ratio
slightly as the search descends).

## Verdict

**Adopted.** All four scenarios cleared their gates by an order
of magnitude in significance:

- step-easy −7.7%   (p = 7e-14)
- step-mid  −13.1%  (p = 1e-27) — model predicted −10% to −18%
- step-hard −12.1%  (p = 1e-13) — model predicted −12% to −20%
- game-mid  −12.0%  (p = 7e-12) — model predicted −5% to −12%

E1 byte-identical at every target, as expected (MAX bound exact
by construction).

The size gate skips 42% of `score_hand` calls at step-easy and
74% at step-mid/step-hard/game-mid (per the per-size MAX table
above). Wall-clock movement matches the surface-area model
within a factor of ~1.5 — the size gate's `count_ones` + compare
adds back a few cycles per iteration, but they're cheap relative
to the LUT load it avoids.

### Decision criteria (as written pre-bench)

- **Adopt** if E1 byte-identical at every target AND Δ S2 step-mid
  ≤ −5% with p < 0.01.  → **Met by huge margin.**
- **Drop** if E1 moves by ≥1pp at any target.  → Not triggered.
- **Drop** if Δ S2 step-mid > −2%.  → Not triggered.

### Follow-up directions

- The `score_hand` frame should now be substantially smaller in
  the profile. Re-record `PROFILE.md` to refresh the picture for
  the next round of experiments.
- The next high-yield target depends on what shrinks vs grows.
  Likely candidates now that `score_hand` is suppressed:
  `Worker::simulate` body (still dominant — selection-loop work
  + HandsIterator), the slow-path's HashMap probes, or `apply_move`.
- The `MAX_PLAY_SCORE` table is also reusable for other cheap
  pruning: e.g., the slow path's UCB selection could use it to
  pre-rank Plays by "could this win the round in `hands_left`
  hands" — a richer hopeless-pruning signal.

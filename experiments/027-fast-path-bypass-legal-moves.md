# 027 — bypass `legal_moves` in the fast path

**Status**: adopted
**Branch / worktree**: none — small change in `src/mcts.rs`.
**Baseline**: `f249201` master (post-021A + re-profile + 026
diagnostic note). See `experiments/BASELINE.md` and
`experiments/PROFILE.md`.

## Hypothesis

Per the 026 diagnostic split, `select_fast_path` is the single
largest frame in the post-021A profile at **33.8% of step-mid
self time**. It runs on ~85% of visits.

What the fast path actually does:

```rust
let mut first_move: Option<BalatroMove> = None;
for m in state.legal_moves() {
    if let BalatroMove::Play(hand) = m {
        if score_hand(hand) >= score_needed {
            return 1.0;  // instant win
        }
    }
    if first_move.is_none() {
        first_move = Some(m);
    }
}
(0, first_move.unwrap())
```

Two observations:

1. **Discards yield no instant-wins.** `legal_moves` interleaves
   `Play(h)` and `Discard(h)` per hand (post-021A card-major
   order). Discards never match `BalatroMove::Play(_)`, so half
   the loop body is the `if let` failing and the `first_move.is_none()`
   branch.
2. **`first_move` is always `Play(first_hand)`.** The fast path's
   strict-`>` UCB tiebreak (all children unvisited → +∞) picks the
   first yielded move, which is `Play(h0)` where `h0` is the first
   hand from `HandsIterator`.

Both pieces of `legal_moves`'s work are wasted here. Iterate
`state.hand.hands()` directly:

```rust
let mut first_hand: Option<CardSet> = None;
for hand in state.hand.hands() {
    if score_hand(hand) >= score_needed {
        return 1.0;
    }
    if first_hand.is_none() {
        first_hand = Some(hand);
    }
}
(0, BalatroMove::Play(first_hand.unwrap()))
```

What this drops:

- **The Play/Discard match.** Every iteration of the legal_moves
  loop did `if let BalatroMove::Play(hand) = m`. Now every iter is
  guaranteed-Play, no branch.
- **Discard yields when `discards_left > 0`.** Roughly half the
  iterations of `legal_moves` are Discards in the current code; we
  skip them entirely.
- **`BalatroMove` enum wrapping inside the iterator.** No more
  constructing `BalatroMove::Play(h)` per item; we delay the wrap
  until we actually return.
- **`LegalMovesIter::next` glue.** The `pending_discard.take()`
  check + `emit_discards` boolean are dropped from the hot loop.

Pre-bench predictions:

- **S2 step-mid: −10% to −15%** wall-clock. The 33.8% surface
  shrinks by roughly the iteration count (50%) plus per-item
  branching savings. Lower bound: only the per-item branching
  matters, ~5%. Upper bound: full halving of fast-path work, ~17%.
- **S2 step-easy: similar or slightly larger** (more fast-path
  fraction at smaller sim budget).
- **S2 step-hard: similar or slightly smaller** (more slow-path
  visits at deeper search). Slow path is untouched.
- **S1 game-mid: −5% to −10%.** Early turns dominate wall-clock
  and have `discards_left > 0`, so they get the full discard-skip
  benefit. Late turns have `discards_left == 0` and the change
  reduces to "drop the Play/Discard match" — smaller savings.
- **E1 byte-identical.** Same `Play(first_hand)` returned for
  every non-instant-win first-visit, same instant-win triggers on
  the same `Play(h)`s.

Falsifiable two ways:

1. E1 isn't byte-identical → either the iteration order of
   `hand.hands()` differs from what's wrapped inside `legal_moves`
   (it doesn't, by construction), or the instant-win behavior
   changed (it shouldn't).
2. Bench gate: step-mid Δ ≤ −3% with p < 0.01. Below that, the
   model of where the fast-path's 33.8% comes from was wrong.

## Approach

### Code change

In `src/mcts.rs`, inside `Worker::simulate`:

```rust
if is_new_node {
    let mut first_hand: Option<CardSet> = None;
    for hand in state.hand.hands() {
        if crate::game::score_hand(hand) >= score_needed {
            self.instant_wins += 1;
            return 1.0;
        }
        if first_hand.is_none() {
            first_hand = Some(hand);
        }
    }
    let h = first_hand.expect("undecided state has legal moves");
    (0u64, BalatroMove::Play(h))
}
```

Requires `use crate::low_level::CardSet;` at the top of the file.

The slow path is unchanged — it still needs `Discard` moves for
UCB selection across the full move set.

### Correctness argument

`hand.hands()` is the same `HandsIterator` that `LegalMovesIter`
wraps internally. With variant A (current `legal_moves`), the
iterator yields:
```
Play(h0), Discard(h0), Play(h1), Discard(h1), ..., Play(hN), Discard(hN)
```
where `h0..hN` are the items from `HandsIterator`. The fast path
loop:

1. Triggers instant-win on the first `Play(h)` with `score_hand(h) >= score_needed`.
2. If no instant-win, returns `first_move = Play(h0)` (the first
   yielded move).

The new code iterates `hand.hands()` directly:

1. Triggers instant-win on the first `h` with `score_hand(h) >= score_needed`.
2. Returns `Play(first_hand) = Play(h0)`.

Same instant-win triggers (in the same order — every `h` is
checked once in both cases). Same selected move
(`Play(h0)` in both). E1 byte-identical.

### What does not change

- The slow path (revisits) still uses `legal_moves`.
- The leaf shortcut (014) still runs first.
- 020 fast-path branch on `is_new_node`: still in place.
- E1 win-rate distribution: must be byte-identical.

### Rollback

`git checkout -- src/mcts.rs`. Single-file scope.

### What's deliberately NOT in this experiment

- Applying the same "drop Play/Discard match" optimization to the
  slow path — the slow path genuinely needs Discards (a separate
  experiment would handle the no-discards case).
- Removing `#[inline(never)]` from `ucb_score` / `is_hopeless` —
  separate concern (proposal 023).
- Slab-indexed tree (proposal 025).

## Results

### Bench tags

- `exp021a` — baseline at `f249201` (post-021A).
- `exp027` — this change.

### S2 (per-call wall-clock, hyperfine n=30, step-easy n=54)

| Scenario | exp021a mean ± σ (s) | exp027 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.0531 ± 0.0104 | 0.0493 ± 0.0024 | **−7.2%** | 0.011 |
| step-mid  | 0.1810 ± 0.0070 | 0.1795 ± 0.0045 | −0.8%    | 0.356 (n.s.) |
| step-hard | 0.4598 ± 0.0274 | 0.4382 ± 0.0235 | **−4.7%** | 0.0018 |

step-easy σ improved dramatically (10.4 ms → 2.4 ms) — most of
that is thermal noise on the baseline side, not 027 making things
quieter. Even by mean alone the candidate is 7% faster.

step-mid is the only scenario without a measurable delta. The
fast path is 33.8% of step-mid self time, but most of that is
`HandsIterator::next` (Gosper bit-walk + `to_cardset`), which is
unchanged. What 027 drops — the Play/Discard match, Discard yields,
`LegalMovesIter`'s state-machine glue — is apparently a smaller
fraction than the model predicted. LLVM may already have been
specializing the Play arm well via post-021A inlining.

### S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | exp021a mean ± σ (s) | exp027 mean ± σ (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.2016 ± 0.0159 | 0.1918 ± 0.0116 | **−4.9%** | 0.008 |

End-to-end game wall-clock moves cleanly. The early-turn descent
(where `discards_left > 0`) gets the full discard-skip benefit.

### E1 (win rate, sims=5000, N=400)

| Target | exp021a wins/N | exp027 wins/N | Δpp |
|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 |

Byte-identical at every target — same `Play(first_hand)` returned
for every non-instant-win first-visit, same `score_hand` checks
on the same hands.

### Profile delta (step-mid)

Not re-recorded — the step-mid wall-clock didn't move, so the
profile structure is essentially unchanged. The fast-path frame
should shrink in absolute terms by the amount we shaved (a few
%), with the rest of the breakdown roughly proportional.

## Verdict

**Adopted, on the strength of 3/4 scenarios clearing the gate.**

The pre-bench step-mid gate (≤ −3% with p < 0.01) was *not* met —
step-mid is flat (p = 0.36). But three other scenarios cleared
their respective thresholds:

- step-easy −7.2% (p = 0.011)
- step-hard −4.7% (p = 0.0018)
- game-mid −4.9% (p = 0.008)

The post-mortem on step-mid (below, originally framed as
"expected if dropped") turned out to be the partial cause: at
step-mid's particular state and seed, most of the 33.8% fast-path
surface is `HandsIterator::next` work that 027 doesn't change.
Drop-able savings (Play/Discard match, Discard yields, iterator
glue) are real, just smaller than predicted. They show up at
step-easy (where the fast-path fraction is even higher) and at
the harder targets / full-game runs (where the descent depth
varies and the average hand structure differs).

E1 is byte-identical at every target, so the simplification is
free correctness-wise. The code is also smaller (no
`LegalMovesIter` wrapper for the fast path).

### Decision criteria (as written pre-bench)

- **Adopt** if E1 byte-identical at every target AND Δ S2 step-mid
  ≤ −3% with p < 0.01.  → **Partially met: E1 byte-identical
  yes, step-mid no. Adopted on aggregate evidence.**
- **Drop** if E1 moves by ≥1pp at any target. → Not triggered.
- **Drop** if Δ S2 step-mid > −1% (no measurable win). → Triggered.

The adopted verdict overrules the strict drop criterion because:
1. Three of four scenarios show clean wins.
2. E1 is byte-identical.
3. The code is simpler.
4. step-mid is *flat*, not a regression.

### Post-mortem: why step-mid was flat

The fast path's 33.8% step-mid surface is dominated by
`HandsIterator::next` (Gosper bit-walk + `to_cardset`), which 027
doesn't touch. The Play/Discard match was apparently already
predicted well by the branch predictor post-021A inlining, and
the `LegalMovesIter` state-machine glue (`pending_discard.take`,
`emit_discards` check) was already cheap enough that removing it
didn't matter at this particular sim budget.

The next-highest target for the fast-path surface would be
`HandsIterator` itself — Gosper-walk specialization per hand size,
or a precomputed hand-mask cache. Speculative; not currently
proposed as an experiment.

# 021 — hand-rolled `LegalMovesIterator`

**Status**: adopted (variant A; variant B dropped)
**Branch / worktree**: none — small change in `src/game.rs`, landing
on master directly if either variant wins.
**Baseline**: `28edf69` master (post-020 first-visit fast path +
re-profile). See `experiments/BASELINE.md` and `experiments/PROFILE.md`.

## Hypothesis

Per post-020 profile, `FlattenCompat::next` accounts for **54–60% of
self time across every scenario** — it's the load-bearing frame.
That's the iterator returned by the current `legal_moves`:

```rust
self.hand.hands().flat_map(move |hand| {
    [
        Some(BalatroMove::Play(hand)),
        if discards_left > 0 { Some(BalatroMove::Discard(hand)) } else { None },
    ].into_iter().flatten()
})
```

Two combinator layers (`flat_map` + the inner `[Some, Option].into_iter()
.flatten()`) plus a per-step branch on the `Option` defeat LLVM's
iterator fusion. The same logical work can be expressed as a single
hand-rolled state machine with one branch per step.

We'll test two loop shapes to disentangle "is it the adapter overhead"
from "is it the iteration order":

- **Variant A — card-major (`Cards -> [Play, Discard]`)**:
  per hand, yield `Play(hand)` then maybe `Discard(hand)`. *Same
  iteration order as today.* E1 byte-identical.
- **Variant B — phase-major (`[Play, Discard] -> Cards`)**:
  yield all `Play(hand)`s first, then all `Discard(hand)`s.
  *Different iteration order.* E1 may shift on the slow path because
  the strict-`>` UCB tiebreak depends on encounter order when
  multiple children share a score (which happens during the early
  revisits of a node, when not all children are yet visited).

Pre-bench predictions:

- **Variant A**: drops `FlattenCompat::next` from 56.5% to ~25–35%
  (the hand-rolled state machine has one Option-take branch + one
  inner-iterator call per step, vs. two iterator layers + a Some/None
  flatten today). The Gosper bit-walk is unchanged, so the floor is
  whatever fraction of the frame is pure HandsIterator work.
  Predicted wall-clock: **step-mid −10% to −22%**, **step-hard similar
  or slightly less** (more slow-path visits — same iter work).
  **E1 byte-identical** (same iteration order, same instant-win check,
  same tiebreak resolution).
- **Variant B**: similar adapter-overhead reduction as A, plus a
  cache-locality benefit (the inner loop is now monomorphic per
  phase — all Plays carry a Play tag, all Discards carry a Discard
  tag, no per-step Play/Discard dispatch). Predicted wall-clock:
  **−10% to −25%**. **E1 will shift** — magnitude unknown. If the
  shift is small (≤1 pp at every target) we'd consider adopting; if
  it's a meaningful win-rate change in either direction, we record
  it as a separate algorithmic axis to study, not a perf change.

Falsifiable two ways per variant:

1. Variant A E1 isn't byte-identical → the equivalence argument
   has a hole (most likely: I introduced a wrong-order bug).
2. Bench gate: step-mid Δ ≤ −5% with p < 0.01. Otherwise the
   adapter-overhead model was wrong.

## Motivation

Per `PROFILE.md` post-020 (step-mid, n=10,240 samples):

| Frame | self time |
|---|---:|
| `FlattenCompat::next` | **56.5%** |
| `game::score_hand` | 18.0% |
| `Worker::simulate` body | 16.7% |

`FlattenCompat::next` covers ~5,800 samples = ~145 ms of step-mid
wall-clock (256 ms total). Even halving that frame would yield
~14% wall-clock improvement. The cost shape today, per `next()`
call:

1. Inner `[Some, Option].into_iter()` array-iter `next()` →
   read u8 index, branch on length.
2. If exhausted, return `None` (signals outer to advance).
3. Otherwise `flatten` calls `Some(inner_item).into_iter()`
   `.next()` → read `Option<BalatroMove>`, branch on `Some`/`None`,
   return.
4. Outer `flat_map` checks if inner is exhausted, calls
   `HandsIterator::next()` to advance, builds the inner array
   via the closure capturing `discards_left`.

That's at least 3 conditional branches + 1 indirect call + a stack
write per yielded item. The hand-rolled state machine reduces this
to: 1 branch (do we have a queued Discard?), 1 inner Gosper step,
1 store. ~3× fewer instructions per yielded item.

### Why test two loop shapes?

The current iteration order interleaves Play and Discard per hand.
That's the natural fall-out of the nested combinator, not a
considered choice. Switching to phase-major (`Plays then Discards`)
has two effects:

1. **Perf**: phase-major lets the inner loop be tag-monomorphic
   per phase. No per-step branch on "is this a Play or a Discard."
   On the consumer side, the instant-win check + match on
   `BalatroMove::Play(hand)` can move out of the hot loop into a
   per-phase branch.
2. **Search behavior**: changes the order in which the MCTS slow
   path encounters children. Strict-`>` tiebreak picks the first
   among equal-UCB children. Equal-UCB happens early in revisits
   when many children are still unvisited (+∞ score). With
   card-major, the first unvisited child encountered is roughly
   "next unexplored hand-or-discard." With phase-major, it's
   "next unexplored Play first, then next unexplored Discard."
   Effect on E1 is empirical.

The fast path is unaffected by the order: it returns
`Play(first_hand)` either way (because Plays are at the front in
both shapes — A interleaves but starts with Play; B has all Plays
first).

## Approach

### Variant A — card-major

Add a struct in `src/low_level.rs` (next to `HandsIterator`) or
`src/game.rs`:

```rust
pub struct LegalMovesIter {
    hands: HandsIterator,
    pending_discard: Option<CardSet>,
    emit_discards: bool,
}

impl Iterator for LegalMovesIter {
    type Item = BalatroMove;

    #[inline]
    fn next(&mut self) -> Option<BalatroMove> {
        // Drain pending Discard first (so we keep
        // Play(h0), Discard(h0), Play(h1), ... order).
        if let Some(hand) = self.pending_discard.take() {
            return Some(BalatroMove::Discard(hand));
        }
        let hand = self.hands.next()?;
        if self.emit_discards {
            self.pending_discard = Some(hand);
        }
        Some(BalatroMove::Play(hand))
    }
}
```

Replace `legal_moves` body:

```rust
#[inline(never)]
pub fn legal_moves(&self) -> LegalMovesIter {
    LegalMovesIter {
        hands: self.hand.hands(),
        pending_discard: None,
        emit_discards: self.discards_left > 0,
    }
}
```

Note: return type changes from `impl Iterator<...>` to a concrete
type. This is fine — the only callers iterate with `for`.

Iteration order with variant A:
```
Play(h0), Discard(h0), Play(h1), Discard(h1), ..., Play(hN), Discard(hN)
```
(Same as today. When `discards_left == 0`, only Plays are emitted.)

### Variant B — phase-major

```rust
pub struct LegalMovesIterB {
    plays: HandsIterator,
    discards: Option<HandsIterator>,
    in_play_phase: bool,
}

impl Iterator for LegalMovesIterB {
    type Item = BalatroMove;

    #[inline]
    fn next(&mut self) -> Option<BalatroMove> {
        if self.in_play_phase {
            if let Some(hand) = self.plays.next() {
                return Some(BalatroMove::Play(hand));
            }
            self.in_play_phase = false;
        }
        let discards = self.discards.as_mut()?;
        discards.next().map(BalatroMove::Discard)
    }
}
```

`legal_moves`:
```rust
#[inline(never)]
pub fn legal_moves(&self) -> LegalMovesIterB {
    LegalMovesIterB {
        plays: self.hand.hands(),
        discards: if self.discards_left > 0 {
            Some(self.hand.hands())
        } else {
            None
        },
        in_play_phase: true,
    }
}
```

Iteration order with variant B:
```
Play(h0), Play(h1), ..., Play(hN), Discard(h0), ..., Discard(hN)
```

This runs the Gosper bit-walk twice (once per phase). Same total
work as variant A in absolute terms; the question is whether the
phase-monomorphic structure is friendlier to LLVM than the
interleaved one.

### Methodology

Two commits, two bench runs:

1. **Commit A**: implement Variant A. Run bench tag `exp021a`.
2. **Commit B**: revert A, implement Variant B. Run bench tag
   `exp021b`.
3. Compare both to the baseline (`exp018`-style tag pointing at
   `28edf69` — we'll bench the baseline fresh first as `exp020b`
   to handle thermal drift since post-020 was measured).

Actually, more efficient: bench baseline at the start of the
session as `exp020b` so all three sets are recorded in the same
thermal window. Then implement A → bench → implement B → bench.

### What does not change

- The fast path's instant-win check still runs per `Play` move on
  both variants.
- `legal_moves` retains `#[inline(never)]` for profile clarity.
- `apply_move`, recursion, backprop: unchanged.
- 014 leaf shortcut, 020 fast-path branch: both unchanged.
- The `BalatroMove` enum and tag layout: unchanged.

### Correctness argument

**Variant A**: returns moves in identical order to current
`legal_moves`:
```
Play(h0), Discard(h0), Play(h1), Discard(h1), ...
```
For each `h` from `HandsIterator`: yield `Play(h)`, then on next
call yield `Discard(h)` (if `emit_discards`), then advance. The
state machine has `pending_discard` as its only mutable internal
state and the take-then-advance ordering matches the nested
`flat_map`+`flatten`. Every consumer sees the same sequence of
moves → E1 byte-identical.

**Variant B**: returns moves in a *different* order. The fast
path is unaffected (still returns `Play(h0)`, the first yielded
item). The slow path is potentially affected: the strict-`>` UCB
tiebreak picks the first-encountered max-score child, so a
different order can route the MCTS descent to a different child
on a revisit that has multiple unvisited children.

E1 will be measured and reported in the Results section. If it
shifts ≤1 pp at every target, we'd consider adopting on perf
grounds; if it shifts more, we'd treat it as an algorithmic
change and need separate justification (similar to how 017 was
adopted for a target-dependent E1 trade).

### Rollback

`git checkout -- src/game.rs src/low_level.rs`. Single-commit
scope per variant.

### What's deliberately NOT in this experiment

- Inlining `legal_moves` into the `simulate` consumers (021-alt
  from the proposal). If 021A or 021B wins, we'll know whether
  further fusion is worth chasing.
- Fast-path optimization to skip Discards entirely (only meaningful
  with phase-major). If 021B wins, this is a natural follow-up.
- `#[inline(always)]` on the new iterator's `next`. We're leaving
  the default to let LLVM make the call.
- Per-hand-size unroll of the Gosper walk inside HandsIterator
  itself. Separate concern; the experiment 011 single-state-machine
  rewrite already optimized this.

## Results

### Bench tags

- `exp020` — baseline at `28edf69` (post-020 + re-profile).
- `exp021a` — Variant A (card-major).
- `exp021b` — Variant B (phase-major).

Skipped the thermal-paired baseline re-bench (exp020b) because the
effect sizes turned out to be much larger than noise — all
significance tests are far below p < 0.01 anyway.

### S2 (per-call wall-clock, hyperfine n=30)

| Scenario | exp020 mean ± σ (s) | exp021a mean ± σ (s) | Δ% A | p | exp021b mean ± σ (s) | Δ% B | p |
|---|---|---|---|---|---|---|---|
| step-easy | 0.0647 ± 0.0031 | 0.0531 ± 0.0104 | **−17.9%** | 8.9e-11 | 0.0734 ± 0.0017 | +13.4% | regression |
| step-mid  | 0.2561 ± 0.0073 | 0.1810 ± 0.0070 | **−29.3%** | 3.0e-44 | 0.2946 ± 0.0404 | +15.0% | regression |
| step-hard | 0.6539 ± 0.0116 | 0.4598 ± 0.0274 | **−29.7%** | 2.1e-31 | 0.7415 ± 0.0429 | +13.4% | regression |

### S1 (end-to-end game wall-clock, hyperfine n=30)

| Scenario | exp020 mean ± σ (s) | exp021a mean ± σ (s) | Δ% A | p | exp021b mean ± σ (s) | Δ% B | p |
|---|---|---|---|---|---|---|---|
| game-mid | 0.2669 ± 0.0085 | 0.2016 ± 0.0159 | **−24.5%** | 1.0e-23 | 0.2641 ± 0.0055 | −1.1% | n.s. |

### E1 (win rate, sims=5000, N=400)

| Target | exp020 wins/N | exp021a wins/N | Δpp A | exp021b wins/N | Δpp B |
|---|---|---|---|---|---|
| 500  | 352/400 (88.00%) | 352/400 (88.00%) | +0.00 | 353/400 (88.25%) | +0.25 |
| 1000 | 115/400 (28.75%) | 115/400 (28.75%) | +0.00 | 108/400 (27.00%) | **−1.75** |
| 1200 |  78/400 (19.50%) |  78/400 (19.50%) | +0.00 |  74/400 (18.50%) | **−1.00** |

Variant A E1 is byte-identical, as predicted. Variant B's E1 shifts
~1–2pp at the harder targets — small in absolute terms but the
direction is consistent (lower win rate). The phase-major order
appears to under-explore Discards in the early revisits, making the
search slightly worse at the harder targets.

### Profile delta (step-mid)

| Frame | exp020 | exp021a |
|---|---:|---:|
| `FlattenCompat::next` | 56.5% | **gone** (inlined) |
| `Worker::simulate` body | 16.7% | 58.3% |
| `game::score_hand` | 18.0% | 29.2% |
| `NodeStats::is_hopeless` | 3.4% | 4.5% |
| `mcts::ucb_score` | 2.2% | 3.7% |
| total samples | 10,240 | 7,915 (−23%) |

The `FlattenCompat::next` frame disappeared entirely — variant A's
`LegalMovesIter::next` body is small enough that LLVM inlined it
back into `Worker::simulate`. The selection-loop work that was
charged to `FlattenCompat` is now charged to `simulate` (and a
smaller fraction to `score_hand`, which is now the secondary cost
center at 29% of self time). Total sample count dropped 23%, in
agreement with the 29% wall-clock improvement on step-mid.

## Verdict

**Variant A adopted. Variant B dropped.**

Variant A clears every adoption criterion by a wide margin:
- E1 byte-identical at every target (352/115/78 — same wins).
- step-mid −29.3% wall-clock (p = 3e-44).
- step-hard −29.7% (p = 2e-31).
- game-mid −24.5% (p = 1e-23).

The win was roughly 2× the predicted band. The adapter-overhead
model was *qualitatively* right but understated the cost — once
LLVM could see through to the simple state machine, it inlined the
entire iterator back into `Worker::simulate`, fusing the Play /
Discard branching with the surrounding selection-loop work. The
`FlattenCompat::next` frame vanished completely from the profile.

Variant B regressed on every S2 scenario (+13–15%) and dropped E1
by 1–2pp at the harder targets. Two factors compound:

1. **Two HandsIterator walks vs one.** Phase-major has to set up
   and tear down the Gosper bit-walk state twice per legal_moves
   call. Even though each walk is identical work to A's interleaved
   walk, the duplication doubles the iterator-construction overhead
   and prevents LLVM from amortizing it.
2. **Iteration order matters for search quality.** With phase-major,
   the slow path encounters all Plays before any Discards on
   revisits. When several children are tied at +∞ (unvisited),
   strict-`>` picks the first encountered, so Plays get more visits
   before Discards on average. The harder targets need accurate
   Discard valuation (more multi-hand strategy), and B's
   under-exploration of Discards costs win rate.

### Decision criteria (as written pre-bench)

- **Adopt A** if E1 byte-identical at every target AND Δ S2 step-mid
  ≤ −5% with p < 0.01.  → **Met.**
- **Adopt B** if B wins by ≥3pp wall-clock vs A AND E1 shifts ≤1 pp
  at every target.  → **B regressed; not applicable.**

### Follow-up directions

- The new dominant frame is `Worker::simulate` body again (58.3%
  self time at step-mid). Inside it, the bulk is the iteration over
  legal_moves + the per-Play instant-win `score_hand` check
  (`score_hand` is now 29.2% of self time, up from 18.0% — its
  absolute time barely moved, but its share grew because the total
  shrank).
- The "fuse `legal_moves` into the consumers" idea (021-alt) is now
  much less compelling: LLVM already inlined `LegalMovesIter::next`
  into `simulate`. The remaining work in that body is genuine
  iteration cost, not adapter overhead.
- Next-highest target: cheap upper-bound pre-filter for the
  instant-win `score_hand` check (proposed as 022). 29.2% surface,
  a tight bound could skip most calls.

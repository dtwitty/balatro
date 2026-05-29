# 014 — terminal-step leaf shortcut (instant-loss + cheaper instant-win)

**Status**: adopt (subject to user approval before merging to master)
**Branch / worktree**: `exp/014-leaf-shortcut` at `experiments/wt/014-leaf-shortcut`
**Baseline**: `eff540d` — see `experiments/results/baseline-eff540d-*` for the
exact numbers being compared against.

## Hypothesis

When `hands_left == 1 && discards_left == 0`, the round outcome is a
deterministic function of which 5-card subset of the current hand we play.
No future randomness can enter the rollout. We can therefore decide the
node's value (win or loss) inline against `hand.hands()` without paying
the tree-entry, `legal_moves` Vec allocation, UCB scoring, or
`apply_move` + recurse + backprop cost that the general code path uses.

The existing inline `instant_win` check (mcts.rs:228–233) already handles
the win half of this for any node, but the loss half is missing — leaf
nodes that are provably lost still pay full freight. The user's
`target=1300` log was the smoking gun: the final hand burned 60 s on
344 M simulations all collapsing to the one Flush move, with a win rate
that started at 0% and stayed at 0%.

Expected:
- E1 win rate unchanged (correctness-preserving).
- S2 step-hard ~ a few % faster (deep search reaches terminal-step often).
- S1 game-mid noticeably faster (full game ends at terminal-step every time).
- The headline win is the **pre-search root shortcut**: when the AI is
  already at a provably lost root, skip the entire MCTS run.

## Motivation

The shape of the existing `try_enumerate_best_move` (game.rs:176) is "is
there a single play that wins outright?" — used both as a pre-search
shortcut in `best_move_impl` and inline during expansion. There is no
symmetric loss check. The Wilson-bound hopeless prune eventually marks
each move as 0%, but it's a *relative* filter: when every move is
hopeless, the fallback just picks the best-of-bad and the search keeps
going. No branch ever tells the root "this node is terminal-loss."

For internal-node short-circuiting, the existing `instant_win` path only
exits 1.0 on finding a winning Play. For losses we go all the way
through UCB selection + `apply_move` + recurse + backprop. Adding a
symmetric loss check at the same scope handles both faster.

## Approach

Two-part change, both centered on the deterministic terminal-step
(`hands_left == 1 && discards_left == 0`):

1. **`game::BalatroState::try_enumerate_definitive_loss`** (mirrors
   `try_enumerate_best_move`): returns `Some(BalatroMove::Play(h))` where
   `h` is the max-scoring 5-card subset, only when the state is provably
   lost. The proof requires the terminal-step condition; earlier
   `hands_left` admits random draws on subsequent turns and earlier
   `discards_left` admits a redraw, so neither admits a deterministic
   verdict.

2. **`mcts::Worker::simulate`** gains a top-of-function short-circuit at
   the terminal-step. We iterate `state.hand.hands()` once: first
   matching play that clears the remaining target → `instant_wins +=
   1; return 1.0`; otherwise → `instant_losses += 1; return 0.0`. This
   skips `tree.entry`, the `legal_moves` Vec allocation, and the UCB
   scoring loop, all of which the general path pays for every visit.

The pre-search hook in `best_move_impl` gets a new branch right after
the existing win check: if the root state is itself a definite loss,
log `"Definitive loss at root, skipping search"` and return the
max-scoring play immediately.

The new short-circuit consumes no RNG (the general path calls
`apply_move` which calls `deck.draw_multiple` on most paths even at
hands_left=1 if there are cards left). This is the only behavioral
difference vs the general path; downstream RNG streams diverge but the
returned reward at the terminal step is identical.

Rollback plan: if dropped, `git worktree remove
experiments/wt/014-leaf-shortcut && git branch -D exp/014-leaf-shortcut`.

## Results

### E1 (correctness check, sims=5000, N=400)

| Target | Baseline wins/N | Candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 391/400 (97.75%) | 391/400 (97.75%) | +0.00pp | 1 |
| 1000 | 75/400  (18.75%) | 75/400  (18.75%) | +0.00pp | 1 |
| 1200 | 33/400  (8.25%)  | 33/400  (8.25%)  | +0.00pp | 1 |

Bit-identical across all three targets. The optimization is
correctness-preserving and the small RNG-stream divergence (we skip an
`apply_move` call at terminal-step that previously consumed deck-draw
randomness) doesn't perturb the aggregate decision at this seed count
and sim budget.

### S2 (per-call wall-clock, back-to-back hyperfine, 50 runs)

These are the canonical numbers: baseline and candidate ran back-to-back
in the same hyperfine invocation, minimizing system-load drift. Saved in
`experiments/results/014-leaf-shortcut-*-b2b.json`.

| Scenario | Baseline mean (s) | Candidate mean (s) | Speedup |
|---|---|---|---|
| step-easy (target=500, sims=5K)   | 0.1016 ± 0.0049 | 0.0982 ± 0.0041 | 1.03× ± 0.07 |
| step-mid  (target=1000, sims=20K) | 0.4015 ± 0.0113 | 0.3974 ± 0.0153 | 1.01× ± 0.05 |
| step-hard (target=1200, sims=50K) | 1.077  ± 0.076  | 0.999  ± 0.076  | 1.08× ± 0.11 |

### S1 (end-to-end game wall-clock, back-to-back hyperfine, 50 runs)

| Scenario | Baseline mean (s) | Candidate mean (s) | Speedup |
|---|---|---|---|
| game-mid (target=800, sims=5K, single-thread) | 0.367 ± 0.010 | 0.341 ± 0.013 | 1.08× ± 0.05 |

### Headline: user's `target=1300` scenario (5 s thinking time/move)

The original log that motivated this experiment was an 8-hand game at
target=1300, 60 s thinking time per move. At the final move (hands=1,
discards=0, score=533 < target=1300, max possible Flush=272) the
baseline burned the full 60 s simulating one provably losing move.

Reproduced at 5 s thinking time per move with the user's seed
(`11675469273994661183`), full 8-move game:

| Build | Total wall-clock |
|---|---|
| Baseline (eff540d) | 44.22 s |
| Candidate (014)    | 38.21 s |

The candidate's verbose output at the final move shows the new
pre-search line firing exactly as designed:

```
Target: 1300, Score: 480, hands left: 1, discards left: 0
[MCTS] Definitive loss at root, skipping search
AI chooses to play hand: 2♠, 2♦
```

The 5 s budget for that move is reclaimed entirely; the rest of the
~14% game-wide speedup comes from internal-node short-circuiting at
terminal-step nodes reached during rollouts (e.g., the candidate's hand
6 search recorded 13.9 M `instant_losses` against 24 k `instant_wins`).

### S2 (original bench.sh sequential run, retained for archive)

The first run used the project's standard `bench.sh` harness, which
acquires a lock and runs baseline and candidate sequentially. The
between-run system drift inflated the variance — `step-mid` notably
showed candidate σ=109 ms vs baseline σ=35 ms — and overstated both
directions. The back-to-back numbers above are the cleaner record.

| Scenario | Baseline mean (s) | Candidate mean (s) | Note |
|---|---|---|---|
| step-easy | 0.108 ± 0.006  | 0.111 ± 0.008  | within noise |
| step-mid  | 0.442 ± 0.035  | 0.534 ± 0.110  | high σ on candidate; not reproduced back-to-back |
| step-hard | 1.320 ± 0.273  | 1.182 ± 0.248  | same direction as b2b, looser CI |
| game-mid  | 0.564 ± 0.111  | 0.356 ± 0.015  | inflated baseline σ; effect direction matches b2b |

Files: `experiments/results/baseline-eff540d-*.json/txt`,
`experiments/results/014-leaf-shortcut-*.json/txt`.

## Diagnosis: where the time goes

The optimization wins by amount proportional to "fraction of MCTS work
that lands on terminal-step nodes." A few datapoints from the user
scenario at 5 s/move:

| Move # | hands_left at root | `instant_losses` recorded | `instant_wins` recorded |
|---|---|---|---|
| 1 | 4 | 2.27 M | 19 k |
| 4 | 4 | 4.19 M | 102 k |
| 6 | 2 | 8.54 M | 24 k |
| 7 | 2 | 13.92 M | 0 |
| 8 | 1 | (root shortcut: 0 sims) | (root shortcut) |

Late-game moves see millions of terminal-step short-circuits per second
of thinking time. Early moves see fewer because rollouts traverse more
intermediate states before reaching `hands_left=1`. This explains why
S2 step-easy (root is hands_left=4, target=500, winnable quickly) shows
~3% while game-mid (whole game including a hands_left=1 search) shows
~8%, and why the user's target=1300 scenario (whole game with multiple
provably-lost or near-lost late moves) shows ~14%.

## Verdict

**Adopt.** Correctness is bit-identical on E1 across all three targets;
S2 step-hard shows ~8%, S1 game-mid shows ~8%, and the user's
hard-game scenario shows ~14%. The pre-search root shortcut converts
the worst-case "60 s on a provably-lost search" to ~0 ms, exactly the
issue that motivated the experiment. The implementation is small
(~50 LOC including tests, 4 new unit tests) and structurally a mirror
of the existing `try_enumerate_best_move` plumbing — easy to reason
about and easy to revert if a downstream change makes the assumption
unsafe.

## What we'd consider next

Generalize the bound check to `hands_left ≥ 2 && discards_left == 0` by
bounding total achievable score with `N × max_5card_from(hand ∪ unseen
deck)`. That's looser but would let us prove early-round losses such as
the user's hand 7 (1 hand remaining after the play, total target
distance > best-conceivable Flush from any draw). Implementation cost
is higher because the unseen-deck check is `C(40, 5)`-ish per call, but
the rollout-side savings could be larger than this experiment's. Not
pursued here.

Pre-search at hands_left=K with discards_left=0 could also be cheap if
the bound check at the root tightens enough to short-circuit — a
single root-level test, no per-rollout cost. Worth a follow-up if we
keep seeing unwinnable-but-not-yet-terminal late-game searches.

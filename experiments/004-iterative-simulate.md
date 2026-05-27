# 004 — iterative-simulate

**Status**: dropped
**Branch / worktree**: `exp/004-iterative-simulate` at `experiments/wt/004-iterative-simulate`
**Baseline**: `a0e95c6` — see `experiments/results/baseline-a0e95c6-*` for the
exact numbers being compared against. The hot-path source files
(`mcts.rs`, `game.rs`, `low_level.rs`) are unchanged between `a0e95c6` and
the current master `30ff2c9`, so the baseline JSONs remain the correct
reference.

## Hypothesis

Replace recursive `Worker::simulate` with an iterative descent + explicit
backprop stack. Each `BalatroState` is still probed twice per simulation
(once on descent for `entry`, once on backprop for `get_mut`), so this is
**not** a probe-count win — it's a recursion-overhead win: no per-frame
prologue/epilogue, no per-call `Entry::Vacant` match, and the borrow on
the children-hashmap is naturally released between descent and the next
state's lookup. Expect a small wall-clock improvement on step-mid /
step-hard (the deepest searches) and on game-mid; E1 must be unchanged
because the algorithm is identical.

Backlog item M7 listed this refactor; the original phrasing claimed it
"avoids the double tree lookup," but reading the code carefully both the
recursive and iterative formulations require one `entry` on descent and
one `get_mut` on backprop per non-terminal node. The honest hypothesis is
"removing call-stack overhead," predicting ~2–5% on step-mid /
step-hard, flat on step-easy (few nodes), flat E1.

## Motivation

Current `simulate`:
- `tree.entry(state)` → produces `&mut TreeNode` for the descent block.
- After the recursive call returns, `tree.get_mut(&state)` → second probe.
- Recursion depth is bounded by game length (≤ ~10 hands).

The recursive form forces the borrow checker to drop the `&mut TreeNode`
borrow before the recursive `simulate(next_state, ...)` call, which is why
the second `get_mut` exists at all. An explicit-stack form has the same
structural constraint but no call-stack machinery; on M1 with `cargo
build --release`, eliminating ~10 stack frames per simulation across
millions of sims is plausibly worth a couple percent.

## Approach

- Convert `Worker::simulate` into a `loop { ... } + backprop loop` form.
- Keep a `Vec<(BalatroState, BalatroMove)>` descent stack sized for
  typical game depth (start with `with_capacity(16)` — bounded by
  game length).
- Preserve all existing behavior: instant-win shortcut still triggers
  before pushing to the stack; hopeless-pruning logic unchanged; tree-hit
  and pruned-move counters incremented in the same places.
- Backprop loop pops the stack in reverse and updates child stats with
  the terminal reward. No probe reduction; reward is uniform along the
  path because rewards are terminal.

Rollback plan: `git worktree remove experiments/wt/004-iterative-simulate
&& git branch -D exp/004-iterative-simulate`.

## Results

Baseline JSONs in the table below are from `baseline-30ff2c9-*` (the
current master, identical hot-path code to `a0e95c6` — re-benched on the
same machine pass for matched conditions).

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | 0.1059 | 0.1060 | +0.08% | 0.90 |
| step-mid  | 0.4240 | 0.4302 | +1.46% | 0.218 |
| step-hard | 1.0311 | 1.0459 | +1.44% | 0.226 |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | 0.4261 | 0.4207 | -1.26% | 0.491 |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500  | 381/400 (95.25%) | 381/400 (95.25%) | +0.00pp | 1.00 |
| 1000 | 59/400 (14.75%)  | 59/400 (14.75%)  | +0.00pp | 1.00 |
| 1200 | 43/400 (10.75%)  | 43/400 (10.75%)  | +0.00pp | 1.00 |

## Verdict

**Dropped.** The change is algorithmically identical (E1 byte-for-byte
the same: 381/59/43 wins per target) and the wall-clock movements on
S1/S2 are all sub-2% with p ≥ 0.2 — i.e., a statistical wash. The
honest hypothesis ("a couple percent off step-mid / step-hard from
removing recursion overhead") didn't pan out: the rustc release-mode
prologue/epilogue for a self-recursive call ~10 deep is too cheap to
matter against the per-simulation cost (LUT lookups, hashmap probes,
RNG, `apply_move`). Net code complexity rises (an explicit `enum Step`,
an index-based backprop loop to satisfy the split-field borrow, a
worker-resident reusable stack) for no measurable win.

### Lessons

1. Iterative simulate is **not** a probe-count win unless you also
   change the keying scheme to one that lets descent and backprop
   share a single lookup (e.g., index-into-arena tree, or pointer
   caching). The "double lookup" in M7 wasn't a lookup count problem;
   it was a borrow-checker symptom.
2. First-cut iterative form **regressed** S1/S2 by ~5–20% because it
   added a per-simulation `Vec::with_capacity(16)` heap alloc. Moving
   the stack onto the `Worker` (one alloc per worker, reused
   `Vec::clear()` per sim) erased that regression — but only erased
   it, didn't turn it into a win. The pattern "per-call buffer →
   per-worker buffer" is a real perf hygiene rule worth remembering
   independently of this experiment's outcome.
3. M7's recommendation in `BACKLOG.md` reads "Avoids the double tree
   lookup" — that claim is incorrect for this codebase. Either drop
   M7 from the backlog or rewrite it to mention the actual structural
   refactor that *would* halve probes (arena-keyed tree).

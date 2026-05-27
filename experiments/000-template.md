# NNN — slug

**Status**: pending | running | adopted | dropped | inconclusive
**Branch / worktree**: `exp/NNN-slug` at `experiments/wt/NNN-slug`
**Baseline**: `<commit-sha>` — see results/baseline-`<sha>-*` for the
exact numbers being compared against.

## Hypothesis

One paragraph: what specific change, and what specific gain is expected on
which scenario(s). Be concrete enough that the result can falsify it. If
this is a pure-perf change, predict E1 stays flat too — that's how we
catch accidental quality regressions.

## Motivation

Profile evidence, asm read, instruction counts — whatever convinced you
the hypothesis is worth testing. A row table from `samply` / `perf stat` /
`cargo asm` is ideal here.

## Approach

Bullet list of code-level changes. Note any LUT / static-data deltas, since
those affect cold-start.

Rollback plan: if dropped, `git worktree remove
experiments/wt/NNN-slug && git branch -D exp/NNN-slug`.

## Results

### S2 (per-call wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| step-easy | | | | |
| step-mid | | | | |
| step-hard | | | | |

### S1 (end-to-end game wall-clock)

| Scenario | baseline mean (s) | candidate mean (s) | Δ% | p |
|---|---|---|---|---|
| game-mid | | | | |

### E1 (win rate, sims=5000, N=400)

| Target | baseline wins/N | candidate wins/N | Δpp | p |
|---|---|---|---|---|
| 500 | | | | |
| 1000 | | | | |
| 1200 | | | | |

## Verdict

**Adopted / Dropped / Inconclusive.** One paragraph explaining why. If the
hypothesis was wrong, say *how* it was wrong — that lesson is the whole
point of writing the file down.

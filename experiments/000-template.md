# NNN — slug

**Status**: pending | running | adopted | dropped | inconclusive
**Branch / worktree**: `exp/NNN-slug` at `experiments/wt/NNN-slug`
**Baseline**: `<commit-sha>`, mid = <mean>s ± <sigma>s, n=30

## Hypothesis

One paragraph: what specific change, and what specific gain is expected on
which scenario(s). Be concrete enough that the result can falsify it.

## Motivation

Profile evidence, asm read, instruction counts — whatever convinced you the
hypothesis is worth testing. A row table from `samply` / `perf stat` /
`cargo asm` is ideal here.

## Approach

Bullet list of code-level changes. Note any LUT / static-data deltas, since
those affect cold-start.

Rollback plan in one line: if dropped, `git worktree remove
experiments/wt/NNN-slug && git branch -D exp/NNN-slug`.

## Results

### Headline: `mid`

| Condition | mean (s) | σ (s) | n | Δ vs baseline | p |
|---|---|---|---|---|---|
| baseline | | | 30 | — | — |
| this     | | | 30 | | |

### Regression gates

| Scenario | baseline mean | this mean | Δ% | verdict |
|---|---|---|---|---|
| small | | | | |
| heavy | | | | |

## Verdict

**Adopted / Dropped / Inconclusive.** One paragraph explaining why. If the
hypothesis was wrong, say *how* it was wrong — that lesson is the whole
point of writing the file down.

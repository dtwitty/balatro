# 065 — Strong-play-only refactor

**Status: IN PROGRESS.** Branch `065-refactor` off master `f38b545`. Behavior-
preserving cleanup: strip everything that isn't the strongest play, decompose the
giant fns, de-changelog the comments, and unify the CLI surface. **No
perf-structural work** — 064 established the per-sim floor is the rollout, which
no layout change touches.

All deleted experiment code is preserved on branch **`archive/experiments-pre-065`**
(= master `f38b545`); any file is recoverable with
`git checkout archive/experiments-pre-065 -- <path>`.

## Safety net

Every phase is one commit, gated by:
1. `cargo test` green.
2. **Byte-identical win counts** vs the Phase-0 golden baseline
   (`experiments/065-refactor/baseline.txt`) — `play-many --single-threaded-mcts`
   per-seed deterministic counts for t300/t800/t1200 × {20K, 200K}, N=150. This is
   the same deterministic oracle 064 used; any behavior change shows as a
   win-count mismatch on some seed.

The strong default play is exactly what the `MonteCarloTreeSearch` constructor
encodes: greedy rollout on, hopeless pruning on, UCB1 (exploration 0.5),
virtual-loss 1. Everything `None`/`off` in that default (value leaf, PUCT/prior,
uniform-root, CRN, widening) is by definition *not* the strongest play and is
removed.

## Decisions (with the user)

- Keep bins: `balatro` (main), `assist`, `play-many`, `bench-step`, and
  `trace-games` (general observability — not experiment-specific).
- **Hardcode greedy rollout**: delete the `--greedy-rollout` toggle and the
  random-rollout code path entirely (greedy is the adopted strong play; 046/052/053).
- Archive (not delete-only): all removed experiment code lives on
  `archive/experiments-pre-065`.

## Phases

- **Phase 0** — freeze golden baseline + create `archive/experiments-pre-065`. ✅
- **Phase 1** — delete experiment-specific binaries.
- **Phase 2** — strip non-strong engine knobs (value/prior/uniform-root/CRN/widening
  + greedy toggle); delete orphaned modules.
- **Phase 3** — decompose `best_move_impl` / `simulate`; de-changelog comments.
- **Phase 4** — unify the CLI surface (shared defaults, consistent flags + help).
- **Phase 5** — document, final verify, merge.

## Results

_(filled in per phase)_

# 065 — Strong-play-only refactor

**Status: DONE.** Branch `065-refactor` off master `f38b545`. Behavior-preserving
cleanup: stripped everything that isn't the strongest play, decomposed the giant
fns, de-changelogged the comments, and unified the CLI surface. **No perf-structural
work** — 064 established the per-sim floor is the rollout, which no layout change
touches. Net −3942 lines, byte-identical throughout.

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

## Phases (all byte-identical to the golden baseline)

- **Phase 0** `068e8bc` — froze golden baseline; created `archive/experiments-pre-065`.
- **Phase 1** `c6d0485` — deleted 9 experiment-specific binaries (dump-positions,
  value-sweep, tau-profile, search-stats, teacher-oracle, policy-headroom,
  policy-eval, prior-fidelity, record-policy). Kept balatro/assist/play-many/
  bench-step/trace-games.
- **Phase 2** `3c405c4` — stripped every non-strong engine knob: value leaf (055),
  PUCT prior (056), uniform-root (056), CRN (059), progressive widening (063), and
  hardcoded the greedy rollout (053). Deleted the 5 orphaned modules
  (value_model/policy_model/cheap_model/features/policy_features) + apply_move_crn
  / draw_multiple_crn. `simulate` went 14 args → 8, `new_node` 4 → 2.
- **Phase 3** `9a89ddb` — collapsed the 4 near-identical worker loops in
  `best_move_impl` into one `run_worker` closure (stop-predicate parameterized);
  rewrote the stale value-net comments.
- **Phase 4** `618a2c9` — unified the CLI: `mcts::DEFAULT_EXPLORATION_CONSTANT` as
  the single source for the strong default; `--num-threads` consistent across bins;
  help text on every flag.

## Results

**Net −3942 lines** across 25 files (+185 / −4127). `mcts.rs` 1586 → 1016. The
engine is now exactly the strongest play with no dead branches: UCB1 selection +
discard-aware greedy rollout + hopeless pruning + the 028 instant-win check.

**Verification.** Every phase passed `cargo test` and the byte-identity gate; the
big-surgery phases (2, 3) and the final tree passed the **full** tier (t300/t800/
t1200 × 20K+200K, N=150) with all six win counts matching the golden baseline
exactly. No behavior change; no perf-structural work (per 064, the per-sim floor is
the rollout, which no cleanup touches).

**Recovery.** Every deleted file is on `archive/experiments-pre-065`:
`git checkout archive/experiments-pre-065 -- <path>`. `data/` (2.5 GB experiment
artifacts) is gitignored/untracked and was left in place.

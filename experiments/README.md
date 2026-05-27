# Experiments

Each numbered file in this directory is one experiment: a hypothesis, an
approach, benchmark results, and a verdict (adopted / dropped /
inconclusive). Layout is modeled on `~/experimental/rust-sudoku/experiments/`.

## Layout

```
experiments/
  001-foo.md            # one markdown per experiment
  002-bar.md
  scripts/
    bench.sh            # hyperfine wrapper + play-many sweep + lock
    scenarios.sh        # named CLI args + the E1 budget constants
    compare.py          # Welch's t-test on two hyperfine JSONs (S1/S2)
    compare-e1.py       # two-proportion z-test on two play-many runs
  results/              # bench output (.gitignored)
  wt/                   # per-experiment git worktrees (.gitignored)
```

## Three measurements per experiment

Every experiment reports three things:

1. **S1 (end-to-end)** — wall-clock for a full game at a fixed config,
   via the main `balatro` binary. One scenario: `game-mid`.
2. **S2 (per-call)** — wall-clock for a single MCTS `best_move()` call on
   a deterministic state, via the `bench-step` binary. Three scenarios:
   `step-easy`, `step-mid`, `step-hard`. These isolate per-call cost from
   the rest of the game loop.
3. **E1 (win rate)** — `wins / N` plus a Wilson 95% CI, via the
   `play-many` binary. Three targets (500, 1000, 1200) at a fixed sim
   budget. Pure-perf changes should show no E1 movement (a built-in
   regression check); algorithmic changes are judged by E1 first.

Concrete numbers (set in `scripts/scenarios.sh`):

| Block | Scenario | Binary | Args | Approx cost |
|---|---|---|---|---|
| S2 | `step-easy` | bench-step | target=500, sims=5,000 | ~60ms × 30 runs |
| S2 | `step-mid` | bench-step | target=1000, sims=20,000 | ~250ms × 30 runs |
| S2 | `step-hard` | bench-step | target=1200, sims=50,000 | ~600ms × 30 runs |
| S1 | `game-mid` | balatro | target=800, sims=5,000, --single-threaded | ~300ms × 30 runs |
| E1 | `e1` | play-many | targets ∈ {500, 1000, 1200}, sims=5,000, N=400 | total ~60s (game-level rayon) |

Total bench run: well under 5 minutes on a modern laptop.

### Why the E1 budget is what it is

`BUDGET_E1_SIMS = 5,000` was picked by a pilot sweep (N=100) on this
codebase:

| sims | t=500 | t=1000 | t=1200 |
|------|-------|--------|--------|
| 1000 | 80% | 6% | 1% |
| 2500 | 89% | 11% | 8% |
| **5000** | **95%** | **14%** | **12%** |
| 10000 | 98% | 20% | 13% |

At sims=5000 every target sits in an informative range (no saturation,
no zero floor), and the whole sweep fits in tens of seconds. At N=400
the 95% CI half-width is ~5 pp at p=0.5 and narrower at the extremes.

## Workflow

1. Pick an item from the **Performance backlog** below and open a new
   `NNN-slug.md`. Use `000-template.md` as the skeleton. Fill in
   **Baseline** with the commit + numbers from
   `experiments/results/baseline-*`.
2. Worktree the change so the baseline binary stays available:

   ```
   git worktree add -b exp/NNN-slug experiments/wt/NNN-slug
   ```

3. Implement in the worktree. `cargo test` there.
4. Build all three binaries in both trees:

   ```
   cargo build --release                                           # baseline
   (cd experiments/wt/NNN-slug && cargo build --release)            # candidate
   ```

5. Bench. The script serializes via `mkdir`-lock so concurrent
   experiments queue rather than fight for cores:

   ```
   experiments/scripts/bench.sh ./target/release \
     baseline-$(git rev-parse --short HEAD)

   experiments/scripts/bench.sh experiments/wt/NNN-slug/target/release \
     NNN-slug
   ```

6. Compare. Per-S1/S2 scenario via Welch's t-test, E1 via two-proportion
   z-test:

   ```
   experiments/scripts/compare.py \
     experiments/results/baseline-<sha>-game-mid.json \
     experiments/results/NNN-slug-game-mid.json

   experiments/scripts/compare-e1.py \
     experiments/results/baseline-<sha>-e1.txt \
     experiments/results/NNN-slug-e1.txt
   ```

7. Write **Results** and **Verdict** in the experiment file. If adopted,
   merge into master and update the **Baseline** line of any in-flight
   experiments. If dropped, leave the file as a record and prune the
   worktree.

## Performance backlog

In rough order of expected return on investment. Each row becomes an
experiment when picked up.

| # | Item | Source |
| --- | --- | --- |
| P1 | Eliminate `Vec::with_capacity(220)` allocation in `legal_moves` (hot path) | review |
| P2 | Avoid duplicate hand-type / score LUT lookups between `legal_moves` and `simulate` | review |
| P3 | Reuse MCTS subtree across turns instead of rebuilding from scratch | review |
| P4 | Drop unused `dashmap` / `parking_lot` deps | review |
| P5 | Raise `Worker` tree pre-allocation above 4096 | review |
| P6 | Try BMI2 `PDEP` path in `select()` | review |
| P7 | Compress 5-card LUTs (relative-positions encoding) | review |
| P8 | Single iterator for `hands()` instead of 5-way chain | review |
| P9 | One-pass `lookup_all` returning (type, scoring, score) | review |
| P10 | Collapse `--single-threaded` flag into `--num-threads 1` | review |

Maintenance items (non-perf) live in `BACKLOG.md` at the repo root.

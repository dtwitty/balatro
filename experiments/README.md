# Performance Experiments

Each numbered file in this directory is one experiment: a hypothesis, an
approach, hyperfine results across the scenario set, and a verdict
(adopted / dropped / inconclusive). Layout is modeled on
`~/experimental/rust-sudoku/experiments/`.

## Layout

```
experiments/
  001-foo.md            # one markdown per experiment
  002-bar.md
  scripts/
    bench.sh            # hyperfine wrapper with a system-wide lock
    scenarios.sh        # named CLI args used by bench.sh
    compare.py          # Welch's t-test on two hyperfine JSONs
  results/              # hyperfine JSON output (.gitignored)
  wt/                   # per-experiment git worktrees (.gitignored)
```

## Workflow

1. Pick an item from the performance backlog and open a new
   `NNN-slug.md`. Fill in **Status** (pending), **Branch / worktree**,
   **Baseline** (commit + scenario means).
2. Create a worktree so the baseline binary stays available alongside
   the experiment binary:

   ```
   git worktree add -b exp/NNN-slug experiments/wt/NNN-slug
   ```

3. Implement the change in the worktree. Run `cargo test` there.
4. Build release binaries in both trees:

   ```
   cargo build --release         # baseline (master)
   (cd experiments/wt/NNN-slug && cargo build --release)
   ```

5. Bench. The script serializes via `mkdir`-lock so concurrent
   experiments queue rather than fight for cores:

   ```
   experiments/scripts/bench.sh ./target/release/balatro \
     baseline-$(git rev-parse --short HEAD)

   experiments/scripts/bench.sh \
     experiments/wt/NNN-slug/target/release/balatro \
     NNN-slug
   ```

6. Compare with Welch's t-test on each scenario:

   ```
   experiments/scripts/compare.py \
     experiments/results/baseline-<sha>-mid.json \
     experiments/results/NNN-slug-mid.json
   ```

7. Write **Results** and **Verdict** sections in the experiment file.
   If adopted, merge / cherry-pick into master and update the **Baseline**
   line of subsequent experiments. If dropped, leave the file as-is and
   prune the worktree.

## Scenarios

Defined in `scripts/scenarios.sh`. All scenarios use `--seed` (so wall-clock
depends on work done, not on game RNG) and `--single-threaded` (so we
measure pure search throughput, not rayon scheduling). Add scenarios that
specifically exercise parallelism as separate entries.

| Scenario | Target | Sims | Notes |
| --- | --- | --- | --- |
| `small` | 300 | 5,000 | smoke / fast iteration |
| `mid` | 800 | 50,000 | **primary gate** |
| `heavy` | 1,500 | 200,000 | scale check |

## Performance backlog

In rough order of expected return on investment. Each row will become an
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

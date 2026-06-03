# Experiments

Each numbered file in this directory is one experiment: a hypothesis, an
approach, benchmark results, and a verdict (adopted / dropped /
inconclusive). Layout is modeled on `~/experimental/rust-sudoku/experiments/`.

## Layout

```
experiments/
  001-foo.md            # one markdown per experiment
  002-bar.md
  BASELINE.md           # current S1/S2/E1 numbers
  PROFILE.md            # current samply hotspot snapshot
  scripts/
    bench.sh            # hyperfine wrapper + play-many sweep + lock
    scenarios.sh        # named CLI args + the E1 budget constants
    compare.py          # Welch's t-test on two hyperfine JSONs (S1/S2)
    compare-e1.py       # two-proportion z-test on two play-many runs
    profile.sh          # samply wrapper (records .json.gz + .syms.json sidecar)
    samply_top.py       # text top-N by self / inclusive time
  results/              # bench + profile output (.gitignored)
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

## Profiling

`scripts/profile.sh` wraps [`samply`](https://github.com/mstange/samply)
to record sampling profiles of the bench scenarios. A profile **answers
where time goes** for one configuration; the bench harness **answers
whether a change moved the needle.** Reach for samply before designing
a new performance experiment; reach for the bench harness after
implementing one.

```
# 1. Build with debug info (line-tables-only — same codegen as release).
cargo build --profile profiling           # produces target/profiling/

# 2. Record a profile for one scenario. Default 4000 Hz × 10 iterations.
experiments/scripts/profile.sh \
  ./target/profiling baseline step-mid

# 3a. Text top-N by self time and inclusive time.
experiments/scripts/samply_top.py \
  experiments/results/profile-baseline-step-mid.json.gz

# 3b. Or open the Firefox profiler UI.
samply load experiments/results/profile-baseline-step-mid.json.gz
```

The `--unstable-presymbolicate` flag is passed automatically by
`profile.sh`, so a `<profile>.syms.json` sidecar is written next to the
profile and `samply_top.py` resolves frames without needing the UI.
Both files are gitignored under `results/`; the committed snapshot
lives in `PROFILE.md`.

Use `--filter <substring>` on `samply_top.py` to drill into one
namespace (e.g., `--filter hashbrown` to inspect the outer-tree probe
cost in isolation).

## Performance backlog

Rough order of expected return on investment, **reordered by profile
data** (see `PROFILE.md` for the current self-time breakdown). Each row
becomes an experiment when picked up.

| # | Item | Hotspot (%self) | Why this rank |
| --- | --- | --- | --- |
| P9 | One-pass `lookup_all` returning (type, scoring, score); share between `legal_moves` and `simulate`'s instant-win check | ~60% (`legal_moves` + `score_hand`) | Merges the two LUT-driven loops that together dominate the profile. Same code touches both top-two self-time entries. |
| P11 | Cache `legal_moves` output (move list + per-move hand_type + score) on `TreeNode` on first visit; reuse on every revisit (new) | up to 60% of legal-moves cost on revisits | Most states get many visits; recomputing `hand.hands() × LUT` per visit is the easiest win. Pairs with P9. |
| P2 | Avoid duplicate hand-type / score LUT lookups between `legal_moves` and `simulate` (instant-win) | ~8% (`score_hand` self) | Stand-alone slice of P9 if we'd rather ship a smaller change first. |
| ~~P3~~ | ~~Reuse MCTS subtree across turns instead of rebuilding from scratch~~ | not visible in S2 — game-level | **Won't do — not a "pure" perf change.** It moves E1 while being invisible to S2, so it sits outside the pure-perf (E1-neutral) discipline. Permanently struck. |
| P7 | Compress / reshape 5-card LUTs for better L2 fit | folded into legal_moves & score_hand (~60%) | Only worth it once we've cut LUT call counts; until then more lookups, not fewer, dominate. |
| P8 | Single iterator for `hands()` instead of 5-way `Chain` | folded into legal_moves (~53%) | Removes branch-predictor pressure inside the legal-moves loop. Smaller piece than P9/P11. |
| P12 | Tighter dominance filter in `legal_moves` (drop Pairs when Trips of same rank exist; drop sub-set Plays of any existing Flush) (new) | shrinks legal-moves output → drops simulate UCB loop cost | Linear-in-output: smaller move set ⇒ less per-visit work everywhere. May also help E1 by concentrating visits. |
| ~~P1~~ | ~~Eliminate `Vec::with_capacity(220)` allocation~~ | ~0.5% (allocator total) | **Tested in 005: regressed −48% to −59%.** Alloc isn't the cost. See `005-legal-moves-alloc.md`. |
| P5 | Raise `Worker` tree pre-allocation above 4096 | 0.7% (`reserve_rehash` self) | Marginal — even eliminating rehash entirely saves <1%. |
| P6 | BMI2 `PDEP` path in `select()` | ~0.05% (`apply_move` self) | Inside `apply_move` which is 0.2% total. Effectively zero ceiling. |
| P4 | Drop unused `dashmap` / `parking_lot` deps | n/a | Cargo hygiene, not perf. Move to `BACKLOG.md`. |
| P10 | Collapse `--single-threaded` flag into `--num-threads 1` | n/a | UX hygiene, not perf. Move to `BACKLOG.md`. |

The HashMap-related work the earlier backlog implied was load-bearing
(probes, rehash, get_mut) is, in aggregate, **~2% of self time** —
not worth a structural refactor. The actual bottleneck is the
LUT-driven hand enumeration; everything that doesn't touch that
plateau is a marginal change.

Maintenance items (non-perf) live in `BACKLOG.md` at the repo root.

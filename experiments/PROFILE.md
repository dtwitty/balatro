# Current Hotspot Profile

samply self-time / inclusive-time snapshot for the four bench
scenarios, recorded against the baseline binary. The raw
`experiments/results/profile-baseline-*.json.gz` files are gitignored;
this file is the committed table.

When an experiment changes the per-call cost profile, re-record and
update this file in the same commit (alongside `BASELINE.md`).

> **STALE post-017.** Experiment 017 gutted `legal_moves` — the
> per-state Vec allocation, both LUT lookups (`lookup_hand_type` and
> the conditional `score_hand`), and the dominance / non-high-card
> trackers are all gone. The 51% self-time row for `legal_moves`
> here is the pre-017 number; it will drop substantially in the
> next profile run. `Worker::simulate`'s share will *grow* as a
> proportion because the move set is ~2× larger and the UCB
> selection loop now walks more children. Re-record before the
> next perf experiment.

## Commit

`30ff2c9` — same source as the `a0e95c6` baseline for the MCTS hot
path (`mcts.rs`, `game.rs`, `low_level.rs`). Profile recorded with
`cargo build --profile profiling` (release codegen + line-tables-only
DWARF).

Post-010 (adoption of `c = 0.5`) doesn't change this snapshot: the
exploration constant only multiplies one term in the UCB formula and
doesn't materially change tree shape (118,719 vs 118,680 nodes at
step-mid). Re-record after any change that touches per-call work.

Post-011 (single-state-machine `HandsIterator`) shifts the breakdown
slightly: `legal_moves` 52.6% → 51.1%, `simulate` 34.4% → 34.9%,
`score_hand` 8.1% → 8.4%. The structural picture (LUT hand enumeration
dominates; HashMap is noise) is unchanged. Absolute time inside
`legal_moves` and `simulate` is materially smaller — that's where the
~5–10% wall-clock win at step-mid / step-hard / game-mid comes from.

## Machine

Macbook Pro 2021, M1 Pro, 32 GB. macOS Darwin 25.5.0. samply 0.13.1.
Default `profile.sh` settings: 4000 Hz sampling, 10 iterations per
scenario.

## Top self-time frames (per scenario)

Stable across all four scenarios within ±2 pp. Three frames account
for ~95% of self time; everything below them sums to ~5%.

| Frame | step-easy | step-mid | step-hard | game-mid |
| --- | ---: | ---: | ---: | ---: |
| `BalatroState::legal_moves` | 53.8% | 52.6% | 54.4% | 53.6% |
| `Worker::simulate` (body) | 34.7% | 34.4% | 33.3% | 34.4% |
| `score_hand` (instant-win check in `simulate`) | 7.2% | 8.1% | 7.1% | 7.8% |
| `hashbrown::*` (all entries combined) | 1.0% | 1.6% | 1.4% | 1.0% |
| `BalatroState::apply_move` | 0.2% | 0.2% | 0.2% | 0.2% |
| `mach_absolute_time` (system clock) | 0.7% | 0.7% | 0.7% | 0.7% |
| `libsystem_malloc.dylib` (allocator total) | 0.7% | 0.7% | 1.2% | 0.6% |

Total samples per scenario: 3,965 (step-easy) / 18,185 (step-mid) /
16,424 (step-hard) / 15,945 (game-mid).

## Key inlining notes

- `hand_lut::lookup_hand_type` / `lookup_score` / `mask_to_index` show
  **zero self time** in the profile — all inlined into their callers
  (`legal_moves`, `score_hand`). Their cost is folded into the top
  three rows.
- `CardSet::hands` (the 5-way `combinations` chain), `Gosper's hack`
  state machine, and `to_cardset` are likewise inlined into
  `legal_moves`.
- `node.children.get(&m)` (the inner-children FxHashMap probe inside
  `simulate`) is also inlined — its cost is included in the 33–35%
  `simulate` self-time row. The 1–2% `hashbrown::*` total is only the
  outer-tree `entry` / `get_mut` / `reserve_rehash` calls that survived
  inlining.

## Headline takeaways

1. **HashMap is not the bottleneck.** ~2% combined. A structural
   refactor (slab tree, arena indices, per-state cached child stats)
   that targets probes alone would shave ≤2% — not worth the cost.
2. **LUT-driven hand enumeration is the bottleneck.** ~60% combined
   between `legal_moves` and the `score_hand` calls in `simulate`'s
   instant-win check. Any optimization should target this loop.
3. **Allocator is noise.** ~1% total. P1 (eliminate
   `Vec::with_capacity(220)`) was attacking a ~0.5% surface, which is
   why experiment 005 regressed (it doubled the LUT cost to save 0.5%
   of alloc).
4. The cost profile is **scenario-independent**. step-easy / step-mid
   / step-hard / game-mid differ in absolute wall-clock by an order of
   magnitude but the relative breakdown is the same. This means: a
   change that wins on one will win on all, and we don't need to
   over-tune per-scenario.

## Tree topology (from `--verbose`, step-mid)

```
[MCTS] Search complete: 20000 simulations in 0.47s (42543 sims/sec)
[MCTS] Tree stats: 118680 total nodes, 20115 transposition hits
```

- **118,680 unique tree nodes** for 20,000 sims at ~6 levels deep ≈
  138,795 state visits total.
- **Transposition rate ≈ 14.5%** (20,115 / 138,795). The stochastic
  deck-draw transition makes the state space huge; most descents land
  in a state the worker has never seen.

This bounds what state-keyed memoization can win. **Caching `legal_moves`
output per node has a ceiling of ~14.5% × 53% ≈ 8% of total wall-clock**
(experiments 007 / 008 / 009 — all dropped). The other 85% of
`legal_moves` self-time comes from first-visit work that no per-state
cache can eliminate.

The real opportunities are therefore:
- **Lower the per-first-visit cost** of `legal_moves` itself
  (LUT consolidation, custom hand iterator, tighter dominance filter).
- **Shrink the first-visit population** structurally — open-loop or
  determinized MCTS shares one realization of the chance node across
  sims, raising the transposition rate from ~15% toward 100%.

See `README.md` "Performance backlog" for the re-ranking these
findings drive.

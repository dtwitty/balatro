# 066 — Architecture cleanup (065 round 2)

**Status: DONE.** Branch `066-architecture-cleanup` off master `b704792`.
Behavior-preserving throughout — every phase gated by the 065 byte-identity
harness (`experiments/065-refactor/verify.sh`).

## Motivation

065 stripped the engine to strongest-play-only at the *file* level (deleted
experiment modules/bins, unified the thread flag). It deliberately left three
things, which this pass addresses:

1. **Dead primitives** the deleted experiments were the only callers of.
2. **Stale comments** referencing removed features.
3. The engine's **structural shape** (what governs "easier to experiment") and
   **CLI surface consistency** (the original 065 goal, only partly met).

No perf-structural work (per [[per-sim-cost-064]] the per-sim floor is the
rollout; tree-layout levers are dead — 063/064).

## Phases (one commit each)

- **A — dead primitives** (`0dd02c2`). Removed, all confirmed to have no live
  caller across `src/` + `build.rs`:
  - `CardSet::{draw (single), random_hand}` (random-rollout leftovers),
    `combinations`/`CombinationIterator` (superseded by `HandsIterator`),
    `rank_histogram`/`suit_histogram` (feature-extractor leftovers),
    `remove` (single, test-only). `select` made private.
  - `BalatroState::{gap, exact_value}` — test-only; sole carriers of the stale
    055 value-head comments (so **phase B folded in here**).
  - mcts: dead `#[allow(dead_code)]` API (`set_hopeless_config`,
    `set_virtual_loss`, `total_visits`, `HopelessConfig::disabled`) + redundant
    `#[allow]` on the pub getters bins use.
  - −17 now-dead unit tests.

- **B — stale comments.** Subsumed by A (the only stale-feature comments lived
  on `gap`/`exact_value`). Post-A grep for value-head/PUCT/widening/CRN/etc.
  in comments is empty.

- **C — `Search` context struct** (`bf2e7f3`). `simulate` had grown to 8 args
  (`#[allow(too_many_arguments)]`); only `(counters, state, rng)` vary per
  descent. Introduced `struct Search<'a,'h> { tree, member, c, hcfg, vloss }`
  built once per worker, with `simulate(&self, counters, state, rng)` a method.
  Drops the clippy allow; gives a future lever one struct to extend instead of
  a recursive signature to re-thread (this was the 14-arg pain of the value/
  PUCT era). Also extracted the duplicated last-hand short-circuit (027) into
  `resolve_last_hand`.

- **E — shared CLI config** (`abf3acd`). New `src/cli.rs` with flattenable
  `#[derive(clap::Args)]` groups + `DEFAULT_*` consts as the single source:
  - `SearchConfig` (exploration + 3 hopeless knobs; `hopeless_config()`,
    `validate()`), `GameShape` (fresh-deal shape; `validate()`),
    `ExecConfig` (`--num-threads`; `install()`).
  - Every bin flattens these. Fixes the drift: play-many/bench-step/trace-games
    gain the hopeless flags; bench-step gains `--num-threads`; trace-games
    `--threads`→`--num-threads` and its exploration default now comes from the
    shared const (was a hardcoded 0.5); per-bin validation + rayon boilerplate
    collapses into the structs.
  - Bin-specific flags (budget, `--num-seeds`, bench mid-game state, oracle,
    output verbosity) stay local — only cross-cutting knobs are shared.

## Verification

- Clean `cargo build --release --all-targets` (no warnings) after every phase.
- `cargo test --release`: 105 + 8 pass (122+8 → after −17 dead tests).
- `verify.sh fast` ALL IDENTICAL after A, C, E.
- `verify.sh full` (20K+200K, all 6 configs): ALL IDENTICAL (final).
- clippy: only pre-existing warnings (build.rs, the deliberately-preserved
  `map_or`/`len-without-is_empty` patterns); no new warnings from 066 code.

## Net effect

Smaller, no dead API, no stale comments; the engine's per-descent signature is
a 3-arg method on a context struct; all five binaries present consistent flags
with defaults from one place. Strength and speed unchanged by construction.

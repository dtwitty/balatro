# Maintenance Backlog

Captured from the May 2026 code review. Performance items are tracked in
`experiments/README.md`; this file holds the non-performance maintenance
work that's worth doing but isn't a benchmarked experiment.

Items are roughly ordered by ease × payoff. Cross out (`~~M1~~`) or remove
the row when an item lands.

## Maintenance

| # | Item | Notes |
| --- | --- | --- |
| ~~M1~~ | ~~Drop file-level `#![allow(dead_code)]`~~ | Done — removed from `game.rs` and `low_level.rs`; per-item `#[allow]` on the public API surface in `mcts.rs` that's exercised only by tests. |
| ~~M2~~ | ~~Deduplicate `HandType`~~ | Done — extracted `src/hand_types.rs`, included by both `build.rs` (via `#[path]`) and the runtime crate. Chip/mult tables now live on `HandType`. |
| M3 | Refactor `legal_moves` heuristics into named helpers | Single closure with `flat_map` + `Option` + `into_iter` is dense. Pull "dominated play", "no single-card discard", "no high card if better exists" into clearly named functions with the rationale on each. They actively change the search space; they deserve to be findable. Likely touched by P1 too. |
| M4 | Move `wilson_upper_bound` math off `NodeStats` | Either onto `HopelessConfig::is_hopeless(stats)` or into its own statistics module. `NodeStats` shouldn't carry the z-score API surface. |
| M5 | Replace hand-rolled `confidence_to_z` Abramowitz–Stegun approximation | Either depend on `statrs` or move the function to its own well-commented module with a citation. Drop the dead `>= 1.0` branch since `main.rs` already validates `< 1.0`. |
| M6 | Hide `MonteCarloTreeSearch::merged_stats` behind a `SearchResult` snapshot | `top_moves`, `estimated_value`, `total_visits` all read internal state that's empty before the first `best_move`. Have `best_move` return a snapshot and remove the temporal coupling. |
| M7 | Make `simulate` non-recursive with an explicit stack of `(state, selected_move)` | Avoids the double tree lookup (entry on the way down, `get_mut` on the way back). Bounded by game length so recursion depth isn't a correctness concern, but the borrow dance is hard to read. |
| ~~M8~~ | ~~Empty `examples/` / `models/`~~ | Done — `.gitkeep` markers added; both stay as scaffolding for future AlphaZero work. |
| M9 | Decide on `prompt` file | It's the AlphaZero ask. Move to `docs/prompts/` or `.gitignore` it. Confusing in repo root. |
| M10 | Split inline `#[cfg(test)] mod tests` blocks into a `tests/` directory | Optional style call. `game.rs` and `mcts.rs` are >700 lines mostly because of test code. |
| ~~M11~~ | ~~Drop unused `strum::EnumIter`~~ | Done — removed from `HandType`, `Suit`, `Rank`. `VariantArray` retained. |
| ~~M12~~ | ~~Derive `Debug, PartialEq, Eq, Clone, Copy` on `Outcome`~~ | Done. |
| ~~M13~~ | ~~`saturating_sub` for `hands_left` / `discards_left`~~ | Done. |
| ~~M14~~ | ~~Drop `+ Clone` bound on `legal_moves`~~ | Done. |
| M15 | Audit and remove `Cargo.toml` deps after each experiment | At minimum `dashmap` and `parking_lot` are unused now (will be removed as part of P4). Confirm `wyrand` / `rustc-hash` are still pulling their weight after P3 lands. |

## Process / Tooling

- Add a CI workflow that runs `cargo test` and `cargo build --release`.
- Add a pre-commit hook (or just document) `cargo fmt --check && cargo clippy --all-targets`.
- Once an experiment is adopted, update the **Baseline** line in any
  in-flight `experiments/NNN-*.md` files that still reference the prior
  baseline.

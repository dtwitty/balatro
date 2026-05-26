# Maintenance Backlog

Captured from the May 2026 code review. Performance items are tracked in
`experiments/README.md`; this file holds the non-performance maintenance
work that's worth doing but isn't a benchmarked experiment.

Items are roughly ordered by ease × payoff. Cross out (`~~M1~~`) or remove
the row when an item lands.

## Maintenance

| # | Item | Notes |
| --- | --- | --- |
| M1 | Drop file-level `#![allow(dead_code)]` from `game.rs`, `hand_lut.rs`, `low_level.rs` | Replace with per-item attributes where actually needed. Currently masks real unused-code in `SearchStats` fields and several `MonteCarloTreeSearch` methods. |
| M2 | Deduplicate `HandType` between `build.rs` and `src/hand_lut.rs` | Same enum + chip/mult tables defined twice. Move chip/mult tables into `build.rs` as generated constants, or factor the enum into a small shared module that both crates can `include!`. Prevents silent drift. |
| M3 | Refactor `legal_moves` heuristics into named helpers | Single closure with `flat_map` + `Option` + `into_iter` is dense. Pull "dominated play", "no single-card discard", "no high card if better exists" into clearly named functions with the rationale on each. They actively change the search space; they deserve to be findable. |
| M4 | Move `wilson_upper_bound` math off `NodeStats` | Either onto `HopelessConfig::is_hopeless(stats)` or into its own statistics module. `NodeStats` shouldn't carry the z-score API surface. |
| M5 | Replace hand-rolled `confidence_to_z` Abramowitz–Stegun approximation | Either depend on `statrs` or move the function to its own well-commented module with a citation. Drop the dead `>= 1.0` branch since `main.rs` already validates `< 1.0`. |
| M6 | Hide `MonteCarloTreeSearch::merged_stats` behind a `SearchResult` snapshot | `top_moves`, `estimated_value`, `total_visits` all read internal state that's empty before the first `best_move`. Have `best_move` return a snapshot and remove the temporal coupling. |
| M7 | Make `simulate` non-recursive with an explicit stack of `(state, selected_move)` | Avoids the double tree lookup (entry on the way down, `get_mut` on the way back). Bounded by game length so recursion depth isn't a correctness concern, but the borrow dance is hard to read. |
| M8 | Delete or `.gitkeep` the empty `examples/` and `models/` directories | They look like missing files. |
| M9 | Decide on `prompt` file | It's the AlphaZero ask. Move to `docs/prompts/` or `.gitignore` it. Confusing in repo root. |
| M10 | Split inline `#[cfg(test)] mod tests` blocks into a `tests/` directory | Optional style call. `game.rs` and `mcts.rs` are >700 lines mostly because of test code. |
| M11 | Drop unused `strum::EnumIter` derive on `HandType` (and re-evaluate on `Suit`/`Rank`) | `VariantArray` is what's used; `EnumIter` is dead. |
| M12 | Add `Debug, PartialEq, Eq, Clone, Copy` to `Outcome` | Tests use `matches!` to compare; `assert_eq!` would be friendlier. |
| M13 | Use `saturating_sub` for `hands_left` / `discards_left` in `apply_move` | Insurance against future callers passing terminal states. Current callers don't, but cost is one CPU cycle. |
| M14 | Drop the `+ Clone` bound on `legal_moves` return type | No caller uses clone today. |
| M15 | Audit and remove `Cargo.toml` deps after each experiment | At minimum `dashmap` and `parking_lot` are unused now (will be removed as part of P4). Confirm `wyrand` / `rustc-hash` are still pulling their weight after P3 lands. |

## Process / Tooling

- Add a CI workflow that runs `cargo test` and `cargo build --release`.
- Add a pre-commit hook (or just document) `cargo fmt --check && cargo clippy --all-targets`.
- Once an experiment is adopted, update the **Baseline** line in any
  in-flight `experiments/NNN-*.md` files that still reference the prior
  baseline.

//! Shared CLI argument groups.
//!
//! Every binary that runs MCTS exposes the same search/game/execution flags
//! with the same defaults. To stop those from drifting apart per binary (the
//! pre-066 state, where only `balatro`/`assist` could tune hopeless pruning and
//! `trace-games` spelled `--num-threads` as `--threads`), the flags live here
//! as `#[derive(clap::Args)]` groups that each binary flattens with
//! `#[command(flatten)]`. The defaults are the `DEFAULT_*` consts below, so the
//! "strongest play" configuration has exactly one source of truth.
//!
//! Bin-specific flags (game budget, `--num-seeds`, the `bench-step` mid-game
//! state, oracle settings, output verbosity) stay local to each binary — only
//! the cross-cutting knobs are shared.

use crate::mcts::{HopelessConfig, DEFAULT_EXPLORATION_CONSTANT};
use clap::Args;

/// Default fresh-deal hand size (cards held).
pub const DEFAULT_INITIAL_HAND_SIZE: u8 = 8;
/// Default number of hands (plays) allowed per round.
pub const DEFAULT_INITIAL_HANDS: u8 = 4;
/// Default number of discards allowed per round.
pub const DEFAULT_INITIAL_DISCARDS: u8 = 3;
/// Default Wilson-upper-bound win-rate threshold for hopeless pruning. Matches
/// `HopelessConfig::default()`.
pub const DEFAULT_HOPELESS_THRESHOLD: f64 = 0.01;
/// Default confidence level for the hopeless-pruning Wilson interval (→ z=1.96).
pub const DEFAULT_HOPELESS_CONFIDENCE: f64 = 0.95;
/// Default minimum visits before a child can be flagged hopeless.
pub const DEFAULT_HOPELESS_MIN_VISITS: u32 = 10;

/// MCTS search knobs shared by every binary that runs a search. Defaults encode
/// the strongest play; `hopeless_config()` and `validate()` centralize the
/// conversions and bounds checks every binary used to repeat.
#[derive(Args, Debug, Clone)]
pub struct SearchConfig {
    #[arg(long, default_value_t = DEFAULT_EXPLORATION_CONSTANT, help = "MCTS exploration constant (must be > 0)")]
    pub exploration_constant: f64,

    #[arg(long, default_value_t = DEFAULT_HOPELESS_THRESHOLD, help = "Hopeless pruning threshold (0 to disable)")]
    pub hopeless_threshold: f64,

    #[arg(long, default_value_t = DEFAULT_HOPELESS_CONFIDENCE, help = "Hopeless pruning confidence (0.90, 0.95, 0.99)")]
    pub hopeless_confidence: f64,

    #[arg(long, default_value_t = DEFAULT_HOPELESS_MIN_VISITS, help = "Minimum visits before considering a branch hopeless")]
    pub hopeless_min_visits: u32,
}

impl SearchConfig {
    /// The `HopelessConfig` these flags describe.
    pub fn hopeless_config(&self) -> HopelessConfig {
        HopelessConfig::new(
            self.hopeless_threshold,
            self.hopeless_confidence,
            self.hopeless_min_visits,
        )
    }

    /// Validate the search flags, returning a human-readable error string on
    /// failure so each `main` can print it and exit.
    pub fn validate(&self) -> Result<(), String> {
        if self.exploration_constant <= 0.0 {
            return Err("--exploration-constant must be > 0".to_string());
        }
        if !(0.0..=1.0).contains(&self.hopeless_threshold) {
            return Err("--hopeless-threshold must be between 0 and 1".to_string());
        }
        if self.hopeless_confidence < 0.5 || self.hopeless_confidence >= 1.0 {
            return Err("--hopeless-confidence must be between 0.5 and 1.0 (exclusive)".to_string());
        }
        Ok(())
    }
}

/// The fresh-deal game shape shared by binaries that start a round from a full
/// deck (`balatro`, `play-many`, `assist`, `trace-games`). `bench-step` builds
/// an arbitrary mid-game state instead and so does not flatten this.
#[derive(Args, Debug, Clone)]
pub struct GameShape {
    #[arg(long, default_value_t = DEFAULT_INITIAL_HAND_SIZE, help = "Initial number of cards in hand")]
    pub initial_hand_size: u8,

    #[arg(long, default_value_t = DEFAULT_INITIAL_HANDS, help = "Initial number of hands allowed")]
    pub initial_hands: u8,

    #[arg(long, default_value_t = DEFAULT_INITIAL_DISCARDS, help = "Initial number of discards allowed")]
    pub initial_discards: u8,
}

impl GameShape {
    /// Validate the shape, returning a human-readable error on failure.
    pub fn validate(&self) -> Result<(), String> {
        if self.initial_hand_size == 0 || self.initial_hand_size > 52 {
            return Err("--initial-hand-size must be between 1 and 52".to_string());
        }
        if self.initial_hands == 0 {
            return Err("--initial-hands must be > 0".to_string());
        }
        Ok(())
    }
}

/// Thread-pool configuration shared by every binary. `install()` configures the
/// global rayon pool (the five-line builder block each `main` used to repeat).
#[derive(Args, Debug, Clone)]
pub struct ExecConfig {
    #[arg(long, help = "Number of threads to use (default: all available cores)")]
    pub num_threads: Option<usize>,
}

impl ExecConfig {
    /// Install the global rayon thread pool if `--num-threads` was given. Call
    /// once, early in `main`; panics if rayon's global pool was already built.
    pub fn install(&self) {
        if let Some(n) = self.num_threads {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build_global()
                .expect("rayon thread pool init");
        }
    }
}

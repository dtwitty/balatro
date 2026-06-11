//! Win-rate measurement.
//!
//! For a fixed game configuration, play `--num-seeds` games using seeds
//! `[0, num_seeds)` and print `wins / num_seeds` plus a Wilson 95% CI.
//! Each game is fully deterministic given its seed, so two runs with the
//! same flags produce the same answer regardless of `--threads`.
//!
//! Output is one line, designed to be machine-parsed by experiment
//! tooling:
//!
//!   target=1000 sims=5000 N=400 wins=287 rate=0.7175 ci95=[0.6731,0.7578]

use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch, DEFAULT_EXPLORATION_CONSTANT};
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-play-many")]
#[command(about = "Play many seeded games and report win rate + 95% CI", long_about = None)]
struct Args {
    #[arg(long, help = "Target score to win the round")]
    target_score: u16,

    #[arg(long, default_value_t = 400, help = "Number of seeded games to play")]
    num_seeds: u64,

    #[arg(long, help = "MCTS simulations per move")]
    num_simulations: usize,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    #[arg(long, default_value_t = DEFAULT_EXPLORATION_CONSTANT, help = "MCTS exploration constant")]
    exploration_constant: f64,

    #[arg(long, help = "Number of threads to use (default: all available)")]
    num_threads: Option<usize>,

    /// When true, each MCTS call runs single-threaded and games run in
    /// parallel via rayon (deterministic per seed). When false, each MCTS
    /// call uses all rayon threads and games run sequentially (matches
    /// production assist-like usage; per-seed determinism is lost but the
    /// aggregate rate is identical in expectation).
    #[arg(long, default_value_t = false, help = "Single-threaded MCTS, games parallel (deterministic per seed)")]
    single_threaded_mcts: bool,
}

/// Play one full game seeded by `seed` and return true iff the AI wins.
/// All randomness — deck deal, MCTS worker seeding, and per-turn redraws —
/// is derived from `seed`, so this function is deterministic for a given
/// `(seed, config)` pair regardless of how many threads the outer caller
/// uses.
fn play_one_game(args: &Args, seed: u64) -> bool {
    let mut rng = WyRand::new(seed);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .expect("deck has at least initial_hand_size cards");

    let mut state = BalatroState::new(
        args.target_score,
        0,
        args.initial_discards,
        args.initial_hands,
        hand,
        deck,
    );

    let mut mcts = MonteCarloTreeSearch::with_options(
        args.exploration_constant,
        HopelessConfig::default(),
    );
    mcts.set_single_threaded(args.single_threaded_mcts);

    loop {
        match state.outcome() {
            Outcome::Win => return true,
            Outcome::Loss => return false,
            Outcome::Undecided => {}
        }
        let turn_seed = rng.next_u64();
        let mv: BalatroMove = mcts.best_move(&state, args.num_simulations, turn_seed);
        state = state.apply_move(mv, &mut rng);
    }
}

/// Wilson score interval for a binomial proportion at 95% confidence.
fn wilson_95(wins: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z: f64 = 1.959963984540054; // 0.975 quantile of N(0,1)
    let n_f = n as f64;
    let p = wins as f64 / n_f;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let center = p + z2 / (2.0 * n_f);
    let spread = z * (p * (1.0 - p) / n_f + z2 / (4.0 * n_f * n_f)).sqrt();
    ((center - spread) / denom, (center + spread) / denom)
}

fn main() {
    let args = Args::parse();

    if let Some(t) = args.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .expect("rayon thread pool init");
    }

    // When MCTS is single-threaded, parallelize games across rayon. When
    // MCTS uses all cores per move, games must run sequentially to avoid
    // oversubscription.
    let wins: u64 = if args.single_threaded_mcts {
        (0..args.num_seeds)
            .into_par_iter()
            .map(|seed| if play_one_game(&args, seed) { 1u64 } else { 0u64 })
            .sum()
    } else {
        (0..args.num_seeds)
            .map(|seed| if play_one_game(&args, seed) { 1u64 } else { 0u64 })
            .sum()
    };

    let n = args.num_seeds;
    let rate = wins as f64 / n as f64;
    let (lo, hi) = wilson_95(wins, n);

    println!(
        "target={} sims={} N={} wins={} rate={:.4} ci95=[{:.4},{:.4}]",
        args.target_score, args.num_simulations, n, wins, rate, lo, hi
    );
}

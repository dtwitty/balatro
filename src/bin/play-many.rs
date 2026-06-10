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
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch, WideningConfig};
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-play-many")]
#[command(about = "Play many seeded games and report win rate + 95% CI", long_about = None)]
struct Args {
    #[arg(long)]
    target_score: u16,

    #[arg(long, default_value_t = 400)]
    num_seeds: u64,

    #[arg(long)]
    num_simulations: usize,

    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4)]
    initial_hands: u8,

    #[arg(long, default_value_t = 3)]
    initial_discards: u8,

    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,

    /// Discard-aware greedy rollout at unexpanded nodes (default on, adopted
    /// 053). Pass `--greedy-rollout false` to A/B against the old rollout.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    greedy_rollout: bool,

    /// Override rayon's thread count. Default: rayon's default (all cores).
    #[arg(long)]
    threads: Option<usize>,

    /// When true, each MCTS call runs single-threaded and games run in
    /// parallel via rayon (deterministic per seed). When false, each MCTS
    /// call uses all rayon threads and games run sequentially (matches
    /// production assist-like usage; per-seed determinism is lost but the
    /// aggregate rate is identical in expectation).
    #[arg(long, default_value_t = false)]
    single_threaded_mcts: bool,

    /// PUCT policy-prior diagnostic (056). 0 = off (plain UCB1). When >0,
    /// selection uses PUCT with this much prior mass on the discard-aware greedy
    /// move (the rest uniform), to test whether a prior helps at fixed sims.
    #[arg(long, default_value_t = 0.0)]
    prior_alpha: f64,

    /// PUCT exploration constant (only used when --prior-alpha > 0).
    #[arg(long, default_value_t = 2.0)]
    c_puct: f64,

    /// 056 D4 "free win": uniform-root PUCT + FPU=parent-Q at this c_puct (0 =
    /// off). Replaces UCB1 root selection only; no learned signal. Mutually
    /// exclusive with --prior-alpha (teacher/greedy take precedence).
    #[arg(long, default_value_t = 0.0)]
    uniform_root: f64,

    /// 059 — common-random-numbers / determinization. `M` = number of shared
    /// draw scenarios sibling moves are compared on (0 = off = master). Small M
    /// ⇒ strong coupling/variance reduction but determinization bias; large M ⇒
    /// approaches stochastic. Use as the in-binary A/B control (--crn 0 vs N).
    #[arg(long, default_value_t = 0)]
    crn: usize,

    /// 063 — progressive widening on the move dimension. `off` (default) =
    /// master (all children eligible). `random` = per-node random child order.
    /// `heuristic` = class-balanced (top plays by score + reasonable discards).
    /// Caps eligible children at ceil(k·N^alpha) of parent visits N.
    #[arg(long, default_value = "off")]
    widening: String,

    /// 063 — widening schedule multiplier k in m(N)=ceil(k·N^alpha).
    #[arg(long, default_value_t = 2.0)]
    widening_k: f64,

    /// 063 — widening schedule exponent alpha in m(N)=ceil(k·N^alpha).
    #[arg(long, default_value_t = 0.5)]
    widening_alpha: f64,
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
    mcts.set_greedy_rollout(args.greedy_rollout);
    mcts.set_prior(args.c_puct, args.prior_alpha);
    if args.uniform_root > 0.0 {
        mcts.set_uniform_root(Some(args.uniform_root));
    }
    if args.crn > 0 {
        mcts.set_crn(Some(args.crn));
    }
    // 063 — progressive widening. Default "off" leaves the byte-identical master
    // selection over all children.
    let widening = match args.widening.as_str() {
        "off" => WideningConfig::off(),
        "random" => WideningConfig::random(args.widening_k, args.widening_alpha),
        "heuristic" => WideningConfig::heuristic(args.widening_k, args.widening_alpha),
        other => panic!("unknown --widening {other:?} (want off|random|heuristic)"),
    };
    mcts.set_widening(widening);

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

    if let Some(t) = args.threads {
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

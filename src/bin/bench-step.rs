//! Single-call MCTS benchmark.
//!
//! Builds a deterministic initial state from CLI args, runs exactly one
//! `best_move()` call, prints the chosen move, and exits. Designed to be
//! wrapped by hyperfine so we can isolate the per-call cost of MCTS
//! independent of how many turns a full game happens to need.

use balatro::game::BalatroState;
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use clap::Parser;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-bench-step")]
#[command(about = "Time a single MCTS best_move() call on a deterministic state", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 800)]
    target_score: u16,

    #[arg(long, default_value_t = 0)]
    score: u16,

    #[arg(long, default_value_t = 4)]
    hands_left: u8,

    #[arg(long, default_value_t = 3)]
    discards_left: u8,

    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value_t = 200_000)]
    num_simulations: usize,

    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,

    #[arg(long, default_value_t = false)]
    single_threaded: bool,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    greedy_rollout: bool,
}

fn main() {
    let args = Args::parse();

    let mut rng = WyRand::new(args.seed);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .expect("deck has at least initial_hand_size cards");

    let state = BalatroState::new(
        args.target_score,
        args.score,
        args.discards_left,
        args.hands_left,
        hand,
        deck,
    );

    let mut mcts = MonteCarloTreeSearch::with_options(
        args.exploration_constant,
        HopelessConfig::default(),
    );
    mcts.set_single_threaded(args.single_threaded);
    mcts.set_greedy_rollout(args.greedy_rollout);

    // Use the seed itself (not a fresh draw) so multiple hyperfine runs
    // do exactly the same MCTS work.
    let mv = mcts.best_move(&state, args.num_simulations, args.seed);

    // Print so the optimizer can't eliminate the call. Cost is negligible
    // compared to MCTS itself.
    println!("{:?}", mv);
    let s = mcts.last_search_stats();
    eprintln!(
        "tree_nodes={} sims={} tree_hits={} nodes_per_sim={:.2}",
        s.tree_nodes,
        s.total_simulations,
        s.tree_hits,
        s.tree_nodes as f64 / s.total_simulations as f64
    );
}

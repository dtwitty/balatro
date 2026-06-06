//! Self-play position dumper for the value head (experiment 055, gate 1/2).
//!
//! Plays `--num-seeds` full games with the current bot (deterministic per seed,
//! exactly as `play-many`), reservoir-samples `--positions-per-game` positions
//! from each game's decision points, and labels every sampled position with the
//! game's realized 0/1 outcome. Emits one CSV row per sampled position:
//!
//!   game_id,turn,label,target,score,discards_left,hands_left,hand,deck,
//!   rollout_pred,exact,<150 value features>
//!
//! - `label`: did THIS game end in a win (the realized outcome; the value target
//!   for option A/D).
//! - `rollout_pred`: one discard-aware greedy rollout from the position (0/1),
//!   byte-faithful to the leaf rollout the value head replaces — the gate-1
//!   baseline to beat.
//! - `exact`: `state.exact_value()` when it is the last decision (exact 0/1
//!   ground truth, gate 2), else empty.
//!
//! `game_id` lets the offline trainer split train/val/test BY GAME (positions in
//! one game share a label and are correlated — a position-level split leaks).
//!
//! Determinism: the game stream is `WyRand::new(seed)` (matches play-many); the
//! reservoir sampler and each rollout-baseline draw use separate, seed-derived
//! streams, so the dump is fully reproducible and never perturbs game play.

use balatro::features::{feature_names, value_features};
use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{greedy_rollout_value, HopelessConfig, MonteCarloTreeSearch};
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use std::fmt::Write as _;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-dump-positions")]
#[command(about = "Dump labeled self-play positions for value-head training (055)", long_about = None)]
struct Args {
    #[arg(long)]
    target_score: u16,

    #[arg(long, default_value_t = 5000)]
    num_seeds: u64,

    #[arg(long, default_value_t = 20_000)]
    num_simulations: usize,

    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4)]
    initial_hands: u8,

    #[arg(long, default_value_t = 3)]
    initial_discards: u8,

    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    greedy_rollout: bool,

    /// Positions reservoir-sampled per game. Few-per-game decorrelates the
    /// training set (AlphaGo's MSE fix); games are <=8 turns so 1-2 is plenty.
    #[arg(long, default_value_t = 2)]
    positions_per_game: usize,

    /// Override rayon's thread count.
    #[arg(long)]
    threads: Option<usize>,
}

/// A decision point captured during play, labeled after the game resolves.
struct Sample {
    turn: u32,
    state: BalatroState,
}

/// Play one full game (deterministic in `seed`), reservoir-sampling up to
/// `k` decision points. Returns `(won, samples)`.
fn play_and_sample(args: &Args, seed: u64, k: usize) -> (bool, Vec<Sample>) {
    let mut rng = WyRand::new(seed);
    // Separate stream for the reservoir decision so it never perturbs play.
    let mut res_rng = WyRand::new(seed ^ 0x9E37_79B9_7F4A_7C15);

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

    let mut mcts =
        MonteCarloTreeSearch::with_options(args.exploration_constant, HopelessConfig::default());
    mcts.set_single_threaded(true);
    mcts.set_greedy_rollout(args.greedy_rollout);

    let mut reservoir: Vec<Sample> = Vec::with_capacity(k);
    let mut seen: u64 = 0; // number of decision points encountered so far

    let won = loop {
        match state.outcome() {
            Outcome::Win => break true,
            Outcome::Loss => break false,
            Outcome::Undecided => {}
        }
        // Reservoir sampling (Algorithm R): keep each of the first k, then
        // replace with probability k/seen for later items — uniform without
        // knowing the trajectory length in advance.
        let candidate = Sample {
            turn: seen as u32,
            state,
        };
        if reservoir.len() < k {
            reservoir.push(candidate);
        } else if k > 0 {
            let j = res_rng.next_u64() % (seen + 1);
            if (j as usize) < k {
                reservoir[j as usize] = candidate;
            }
        }
        seen += 1;

        let turn_seed = rng.next_u64();
        let mv: BalatroMove = mcts.best_move(&state, args.num_simulations, turn_seed);
        state = state.apply_move(mv, &mut rng);
    };

    (won, reservoir)
}

fn main() {
    let args = Args::parse();

    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .expect("rayon thread pool init");
    }

    // Header.
    let mut header =
        String::from("game_id,turn,label,target,score,discards_left,hands_left,hand,deck,rollout_pred,exact");
    for name in feature_names() {
        header.push(',');
        header.push_str(&name);
    }
    println!("{header}");

    // Games are independent and deterministic per seed -> parallelize, collect
    // each game's CSV block, print in seed order for a stable dump.
    let blocks: Vec<String> = (0..args.num_seeds)
        .into_par_iter()
        .map(|seed| {
            let (won, samples) = play_and_sample(&args, seed, args.positions_per_game);
            let label = if won { 1 } else { 0 };
            let mut block = String::new();
            for s in &samples {
                let st = &s.state;
                // One greedy rollout from this position = the gate-1 baseline.
                // Deterministic per (seed, turn) so the dump is reproducible.
                let mut roll_rng = WyRand::new(seed ^ ((s.turn as u64) << 32) ^ 0xD1B5_4A32_D192_ED03);
                let rollout_pred = greedy_rollout_value(st, &mut roll_rng) as u8;
                let exact = match st.exact_value() {
                    Some(v) => format!("{}", v as u8),
                    None => String::new(),
                };
                let _ = write!(
                    block,
                    "{},{},{},{},{},{},{},{},{},{},{}",
                    seed,
                    s.turn,
                    label,
                    st.target_score,
                    st.score,
                    st.discards_left,
                    st.hands_left,
                    st.hand.0,
                    st.deck.0,
                    rollout_pred,
                    exact,
                );
                for v in value_features(st) {
                    let _ = write!(block, ",{v}");
                }
                block.push('\n');
            }
            block
        })
        .collect();

    let mut out = String::new();
    for b in &blocks {
        out.push_str(b);
    }
    print!("{out}");
}

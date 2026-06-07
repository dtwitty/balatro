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
use std::io::{self, BufWriter, Write as _W};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-dump-positions")]
#[command(about = "Dump labeled self-play positions for value-head training (055)", long_about = None)]
struct Args {
    /// Fixed target (used only when `--target-max` is 0). Broad runs set the
    /// range flags below instead and this is ignored.
    #[arg(long, default_value_t = 800)]
    target_score: u16,

    /// Broad mode: when `--target-max > 0`, each game samples a target uniformly
    /// in `[target_min, target_max]` (inclusive) from a per-seed config RNG.
    #[arg(long, default_value_t = 0)]
    target_min: u16,
    #[arg(long, default_value_t = 0)]
    target_max: u16,

    /// Broad mode: comma-separated set of initial hand counts to sample per game
    /// (e.g. "3,4,5"). Empty => fixed `--initial-hands`. Populates the
    /// hands_left one-hot up to MAX_HANDS=5.
    #[arg(long, default_value_t = String::new())]
    hands_set: String,

    /// Broad mode: comma-separated set of initial discard counts (e.g. "2,3,4").
    /// Empty => fixed `--initial-discards`. Populates discards_left up to 4.
    #[arg(long, default_value_t = String::new())]
    discards_set: String,

    #[arg(long, default_value_t = 5000)]
    num_seeds: u64,

    /// First seed (inclusive). Lets a follow-up run generate FRESH games that
    /// don't overlap an existing dump: the dump is deterministic per seed, so
    /// seeds `[seed_offset, seed_offset+num_seeds)` extend `[0, seed_offset)`
    /// without recomputing them. game_id stays globally unique (= seed).
    #[arg(long, default_value_t = 0)]
    seed_offset: u64,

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

    /// Emit a stderr progress line (games done, ETA, running win-rate + 95% CI,
    /// rows) every this many completed games. Lets a long run be watched and
    /// killed early with a usable partial dump.
    #[arg(long, default_value_t = 100)]
    progress_every: u64,
}

/// Wilson score interval for a binomial proportion at 95% confidence.
fn wilson_95(wins: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z: f64 = 1.959963984540054;
    let n_f = n as f64;
    let p = wins as f64 / n_f;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let center = p + z2 / (2.0 * n_f);
    let spread = z * (p * (1.0 - p) / n_f + z2 / (4.0 * n_f * n_f)).sqrt();
    ((center - spread) / denom, (center + spread) / denom)
}

/// A decision point captured during play, labeled after the game resolves.
struct Sample {
    turn: u32,
    state: BalatroState,
}

/// Parse a comma-separated list of small ints (e.g. "3,4,5"). Empty => `None`.
fn parse_set(s: &str) -> Option<Vec<u8>> {
    let v: Vec<u8> = s
        .split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse().expect("hands/discards set must be ints"))
        .collect();
    if v.is_empty() {
        None
    } else {
        Some(v)
    }
}

/// Per-game (target, initial_hands, initial_discards), sampled from a config RNG
/// seeded off `seed` so every game's setup is reproducible and **independent of
/// the play/reservoir streams** (does not perturb labels). In fixed mode (no
/// `--target-max`, empty sets) this returns the CLI values unchanged.
fn sample_config(args: &Args, seed: u64) -> (u16, u8, u8) {
    let mut crng = WyRand::new(seed ^ 0xC0FF_EE15_C0DE_BABE);
    let target = if args.target_max > 0 {
        let lo = args.target_min.max(1) as u64;
        let hi = args.target_max as u64;
        (lo + crng.next_u64() % (hi - lo + 1)) as u16
    } else {
        args.target_score
    };
    let pick = |set: &Option<Vec<u8>>, dflt: u8, r: &mut WyRand| -> u8 {
        match set {
            Some(v) => v[(r.next_u64() % v.len() as u64) as usize],
            None => dflt,
        }
    };
    let hands = pick(&parse_set(&args.hands_set), args.initial_hands, &mut crng);
    let discards = pick(&parse_set(&args.discards_set), args.initial_discards, &mut crng);
    (target, hands, discards)
}

/// Play one full game (deterministic in `seed`), reservoir-sampling up to
/// `k` decision points. The round setup `(target, hands, discards)` is supplied
/// by [`sample_config`]. Returns `(won, samples)`.
fn play_and_sample(
    args: &Args,
    seed: u64,
    k: usize,
    target: u16,
    init_hands: u8,
    init_discards: u8,
) -> (bool, Vec<Sample>) {
    let mut rng = WyRand::new(seed);
    // Separate stream for the reservoir decision so it never perturbs play.
    let mut res_rng = WyRand::new(seed ^ 0x9E37_79B9_7F4A_7C15);

    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .expect("deck has at least initial_hand_size cards");
    let mut state = BalatroState::new(target, 0, init_discards, init_hands, hand, deck);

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

    // Streaming output: each game writes its CSV block to stdout as soon as it
    // finishes (unordered — order is irrelevant for training, and streaming
    // keeps a killed run's partial dump usable). Progress + running win-rate CI
    // go to stderr every `progress_every` games, with an ETA. (055 feedback:
    // long runs must be observable and interruptible-with-value.)
    let out = Mutex::new(BufWriter::new(io::stdout()));
    {
        let mut g = out.lock().unwrap();
        let _ = writeln!(g, "{header}");
    }
    let done = AtomicU64::new(0);
    let wins = AtomicU64::new(0);
    let rows = AtomicU64::new(0);
    let start = Instant::now();
    let total = args.num_seeds;

    (args.seed_offset..args.seed_offset + args.num_seeds).into_par_iter().for_each(|seed| {
        let (target, init_hands, init_discards) = sample_config(&args, seed);
        let (won, samples) =
            play_and_sample(&args, seed, args.positions_per_game, target, init_hands, init_discards);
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
                seed, s.turn, label, st.target_score, st.score, st.discards_left,
                st.hands_left, st.hand.0, st.deck.0, rollout_pred, exact,
            );
            for v in value_features(st) {
                let _ = write!(block, ",{v}");
            }
            block.push('\n');
        }
        rows.fetch_add(samples.len() as u64, Ordering::Relaxed);
        {
            let mut g = out.lock().unwrap();
            let _ = g.write_all(block.as_bytes());
        }

        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        let w = wins.fetch_add(label as u64, Ordering::Relaxed) + label as u64;
        if n.is_multiple_of(args.progress_every) || n == total {
            let elapsed = start.elapsed().as_secs_f64();
            let rate = w as f64 / n as f64;
            let (lo, hi) = wilson_95(w, n);
            let eta = elapsed / n as f64 * (total - n) as f64;
            let nrows = rows.load(Ordering::Relaxed);
            let gps = n as f64 / elapsed.max(1e-9);
            eprintln!(
                "[{n}/{total}] {elapsed:.0}s elapsed, ETA {eta:.0}s | win_rate={rate:.4} ci95=[{lo:.4},{hi:.4}] | rows={nrows} ({gps:.1} games/s)"
            );
        }
    });

    let mut g = out.lock().unwrap();
    let _ = g.flush();
}

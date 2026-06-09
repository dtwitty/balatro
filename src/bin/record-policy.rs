//! 058 Phase 1 — ExIt teacher-data recorder.
//!
//! Plays `--num-seeds` seeded self-play games with a *generator* search
//! (`--gen-sims`, deterministic per seed like `play-many`/`dump-positions`),
//! reservoir-samples `--positions-per-game` decision points per game, and at each
//! sampled position runs a *strong teacher* search (`--teacher-sims`) to label
//! every legal move with its root visit count and Q. Emits one CSV row per
//! (position, legal move):
//!
//!   game_id,turn,target,score,hands_left,discards_left,hand,deck,
//!   is_play,move_mask,visits,q,total_visits
//!
//! - `game_id` (= seed) + `turn` identify the position = the ranker query group.
//! - `hand`,`deck`,`move_mask` are raw 52-bit CardSet masks (bit = rank*4+suit,
//!   Spades=0,Clubs=1,Hearts=2,Diamonds=3). Featurization AND the 24-permutation
//!   suit augmentation happen offline in Phase 2 — a suit permutation is just a
//!   within-rank-nibble bit shuffle of these masks, so we keep them raw here.
//! - `visits`,`q` are the teacher's per-move root stats; `total_visits` is their
//!   sum (normaliser). The policy target is log(1+visits) (computed in Phase 2);
//!   q is kept as the 033-§3 hedge in case visits-as-target underperforms.
//! - NO top-K filter (033's filter excluded winning plays) — every legal move is
//!   recorded, including zero-visit ones, so the distribution is honest.
//!
//! Determinism: game stream = WyRand::new(seed); reservoir + teacher rng are
//! separate seed-derived streams, so play is never perturbed and the dump is
//! reproducible. Broad target/hands/discards sampling mirrors `dump-positions`.
//!
//!   record-policy --target-min 400 --target-max 1200 --hands-set 3,4 \
//!       --discards-set 2,3 --num-seeds 2000 --positions-per-game 2 \
//!       --gen-sims 50000 --teacher-sims 300000 --threads 7 > data/058/teacher.csv

use balatro::game::{score_hand, BalatroMove, BalatroState, Outcome};
use balatro::hand_lut::lookup_hand_type;
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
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
#[command(name = "record-policy", about = "058 Phase-1 ExIt teacher-data recorder", long_about = None)]
struct Args {
    /// Fixed target when `--target-max` == 0.
    #[arg(long, default_value_t = 800)]
    target_score: u16,
    /// Broad mode: target ~ U[target_min, target_max] per game when max > 0.
    #[arg(long, default_value_t = 0)]
    target_min: u16,
    #[arg(long, default_value_t = 0)]
    target_max: u16,
    /// Broad mode: comma-set of initial hand counts (e.g. "3,4"); empty => fixed.
    #[arg(long, default_value_t = String::new())]
    hands_set: String,
    /// Broad mode: comma-set of initial discard counts; empty => fixed.
    #[arg(long, default_value_t = String::new())]
    discards_set: String,

    #[arg(long, default_value_t = 2000)]
    num_seeds: u64,
    /// First seed (inclusive) — extend an existing dump without overlap.
    #[arg(long, default_value_t = 0)]
    seed_offset: u64,
    /// Generator (trajectory) search budget.
    #[arg(long, default_value_t = 50_000)]
    gen_sims: usize,
    /// Teacher (label) search budget — the prior source; stronger = better labels.
    #[arg(long, default_value_t = 300_000)]
    teacher_sims: usize,

    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,
    #[arg(long, default_value_t = 4)]
    initial_hands: u8,
    #[arg(long, default_value_t = 3)]
    initial_discards: u8,
    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,

    /// Positions reservoir-sampled per game (few-per-game decorrelates; AlphaGo).
    #[arg(long, default_value_t = 2)]
    positions_per_game: usize,

    #[arg(long)]
    threads: Option<usize>,
    #[arg(long, default_value_t = 50)]
    progress_every: u64,
}

/// Teacher rng salt — separate stream so labeling never perturbs play.
const TEACHER_SALT: u64 = 0x7EAC_4E12_0DAC_1A50;

/// A sampled decision point.
struct Sample {
    turn: u32,
    state: BalatroState,
}

fn parse_set(s: &str) -> Option<Vec<u8>> {
    let v: Vec<u8> = s
        .split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse().expect("set must be ints"))
        .collect();
    if v.is_empty() { None } else { Some(v) }
}

/// Per-game (target, hands, discards) from a config rng independent of play.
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

fn new_mcts(args: &Args) -> MonteCarloTreeSearch {
    let mut m = MonteCarloTreeSearch::with_options(args.exploration_constant, HopelessConfig::default());
    m.set_single_threaded(true);
    m.set_greedy_rollout(true);
    m
}

/// Play one game with the generator budget, reservoir-sampling up to k decisions.
fn play_and_sample(args: &Args, seed: u64, k: usize, target: u16, init_hands: u8, init_discards: u8) -> Vec<Sample> {
    let mut rng = WyRand::new(seed);
    let mut res_rng = WyRand::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .expect("deck has >= initial_hand_size cards");
    let mut state = BalatroState::new(target, 0, init_discards, init_hands, hand, deck);
    let mut mcts = new_mcts(args);

    let mut reservoir: Vec<Sample> = Vec::with_capacity(k);
    let mut seen: u64 = 0; // samplable decisions seen (reservoir denominator)
    let mut turn_idx: u32 = 0; // true decision index within the game
    loop {
        match state.outcome() {
            Outcome::Win | Outcome::Loss => break,
            Outcome::Undecided => {}
        }
        // Only sample positions where the search ACTUALLY RUNS at serve time:
        // skip instant-win / definitive-loss shortcuts (best_move_impl returns
        // early there WITHOUT a search — 033 §3 visit-count corruption) and
        // skip single-legal-move positions (no decision for a prior to make).
        // These are out-of-distribution for the policy prior.
        let samplable = state.legal_moves().count() >= 2
            && state.try_enumerate_best_move().is_none()
            && state.try_enumerate_definitive_loss().is_none();
        if samplable {
            let candidate = Sample { turn: turn_idx, state };
            if reservoir.len() < k {
                reservoir.push(candidate);
            } else if k > 0 {
                let j = res_rng.next_u64() % (seen + 1);
                if (j as usize) < k {
                    reservoir[j as usize] = candidate;
                }
            }
            seen += 1;
        }
        let turn_seed = rng.next_u64();
        let mv = mcts.best_move(&state, args.gen_sims, turn_seed);
        state = state.apply_move(mv, &mut rng);
        turn_idx += 1;
    }
    reservoir
}

fn main() {
    let args = Args::parse();
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global().expect("rayon init");
    }

    let header = "game_id,turn,target,score,hands_left,discards_left,hand,deck,is_play,move_mask,action_score,would_win,hand_type,visits,q,total_visits";
    let out = Mutex::new(BufWriter::new(io::stdout()));
    {
        let mut g = out.lock().unwrap();
        let _ = writeln!(g, "{header}");
    }
    let done = AtomicU64::new(0);
    let rows = AtomicU64::new(0);
    let positions = AtomicU64::new(0);
    let start = Instant::now();
    let total = args.num_seeds;

    (args.seed_offset..args.seed_offset + args.num_seeds).into_par_iter().for_each(|seed| {
        let (target, init_hands, init_discards) = sample_config(&args, seed);
        let samples = play_and_sample(&args, seed, args.positions_per_game, target, init_hands, init_discards);

        let mut block = String::new();
        let mut n_rows = 0u64;
        for s in &samples {
            let st = &s.state;
            let n_legal = st.legal_moves().count();
            // Fresh MCTS per position: top_moves reads last_root_stats, which is
            // only repopulated by a full search — a fresh instance can never
            // serve a stale prior position's tree.
            let mut teacher = new_mcts(&args);
            let tseed = seed ^ ((s.turn as u64) << 40) ^ TEACHER_SALT;
            let _ = teacher.best_move(st, args.teacher_sims, tseed);
            let moves = teacher.top_moves(n_legal); // (move, q, visits) for ALL legal moves
            let total_visits: u64 = moves.iter().map(|(_, _, v)| *v as u64).sum();
            // Guard: a samplable position must yield a real search distribution.
            if moves.is_empty() || total_visits == 0 {
                continue;
            }
            for (mv, q, v) in moves {
                let (is_play, cards) = match mv {
                    BalatroMove::Play(cs) => (1u8, cs),
                    BalatroMove::Discard(cs) => (0u8, cs),
                };
                // Scoring-derived, suit-INVARIANT features (constant across the 24
                // suit permutations, so emit once from Rust rather than re-derive
                // them in Python). action_score = chips×mult of the play; would_win
                // = does the play reach target; hand_type = poker category (255 for
                // discards). Plays are always 1..=5 cards (legal-play invariant).
                let len = cards.len();
                let (action_score, hand_type) = if is_play == 1 && (1..=5).contains(&len) {
                    (score_hand(cards), lookup_hand_type(cards) as u8)
                } else {
                    (0u16, 255u8)
                };
                let would_win =
                    (is_play == 1 && st.score.saturating_add(action_score) >= st.target_score) as u8;
                let _ = writeln!(
                    block,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    seed, s.turn, st.target_score, st.score, st.hands_left, st.discards_left,
                    st.hand.0, st.deck.0, is_play, cards.0, action_score, would_win, hand_type,
                    v, q, total_visits,
                );
                n_rows += 1;
            }
        }
        rows.fetch_add(n_rows, Ordering::Relaxed);
        positions.fetch_add(samples.len() as u64, Ordering::Relaxed);
        {
            let mut g = out.lock().unwrap();
            let _ = g.write_all(block.as_bytes());
        }

        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(args.progress_every) || n == total {
            let elapsed = start.elapsed().as_secs_f64();
            let eta = elapsed / n as f64 * (total - n) as f64;
            let nrows = rows.load(Ordering::Relaxed);
            let npos = positions.load(Ordering::Relaxed);
            let gps = n as f64 / elapsed.max(1e-9);
            eprintln!(
                "[{n}/{total}] {elapsed:.0}s elapsed, ETA {eta:.0}s | positions={npos} rows={nrows} ({gps:.2} games/s)"
            );
        }
    });

    let mut g = out.lock().unwrap();
    let _ = g.flush();
}

//! 056 — Teacher-visit oracle: the decisive H1-vs-H2 test for a policy prior.
//!
//! D3 showed a *crude* (single-greedy-move) prior hurts. That does NOT rule out a
//! *good* prior. This binary builds the best prior we can: for each decision, run
//! a STRONG search (`--teacher-sims`) and use its root visit distribution as the
//! PUCT prior for a WEAK search (`--weak-sims`) at the SAME state — applied at the
//! root only (we only have a strong signal at the decision point). Three arms play
//! full games over identical seeds (paired on the deck deal):
//!
//!   A  plain weak   (weak-sims, UCB1)               — the baseline to beat
//!   B  weak+teacher (weak-sims search, teacher prior at root)
//!   C  plain teacher(teacher-sims, UCB1)            — the strength ceiling
//!
//! Reading:
//!   B ≈ A  → even a perfect root prior doesn't help ⇒ breadth is irreducible (H1);
//!            policy priors are dead for this game, compute/speed is the only lever.
//!   B → C  → the prior transfers the strong search's strength to the cheap search
//!            ⇒ ExIt is viable (H2); a learned policy is justified.
//!
//! `--prior-temp t` tempers the teacher dist (weight = visits^t): t=1 raw (sharpest
//! honest teacher), t<1 flatter (simulates an imperfect learned net), t→0 uniform
//! over visited moves. Lets us see how good the net must be.
//!
//! Streams running rates + paired McNemar (B vs A) every `--report-every` seeds,
//! appends one line per batch to `--out`, and is killable-with-value.
//!
//!   teacher-oracle --target 1200 --weak-sims 20000 --teacher-sims 80000 \
//!       --c-puct 2.0 --prior-temp 1.0 --num-seeds 200 --report-every 20 \
//!       --threads 7 --out data/056/teacher_t1200.log

use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::OpenOptions;
use std::io::Write;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "teacher-oracle", about = "056 teacher-visit oracle prior gate", long_about = None)]
struct Args {
    #[arg(long)]
    target: u16,
    #[arg(long, default_value_t = 20000)]
    weak_sims: usize,
    #[arg(long, default_value_t = 80000)]
    teacher_sims: usize,
    #[arg(long, default_value_t = 2.0)]
    c_puct: f64,
    /// Temper the teacher distribution: weight = visits^prior_temp.
    #[arg(long, default_value_t = 1.0)]
    prior_temp: f64,
    #[arg(long, default_value_t = 200)]
    num_seeds: u64,
    #[arg(long, default_value_t = 20)]
    report_every: u64,
    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,
    #[arg(long, default_value_t = 4)]
    initial_hands: u8,
    #[arg(long, default_value_t = 3)]
    initial_discards: u8,
    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,
    #[arg(long, default_value_t = 7)]
    threads: usize,
    #[arg(long, default_value = "data/056/teacher.log")]
    out: String,
}

/// Teacher rng salt: the teacher search's worker seeds are drawn from a separate
/// stream so arm B's *main* rng (deal + weak-search seeds + redraws) is consumed
/// identically to arm A up to the first divergent move — tighter pairing.
const TEACHER_SALT: u64 = 0x7EAC_4E12_0DAC_1A50;

fn new_mcts(args: &Args) -> MonteCarloTreeSearch {
    let mut m = MonteCarloTreeSearch::with_options(args.exploration_constant, HopelessConfig::default());
    m.set_single_threaded(true);
    m.set_greedy_rollout(true);
    m
}

fn initial_state(args: &Args, rng: &mut WyRand) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, rng)
        .expect("deck has at least initial_hand_size cards");
    BalatroState::new(args.target, 0, args.initial_discards, args.initial_hands, hand, deck)
}

/// Arms A and C: a plain UCB1 game at a fixed sim budget.
fn play_plain(args: &Args, seed: u64, sims: usize) -> bool {
    let mut rng = WyRand::new(seed);
    let mut state = initial_state(args, &mut rng);
    let mut mcts = new_mcts(args);
    loop {
        match state.outcome() {
            Outcome::Win => return true,
            Outcome::Loss => return false,
            Outcome::Undecided => {}
        }
        let turn_seed = rng.next_u64();
        let mv = mcts.best_move(&state, sims, turn_seed);
        state = state.apply_move(mv, &mut rng);
    }
}

/// Arm B: a weak search whose root prior is the teacher's visit distribution.
fn play_teacher(args: &Args, seed: u64) -> bool {
    let mut rng = WyRand::new(seed);
    let mut teacher_rng = WyRand::new(seed ^ TEACHER_SALT);
    let mut state = initial_state(args, &mut rng);
    let mut mcts_t = new_mcts(args);
    let mut mcts_w = new_mcts(args);
    loop {
        match state.outcome() {
            Outcome::Win => return true,
            Outcome::Loss => return false,
            Outcome::Undecided => {}
        }
        let n_legal = state.legal_moves().count();
        // Teacher pass → root visit distribution (tempered).
        let _ = mcts_t.best_move(&state, args.teacher_sims, teacher_rng.next_u64());
        let mut dist: FxHashMap<BalatroMove, f32> = FxHashMap::default();
        for (m, _q, v) in mcts_t.top_moves(n_legal) {
            dist.insert(m, (v as f64).powf(args.prior_temp) as f32);
        }
        mcts_w.set_root_prior(Some((args.c_puct, dist)));
        // Weak search guided by the teacher prior picks the move.
        let turn_seed = rng.next_u64();
        let mv = mcts_w.best_move(&state, args.weak_sims, turn_seed);
        state = state.apply_move(mv, &mut rng);
    }
}

fn wilson_95(wins: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959963984540054;
    let nf = n as f64;
    let p = wins as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = p + z2 / (2.0 * nf);
    let spread = z * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt();
    ((center - spread) / denom, (center + spread) / denom)
}

fn main() {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global().unwrap();

    if let Some(dir) = std::path::Path::new(&args.out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut out = OpenOptions::new().create(true).append(true).open(&args.out).expect("open out");
    let header = format!(
        "# teacher-oracle target={} weak={} teacher={} c_puct={} prior_temp={} N={}",
        args.target, args.weak_sims, args.teacher_sims, args.c_puct, args.prior_temp, args.num_seeds
    );
    eprintln!("{header}");
    writeln!(out, "{header}").ok();
    writeln!(out, "# seeds  A_plain_weak  B_weak+teacher  C_plain_teacher  | McNemar(B vs A): b10 b01 chi2").ok();

    // Running tallies. b10 = B win & A loss; b01 = A win & B loss (discordant).
    let (mut a_wins, mut b_wins, mut c_wins) = (0u64, 0u64, 0u64);
    let (mut b10, mut b01) = (0u64, 0u64);
    let mut done = 0u64;

    let mut s = 0u64;
    while s < args.num_seeds {
        let end = (s + args.report_every).min(args.num_seeds);
        // One batch of seeds, all three arms, in parallel.
        let batch: Vec<(bool, bool, bool)> = (s..end)
            .into_par_iter()
            .map(|seed| (play_plain(&args, seed, args.weak_sims), play_teacher(&args, seed), play_plain(&args, seed, args.teacher_sims)))
            .collect();
        for (a, b, c) in batch {
            a_wins += a as u64;
            b_wins += b as u64;
            c_wins += c as u64;
            if b && !a {
                b10 += 1;
            }
            if a && !b {
                b01 += 1;
            }
            done += 1;
        }
        s = end;

        let ar = a_wins as f64 / done as f64;
        let br = b_wins as f64 / done as f64;
        let cr = c_wins as f64 / done as f64;
        let (alo, ahi) = wilson_95(a_wins, done);
        let (blo, bhi) = wilson_95(b_wins, done);
        let (clo, chi) = wilson_95(c_wins, done);
        let disc = b10 + b01;
        // McNemar chi-square with continuity correction; >3.841 ⇒ p<0.05 (2-sided).
        let chi2 = if disc > 0 {
            let d = (b10 as f64 - b01 as f64).abs() - 1.0;
            (d.max(0.0)).powi(2) / disc as f64
        } else {
            0.0
        };
        let sig = if chi2 > 6.635 { "**" } else if chi2 > 3.841 { "*" } else { "" };
        let line = format!(
            "seeds={done:<4}  A={ar:.4}[{alo:.3},{ahi:.3}]  B={br:.4}[{blo:.3},{bhi:.3}]  C={cr:.4}[{clo:.3},{chi:.3}]  | B-A={:+.4}  McNemar b10={b10} b01={b01} chi2={chi2:.2}{sig}",
            br - ar
        );
        eprintln!("{line}");
        writeln!(out, "{line}").ok();
        out.flush().ok();
    }

    eprintln!(
        "\nDONE target={} N={done}: A(weak)={:.4}  B(weak+teacher)={:.4}  C(teacher)={:.4}  B-A={:+.4}  B-C={:+.4}",
        args.target,
        a_wins as f64 / done as f64,
        b_wins as f64 / done as f64,
        c_wins as f64 / done as f64,
        (b_wins as f64 - a_wins as f64) / done as f64,
        (b_wins as f64 - c_wins as f64) / done as f64,
    );
}

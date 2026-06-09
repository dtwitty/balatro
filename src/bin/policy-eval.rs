//! 058 Phase 4 — E1 gate for the learned policy prior.
//!
//! Paired self-play: arm A = plain UCB1 search; arm B = the SAME search whose
//! root PUCT prior is the learned model's per-move distribution (FPU=parent-Q,
//! c_puct, prior_temp — the 056/057 serving path). Reports B−A win-rate lift with
//! a McNemar test on the identical paired deals. This is the decisive test the
//! offline NDCG only gestures at: does the net actually win more games?
//!
//!   policy-eval --target 1200 --weak-sims 200000 --model data/058/policy_r1.trees.txt \
//!       --c-puct 8.0 --prior-temp 2.0 --num-seeds 200 --threads 7

use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use balatro::policy_model::PolicyModel;
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use std::fs::OpenOptions;
use std::io::Write;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "policy-eval", about = "058 learned-policy-prior E1 gate", long_about = None)]
struct Args {
    #[arg(long)]
    target: u16,
    #[arg(long, default_value_t = 200000)]
    weak_sims: usize,
    #[arg(long)]
    model: String,
    #[arg(long, default_value_t = 8.0)]
    c_puct: f64,
    #[arg(long, default_value_t = 2.0)]
    prior_temp: f64,
    #[arg(long, default_value_t = 200)]
    num_seeds: u64,
    #[arg(long, default_value_t = 10)]
    report_every: u64,
    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,
    #[arg(long, default_value_t = 7)]
    threads: usize,
    #[arg(long, default_value = "data/058/policy_eval.log")]
    out: String,
}

fn new_mcts(args: &Args) -> MonteCarloTreeSearch {
    let mut m = MonteCarloTreeSearch::with_options(args.exploration_constant, HopelessConfig::default());
    m.set_single_threaded(true);
    m.set_greedy_rollout(true);
    m
}

fn initial_state(args: &Args, rng: &mut WyRand) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(8, rng).expect("deck has >=8 cards");
    BalatroState::new(args.target, 0, 3, 4, hand, deck)
}

/// Arm A: plain UCB1.
fn play_plain(args: &Args, seed: u64) -> bool {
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
        let mv: BalatroMove = mcts.best_move(&state, args.weak_sims, turn_seed);
        state = state.apply_move(mv, &mut rng);
    }
}

/// Arm B: same search, root prior = the learned model's distribution.
fn play_model(args: &Args, model: &PolicyModel, seed: u64) -> bool {
    let mut rng = WyRand::new(seed);
    let mut state = initial_state(args, &mut rng);
    let mut mcts = new_mcts(args);
    loop {
        match state.outcome() {
            Outcome::Win => return true,
            Outcome::Loss => return false,
            Outcome::Undecided => {}
        }
        let dist = model.root_prior(&state, args.prior_temp);
        mcts.set_root_prior(Some((args.c_puct, dist)));
        let turn_seed = rng.next_u64();
        let mv = mcts.best_move(&state, args.weak_sims, turn_seed);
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

fn mcnemar(b10: u64, b01: u64) -> f64 {
    let disc = b10 + b01;
    if disc == 0 {
        return 0.0;
    }
    let d = (b10 as f64 - b01 as f64).abs() - 1.0;
    d.max(0.0).powi(2) / disc as f64
}

fn sig(chi2: f64) -> &'static str {
    if chi2 > 6.635 {
        "**"
    } else if chi2 > 3.841 {
        "*"
    } else {
        ""
    }
}

fn main() {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global().unwrap();
    let model = PolicyModel::from_file(&args.model).expect("load policy model");

    if let Some(dir) = std::path::Path::new(&args.out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut out = OpenOptions::new().create(true).append(true).open(&args.out).expect("open out");
    let header = format!(
        "# policy-eval target={} weak={} model={} c_puct={} prior_temp={} N={}",
        args.target, args.weak_sims, args.model, args.c_puct, args.prior_temp, args.num_seeds
    );
    eprintln!("{header}");
    writeln!(out, "{header}").ok();

    let (mut a_wins, mut b_wins) = (0u64, 0u64);
    let (mut b10, mut b01) = (0u64, 0u64); // B vs A discordant
    let mut done = 0u64;

    let mut s = 0u64;
    while s < args.num_seeds {
        let end = (s + args.report_every).min(args.num_seeds);
        let batch: Vec<(bool, bool)> = (s..end)
            .into_par_iter()
            .map(|seed| (play_plain(&args, seed), play_model(&args, &model, seed)))
            .collect();
        for (a, b) in batch {
            a_wins += a as u64;
            b_wins += b as u64;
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
        let (alo, ahi) = wilson_95(a_wins, done);
        let (blo, bhi) = wilson_95(b_wins, done);
        let chi = mcnemar(b10, b01);
        let line = format!(
            "seeds={done:<4} A={ar:.4}[{alo:.3},{ahi:.3}] B={br:.4}[{blo:.3},{bhi:.3}] | lift={:+.4}(chi2={chi:.2}{})",
            br - ar,
            sig(chi),
        );
        eprintln!("{line}");
        writeln!(out, "{line}").ok();
        out.flush().ok();
    }

    eprintln!(
        "\nDONE target={} weak={} N={done}: A={:.4} B={:.4} lift={:+.4} (b10={b10} b01={b01} chi2={:.2})",
        args.target,
        args.weak_sims,
        a_wins as f64 / done as f64,
        b_wins as f64 / done as f64,
        (b_wins as f64 - a_wins as f64) / done as f64,
        mcnemar(b10, b01),
    );
}

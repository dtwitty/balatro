//! Streaming λ-sweep E1 for the learned value head (experiment 055 Phase 3c).
//!
//! Option D scores a freshly expanded MCTS leaf as `(1-λ)·net + λ·rollout`.
//! This binary measures win rate across a sweep of λ for one or more targets and
//! reports, per arm, whether mixing the net in (λ<1) beats the pure-rollout
//! master leaf (λ=1) — the real Gate-3 test the offline gates only gesture at.
//!
//! Design (per 055 streaming feedback — observable + killable-with-value):
//!   * Every seed plays ALL arms on the SAME initial deck, so an arm's delta vs
//!     the off-arm is *paired* on deck luck (variance reduction) and a McNemar
//!     test on the discordant pairs is exact.
//!   * Running per-arm win rate + Wilson 95% CI, and per-λ McNemar paired delta
//!     vs that target's λ=1 arm, are printed every `--progress-every` seeds.
//!     Kill anytime: every arm has been sampled on exactly the seeds done so far.
//!   * `--time-budget-ms` switches every search from fixed-sims to fixed-wall-
//!     clock. Fixed-sims gives the (slower) net free compute; fixed-wall-clock is
//!     the fair test. Run both; Gate 3 needs a λ<1 arm non-regressing under BOTH.
//!
//! The λ=1 arm is the in-batch off-arm baseline (055 rule: never trust a
//! memorized rate — re-derive it here, same seeds, same build). With λ=1 the net
//! is never queried, so the λ=1 arm is byte-identical to master regardless of
//! whether a model is loaded.

use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use balatro::cheap_model::CheapModel;
use balatro::value_model::{LeafValue, ValueModel};
use clap::Parser;
use rand::RngCore;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-value-sweep")]
#[command(about = "Streaming λ-sweep win-rate E1 for the 055 value head", long_about = None)]
struct Args {
    /// Path to the exported value model (`*.trees.txt`). Required: every arm but
    /// λ=1 needs it; λ=1 ignores it.
    #[arg(long)]
    value_model: String,

    /// Targets to sweep (repeat the flag). Each target × each λ is one arm.
    #[arg(long = "target", required = true)]
    targets: Vec<u16>,

    /// λ values to sweep (repeat the flag). 1.0 is the off-arm (pure rollout);
    /// it is added automatically if omitted so every target has a baseline.
    #[arg(long = "lambda", default_values_t = [1.0, 0.75, 0.5, 0.25, 0.0])]
    lambdas: Vec<f64>,

    #[arg(long, default_value_t = 400)]
    num_seeds: u64,

    /// Fixed simulations per move (ignored when `--time-budget-ms` is set).
    #[arg(long, default_value_t = 5000)]
    num_simulations: usize,

    /// Fixed wall-clock per move in ms. When set, overrides `--num-simulations`
    /// — the fair (net-pays-for-itself) comparison.
    #[arg(long)]
    time_budget_ms: Option<u64>,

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

    #[arg(long)]
    threads: Option<usize>,

    /// Emit the running per-arm table every this many completed seeds.
    #[arg(long, default_value_t = 25)]
    progress_every: u64,
}

/// One sweep arm: a (target, λ) cell.
#[derive(Clone, Copy)]
struct Arm {
    target: u16,
    lambda: f64,
    /// Index of this target's λ=1 off-arm in the arm list (for McNemar pairing).
    off_idx: usize,
    is_off: bool,
}

/// Play one full game for `arm` on `seed`, returning the win bit. All randomness
/// derives from `seed`, so the *initial deal* is identical across arms (paired);
/// arms diverge only as their leaf values steer different moves. Single-threaded
/// MCTS keeps each game deterministic; games/arms parallelize across rayon.
fn play_one(args: &Args, arm: Arm, model: &Arc<dyn LeafValue>, seed: u64) -> bool {
    let mut rng = WyRand::new(seed);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .expect("deck has at least initial_hand_size cards");

    let mut state = BalatroState::new(
        arm.target,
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
    // λ=1 is the off-arm: leave the model unset so the path is provably identical
    // to master (no net query, identical rng draw). λ<1 installs the net.
    if !arm.is_off {
        mcts.set_value_model(Some(Arc::clone(model)));
        mcts.set_lambda(arm.lambda);
    }

    let time_budget = args.time_budget_ms.map(Duration::from_millis);
    loop {
        match state.outcome() {
            Outcome::Win => return true,
            Outcome::Loss => return false,
            Outcome::Undecided => {}
        }
        let turn_seed = rng.next_u64();
        let mv: BalatroMove = match time_budget {
            Some(d) => mcts.best_move_timed(&state, d, turn_seed),
            None => mcts.best_move(&state, args.num_simulations, turn_seed),
        };
        state = state.apply_move(mv, &mut rng);
    }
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

/// McNemar paired test on discordant pairs `b` (off win / arm loss) and
/// `c` (arm win / off loss). Returns `(delta, z)` where `delta = (c-b)/n_pairs`
/// is the paired win-rate lift and `z = (c-b)/sqrt(b+c)` is the (continuity-free)
/// normal statistic; |z|>1.96 ⇒ significant at 95%. `n_pairs` is the total seeds
/// played so the delta is on the same scale as the raw rates.
fn mcnemar(b: u64, c: u64, n_pairs: u64) -> (f64, f64) {
    if n_pairs == 0 {
        return (0.0, 0.0);
    }
    let delta = (c as f64 - b as f64) / n_pairs as f64;
    let disc = (b + c) as f64;
    let z = if disc > 0.0 {
        (c as f64 - b as f64) / disc.sqrt()
    } else {
        0.0
    };
    (delta, z)
}

fn main() {
    let mut args = Args::parse();

    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .expect("rayon thread pool init");
    }

    // Ensure every target has a λ=1 off-arm, and dedup λ.
    if !args.lambdas.iter().any(|&l| l == 1.0) {
        args.lambdas.push(1.0);
    }
    args.lambdas
        .sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    args.lambdas.dedup();

    // Load either the GBT (`ntrees ...`) or a cheap linear/FM model, behind one
    // `Arc<dyn LeafValue>` so all arms share a single instance.
    let model: Arc<dyn LeafValue> = {
        let s = std::fs::read_to_string(&args.value_model)
            .unwrap_or_else(|e| panic!("read value model {}: {e}", args.value_model));
        let first = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
        if first.starts_with("ntrees") {
            Arc::new(ValueModel::parse(&s).unwrap_or_else(|e| panic!("parse GBT: {e}")))
        } else {
            Arc::new(CheapModel::parse(&s).unwrap_or_else(|e| panic!("parse cheap model: {e}")))
        }
    };

    // Build the arm list grouped by target, recording each target's off-arm idx.
    let mut arms: Vec<Arm> = Vec::new();
    for &target in &args.targets {
        let group_start = arms.len();
        let off_local = args
            .lambdas
            .iter()
            .position(|&l| l == 1.0)
            .expect("λ=1 ensured present");
        let off_idx = group_start + off_local;
        for &lambda in &args.lambdas {
            arms.push(Arm {
                target,
                lambda,
                off_idx,
                is_off: lambda == 1.0,
            });
        }
    }
    let num_arms = arms.len();

    let mode = match args.time_budget_ms {
        Some(ms) => format!("time={ms}ms/move"),
        None => format!("sims={}/move", args.num_simulations),
    };
    eprintln!(
        "value-sweep: {} targets × {} λ = {} arms, N={} seeds, {mode}, model={}",
        args.targets.len(),
        args.lambdas.len(),
        num_arms,
        args.num_seeds,
        args.value_model,
    );
    eprintln!("λ list (desc): {:?}", args.lambdas);

    // Per-arm win counts; per-arm McNemar (b,c) vs its target's off-arm.
    let wins: Vec<AtomicU64> = (0..num_arms).map(|_| AtomicU64::new(0)).collect();
    let mcn_b: Vec<AtomicU64> = (0..num_arms).map(|_| AtomicU64::new(0)).collect();
    let mcn_c: Vec<AtomicU64> = (0..num_arms).map(|_| AtomicU64::new(0)).collect();
    let done = AtomicU64::new(0);
    let start = Instant::now();
    let total = args.num_seeds;
    let arms = Arc::new(arms);

    let report = |n: u64| {
        let elapsed = start.elapsed().as_secs_f64();
        let eta = if n > 0 { elapsed / n as f64 * (total - n) as f64 } else { 0.0 };
        eprintln!(
            "\n=== [{n}/{total}] {elapsed:.0}s elapsed, ETA {eta:.0}s ===",
        );
        eprintln!(
            "  {:>6} {:>5} {:>6} {:>8} {:>17}   {:>8} {:>7}",
            "target", "λ", "wins", "rate", "ci95", "Δpair", "z"
        );
        for (ai, arm) in arms.iter().enumerate() {
            let w = wins[ai].load(Ordering::Relaxed);
            let rate = if n > 0 { w as f64 / n as f64 } else { 0.0 };
            let (lo, hi) = wilson_95(w, n);
            if arm.is_off {
                eprintln!(
                    "  {:>6} {:>5.2} {:>6} {:>8.4} [{:>6.4},{:>6.4}]   {:>8} {:>7}",
                    arm.target, arm.lambda, w, rate, lo, hi, "—(off)", ""
                );
            } else {
                let b = mcn_b[ai].load(Ordering::Relaxed);
                let c = mcn_c[ai].load(Ordering::Relaxed);
                let (delta, z) = mcnemar(b, c, n);
                let sig = if z.abs() > 1.96 { "*" } else { " " };
                eprintln!(
                    "  {:>6} {:>5.2} {:>6} {:>8.4} [{:>6.4},{:>6.4}]   {:>+8.4} {:>+6.2}{sig}",
                    arm.target, arm.lambda, w, rate, lo, hi, delta, z
                );
            }
        }
    };

    (0..args.num_seeds).into_par_iter().for_each(|seed| {
        // Play every arm on this seed; record paired outcomes.
        let mut outcome = vec![false; num_arms];
        for (ai, arm) in arms.iter().enumerate() {
            outcome[ai] = play_one(&args, *arm, &model, seed);
        }
        for (ai, &won) in outcome.iter().enumerate() {
            if won {
                wins[ai].fetch_add(1, Ordering::Relaxed);
            }
            let arm = &arms[ai];
            if !arm.is_off {
                let off = outcome[arm.off_idx];
                if off && !won {
                    mcn_b[ai].fetch_add(1, Ordering::Relaxed);
                } else if won && !off {
                    mcn_c[ai].fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(args.progress_every) || n == total {
            report(n);
        }
    });

    // Final machine-parsable summary (one line per arm).
    let n = done.load(Ordering::Relaxed);
    println!("# target lambda wins n rate ci_lo ci_hi mcnemar_b mcnemar_c delta z");
    for (ai, arm) in arms.iter().enumerate() {
        let w = wins[ai].load(Ordering::Relaxed);
        let rate = if n > 0 { w as f64 / n as f64 } else { 0.0 };
        let (lo, hi) = wilson_95(w, n);
        let b = mcn_b[ai].load(Ordering::Relaxed);
        let c = mcn_c[ai].load(Ordering::Relaxed);
        let (delta, z) = mcnemar(b, c, n);
        println!(
            "{} {:.2} {} {} {:.4} {:.4} {:.4} {} {} {:+.4} {:+.3}",
            arm.target, arm.lambda, w, n, rate, lo, hi, b, c, delta, z
        );
    }
}

//! 058 Phase 0 — Prior fidelity calibration.
//!
//! Companion to `policy-headroom`. The lift sweep answers "how much does a
//! teacher-of-budget-b prior lift a 200K search?"; this answers "how GOOD (in
//! offline ranking metrics) is a teacher-of-budget-b prior, measured against a
//! strong reference (800K)?". Composing the two over the shared budget grid
//! converts the lift curve from x=teacher-budget to x=offline-fidelity, so we can
//! read the realized lift at 033's *already-achieved* fidelity (NDCG@5=0.74,
//! top-1=27%). That is the Phase-0 gate: build the ExIt trainer only if the
//! break-even fidelity sits at/below what 033 already hit.
//!
//! Why a weaker SEARCH as the proxy for a weaker NET (vs the draft's random
//! top-1 corruption): a low-budget search degrades the way a learned net does —
//! it smears mass toward plausible-but-wrong moves with *structured* (not random)
//! error — and it lets us score each proxy on the exact same NDCG@5 metric 033
//! reported. Random argmax corruption would model an error mode no real net has.
//!
//! Per sampled position we run the reference search (ref_sims) and each candidate
//! budget, then compute, candidate-vs-reference:
//!   - top1   : argmax(cand) == argmax(ref)
//!   - top5   : |top5(cand) ∩ top5(ref)| / 5   (overlap)
//!   - ndcg5  : rank moves by cand visits, relevance = ref visit fraction,
//!              DCG@5 / IDCG@5  (ideal = rank by ref)
//!   - kl     : KL(cand_visit_dist || ref_visit_dist), ref smoothed by eps
//!
//! Positions are sampled by playing seeded games at a cheap generator budget and
//! reservoir-sampling a few decisions per game (the headroom game dynamics:
//! same initial_state, greedy rollout). Streams running means; killable.
//!
//!   prior-fidelity --target 1200 --ref-sims 800000 \
//!       --budgets 40000,80000,200000 --num-games 120 --samples-per-game 2 \
//!       --gen-sims 50000 --threads 7 --out data/058/fidelity.log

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
#[command(name = "prior-fidelity", about = "058 Phase-0 prior fidelity calibration", long_about = None)]
struct Args {
    #[arg(long)]
    target: u16,
    /// Strong reference search the candidate budgets are scored against.
    #[arg(long, default_value_t = 800000)]
    ref_sims: usize,
    /// Comma-separated candidate teacher budgets to calibrate.
    #[arg(long, default_value = "40000,80000,200000")]
    budgets: String,
    /// Number of seeded games to sample positions from.
    #[arg(long, default_value_t = 120)]
    num_games: u64,
    /// Reservoir-sampled decisions kept per game.
    #[arg(long, default_value_t = 2)]
    samples_per_game: usize,
    /// Sim budget of the generator that plays games to produce positions.
    #[arg(long, default_value_t = 50000)]
    gen_sims: usize,
    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,
    #[arg(long, default_value_t = 16)]
    report_every: usize,
    #[arg(long, default_value_t = 7)]
    threads: usize,
    #[arg(long, default_value = "data/058/fidelity.log")]
    out: String,
}

/// Separate the generator's per-turn rng stream from the deal/sample stream so a
/// position's identity is stable regardless of generator budget.
const GEN_SALT: u64 = 0x6F1D_E117_C0DE_5A11;

fn new_mcts(exploration_constant: f64) -> MonteCarloTreeSearch {
    let mut m = MonteCarloTreeSearch::with_options(exploration_constant, HopelessConfig::default());
    m.set_single_threaded(true);
    m.set_greedy_rollout(true);
    m
}

fn initial_state(target: u16, rng: &mut WyRand) -> BalatroState {
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(8, rng).expect("deck has >=8 cards");
    BalatroState::new(target, 0, 3, 4, hand, deck)
}

/// Play one seeded game with the generator budget; reservoir-sample up to
/// `samples_per_game` non-terminal decision states (each with >=2 legal moves so
/// there is something to rank).
fn sample_positions(args: &Args, seed: u64) -> Vec<BalatroState> {
    let mut rng = WyRand::new(seed);
    let mut gen_rng = WyRand::new(seed ^ GEN_SALT);
    let mut state = initial_state(args.target, &mut rng);
    let mut mcts = new_mcts(args.exploration_constant);
    let mut reservoir: Vec<BalatroState> = Vec::with_capacity(args.samples_per_game);
    let mut seen = 0u64;
    loop {
        match state.outcome() {
            Outcome::Win | Outcome::Loss => return reservoir,
            Outcome::Undecided => {}
        }
        if state.legal_moves().count() >= 2 {
            seen += 1;
            if reservoir.len() < args.samples_per_game {
                reservoir.push(state);
            } else {
                // Reservoir sampling: replace with prob k/seen.
                let j = gen_rng.next_u64() % seen;
                if (j as usize) < args.samples_per_game {
                    reservoir[j as usize] = state;
                }
            }
        }
        let turn_seed = gen_rng.next_u64();
        let mv = mcts.best_move(&state, args.gen_sims, turn_seed);
        state = state.apply_move(mv, &mut rng);
    }
}

/// Visit distribution (move -> fraction of visits) at a given budget.
fn visit_dist(state: &BalatroState, sims: usize, ec: f64, seed: u64) -> FxHashMap<BalatroMove, f64> {
    let mut mcts = new_mcts(ec);
    let n = state.legal_moves().count();
    let _ = mcts.best_move(state, sims, seed);
    let moves = mcts.top_moves(n);
    let total: u64 = moves.iter().map(|(_, _, v)| *v as u64).sum();
    let mut d = FxHashMap::default();
    if total == 0 {
        return d;
    }
    for (m, _q, v) in moves {
        d.insert(m, v as f64 / total as f64);
    }
    d
}

fn argmax(d: &FxHashMap<BalatroMove, f64>) -> Option<BalatroMove> {
    d.iter()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(m, _)| *m)
}

/// Moves sorted by descending weight.
fn ranked(d: &FxHashMap<BalatroMove, f64>) -> Vec<BalatroMove> {
    let mut v: Vec<(BalatroMove, f64)> = d.iter().map(|(m, w)| (*m, *w)).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v.into_iter().map(|(m, _)| m).collect()
}

fn dcg_at5(order: &[BalatroMove], rel: &FxHashMap<BalatroMove, f64>) -> f64 {
    order
        .iter()
        .take(5)
        .enumerate()
        .map(|(i, m)| rel.get(m).copied().unwrap_or(0.0) / ((i + 2) as f64).log2())
        .sum()
}

/// Per-position metrics of `cand` against `reff`.
struct Metrics {
    top1: f64,
    top5: f64,
    ndcg5: f64,
    kl: f64,
}

fn score(cand: &FxHashMap<BalatroMove, f64>, reff: &FxHashMap<BalatroMove, f64>) -> Metrics {
    let top1 = match (argmax(cand), argmax(reff)) {
        (Some(a), Some(b)) => (a == b) as u8 as f64,
        _ => 0.0,
    };
    let cr = ranked(cand);
    let rr = ranked(reff);
    let c5: std::collections::HashSet<BalatroMove> = cr.iter().take(5).copied().collect();
    let r5: std::collections::HashSet<BalatroMove> = rr.iter().take(5).copied().collect();
    let inter = c5.intersection(&r5).count();
    let denom = r5.len().max(1);
    let top5 = inter as f64 / denom as f64;
    let idcg = dcg_at5(&rr, reff);
    let ndcg5 = if idcg > 0.0 { dcg_at5(&cr, reff) / idcg } else { 0.0 };
    // KL(cand || ref), ref smoothed so unseen-by-ref moves don't blow up.
    let eps = 1e-9;
    let mut kl = 0.0;
    for (m, &pc) in cand.iter() {
        if pc <= 0.0 {
            continue;
        }
        let pr = reff.get(m).copied().unwrap_or(0.0).max(eps);
        kl += pc * (pc / pr).ln();
    }
    Metrics { top1, top5, ndcg5, kl }
}

#[derive(Clone, Default)]
struct Acc {
    n: u64,
    top1: f64,
    top5: f64,
    ndcg5: f64,
    kl: f64,
}
impl Acc {
    fn add(&mut self, m: &Metrics) {
        self.n += 1;
        self.top1 += m.top1;
        self.top5 += m.top5;
        self.ndcg5 += m.ndcg5;
        self.kl += m.kl;
    }
    fn line(&self, b: usize) -> String {
        let n = self.n.max(1) as f64;
        format!(
            "budget={b:<7} N={:<4} top1={:.3} top5={:.3} ndcg5={:.3} KL={:.3}",
            self.n,
            self.top1 / n,
            self.top5 / n,
            self.ndcg5 / n,
            self.kl / n,
        )
    }
}

fn main() {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global().unwrap();
    let budgets: Vec<usize> = args
        .budgets
        .split(',')
        .map(|s| s.trim().parse().expect("budget int"))
        .collect();

    if let Some(dir) = std::path::Path::new(&args.out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut out = OpenOptions::new().create(true).append(true).open(&args.out).expect("open out");
    let header = format!(
        "# prior-fidelity target={} ref={} budgets={:?} num_games={} samples/game={} gen={}",
        args.target, args.ref_sims, budgets, args.num_games, args.samples_per_game, args.gen_sims
    );
    eprintln!("{header}");
    writeln!(out, "{header}").ok();
    writeln!(out, "# metrics are candidate-budget visit-dist vs {}-sim reference", args.ref_sims).ok();

    // Stage 1: sample positions (parallel over games).
    eprintln!("sampling positions from {} games @ gen={} ...", args.num_games, args.gen_sims);
    let positions: Vec<BalatroState> = (0..args.num_games)
        .into_par_iter()
        .flat_map_iter(|g| sample_positions(&args, g).into_iter())
        .collect();
    let total_pos = positions.len();
    eprintln!("collected {total_pos} positions; scoring vs ref ...");
    writeln!(out, "# collected {total_pos} positions").ok();
    out.flush().ok();

    // Stage 2: score each position at ref + every budget. Accumulate per budget.
    let mut accs: Vec<Acc> = budgets.iter().map(|_| Acc::default()).collect();
    let mut done = 0usize;
    for chunk in positions.chunks(args.report_every) {
        // Per-position rows: (budget_index, metrics).
        let rows: Vec<Vec<Metrics>> = chunk
            .par_iter()
            .enumerate()
            .map(|(i, st)| {
                // Distinct seeds per position; ref + each budget on the same state.
                let base = (done as u64 + i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let reff = visit_dist(st, args.ref_sims, args.exploration_constant, base ^ 0xFEED_0000_0000_0000);
                budgets
                    .iter()
                    .enumerate()
                    .map(|(bi, &b)| {
                        let d = visit_dist(st, b, args.exploration_constant, base ^ ((bi as u64 + 1) << 32));
                        score(&d, &reff)
                    })
                    .collect()
            })
            .collect();
        for row in &rows {
            for (bi, m) in row.iter().enumerate() {
                accs[bi].add(m);
            }
        }
        done += chunk.len();
        eprintln!("--- scored {done}/{total_pos} ---");
        for (bi, &b) in budgets.iter().enumerate() {
            let l = accs[bi].line(b);
            eprintln!("{l}");
            writeln!(out, "{l}").ok();
        }
        out.flush().ok();
    }

    eprintln!("\nDONE fidelity target={} ref={} positions={total_pos}", args.target, args.ref_sims);
    writeln!(out, "# DONE positions={total_pos}").ok();
    for (bi, &b) in budgets.iter().enumerate() {
        writeln!(out, "FINAL {}", accs[bi].line(b)).ok();
    }
}

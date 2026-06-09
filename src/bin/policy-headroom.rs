//! 057 — Policy-prior headroom vs sim budget: does the LEARNED component survive?
//!
//! 056 split the teacher-prior lift into two parts at weak=20K:
//!   - structural selection win (PUCT+FPU=parent-Q vs UCB1's forced root sweep)
//!   - learned/teacher-information win (the part only a learned policy could supply)
//! and showed (via `uniform_budget`) that the STRUCTURAL part decays to neutral by
//! 60K. The open question — "where can a learner do the most good at HIGH sim
//! counts" — is whether the LEARNED part also decays, or persists.
//!
//! This binary measures all four arms on identical paired seeds in ONE run, so the
//! decomposition is exact (no cross-run seed drift):
//!
//!   A        plain weak (UCB1)                         — baseline
//!   B_flat   weak + uniform-over-teacher-visited prior — structural only (temp=0)
//!   B_sharp  weak + tempered teacher-visit prior       — structural + information
//!   C        plain teacher (UCB1), optional            — strength ceiling
//!
//! Decomposition at the given budget:
//!   structural      = B_flat  - A
//!   learned ceiling = B_sharp - B_flat   <-- the ExIt headroom; THE number
//!   total           = B_sharp - A
//!
//! Sweep weak_sims with teacher_sims = 4*weak (holding the teacher's RELATIVE
//! strength fixed — the generous bound: the prior always comes from a meaningfully
//! stronger search). If learned ceiling stays ~flat as weak grows, ExIt is
//! justified at production; if it decays like the structural win, ExIt is dead at
//! production budgets and only the low-budget/fast modes benefit.
//!
//! Streams running rates + McNemar(B_sharp vs B_flat) [learned] and
//! McNemar(B_flat vs A) [structural] every `--report-every` seeds; killable.
//!
//!   policy-headroom --target 1200 --weak-sims 200000 --teacher-sims 800000 \
//!       --c-puct 8.0 --prior-temp 2.0 --num-seeds 120 --report-every 10 \
//!       --threads 7 --no-teacher-game --out data/057/headroom_200k.log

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
#[command(name = "policy-headroom", about = "057 learned-prior headroom vs budget", long_about = None)]
struct Args {
    #[arg(long)]
    target: u16,
    #[arg(long, default_value_t = 200000)]
    weak_sims: usize,
    #[arg(long, default_value_t = 800000)]
    teacher_sims: usize,
    #[arg(long, default_value_t = 8.0)]
    c_puct: f64,
    /// Sharp arm temper: weight = visits^prior_temp. Flat arm always uses temp=0.
    #[arg(long, default_value_t = 2.0)]
    prior_temp: f64,
    #[arg(long, default_value_t = 120)]
    num_seeds: u64,
    #[arg(long, default_value_t = 10)]
    report_every: u64,
    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,
    /// Include arm C (plain teacher game). Off by default — it is the most
    /// expensive arm and only a ceiling reference, not needed for decomposition.
    #[arg(long, default_value_t = false)]
    with_teacher_game: bool,
    #[arg(long, default_value_t = 7)]
    threads: usize,
    #[arg(long, default_value = "data/057/headroom.log")]
    out: String,
}

/// Teacher rng salt: keep the teacher search's worker seeds on a separate stream so
/// the B arms' *main* rng (deal + weak seeds + redraws) is consumed identically to A
/// up to first divergence — tighter pairing (matches 056 teacher-oracle).
const TEACHER_SALT: u64 = 0x7EAC_4E12_0DAC_1A50;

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

/// Arm B: weak search whose ROOT prior is the teacher's visit distribution,
/// tempered by `temp` (weight = visits^temp; temp=0 ⇒ uniform over visited moves).
fn play_teacher(args: &Args, seed: u64, temp: f64) -> bool {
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
        let _ = mcts_t.best_move(&state, args.teacher_sims, teacher_rng.next_u64());
        let mut dist: FxHashMap<BalatroMove, f32> = FxHashMap::default();
        for (m, _q, v) in mcts_t.top_moves(n_legal) {
            dist.insert(m, (v as f64).powf(temp) as f32);
        }
        mcts_w.set_root_prior(Some((args.c_puct, dist)));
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

/// McNemar chi-square (continuity-corrected) on discordant pairs b10/b01.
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

    if let Some(dir) = std::path::Path::new(&args.out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut out = OpenOptions::new().create(true).append(true).open(&args.out).expect("open out");
    let header = format!(
        "# policy-headroom target={} weak={} teacher={} c_puct={} prior_temp={} N={} teacher_game={}",
        args.target, args.weak_sims, args.teacher_sims, args.c_puct, args.prior_temp, args.num_seeds, args.with_teacher_game
    );
    eprintln!("{header}");
    writeln!(out, "{header}").ok();
    writeln!(out, "# decomposition: structural=B_flat-A  learned=B_sharp-B_flat  total=B_sharp-A").ok();

    let (mut a_wins, mut bf_wins, mut bs_wins, mut c_wins) = (0u64, 0u64, 0u64, 0u64);
    // learned: B_sharp vs B_flat ; structural: B_flat vs A
    let (mut l10, mut l01) = (0u64, 0u64);
    let (mut s10, mut s01) = (0u64, 0u64);
    let mut done = 0u64;

    let mut s = 0u64;
    while s < args.num_seeds {
        let end = (s + args.report_every).min(args.num_seeds);
        let batch: Vec<(bool, bool, bool, bool)> = (s..end)
            .into_par_iter()
            .map(|seed| {
                let a = play_plain(&args, seed, args.weak_sims);
                let bf = play_teacher(&args, seed, 0.0);
                let bs = play_teacher(&args, seed, args.prior_temp);
                let c = if args.with_teacher_game { play_plain(&args, seed, args.teacher_sims) } else { false };
                (a, bf, bs, c)
            })
            .collect();
        for (a, bf, bs, c) in batch {
            a_wins += a as u64;
            bf_wins += bf as u64;
            bs_wins += bs as u64;
            c_wins += c as u64;
            if bs && !bf {
                l10 += 1;
            }
            if bf && !bs {
                l01 += 1;
            }
            if bf && !a {
                s10 += 1;
            }
            if a && !bf {
                s01 += 1;
            }
            done += 1;
        }
        s = end;

        let ar = a_wins as f64 / done as f64;
        let bfr = bf_wins as f64 / done as f64;
        let bsr = bs_wins as f64 / done as f64;
        let (alo, ahi) = wilson_95(a_wins, done);
        let (bflo, bfhi) = wilson_95(bf_wins, done);
        let (bslo, bshi) = wilson_95(bs_wins, done);
        let chi_learned = mcnemar(l10, l01);
        let chi_struct = mcnemar(s10, s01);
        let cstr = if args.with_teacher_game {
            format!("  C={:.4}", c_wins as f64 / done as f64)
        } else {
            String::new()
        };
        let line = format!(
            "seeds={done:<4} A={ar:.4}[{alo:.3},{ahi:.3}] Bflat={bfr:.4}[{bflo:.3},{bfhi:.3}] Bsharp={bsr:.4}[{bslo:.3},{bshi:.3}]{cstr} | struct={:+.4}(chi2={chi_struct:.2}{}) learned={:+.4}(chi2={chi_learned:.2}{})",
            bfr - ar,
            sig(chi_struct),
            bsr - bfr,
            sig(chi_learned),
        );
        eprintln!("{line}");
        writeln!(out, "{line}").ok();
        out.flush().ok();
    }

    eprintln!(
        "\nDONE target={} weak={} N={done}: A={:.4} Bflat={:.4} Bsharp={:.4}  | structural={:+.4}  learned={:+.4}  total={:+.4}",
        args.target,
        args.weak_sims,
        a_wins as f64 / done as f64,
        bf_wins as f64 / done as f64,
        bs_wins as f64 / done as f64,
        (bf_wins as f64 - a_wins as f64) / done as f64,
        (bs_wins as f64 - bf_wins as f64) / done as f64,
        (bs_wins as f64 - a_wins as f64) / done as f64,
    );
}

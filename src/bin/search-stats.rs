//! 055 follow-up diagnostic #2 — visit concentration / effective branching.
//!
//! If move ranking is bottlenecked by SELECTION breadth (too many moves, no
//! prior to focus on the good ones), the search spreads its sims thinly: many
//! legal moves get ≥1 visit, the top move holds only a small visit share, and
//! the visit-distribution perplexity (effective branching) is large. A learned
//! policy prior (PUCT) would concentrate visits — so this measures the headroom
//! such a prior has to work with.
//!
//! Plays N seeded games (single-thread MCTS, games parallel) and at EVERY
//! decision records: #legal moves, #moves visited ≥1 / ≥2, top-1 & top-5 visit
//! share, and perplexity = exp(−Σ pᵢ ln pᵢ). Aggregated overall and bucketed by
//! hands_left (a depth/branching proxy).
//!
//! Usage: search-stats --target 1200 --num-games 100 --num-simulations 20000 [--threads 7]

use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use rand::RngCore;
use rayon::prelude::*;
use wyrand::WyRand;

#[derive(Clone, Copy)]
struct Decision {
    hands_left: u8,
    n_legal: u32,
    n_vis1: u32,
    n_vis2: u32,
    top1: f64,
    top5: f64,
    perplexity: f64,
}

fn play_one(target: u16, sims: usize, seed: u64) -> Vec<Decision> {
    let mut rng = WyRand::new(seed);
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(8, &mut rng).expect("deck");
    let mut state = BalatroState::new(target, 0, 3, 4, hand, deck);
    let mut mcts = MonteCarloTreeSearch::with_options(0.5, HopelessConfig::default());
    mcts.set_single_threaded(true);
    mcts.set_greedy_rollout(true);

    let mut out = Vec::new();
    loop {
        match state.outcome() {
            Outcome::Win | Outcome::Loss => break,
            Outcome::Undecided => {}
        }
        let n_legal = state.legal_moves().count() as u32;
        let seed_t = rng.next_u64();
        let mv: BalatroMove = mcts.best_move(&state, sims, seed_t);
        // Pull the full root visit distribution.
        let moves = mcts.top_moves(n_legal as usize);
        let total: u32 = moves.iter().map(|(_, _, v)| *v).sum();
        if total > 0 {
            let tf = total as f64;
            let n_vis1 = moves.iter().filter(|(_, _, v)| *v >= 1).count() as u32;
            let n_vis2 = moves.iter().filter(|(_, _, v)| *v >= 2).count() as u32;
            let top1 = moves.first().map(|(_, _, v)| *v as f64 / tf).unwrap_or(0.0);
            let top5 = moves.iter().take(5).map(|(_, _, v)| *v as f64).sum::<f64>() / tf;
            let h: f64 = moves
                .iter()
                .map(|(_, _, v)| *v as f64 / tf)
                .filter(|p| *p > 0.0)
                .map(|p| -p * p.ln())
                .sum();
            out.push(Decision {
                hands_left: state.hands_left,
                n_legal,
                n_vis1,
                n_vis2,
                top1,
                top5,
                perplexity: h.exp(),
            });
        }
        state = state.apply_move(mv, &mut rng);
    }
    out
}

fn main() {
    let mut target = 1200u16;
    let mut num_games = 100u64;
    let mut sims = 20000usize;
    let mut threads = 7usize;
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < a.len() {
        match a[i].as_str() {
            "--target" => target = a[i + 1].parse().unwrap(),
            "--num-games" => num_games = a[i + 1].parse().unwrap(),
            "--num-simulations" => sims = a[i + 1].parse().unwrap(),
            "--threads" => threads = a[i + 1].parse().unwrap(),
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    eprintln!("search-stats: target {target}, {num_games} games @ {sims} sims, {threads} threads");

    let all: Vec<Decision> = (0..num_games)
        .into_par_iter()
        .flat_map(|s| play_one(target, sims, s ^ 0x5EED_1234_ABCD))
        .collect();

    let summarize = |label: &str, d: &[Decision]| {
        if d.is_empty() {
            println!("{label:>14}  (no decisions)");
            return;
        }
        let n = d.len() as f64;
        let mean = |f: &dyn Fn(&Decision) -> f64| d.iter().map(|x| f(x)).sum::<f64>() / n;
        println!(
            "{label:>14}  decisions={:<6} legal={:>5.1}  visited≥1={:>5.1} ({:>4.0}%)  visited≥2={:>5.1}  \
             top1={:>5.1}%  top5={:>5.1}%  eff_branch(perplexity)={:>6.1}",
            d.len(),
            mean(&|x| x.n_legal as f64),
            mean(&|x| x.n_vis1 as f64),
            100.0 * mean(&|x| x.n_vis1 as f64) / mean(&|x| x.n_legal as f64),
            mean(&|x| x.n_vis2 as f64),
            100.0 * mean(&|x| x.top1),
            100.0 * mean(&|x| x.top5),
            mean(&|x| x.perplexity),
        );
    };

    println!("\n=== visit concentration (target {target}, {sims} sims) ===");
    summarize("ALL", &all);
    for hl in (1..=5).rev() {
        let sub: Vec<Decision> = all.iter().copied().filter(|d| d.hands_left == hl).collect();
        summarize(&format!("hands_left={hl}"), &sub);
    }
}

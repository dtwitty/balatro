//! 055 follow-up — τ-decomposition microbenchmark.
//!
//! The net-leaf "tax" τ = (cost of a net leaf eval) / (cost of the greedy
//! rollout it replaces). Gate-3 fixed-wall-clock turned on whether τ can reach
//! ~1.0. This binary splits the net leaf into its two independent halves so we
//! know which to attack:
//!   - FEATURE EXTRACTION  `value_features(state)`     — model-independent
//!   - MODEL EVAL          `model.predict(&x)`         — the architecture lever
//! and compares both against the rollout baseline `greedy_rollout_value`.
//!
//! Realistic on-policy states are collected by actually playing games with MCTS
//! (low sims — we only need the state distribution, not strong play), keeping
//! every undecided decision state along each trajectory.
//!
//! Usage: tau-profile <model.trees.txt> [--num-games 150] [--collect-sims 2000]
//!        [--iters 20] [--target 800]

use balatro::cheap_model::CheapModel;
use balatro::features::{value_features, NUM_FEATURES};
use balatro::game::{BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts::{greedy_rollout_value, HopelessConfig, MonteCarloTreeSearch};
use balatro::value_model::ValueModel;
use rand::RngCore;
use std::hint::black_box;
use std::time::Instant;
use wyrand::WyRand;

/// Either leaf model, dispatched by the first non-empty line of the file
/// (`ntrees ...` ⇒ GBT, `linear`/`fm` ⇒ cheap).
enum AnyModel {
    Gbt(ValueModel),
    Cheap(CheapModel),
}

impl AnyModel {
    fn from_file(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let first = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
        if first.starts_with("ntrees") {
            Ok(AnyModel::Gbt(ValueModel::parse(&s)?))
        } else {
            Ok(AnyModel::Cheap(CheapModel::parse(&s)?))
        }
    }
    #[inline]
    fn predict(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        match self {
            AnyModel::Gbt(m) => m.predict(x),
            AnyModel::Cheap(m) => m.predict(x),
        }
    }
    #[inline]
    fn value(&self, s: &BalatroState) -> f64 {
        match self {
            AnyModel::Gbt(m) => m.value(s),
            AnyModel::Cheap(m) => m.predict(&value_features(s)),
        }
    }
    fn kind(&self) -> &'static str {
        match self {
            AnyModel::Gbt(_) => "GBT",
            AnyModel::Cheap(CheapModel::Linear(_)) => "linear",
            AnyModel::Cheap(CheapModel::Fm(_)) => "FM",
        }
    }
}

fn collect_states(target: u16, num_games: u64, sims: usize) -> Vec<BalatroState> {
    let mut states = Vec::new();
    for seed in 0..num_games {
        let mut rng = WyRand::new(seed ^ 0xA17C_0DE5_1234_5678);
        let deck = CardSet::new_deck();
        let (hand, deck) = deck.draw_multiple(8, &mut rng).expect("deck");
        let mut state = BalatroState::new(target, 0, 3, 4, hand, deck);
        let mut mcts = MonteCarloTreeSearch::with_options(0.5, HopelessConfig::default());
        mcts.set_single_threaded(true);
        mcts.set_greedy_rollout(true);
        loop {
            match state.outcome() {
                Outcome::Win | Outcome::Loss => break,
                Outcome::Undecided => {}
            }
            states.push(state);
            let mv: BalatroMove = mcts.best_move(&state, sims, rng.next_u64());
            state = state.apply_move(mv, &mut rng);
        }
    }
    states
}

/// Median + mean nanoseconds per op over `iters` passes of the whole state set.
fn bench<F: FnMut(&BalatroState) -> f64>(states: &[BalatroState], iters: usize, mut f: F) -> f64 {
    // One warmup pass.
    let mut acc = 0.0;
    for s in states {
        acc += f(s);
    }
    black_box(acc);
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        let mut a = 0.0;
        for s in states {
            a += black_box(f(black_box(s)));
        }
        black_box(a);
        let ns = t0.elapsed().as_nanos() as f64 / states.len() as f64;
        if ns < best {
            best = ns;
        }
    }
    best
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().expect("usage: tau-profile <model.trees.txt> [flags]");
    let mut num_games = 150u64;
    let mut collect_sims = 2000usize;
    let mut iters = 20usize;
    let mut target = 800u16;
    let rest: Vec<String> = args.collect();
    let mut i = 0;
    while i + 1 < rest.len() {
        match rest[i].as_str() {
            "--num-games" => num_games = rest[i + 1].parse().unwrap(),
            "--collect-sims" => collect_sims = rest[i + 1].parse().unwrap(),
            "--iters" => iters = rest[i + 1].parse().unwrap(),
            "--target" => target = rest[i + 1].parse().unwrap(),
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }

    let model = AnyModel::from_file(&model_path).expect("load model");
    eprintln!("collecting states (target {target}, {num_games} games @ {collect_sims} sims)...");
    let states = collect_states(target, num_games, collect_sims);
    // Pre-extract features so the model-eval bench measures eval alone.
    let feats: Vec<[f32; balatro::features::NUM_FEATURES]> =
        states.iter().map(value_features).collect();
    eprintln!("collected {} states; benchmarking ({iters} passes, best-of)\n", states.len());

    // (1) feature extraction only — sum all slots so none can be DCE'd.
    let t_feat = bench(&states, iters, |s| {
        let x = value_features(s);
        black_box(&x);
        x.iter().map(|&v| v as f64).sum()
    });
    // (2) model eval given precomputed features
    let t_eval = {
        // best-of over passes, indexed parallel to feats
        let mut best = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            let mut a = 0.0;
            for x in &feats {
                a += black_box(model.predict(black_box(x)));
            }
            black_box(a);
            let ns = t0.elapsed().as_nanos() as f64 / feats.len() as f64;
            if ns < best {
                best = ns;
            }
        }
        best
    };
    // (3) full net leaf = feat + eval (model.value)
    let t_net = bench(&states, iters, |s| model.value(s));
    // (4) the rollout it replaces
    let t_roll = bench(&states, iters, |s| {
        let mut rng = WyRand::new(0xDEAD_BEEF);
        greedy_rollout_value(s, &mut rng)
    });

    let tau = t_net / t_roll;
    println!("=== τ-decomposition  (model: {model_path} [{}]) ===", model.kind());
    println!("  states sampled        : {}", states.len());
    println!("  feature extraction    : {t_feat:8.1} ns/op");
    println!("  model eval (trees)    : {t_eval:8.1} ns/op");
    println!("  net leaf (feat+eval)  : {t_net:8.1} ns/op   (feat {:.0}% / eval {:.0}%)",
             100.0 * t_feat / (t_feat + t_eval), 100.0 * t_eval / (t_feat + t_eval));
    println!("  greedy rollout (base) : {t_roll:8.1} ns/op");
    println!();
    println!("  τ (net / rollout)     : {tau:.3}×");
    println!("  → if model-eval were FREE, τ = {:.3}× (feat-only tax)", t_feat / t_roll);
    println!("  → if feat were FREE,     τ = {:.3}× (eval-only tax)", t_eval / t_roll);
}

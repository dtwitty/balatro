//! Game-trace observability + blunder attribution.
//!
//! Plays `--num-seeds` seeded games with the production MCTS (exactly the
//! `play-many` move sequence, so traces describe the *real* bot) and emits one
//! JSONL record **per decision** plus one summary record **per game**. With
//! `--oracle-sims > 0`, every searched decision is also evaluated by a
//! high-budget reference search, yielding a per-decision **blunder** signal
//! (disagreement + Q-gap = how much win-rate the bot's move concedes vs. the
//! oracle's, in the oracle's own estimate).
//!
//! Consumed by `experiments/scripts/diag_report.py`, which attributes losses to
//! luck vs. misplay and localizes blunders by game phase and move type.
//!
//! Output is line-oriented JSON (one object per line). Decision records carry
//! `"rec":"decision"`; per-game summaries carry `"rec":"game"`. Nothing here
//! changes search behavior — it is pure instrumentation over the public API.

use balatro::game::{score_hand, BalatroMove, BalatroState, Outcome};
use balatro::hand_lut::min_winning_play_size;
use balatro::low_level::CardSet;
use balatro::mcts::{HopelessConfig, MonteCarloTreeSearch};
use clap::Parser;
use rand::RngCore;
use wyrand::WyRand;

#[derive(Parser, Debug)]
#[command(name = "balatro-trace-games")]
#[command(about = "Per-decision game traces + oracle blunder attribution (JSONL)", long_about = None)]
struct Args {
    #[arg(long)]
    target_score: u16,

    #[arg(long, default_value_t = 50)]
    num_seeds: u64,

    /// Seed of the first game; games use `[seed_start, seed_start+num_seeds)`.
    #[arg(long, default_value_t = 0)]
    seed_start: u64,

    /// Production search budget — the bot being diagnosed.
    #[arg(long, default_value_t = 200_000)]
    search_sims: usize,

    /// Reference (oracle) budget per decision. `0` disables blunder attribution.
    #[arg(long, default_value_t = 0)]
    oracle_sims: usize,

    #[arg(long, default_value_t = 8)]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4)]
    initial_hands: u8,

    #[arg(long, default_value_t = 3)]
    initial_discards: u8,

    #[arg(long, default_value_t = 0.5)]
    exploration_constant: f64,

    /// Override rayon thread count (applies to both production and oracle).
    #[arg(long)]
    threads: Option<usize>,
}

fn move_kind(m: &BalatroMove) -> &'static str {
    match m {
        BalatroMove::Play(_) => "play",
        BalatroMove::Discard(_) => "discard",
    }
}

fn move_size(m: &BalatroMove) -> usize {
    match m {
        BalatroMove::Play(h) | BalatroMove::Discard(h) => h.len(),
    }
}

/// One decision's instrumentation, buffered until the game ends so we can stamp
/// the eventual outcome onto every ply (lets the report join blunders→losses
/// without a second pass).
struct Decision {
    ply: usize,
    score: u16,
    score_needed: u16,
    hands_left: u8,
    discards_left: u8,
    hand_size: usize,
    deck_size: usize,
    min_win_size: u32,
    best_play_score: u16,
    can_win_now: bool,
    forced: &'static str, // "none" | "win" | "loss"
    mv_kind: &'static str,
    mv_size: usize,
    // search-derived (None when forced — root stats would be stale)
    chosen_q: Option<f64>,
    chosen_visits: Option<u32>,
    runner_q: Option<f64>,
    margin: Option<f64>,
    n_explored: Option<usize>,
    tree_nodes: Option<usize>,
    tree_hits: Option<u64>,
    pruned: Option<u64>,
    instant_wins: Option<u64>,
    instant_losses: Option<u64>,
    elapsed_ms: Option<f64>,
    // oracle (None unless oracle enabled and this decision was searched)
    oracle_kind: Option<&'static str>,
    oracle_size: Option<usize>,
    agree: Option<bool>,
    oq_chosen: Option<f64>,
    oq_oracle: Option<f64>,
    q_gap: Option<f64>,
}

fn fopt(x: Option<f64>) -> String {
    match x {
        Some(v) => format!("{:.5}", v),
        None => "null".to_string(),
    }
}
fn iopt<T: std::fmt::Display>(x: Option<T>) -> String {
    match x {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}
fn bopt(x: Option<bool>) -> String {
    match x {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn main() {
    let args = Args::parse();

    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .expect("rayon thread pool init");
    }

    for seed in args.seed_start..(args.seed_start + args.num_seeds) {
        let mut rng = WyRand::new(seed);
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

        // Production searcher reused across the game (matches play-many: one
        // MCTS instance per game). Oracle is separate.
        let mut prod = MonteCarloTreeSearch::with_options(
            args.exploration_constant,
            HopelessConfig::default(),
        );
        let mut oracle = MonteCarloTreeSearch::with_options(
            args.exploration_constant,
            HopelessConfig::default(),
        );

        let mut decisions: Vec<Decision> = Vec::new();
        let won;
        let mut ply = 0usize;

        loop {
            match state.outcome() {
                Outcome::Win => {
                    won = true;
                    break;
                }
                Outcome::Loss => {
                    won = false;
                    break;
                }
                Outcome::Undecided => {}
            }

            let score_needed = args.target_score.saturating_sub(state.score);
            let best_play_score = state.hand.hands().map(score_hand).max().unwrap_or(0);

            // Mirror play-many's rng usage exactly: draw the turn seed every
            // ply, then call best_move (which internally short-circuits forced
            // moves without touching rng). So this game === the play-many game.
            let turn_seed = rng.next_u64();
            let forced = if state.try_enumerate_best_move().is_some() {
                "win"
            } else if state.try_enumerate_definitive_loss().is_some() {
                "loss"
            } else {
                "none"
            };
            let chosen = prod.best_move(&state, args.search_sims, turn_seed);

            // Search-derived stats are valid only when a real search ran.
            let (chosen_q, chosen_visits, runner_q, margin, n_explored, tree_nodes, tree_hits, pruned, iw, il, elapsed_ms) =
                if forced == "none" {
                    let top = prod.top_moves(2);
                    let chosen_q = top.first().map(|t| t.1);
                    let chosen_visits = top.first().map(|t| t.2);
                    let runner_q = top.get(1).map(|t| t.1);
                    let margin = match (chosen_q, runner_q) {
                        (Some(a), Some(b)) => Some(a - b),
                        _ => None,
                    };
                    let s = prod.last_search_stats();
                    (
                        chosen_q,
                        chosen_visits,
                        runner_q,
                        margin,
                        Some(prod.top_moves(usize::MAX).len()),
                        Some(s.tree_nodes),
                        Some(s.tree_hits),
                        Some(s.pruned_moves),
                        Some(s.instant_wins),
                        Some(s.instant_losses),
                        Some(s.elapsed.as_secs_f64() * 1000.0),
                    )
                } else {
                    (None, None, None, None, None, None, None, None, None, None, None)
                };

            // Oracle blunder check (searched decisions only).
            let (oracle_kind, oracle_size, agree, oq_chosen, oq_oracle, q_gap) =
                if forced == "none" && args.oracle_sims > 0 {
                    let omv = oracle.best_move(&state, args.oracle_sims, turn_seed ^ 0x9E37_79B9_7F4A_7C15);
                    let oqo = oracle.estimated_value(&omv);
                    let oqc = oracle.estimated_value(&chosen);
                    let gap = match (oqo, oqc) {
                        (Some(a), Some(b)) => Some(a - b),
                        _ => None,
                    };
                    (
                        Some(move_kind(&omv)),
                        Some(move_size(&omv)),
                        Some(omv == chosen),
                        oqc,
                        oqo,
                        gap,
                    )
                } else {
                    (None, None, None, None, None, None)
                };

            decisions.push(Decision {
                ply,
                score: state.score,
                score_needed,
                hands_left: state.hands_left,
                discards_left: state.discards_left,
                hand_size: state.hand.len(),
                deck_size: state.deck.len(),
                min_win_size: min_winning_play_size(score_needed),
                best_play_score,
                can_win_now: best_play_score >= score_needed,
                forced,
                mv_kind: move_kind(&chosen),
                mv_size: move_size(&chosen),
                chosen_q,
                chosen_visits,
                runner_q,
                margin,
                n_explored,
                tree_nodes,
                tree_hits,
                pruned,
                instant_wins: iw,
                instant_losses: il,
                elapsed_ms,
                oracle_kind,
                oracle_size,
                agree,
                oq_chosen,
                oq_oracle,
                q_gap,
            });

            state = state.apply_move(chosen, &mut rng);
            ply += 1;
        }

        let final_score = state.score;
        let plies = decisions.len();
        for d in &decisions {
            println!(
                concat!(
                    "{{\"rec\":\"decision\",\"seed\":{},\"won\":{},\"ply\":{},",
                    "\"target\":{},\"score\":{},\"score_needed\":{},\"hands_left\":{},\"discards_left\":{},",
                    "\"plies_left\":{},\"hand_size\":{},\"deck_size\":{},\"min_win_size\":{},",
                    "\"best_play_score\":{},\"can_win_now\":{},\"forced\":\"{}\",",
                    "\"move_kind\":\"{}\",\"move_size\":{},",
                    "\"chosen_q\":{},\"chosen_visits\":{},\"runner_q\":{},\"margin\":{},\"n_explored\":{},",
                    "\"tree_nodes\":{},\"tree_hits\":{},\"pruned\":{},\"instant_wins\":{},\"instant_losses\":{},\"elapsed_ms\":{},",
                    "\"oracle_kind\":{},\"oracle_size\":{},\"agree\":{},\"oq_chosen\":{},\"oq_oracle\":{},\"q_gap\":{}}}"
                ),
                seed,
                won,
                d.ply,
                args.target_score,
                d.score,
                d.score_needed,
                d.hands_left,
                d.discards_left,
                d.hands_left as u16 + d.discards_left as u16,
                d.hand_size,
                d.deck_size,
                d.min_win_size,
                d.best_play_score,
                d.can_win_now,
                d.forced,
                d.mv_kind,
                d.mv_size,
                fopt(d.chosen_q),
                iopt(d.chosen_visits),
                fopt(d.runner_q),
                fopt(d.margin),
                iopt(d.n_explored),
                iopt(d.tree_nodes),
                iopt(d.tree_hits),
                iopt(d.pruned),
                iopt(d.instant_wins),
                iopt(d.instant_losses),
                fopt(d.elapsed_ms),
                match d.oracle_kind { Some(k) => format!("\"{}\"", k), None => "null".to_string() },
                iopt(d.oracle_size),
                bopt(d.agree),
                fopt(d.oq_chosen),
                fopt(d.oq_oracle),
                fopt(d.q_gap),
            );
        }
        println!(
            "{{\"rec\":\"game\",\"seed\":{},\"target\":{},\"won\":{},\"plies\":{},\"final_score\":{}}}",
            seed, args.target_score, won, plies, final_score
        );
        eprintln!("seed {} {} ({} plies, score {})", seed, if won { "WIN " } else { "LOSS" }, plies, final_score);
    }
}

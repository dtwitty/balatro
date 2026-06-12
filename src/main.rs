use balatro::cli::{ExecConfig, GameShape, SearchConfig};
use balatro::fmt;
use balatro::game::{self, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts;
use balatro::played_hand::HandType;
use clap::Parser;
use itertools::Itertools;
use rand::RngCore;
use std::time::Duration;
use wyrand::WyRand;

/// Space-joined card string, e.g. "2♠ 2♥ 6♥".
fn cards_str(set: CardSet) -> String {
    set.iter().map(|c| c.to_string()).join(" ")
}

#[derive(Parser, Debug)]
#[command(name = "balatro")]
#[command(about = "Monte Carlo Tree Search AI for Balatro", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 1000, help = "Target score to win")]
    target_score: u16,

    #[command(flatten)]
    shape: GameShape,

    #[arg(long, conflicts_with = "max_thinking_time", help = "Number of MCTS simulations per move")]
    num_simulations: Option<usize>,

    #[arg(long, conflicts_with = "num_simulations", help = "Max thinking time in seconds per move")]
    max_thinking_time: Option<f64>,

    #[command(flatten)]
    search: SearchConfig,

    #[arg(long, help = "Random seed for reproducibility")]
    seed: Option<u64>,

    #[arg(long, default_value_t = false, help = "Enable verbose MCTS logging")]
    verbose: bool,

    #[arg(long, help = "Show top N moves with win rates")]
    top_moves: Option<usize>,

    #[arg(long, default_value_t = 1000, help = "Sampled play-outs per move to project the typical line (0 = off)")]
    line_samples: usize,

    #[command(flatten)]
    exec: ExecConfig,

    #[arg(long, default_value_t = false, help = "Use single-threaded search (for profiling)")]
    single_threaded: bool,
}

fn main() {
    let args = Args::parse();

    if args.num_simulations.is_none() && args.max_thinking_time.is_none() {
        eprintln!("Error: Must specify either --num-simulations or --max-thinking-time");
        std::process::exit(1);
    }

    // Input validation
    if args.target_score == 0 {
        eprintln!("Error: --target-score must be > 0");
        std::process::exit(1);
    }
    if let Err(e) = args.shape.validate() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
    if let Err(e) = args.search.validate() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }

    args.exec.install();

    let seed = args.seed.unwrap_or_else(|| rand::rng().next_u64());
    let mut rng = WyRand::new(seed);
    
    println!("Configuration:");
    println!("  Target score: {}", args.target_score);
    println!("  Initial hand size: {}", args.shape.initial_hand_size);
    println!("  Initial hands: {}", args.shape.initial_hands);
    println!("  Initial discards: {}", args.shape.initial_discards);
    println!("  Exploration constant: {}", args.search.exploration_constant);
    if let Some(sims) = args.num_simulations {
        println!("  MCTS simulations: {}", fmt::commas(sims as u64));
    }
    if let Some(time) = args.max_thinking_time {
        println!("  Max thinking time: {:.2}s", time);
    }
    println!("  Hopeless pruning: threshold={}, confidence={}, min_visits={}",
        args.search.hopeless_threshold, args.search.hopeless_confidence, args.search.hopeless_min_visits);
    println!("  Threads: {}", if args.single_threaded {
        "1 (single-threaded mode)".to_string()
    } else {
        args.exec.num_threads.map_or_else(
            || format!("{} (auto)", rayon::current_num_threads()),
            |n| n.to_string()
        )
    });
    println!("  Random seed: {}\n", seed);

    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(args.shape.initial_hand_size as usize, &mut rng).unwrap();

    let mut state = BalatroState::new(
        args.target_score,
        0,
        args.shape.initial_discards,
        args.shape.initial_hands,
        hand,
        deck,
    );

    loop {
        use Outcome::*;
        println!("\n{}", "─".repeat(60));
        println!(
            "  Score {}  (target {})      Hands left: {}      Discards left: {}",
            fmt::commas(state.score as u64),
            fmt::commas(state.target_score as u64),
            state.hands_left,
            state.discards_left,
        );
        match state.outcome() {
            Win => {
                println!(
                    "\n  ★ You win!   Final score {}  (target {})",
                    fmt::commas(state.score as u64),
                    fmt::commas(state.target_score as u64),
                );
                return;
            }
            Loss => {
                println!(
                    "\n  ✗ You lose.   Final score {}  (target {})",
                    fmt::commas(state.score as u64),
                    fmt::commas(state.target_score as u64),
                );
                break;
            }
            Undecided => {}
        }

        println!("  Hand:  {}", state.hand.iter().map(|c| c.to_string()).join("  "));
        let mut mcts = mcts::MonteCarloTreeSearch::with_options(
            args.search.exploration_constant,
            args.search.hopeless_config(),
        );
        mcts.set_verbose(args.verbose);
        mcts.set_single_threaded(args.single_threaded);
        // Project lines for the moves we'll display (top-N if requested, else
        // just the chosen move).
        let line_top = args.top_moves.unwrap_or(1).max(1);
        if args.line_samples > 0 {
            mcts.set_line_samples(args.line_samples, line_top);
        }
        // Draw a per-turn seed from the CLI-seeded RNG so MCTS is fully
        // reproducible whenever --seed is set. Each turn consumes one u64
        // from `rng`, alongside the u64s consumed by deck draws in
        // apply_move.
        let turn_seed = rng.next_u64();
        let best_move = if let Some(num_sims) = args.num_simulations {
            mcts.best_move(&state, num_sims, turn_seed)
        } else if let Some(time_secs) = args.max_thinking_time {
            mcts.best_move_timed(&state, Duration::from_secs_f64(time_secs), turn_seed)
        } else {
            unreachable!()
        };

        // Display top moves if requested
        if let Some(n) = args.top_moves {
            println!("\nTop {} moves:", n);
            let top = mcts.top_moves(n);
            if top.is_empty() {
                // Search was skipped because a single play already wins (028
                // instant-win / definitive-loss path), so there are no visit
                // stats. Enumerate the guaranteed-winning plays by score so the
                // decisive last move isn't shown as an empty list.
                let needed = state.target_score.saturating_sub(state.score);
                let mut winners: Vec<game::BalatroMove> = state
                    .legal_moves()
                    .filter(|mv| matches!(mv, game::BalatroMove::Play(h) if game::score_hand(*h) >= needed))
                    .collect();
                winners.sort_by_key(|mv| match mv {
                    game::BalatroMove::Play(h) => std::cmp::Reverse(game::score_hand(*h)),
                    _ => std::cmp::Reverse(0),
                });
                winners.truncate(n);
                if winners.is_empty() {
                    println!("  (no winning move — this hand is a definitive loss)");
                }
                for (i, mv) in winners.iter().enumerate() {
                    if let game::BalatroMove::Play(h) = mv {
                        println!(
                            "  {:>2}. Play     {:<22}  {} for {} pts (guaranteed win)",
                            i + 1,
                            cards_str(*h),
                            fmt::describe_hand(*h),
                            fmt::commas(game::score_hand(*h) as u64),
                        );
                    }
                }
            }
            for (i, (mv, win_rate, visits)) in top.iter().enumerate() {
                let (label, cards) = match mv {
                    game::BalatroMove::Play(h) => ("Play", cards_str(*h)),
                    game::BalatroMove::Discard(h) => ("Discard", cards_str(*h)),
                };
                println!(
                    "  {:>2}. {:<8} {:<22}  win {:>5.1}%   visits {}",
                    i + 1,
                    label,
                    cards,
                    win_rate * 100.0,
                    fmt::commas(*visits as u64),
                );
                if let Some(ls) = mcts.line_stats(mv) {
                    for l in ls.summary_lines(mv, state.hands_left) {
                        println!("      {l}");
                    }
                }
            }
            println!();
        }

        // Projected line for the move the AI actually chose.
        if args.top_moves.is_none() {
            if let Some(ls) = mcts.line_stats(&best_move) {
                println!("  Projected line:");
                for l in ls.summary_lines(&best_move, state.hands_left) {
                    println!("    {l}");
                }
            }
        }

        use game::BalatroMove::*;

        match &best_move {
            Play(hand) => {
                let ht = HandType::classify_hand(*hand);
                let hand_score = game::score_hand(*hand);
                let base_chips = ht.base_chips();
                let mult = ht.base_mult();
                // Derive the card-chip bonus from the actual scoring cards
                // instead of dividing the (possibly saturated) final score by
                // mult. This keeps the display honest if hand scoring ever
                // saturates u16.
                let scoring = ht.matching_cards(*hand).unwrap_or(*hand);
                let bonus: u32 = scoring.iter().map(|c| c.value()).sum();
                println!(
                    "\n  ▶ Play {} — {} for {} points  ({} + {}) × {}",
                    cards_str(*hand),
                    fmt::describe_hand(*hand),
                    fmt::commas(hand_score as u64),
                    base_chips,
                    bonus,
                    mult,
                );
                state = state.apply_move(best_move, &mut rng);
            }

            Discard(hand) => {
                println!("\n  ▶ Discard {} ({} cards)", cards_str(*hand), hand.len());
                state = state.apply_move(best_move, &mut rng);
            }
        }
    }
}

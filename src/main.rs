use crate::game::{BalatroState, Outcome};
use crate::low_level::CardSet;
use crate::played_hand::HandType;
use clap::Parser;
use itertools::Itertools;
use rand::RngCore;
use std::time::Duration;
use wyrand::WyRand;

mod card;
mod game;
pub mod hand_lut;
mod hand_types;
mod low_level;
mod mcts;
mod played_hand;

#[derive(Parser, Debug)]
#[command(name = "balatro")]
#[command(about = "Monte Carlo Tree Search AI for Balatro", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 1000, help = "Target score to win")]
    target_score: u16,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,

    #[arg(long, conflicts_with = "max_thinking_time", help = "Number of MCTS simulations per move")]
    num_simulations: Option<usize>,

    #[arg(long, conflicts_with = "num_simulations", help = "Max thinking time in seconds per move")]
    max_thinking_time: Option<f64>,

    #[arg(long, default_value_t = 1.41, help = "MCTS exploration constant (must be > 0)")]
    exploration_constant: f64,

    #[arg(long, help = "Random seed for reproducibility")]
    seed: Option<u64>,

    #[arg(long, default_value_t = false, help = "Enable verbose MCTS logging")]
    verbose: bool,

    #[arg(long, help = "Show top N moves with win rates")]
    top_moves: Option<usize>,

    #[arg(long, default_value_t = 0.01, help = "Hopeless pruning threshold (0 to disable)")]
    hopeless_threshold: f64,

    #[arg(long, default_value_t = 0.95, help = "Confidence level for hopeless pruning (0.90, 0.95, 0.99)")]
    hopeless_confidence: f64,

    #[arg(long, default_value_t = 10, help = "Minimum visits before considering a branch hopeless")]
    hopeless_min_visits: u32,

    #[arg(long, help = "Number of threads to use (default: all available)")]
    num_threads: Option<usize>,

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
    if args.initial_hand_size == 0 || args.initial_hand_size > 52 {
        eprintln!("Error: --initial-hand-size must be between 1 and 52");
        std::process::exit(1);
    }
    if args.initial_hands == 0 {
        eprintln!("Error: --initial-hands must be > 0");
        std::process::exit(1);
    }
    if args.exploration_constant <= 0.0 {
        eprintln!("Error: --exploration-constant must be > 0");
        std::process::exit(1);
    }
    if args.hopeless_threshold < 0.0 || args.hopeless_threshold > 1.0 {
        eprintln!("Error: --hopeless-threshold must be between 0 and 1");
        std::process::exit(1);
    }
    if args.hopeless_confidence < 0.5 || args.hopeless_confidence >= 1.0 {
        eprintln!("Error: --hopeless-confidence must be between 0.5 and 1.0 (exclusive)");
        std::process::exit(1);
    }

    // Configure thread pool if specified
    if let Some(num_threads) = args.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build_global()
            .expect("Failed to configure thread pool");
    }

    let seed = args.seed.unwrap_or_else(|| rand::rng().next_u64());
    let mut rng = WyRand::new(seed);
    
    println!("Configuration:");
    println!("  Target score: {}", args.target_score);
    println!("  Initial hand size: {}", args.initial_hand_size);
    println!("  Initial hands: {}", args.initial_hands);
    println!("  Initial discards: {}", args.initial_discards);
    println!("  Exploration constant: {}", args.exploration_constant);
    if let Some(sims) = args.num_simulations {
        println!("  MCTS simulations: {}", sims);
    }
    if let Some(time) = args.max_thinking_time {
        println!("  Max thinking time: {:.2}s", time);
    }
    println!("  Hopeless pruning: threshold={}, confidence={}, min_visits={}",
        args.hopeless_threshold, args.hopeless_confidence, args.hopeless_min_visits);
    println!("  Threads: {}", if args.single_threaded {
        "1 (single-threaded mode)".to_string()
    } else {
        args.num_threads.map_or_else(
            || format!("{} (auto)", rayon::current_num_threads()),
            |n| n.to_string()
        )
    });
    println!("  Random seed: {}\n", seed);

    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(args.initial_hand_size as usize, &mut rng).unwrap();

    let mut state = BalatroState::new(
        args.target_score,
        0,
        args.initial_discards,
        args.initial_hands,
        hand,
        deck,
    );

    loop {
        use Outcome::*;
        println!(
            "\nTarget: {}, Score: {}, hands left: {}, discards left: {}",
            state.target_score, state.score, state.hands_left, state.discards_left
        );
        match state.outcome() {
            Win => {
                println!("You win!");
                return;
            }
            Loss => {
                println!("You lose!");
                break;
            }
            Undecided => {}
        }

        println!("Current hand: {}", state.hand.iter().join(", "));
        let hopeless_config = mcts::HopelessConfig::new(
            args.hopeless_threshold,
            args.hopeless_confidence,
            args.hopeless_min_visits,
        );
        let mut mcts = mcts::MonteCarloTreeSearch::with_options(
            args.exploration_constant,
            hopeless_config,
        );
        mcts.set_verbose(args.verbose);
        mcts.set_single_threaded(args.single_threaded);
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
            for (i, (mv, win_rate, visits)) in mcts.top_moves(n).iter().enumerate() {
                let mv_str = match mv {
                    game::BalatroMove::Play(hand) => format!("Play: {}", hand.iter().join(", ")),
                    game::BalatroMove::Discard(hand) => format!("Discard: {}", hand.iter().join(", ")),
                };
                println!("  {}. {:50} win_rate={:.1}% visits={}", i + 1, mv_str, win_rate * 100.0, visits);
            }
            println!();
        }

        use game::BalatroMove::*;

        match &best_move {
            Play(hand) => {
                println!("AI chooses to play hand: {}", hand.iter().join(", "));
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
                    "This is a {:?} worth {} points: ({} + {}) * {} ",
                    ht, hand_score, base_chips, bonus, mult
                );
                state = state.apply_move(best_move, &mut rng);
            }

            Discard(hand) => {
                println!("AI chooses to discard hand: {}", hand.iter().join(", "));
                state = state.apply_move(best_move, &mut rng);
            }
        }
    }
}

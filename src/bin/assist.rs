//! Interactive Balatro player-assistant.
//!
//! You play a round of real Balatro on one screen and run this on another.
//! Tell it what cards you're dealt, it runs MCTS, shows the top-N moves with
//! win rates, then asks what move you actually played and what your hand
//! looks like after the draw. Loops until you win or lose.
//!
//! Unlike `main.rs` (which simulates a full round end-to-end with an internal
//! RNG-driven deck), this binary keeps the deck *implicit*: at any time the
//! tool knows which cards have been revealed (initial hand + every drawn
//! card), so `deck = full_52 - revealed`. The MCTS state is built fresh each
//! turn from `(score, hands_left, discards_left, hand_now, deck_now)`.
//!
//! Card shorthand: `AH KS TC 9D 5S`. Ranks `23456789TJQKA`, suits `SCHD`
//! (case-insensitive, commas optional). Move shorthand: a number `1`..`N`
//! picks from the displayed list, or `P <cards>` / `D <cards>` plays an
//! off-list move.

use balatro::card::{Card, Rank, Suit};
use balatro::game::{self, BalatroMove, BalatroState, Outcome};
use balatro::low_level::CardSet;
use balatro::mcts;
use balatro::played_hand::HandType;
use clap::Parser;
use itertools::Itertools;
use std::io::{self, BufRead, Write};
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "balatro-assist")]
#[command(about = "Interactive MCTS advisor for a real game of Balatro", long_about = None)]
struct Args {
    #[arg(long, help = "Target score for the round")]
    target_score: u16,

    #[arg(long, default_value_t = 8, help = "Hand size (cards held)")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial discards allowed")]
    initial_discards: u8,

    #[arg(long, default_value_t = 5.0, help = "Thinking time per move (seconds)")]
    thinking_time: f64,

    #[arg(long, default_value_t = 10, help = "Number of top moves to display")]
    top_n: usize,

    #[arg(long, default_value_t = 0.5, help = "MCTS exploration constant")]
    exploration_constant: f64,

    /// 056 D4: uniform-root PUCT + FPU=parent-Q at this c_puct (0 = off, the
    /// default). Helps only at LOW sim budgets (~+5pp at 20K t1200; neutral by
    /// 60K and at production time budgets where the root gets millions of
    /// visits). Off by default because production runs long; exposed for
    /// low-budget/fast modes. See experiments/056-policy-prior.md.
    #[arg(long, default_value_t = 0.0, help = "Uniform-root PUCT c_puct (0=off, low-budget only)")]
    uniform_root_cpuct: f64,

    #[arg(long, default_value_t = 0.01, help = "Hopeless pruning threshold (0 to disable)")]
    hopeless_threshold: f64,

    #[arg(long, default_value_t = 0.95, help = "Hopeless pruning confidence")]
    hopeless_confidence: f64,

    #[arg(long, default_value_t = 10, help = "Min visits before hopeless pruning")]
    hopeless_min_visits: u32,

    #[arg(long, help = "Override thread count (default: all cores)")]
    num_threads: Option<usize>,

    #[arg(long, default_value_t = false, help = "Single-threaded search")]
    single_threaded: bool,

    #[arg(long, default_value_t = false, help = "Verbose MCTS logging")]
    verbose: bool,

    #[arg(long, help = "Random seed for MCTS workers (default: 0)")]
    seed: Option<u64>,
}

fn parse_rank(c: char) -> Option<Rank> {
    use Rank::*;
    match c.to_ascii_uppercase() {
        '2' => Some(Two),
        '3' => Some(Three),
        '4' => Some(Four),
        '5' => Some(Five),
        '6' => Some(Six),
        '7' => Some(Seven),
        '8' => Some(Eight),
        '9' => Some(Nine),
        'T' => Some(Ten),
        'J' => Some(Jack),
        'Q' => Some(Queen),
        'K' => Some(King),
        'A' => Some(Ace),
        _ => None,
    }
}

fn parse_suit(c: char) -> Option<Suit> {
    use Suit::*;
    match c.to_ascii_uppercase() {
        'S' => Some(Spades),
        'C' => Some(Clubs),
        'H' => Some(Hearts),
        'D' => Some(Diamonds),
        _ => None,
    }
}

fn parse_card(tok: &str) -> Result<Card, String> {
    // Accept "TS" (preferred shorthand) and "10S" (Balatro's own UI prints "10").
    let (rank_char, suit_char) = match tok.len() {
        2 => {
            let mut it = tok.chars();
            (it.next().unwrap(), it.next().unwrap())
        }
        3 if tok.starts_with("10") => ('T', tok.chars().nth(2).unwrap()),
        _ => return Err(format!("'{tok}' is not a valid card token (use e.g. 'AH', 'TS', or '10S')")),
    };
    let rank = parse_rank(rank_char)
        .ok_or_else(|| format!("'{}' is not a valid rank in '{tok}'", rank_char))?;
    let suit = parse_suit(suit_char)
        .ok_or_else(|| format!("'{}' is not a valid suit in '{tok}'", suit_char))?;
    Ok(Card::new(suit, rank))
}

/// Parse a whitespace/comma-separated card list into a CardSet.
/// Errors on duplicate tokens.
fn parse_card_set(input: &str) -> Result<CardSet, String> {
    let mut set = CardSet::empty();
    let mut count = 0usize;
    for tok in input.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()) {
        let card = parse_card(tok)?;
        let next = set.insert(card);
        if next.len() == set.len() {
            return Err(format!("duplicate card '{tok}' in input"));
        }
        set = next;
        count += 1;
    }
    if count == 0 {
        return Err("no cards provided".to_string());
    }
    Ok(set)
}

fn format_cards(set: CardSet) -> String {
    set.iter().map(|c| c.to_string()).join(" ")
}

fn format_move(mv: &BalatroMove) -> String {
    match mv {
        BalatroMove::Play(h) => format!("Play    {}", format_cards(*h)),
        BalatroMove::Discard(h) => format!("Discard {}", format_cards(*h)),
    }
}

fn prompt(label: &str) -> io::Result<String> {
    print!("{label}");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().lock().read_line(&mut line)?;
    if n == 0 {
        // EOF
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF"));
    }
    Ok(line.trim().to_string())
}

/// Read a card set of exactly `expected` cards from the user, looping on bad
/// input. Returns Err on EOF or explicit quit.
fn prompt_card_set(label: &str, expected: usize) -> io::Result<CardSet> {
    loop {
        let line = prompt(label)?;
        if matches!(line.as_str(), "q" | "quit" | "exit") {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "user quit"));
        }
        match parse_card_set(&line) {
            Ok(set) if set.len() == expected => return Ok(set),
            Ok(set) => {
                eprintln!("  expected {expected} cards, got {}", set.len());
            }
            Err(e) => {
                eprintln!("  {e}");
            }
        }
    }
}

/// A move parsed from one line of input. `Indexed(i)` refers to the i-th
/// entry of the most recently displayed top-N list (1-based).
enum MoveInput {
    Indexed(usize),
    Explicit(BalatroMove),
    ReDisplay,
    Quit,
}

fn parse_move_input(line: &str) -> Result<MoveInput, String> {
    let line = line.trim();
    if line.is_empty() || line == "?" || line.eq_ignore_ascii_case("show") {
        return Ok(MoveInput::ReDisplay);
    }
    if matches!(line, "q" | "quit" | "exit") {
        return Ok(MoveInput::Quit);
    }
    if let Ok(n) = line.parse::<usize>() {
        if n == 0 {
            return Err("move index must be >= 1".to_string());
        }
        return Ok(MoveInput::Indexed(n));
    }
    let (kind, rest) = line
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("can't parse '{line}': expected an index, 'P <cards>', or 'D <cards>'"))?;
    let cards = parse_card_set(rest)?;
    match kind.to_ascii_lowercase().as_str() {
        "p" | "play" => Ok(MoveInput::Explicit(BalatroMove::Play(cards))),
        "d" | "discard" => Ok(MoveInput::Explicit(BalatroMove::Discard(cards))),
        other => Err(format!("unknown move kind '{other}' (use P or D)")),
    }
}

fn display_top_moves(top: &[(BalatroMove, f64, u32)]) {
    println!("\nTop {} moves:", top.len());
    for (i, (mv, rate, visits)) in top.iter().enumerate() {
        // visits==0 means the search was skipped and these are exhaustively
        // enumerated guaranteed-winning plays. Show the hand score instead of
        // the (uninformative) 100%/0 columns.
        if *visits == 0 {
            if let BalatroMove::Play(h) = mv {
                let ht = HandType::classify_hand(*h);
                println!(
                    "  {:>2}. {:50}  {:?} for {} pts (guaranteed win)",
                    i + 1,
                    format_move(mv),
                    ht,
                    game::score_hand(*h),
                );
                continue;
            }
        }
        println!(
            "  {:>2}. {:50}  win_rate={:5.1}%  visits={}",
            i + 1,
            format_move(mv),
            rate * 100.0,
            visits
        );
    }
    println!();
}

fn main() -> io::Result<()> {
    let args = Args::parse();

    if args.target_score == 0 {
        eprintln!("Error: --target-score must be > 0");
        std::process::exit(1);
    }
    if args.exploration_constant <= 0.0 {
        eprintln!("Error: --exploration-constant must be > 0");
        std::process::exit(1);
    }

    if let Some(t) = args.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .expect("rayon thread pool init");
    }

    println!("Balatro Assist — interactive MCTS advisor");
    println!("  Target: {}  |  Hands: {}  |  Discards: {}  |  Hand size: {}",
        args.target_score, args.initial_hands, args.initial_discards, args.initial_hand_size);
    println!("  Thinking time: {:.1}s  |  Top-N: {}  |  c={}",
        args.thinking_time, args.top_n, args.exploration_constant);
    println!("  Card shorthand: rank+suit, e.g. 'AH KS TC 9D 5S'");
    println!("  Move shorthand: '<n>' picks from the list, or 'P <cards>' / 'D <cards>'");
    println!("  Type 'show' to redisplay top moves, 'quit' to exit.\n");

    let starting_hand = match prompt_card_set(
        &format!("Initial hand ({} cards): ", args.initial_hand_size),
        args.initial_hand_size as usize,
    ) {
        Ok(h) => h,
        Err(e) if e.kind() == io::ErrorKind::Interrupted => return Ok(()),
        Err(e) => return Err(e),
    };

    // `revealed` = every card we've seen this round (in hand or in discard
    // pile after play/discard). The deck is `full_52 - revealed`.
    let mut revealed = starting_hand;
    let mut hand = starting_hand;
    let mut score: u16 = 0;
    let mut hands_left = args.initial_hands;
    let mut discards_left = args.initial_discards;

    let hopeless_config = mcts::HopelessConfig::new(
        args.hopeless_threshold,
        args.hopeless_confidence,
        args.hopeless_min_visits,
    );
    let seed = args.seed.unwrap_or(0);

    loop {
        let deck = CardSet::new_deck().remove_all(revealed);
        let state = BalatroState::new(
            args.target_score,
            score,
            discards_left,
            hands_left,
            hand,
            deck,
        );

        println!("--------------------------------------------------------");
        println!(
            "Score: {} / {}   Hands left: {}   Discards left: {}",
            state.score, state.target_score, state.hands_left, state.discards_left
        );
        println!("Hand ({} cards): {}", hand.len(), format_cards(hand));
        println!("Deck ({} cards unseen)", deck.len());

        match state.outcome() {
            Outcome::Win => {
                println!("\n*** You win! ***");
                return Ok(());
            }
            Outcome::Loss => {
                println!("\n*** You lose. ***");
                return Ok(());
            }
            Outcome::Undecided => {}
        }

        let mut mcts = mcts::MonteCarloTreeSearch::with_options(
            args.exploration_constant,
            hopeless_config.clone(),
        );
        mcts.set_verbose(args.verbose);
        mcts.set_single_threaded(args.single_threaded);
        if args.uniform_root_cpuct > 0.0 {
            mcts.set_uniform_root(Some(args.uniform_root_cpuct));
        }

        println!("\nThinking for {:.1}s...", args.thinking_time);
        let chosen = mcts.best_move_timed(
            &state,
            Duration::from_secs_f64(args.thinking_time),
            seed,
        );
        let stats = mcts.last_search_stats();
        if stats.total_simulations > 0 {
            println!(
                "  {} simulations  ({:.0} sims/sec)",
                stats.total_simulations,
                stats.simulations_per_second(),
            );
        } else {
            println!("  (instant win detected — search skipped)");
        }

        let top_raw = mcts.top_moves(args.top_n);
        let top: Vec<(BalatroMove, f64, u32)> = if top_raw.is_empty() {
            // Search was skipped by `state.try_enumerate_best_move()` because
            // a single play wins. MCTS's "any winner is fine" choice is wrong
            // for an advisor — we want the *best* winner (highest score, in
            // case the player wants headroom or just a prettier hand). Rank
            // all winning Plays by score descending.
            let _ = chosen; // its lower-scoring sibling may have been chosen
            let score_needed = state.target_score.saturating_sub(state.score);
            let mut winning: Vec<BalatroMove> = state
                .legal_moves()
                .filter(|mv| match mv {
                    BalatroMove::Play(h) => game::score_hand(*h) >= score_needed,
                    BalatroMove::Discard(_) => false,
                })
                .collect();
            winning.sort_by_key(|mv| match mv {
                BalatroMove::Play(h) => std::cmp::Reverse(game::score_hand(*h)),
                _ => unreachable!(),
            });
            winning.truncate(args.top_n);
            winning.into_iter().map(|mv| (mv, 1.0, 0)).collect()
        } else {
            top_raw
        };
        display_top_moves(&top);

        // Prompt for the move the human actually played.
        let played_move = loop {
            let line = match prompt("Your move? ") {
                Ok(s) => s,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(e) => return Err(e),
            };
            match parse_move_input(&line) {
                Ok(MoveInput::ReDisplay) => {
                    display_top_moves(&top);
                    continue;
                }
                Ok(MoveInput::Quit) => return Ok(()),
                Ok(MoveInput::Indexed(i)) => {
                    if i > top.len() {
                        eprintln!("  index {i} is out of range (1..={})", top.len());
                        continue;
                    }
                    break top[i - 1].0;
                }
                Ok(MoveInput::Explicit(mv)) => {
                    let cards = match &mv {
                        BalatroMove::Play(h) | BalatroMove::Discard(h) => *h,
                    };
                    if cards.remove_all(hand).len() != 0 {
                        eprintln!("  one or more of those cards isn't in your current hand");
                        continue;
                    }
                    if cards.len() < 1 || cards.len() > 5 {
                        eprintln!("  a hand must be 1-5 cards (got {})", cards.len());
                        continue;
                    }
                    if matches!(mv, BalatroMove::Discard(_)) && discards_left == 0 {
                        eprintln!("  no discards left");
                        continue;
                    }
                    break mv;
                }
                Err(e) => {
                    eprintln!("  {e}");
                }
            }
        };

        // Apply the move to score / counters / hand (deck handled by `revealed`).
        let played_cards = match played_move {
            BalatroMove::Play(h) => {
                let ht = HandType::classify_hand(h);
                let inc = game::score_hand(h);
                score = score.saturating_add(inc);
                hands_left = hands_left.saturating_sub(1);
                println!("  You played {:?} for {} points.", ht, inc);
                h
            }
            BalatroMove::Discard(h) => {
                discards_left = discards_left.saturating_sub(1);
                println!("  You discarded {} card(s).", h.len());
                h
            }
        };

        hand = hand.remove_all(played_cards);

        // If the round is now decided we don't need a new draw.
        let intermediate = BalatroState::new(
            args.target_score,
            score,
            discards_left,
            hands_left,
            hand,
            CardSet::new_deck().remove_all(revealed),
        );
        if !matches!(intermediate.outcome(), Outcome::Undecided) {
            // Top of the next loop iteration will print and exit.
            continue;
        }

        // How many cards should the next hand have? Up to `initial_hand_size`,
        // capped by what's still in the (implicit) deck.
        let unseen_in_deck = 52 - revealed.len();
        let want = (args.initial_hand_size as usize).saturating_sub(hand.len());
        let expected_draw = want.min(unseen_in_deck);
        let expected_total = hand.len() + expected_draw;

        let new_hand = loop {
            let label = format!(
                "Drew {} card(s). New hand ({} cards total): ",
                expected_draw, expected_total
            );
            let nh = match prompt_card_set(&label, expected_total) {
                Ok(s) => s,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => return Ok(()),
                Err(e) => return Err(e),
            };
            // Cards retained from before the draw must still be in `hand`.
            let retained = nh.remove_all(CardSet::new_deck().remove_all(hand));
            // ^ retained = nh ∩ hand. (Compute via set algebra on CardSet.)
            //   `full - hand` gives everything that ISN'T in hand;
            //   `nh.remove_all(full - hand)` leaves nh ∩ hand.
            if retained.len() != hand.len() {
                eprintln!(
                    "  new hand must include all {} retained cards ({})",
                    hand.len(),
                    format_cards(hand)
                );
                continue;
            }
            // Newly drawn = nh - hand. These must come from the unseen deck.
            let drawn = nh.remove_all(hand);
            let unseen = CardSet::new_deck().remove_all(revealed);
            if drawn.remove_all(unseen).len() != 0 {
                eprintln!(
                    "  drew a card that's already been seen this round; check your input"
                );
                continue;
            }
            break nh;
        };

        let drawn = new_hand.remove_all(hand);
        revealed = revealed.insert_all(drawn);
        hand = new_hand;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basic_card_list() {
        let set = parse_card_set("AH KS TC 9D 5S").unwrap();
        assert_eq!(set.len(), 5);
        assert!(set.iter().any(|c| matches!(c.rank(), Rank::Ace) && matches!(c.suit(), Suit::Hearts)));
        assert!(set.iter().any(|c| matches!(c.rank(), Rank::Ten) && matches!(c.suit(), Suit::Clubs)));
    }

    #[test]
    fn parses_case_insensitive_and_commas() {
        let a = parse_card_set("ah,ks,tc").unwrap();
        let b = parse_card_set("AH KS TC").unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_duplicates() {
        let err = parse_card_set("AH AH").unwrap_err();
        assert!(err.contains("duplicate"));
    }

    #[test]
    fn rejects_bad_tokens() {
        assert!(parse_card_set("ZZ").is_err());
        assert!(parse_card_set("A").is_err());
        assert!(parse_card_set("AHH").is_err());
    }

    #[test]
    fn accepts_10_long_form_for_ten() {
        let a = parse_card_set("TS").unwrap();
        let b = parse_card_set("10S").unwrap();
        assert_eq!(a, b);
        // mixed forms in one input
        let mixed = parse_card_set("10H TS 10C").unwrap();
        assert_eq!(mixed.len(), 3);
    }

    #[test]
    fn parses_indexed_move() {
        match parse_move_input("3").unwrap() {
            MoveInput::Indexed(3) => {}
            _ => panic!("expected Indexed(3)"),
        }
    }

    #[test]
    fn parses_play_and_discard() {
        match parse_move_input("P AH KS").unwrap() {
            MoveInput::Explicit(BalatroMove::Play(s)) => assert_eq!(s.len(), 2),
            _ => panic!(),
        }
        match parse_move_input("discard 2C 3H").unwrap() {
            MoveInput::Explicit(BalatroMove::Discard(s)) => assert_eq!(s.len(), 2),
            _ => panic!(),
        }
    }

    #[test]
    fn redisplay_and_quit_keywords() {
        assert!(matches!(parse_move_input("show").unwrap(), MoveInput::ReDisplay));
        assert!(matches!(parse_move_input("").unwrap(), MoveInput::ReDisplay));
        assert!(matches!(parse_move_input("quit").unwrap(), MoveInput::Quit));
    }
}

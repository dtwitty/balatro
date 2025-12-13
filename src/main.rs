use crate::game::BalatroState;
use crate::low_level::CardSet;
use crate::mcts::GameState;
use crate::played_hand::HandType;
use itertools::Itertools;
use rand::RngCore;
use wyrand::WyRand;

mod card;
mod game;
pub mod hand_lut;
mod low_level;
mod mcts;
mod played_hand;

fn main() {
    let mut rng = WyRand::new(rand::rng().next_u64());
    let deck = CardSet::new_deck();
    let (hand, deck) = deck.draw_multiple(8, &mut rng).unwrap();

    let mut state = BalatroState {
        target_score: 1000,
        score: 0,
        discards_left: 3,
        hands_left: 4,
        hand,
        deck,
    };

    loop {
        use mcts::Outcome::*;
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
        let mut mcts = mcts::MonteCarloTreeSearch::<game::Balatro>::new(1.4);
        let best_move = mcts.best_move(&state, 1 << 20);

        use game::BalatroMove::*;

        let print_prob = || {
            if let Some(value) = mcts.estimated_value(&state, &best_move) {
                println!(
                    "Estimated value after this move: {:.2}%",
                    value * 100.0
                );
            } else {
                println!("Unknown estimated value for playing this move");
            }
        };

        match &best_move {
            Play(hand) => {
                println!("AI chooses to play hand: {}", hand.iter().join(", "));
                let ht = HandType::classify_hand(*hand);
                let hand_score = game::score_hand(*hand);
                let base_chips = ht.base_chips() as u16;
                let mult = ht.base_mult() as u16;
                let bonus = hand_score / mult - base_chips;
                println!(
                    "This is a {:?} worth {} points: ({} + {}) * {} ",
                    ht, hand_score, base_chips, bonus, mult
                );
                print_prob();
                state = state.apply_move(best_move, &mut rng);
            }

            Discard(hand) => {
                println!("AI chooses to discard hand: {}", hand.iter().join(", "));
                print_prob();
                state = state.apply_move(best_move, &mut rng);
            }
        }
    }
}

use crate::game::BalatroState;
use crate::low_level::CardSet;
use crate::mcts::GameState;
use crate::mcts::Outcome::Undecided;
use crate::played_hand::HandType;
use burn::prelude::Backend;
use clap::Parser;
use itertools::Itertools;
use rand::RngCore;
use std::time::Duration;
use wyrand::WyRand;

mod card;
mod game;
pub mod hand_lut;
mod low_level;
mod played_hand;
mod rl;

#[derive(Parser, Debug)]
#[command(name = "balatro")]
#[command(about = "Monte Carlo Tree Search AI for Balatro", long_about = None)]
struct Args {
    #[arg(long, default_value_t = 300, help = "Target score to win")]
    target_score: u16,

    #[arg(long, default_value_t = 8, help = "Initial number of cards in hand")]
    initial_hand_size: u8,

    #[arg(long, default_value_t = 4, help = "Initial number of hands allowed")]
    initial_hands: u8,

    #[arg(long, default_value_t = 3, help = "Initial number of discards allowed")]
    initial_discards: u8,
}

type MyBackend = burn::backend::Autodiff<burn::backend::NdArray>;

fn main() {
    let args = Args::parse();

    let seed = rand::rng().next_u64();
    let mut rng = WyRand::new(seed);

    let model_config = rl::ModelConfig { hidden_size: 128 };
    let device = MyBackend::Device::default();
    let model = model_config.init::<MyBackend>(&device);

    let deck = CardSet::new_deck();
    let (hand, deck) = deck
        .draw_multiple(args.initial_hand_size as usize, &mut rng)
        .unwrap();

    let mut state = BalatroState {
        target_score: args.target_score,
        score: 0,
        discards_left: args.initial_discards,
        hands_left: args.initial_hands,
        hand,
        deck,
    };
}

fn play_game<B: Backend>(
    mut state: BalatroState,
    model: &rl::Model<B>,
    device: &B::Device,
    rng: &mut impl RngCore,
) -> f64 {
    loop {
        if state.outcome() != Undecided {
            return state.terminal_reward();
        }

        for m in state.legal_moves() {
            todo!()
        }

        let state = state.apply_move(best_action);
    }
}

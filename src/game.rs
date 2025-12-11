#![allow(dead_code)]

use crate::low_level::CardSet;
use crate::mcts::{Game, GameMove, GameState, Outcome};
use crate::played_hand::HandType;
use rand::RngCore;
use std::cell::RefCell;
use strum::IntoEnumIterator;
use wyrand::WyRand;

thread_local! {
    static THREAD_RNG: RefCell<WyRand> = RefCell::new(WyRand::new(rand::rng().next_u64()));
}

const TRIALS_PER_ACTION: usize = 10;

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct BalatroState {
    pub target_score: u32,
    pub score: u32,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand: CardSet,
    pub deck: CardSet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalatroMove {
    Play(CardSet),
    Discard(CardSet),
}

pub struct Balatro {}
impl Game for Balatro {
    type State = BalatroState;
    type Move = BalatroMove;
}

impl GameState<Balatro> for BalatroState {
    fn outcome(&self) -> Outcome {
        if self.score >= self.target_score {
            Outcome::Win
        } else if self.hands_left == 0 {
            Outcome::Loss
        } else {
            Outcome::Undecided
        }
    }

    fn legal_moves(&self) -> impl Iterator<Item = BalatroMove> + Clone {
        let discards_iter = if self.discards_left > 0 {
            Some(self.hand.hands().map(BalatroMove::Discard))
        } else {
            None
        };

        let plays_iter = self.hand.hands().map(BalatroMove::Play);
        discards_iter.into_iter().flatten().chain(plays_iter)
    }

    fn apply_move(&self, mv: BalatroMove) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score + score_hand(hand);
                let hands_left = self.hands_left - 1;
                let (new_cards, new_deck) = THREAD_RNG.with(|rng| {
                    self.deck
                        .draw_multiple(hand.len(), &mut *rng.borrow_mut())
                        .unwrap()
                });
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState {
                    target_score: self.target_score,
                    score,
                    discards_left: self.discards_left,
                    hands_left,
                    hand: new_hand,
                    deck: new_deck,
                }
            }

            Discard(hand) => {
                let discards_left = self.discards_left - 1;
                let (new_cards, new_deck) = THREAD_RNG.with(|rng| {
                    self.deck
                        .draw_multiple(hand.len(), &mut *rng.borrow_mut())
                        .unwrap()
                });
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState {
                    target_score: self.target_score,
                    score: self.score,
                    discards_left,
                    hands_left: self.hands_left,
                    hand: new_hand,
                    deck: new_deck,
                }
            }
        }
    }

    fn terminal_reward(&self) -> f64 {
        let score_ratio = self.score as f64 / self.target_score as f64;

        if score_ratio >= 1.0 {
            // Win: full reward
            1.0
        } else {
            // This is a loss.
            // It is always better to discard than lose with unused resources.
            if self.discards_left > 0 {
                // No reward if resources are left
                return 0.0;
            }

            // No resources left: reward proportional to score achieved
            score_ratio
        }
    }
}

pub fn score_hand(hand: CardSet) -> u32 {
    HandType::iter()
        .filter_map(|ht| {
            let cards = ht.matching_cards(hand)?;
            let mult = ht.base_mult();
            let mut chips = ht.base_chips();
            chips += cards.iter().map(|c| c.value()).sum::<u32>();
            Some(chips * mult)
        })
        .next()
        .unwrap()
}

impl GameMove<Balatro> for BalatroMove {}

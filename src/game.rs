#![allow(dead_code)]

use crate::low_level::CardSet;
use crate::mcts::{Game, GameMove, GameState, Outcome};
use crate::played_hand::HandType;
use strum::IntoEnumIterator;
use wyrand::WyRand;

const TRIALS_PER_ACTION: usize = 10;

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct BalatroState {
    pub target_score: u16,
    pub score: u16,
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
        let hands = self.hand.hands();
        hands.flat_map(|hand| {
            [
                Some(BalatroMove::Play(hand)),
                if self.discards_left > 0 {
                    Some(BalatroMove::Discard(hand))
                } else {
                    None
                },
            ]
            .into_iter()
            .flatten()
        })
    }

    fn apply_move(&self, mv: BalatroMove, rng: &mut WyRand) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score.saturating_add(score_hand(hand));
                let hands_left = self.hands_left - 1;
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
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
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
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
        let reward = score_ratio * score_ratio;

        if score_ratio >= 1.0 {
            // This will be at least 1.
            reward
        } else {
            // This is a loss.
            // It is always better to discard than lose with unused resources.
            if self.discards_left > 0 {
                // No reward if resources are left
                return 0.0;
            }

            // This will be less than 1.
            reward
        }
    }
}

pub fn score_hand(hand: CardSet) -> u16 {
    HandType::iter()
        .filter_map(|ht| {
            let cards = ht.matching_cards(hand)?;
            let mult = ht.base_mult() as u32;
            let chips = ht.base_chips() as u32 + cards.iter().map(|c| c.value()).sum::<u32>();
            Some((chips * mult).min(u16::MAX as u32) as u16)
        })
        .next()
        .unwrap()
}

impl GameMove<Balatro> for BalatroMove {}

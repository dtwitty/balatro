#![allow(dead_code)]

use crate::low_level::CardSet;
use crate::mcts::{Game, GameMove, GameState, Outcome};
use crate::hand_lut;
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

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct DownsampledState {
    pub target_score: u16,
    pub score_bucket: u8,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand_rank_histogram: [u8; 13],
    pub hand_suit_histogram: [u8; 4],
    pub deck_rank_histogram: [u8; 13],
    pub deck_suit_histogram: [u8; 4],
}

impl BalatroState {
    pub fn downsample(&self) -> DownsampledState {
        let score_ratio = self.score as f64 / self.target_score as f64;
        let score_bucket = ((score_ratio / 0.2).floor() * 5.0) as u8;
        
        DownsampledState {
            target_score: self.target_score,
            score_bucket,
            discards_left: self.discards_left,
            hands_left: self.hands_left,
            hand_rank_histogram: self.hand.rank_histogram(),
            hand_suit_histogram: self.hand.suit_histogram(),
            deck_rank_histogram: self.deck.rank_histogram(),
            deck_suit_histogram: self.deck.suit_histogram(),
        }
    }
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
    type TreeKey = DownsampledState;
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

    fn downsample(&self) -> DownsampledState {
        self.downsample()
    }

    fn try_enumerate_best_move(&self) -> Option<BalatroMove> {
        let moves: Vec<_> = self.legal_moves().collect();
        
        for mv in &moves {
            if let BalatroMove::Play(hand) = mv {
                if self.score.saturating_add(score_hand(*hand)) >= self.target_score {
                    return Some(*mv);
                }
            }
        }

        if self.hands_left == 1 && self.discards_left == 0 {
            moves.into_iter()
                .max_by_key(|mv| {
                    if let BalatroMove::Play(hand) = mv {
                        score_hand(*hand)
                    } else {
                        0
                    }
                })
        } else {
            None
        }
    }
}

pub fn score_hand(hand: CardSet) -> u16 {
    hand_lut::lookup_score(hand)
}

impl GameMove<Balatro> for BalatroMove {}

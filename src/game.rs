#![allow(dead_code)]

use crate::hand_lut::{self, HandType};
use crate::low_level::CardSet;
use wyrand::WyRand;

pub enum Outcome {
    Win,
    Loss,
    Undecided,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct BalatroState {
    pub target_score: u16,
    pub score: u16,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand: CardSet,
    pub deck: CardSet,
}

impl BalatroState {
    pub fn new(
        target_score: u16,
        score: u16,
        discards_left: u8,
        hands_left: u8,
        hand: CardSet,
        deck: CardSet,
    ) -> Self {
        Self {
            target_score,
            score,
            discards_left,
            hands_left,
            hand,
            deck,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalatroMove {
    Play(CardSet),
    Discard(CardSet),
}

impl BalatroState {
    pub fn outcome(&self) -> Outcome {
        if self.score >= self.target_score {
            Outcome::Win
        } else if self.hands_left == 0 {
            Outcome::Loss
        } else {
            Outcome::Undecided
        }
    }

    pub fn legal_moves(&self) -> impl Iterator<Item = BalatroMove> + Clone {
        let dominated_play = self.dominated_play();
        let dominated_discard = self.dominated_discard();
        let has_non_high_card = self.has_non_high_card_play();
        let hands = self.hand.hands();
        let discards_left = self.discards_left;
        hands.flat_map(move |hand| {
            let dominated_play = dominated_play;
            let dominated_discard = dominated_discard;
            [
                // Heuristic: if straight+ exists, only play that (dominated_play is Some)
                // Heuristic: never play high card if better options exist
                if dominated_play.is_none() || dominated_play == Some(hand) {
                    let hand_type = hand_lut::lookup_hand_type(hand);
                    // Allow high card only if there are no better plays available
                    if hand_type != HandType::HighCard || !has_non_high_card {
                        Some(BalatroMove::Play(hand))
                    } else {
                        None
                    }
                } else {
                    None
                },
                // Heuristic: never discard one card
                if discards_left > 0 && hand.len() > 1 {
                    if dominated_discard.is_none() || dominated_discard == Some(hand) {
                        Some(BalatroMove::Discard(hand))
                    } else {
                        None
                    }
                } else {
                    None
                },
            ]
            .into_iter()
            .flatten()
        })
    }

    /// Returns true if there's at least one non-high-card play available.
    fn has_non_high_card_play(&self) -> bool {
        self.hand.hands().any(|hand| {
            hand_lut::lookup_hand_type(hand) != HandType::HighCard
        })
    }

    /// Returns Some(hand) if there's a "straight or better" play that dominates.
    /// When this returns Some, only that hand should be considered for playing.
    fn dominated_play(&self) -> Option<CardSet> {
        let mut best_hand: Option<(CardSet, u16)> = None;
        
        for hand in self.hand.hands() {
            let hand_type = hand_lut::lookup_hand_type(hand);
            // Straight or better (Straight=4, Flush=5, FullHouse=6, FourOfAKind=7, StraightFlush=8)
            if hand_type >= HandType::Straight {
                let score = score_hand(hand);
                if best_hand.map_or(true, |(_, best_score)| score > best_score) {
                    best_hand = Some((hand, score));
                }
            }
        }
        
        best_hand.map(|(hand, _)| hand)
    }

    /// Returns Some(hand) if there's a dominated discard.
    /// Currently returns None (no discard domination logic yet).
    fn dominated_discard(&self) -> Option<CardSet> {
        None
    }

    pub fn apply_move(&self, mv: BalatroMove, rng: &mut WyRand) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score.saturating_add(score_hand(hand));
                let hands_left = self.hands_left - 1;
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState::new(
                    self.target_score,
                    score,
                    self.discards_left,
                    hands_left,
                    new_hand,
                    new_deck,
                )
            }

            Discard(hand) => {
                let discards_left = self.discards_left - 1;
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState::new(
                    self.target_score,
                    self.score,
                    discards_left,
                    self.hands_left,
                    new_hand,
                    new_deck,
                )
            }
        }
    }

    pub fn terminal_reward(&self) -> f64 {
        if self.score >= self.target_score {
            1.0
        } else {
            0.0
        }
    }

    pub fn try_enumerate_best_move(&self) -> Option<BalatroMove> {
        let score_needed = self.target_score.saturating_sub(self.score);

        // If any hand wins immediately, play it (prefer lowest score to save cards)
        let mut winning_hand: Option<(CardSet, u16)> = None;
        for hand in self.hand.hands() {
            let score = score_hand(hand);
            if score >= score_needed {
                if winning_hand.map_or(true, |(_, best)| score < best) {
                    winning_hand = Some((hand, score));
                }
            }
        }
        if let Some((hand, _)) = winning_hand {
            return Some(BalatroMove::Play(hand));
        }

        // Heuristic: if straight or better exists, just play the best one
        if let Some(hand) = self.dominated_play() {
            return Some(BalatroMove::Play(hand));
        }

        None
    }
}

pub fn score_hand(hand: CardSet) -> u16 {
    hand_lut::lookup_score(hand)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};

    fn cs(v: &[(crate::card::Suit, crate::card::Rank)]) -> CardSet {
        let mut s = CardSet::empty();
        for &(su, ra) in v {
            s = s.insert(Card::new(su, ra));
        }
        s
    }

    #[test]
    fn test_score_high_card_single() {
        let hand = cs(&[(Spades, Two)]);
        let score = score_hand(hand);
        assert_eq!(score, 7);
    }

    #[test]
    fn test_score_high_card_ace() {
        let hand = cs(&[(Hearts, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 16);
    }

    #[test]
    fn test_score_high_card_multiple() {
        let hand = cs(&[(Spades, Two), (Hearts, Five), (Diamonds, Nine)]);
        let score = score_hand(hand);
        assert_eq!(score, 14);
    }

    #[test]
    fn test_score_high_card_king() {
        let hand = cs(&[(Diamonds, King)]);
        let score = score_hand(hand);
        assert_eq!(score, 15);
    }

    #[test]
    fn test_score_high_card_five_cards() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Four),
            (Clubs, Six),
            (Diamonds, Eight),
            (Spades, Jack),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 15);
    }

    #[test]
    fn test_score_pair_twos() {
        let hand = cs(&[(Spades, Two), (Hearts, Two)]);
        let score = score_hand(hand);
        assert_eq!(score, 28);
    }

    #[test]
    fn test_score_pair_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 64);
    }

    #[test]
    fn test_score_pair_with_kicker() {
        let hand = cs(&[(Spades, Five), (Hearts, Five), (Diamonds, Nine)]);
        let score = score_hand(hand);
        assert_eq!(score, 40);
    }

    #[test]
    fn test_score_pair_kings() {
        let hand = cs(&[(Clubs, King), (Diamonds, King)]);
        let score = score_hand(hand);
        assert_eq!(score, 60);
    }

    #[test]
    fn test_score_two_pair_small() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Clubs, Three),
            (Diamonds, Three),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 60);
    }

    #[test]
    fn test_score_two_pair_with_kicker() {
        let hand = cs(&[
            (Spades, Four),
            (Hearts, Four),
            (Clubs, Seven),
            (Diamonds, Seven),
            (Spades, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 84);
    }

    #[test]
    fn test_score_two_pair_high() {
        let hand = cs(&[
            (Spades, Queen),
            (Hearts, Queen),
            (Clubs, King),
            (Diamonds, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 120);
    }

    #[test]
    fn test_score_three_of_kind_threes() {
        let hand = cs(&[(Spades, Three), (Hearts, Three), (Clubs, Three)]);
        let score = score_hand(hand);
        assert_eq!(score, 117);
    }

    #[test]
    fn test_score_three_of_kind_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace), (Clubs, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 189);
    }

    #[test]
    fn test_score_three_of_kind_with_kickers() {
        let hand = cs(&[
            (Spades, Six),
            (Hearts, Six),
            (Clubs, Six),
            (Diamonds, Two),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 144);
    }

    #[test]
    fn test_score_straight_low() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Three),
            (Clubs, Four),
            (Diamonds, Five),
            (Spades, Six),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 200);
    }

    #[test]
    fn test_score_straight_mixed_suits() {
        let hand = cs(&[
            (Spades, Five),
            (Clubs, Six),
            (Hearts, Seven),
            (Spades, Eight),
            (Diamonds, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 260);
    }

    #[test]
    fn test_score_straight_high() {
        let hand = cs(&[
            (Clubs, Ten),
            (Spades, Jack),
            (Hearts, Queen),
            (Clubs, King),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 324);
    }

    #[test]
    fn test_score_flush_low_cards() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Five),
            (Hearts, Seven),
            (Hearts, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 244);
    }

    #[test]
    fn test_score_flush_high_cards() {
        let hand = cs(&[
            (Spades, Nine),
            (Spades, Ten),
            (Spades, Jack),
            (Spades, Queen),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1192);
    }

    #[test]
    fn test_score_flush_with_ace() {
        let hand = cs(&[
            (Diamonds, Two),
            (Diamonds, Five),
            (Diamonds, Nine),
            (Diamonds, Jack),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 288);
    }

    #[test]
    fn test_score_full_house_threes_over_twos() {
        let hand = cs(&[
            (Spades, Three),
            (Hearts, Three),
            (Clubs, Three),
            (Diamonds, Two),
            (Spades, Two),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 212);
    }

    #[test]
    fn test_score_full_house_aces_over_kings() {
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Ace),
            (Diamonds, King),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 372);
    }

    #[test]
    fn test_score_full_house_sixes_over_sevens() {
        let hand = cs(&[
            (Spades, Six),
            (Hearts, Six),
            (Clubs, Six),
            (Spades, Seven),
            (Hearts, Seven),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 288);
    }

    #[test]
    fn test_score_four_of_kind_fours() {
        let hand = cs(&[
            (Spades, Four),
            (Hearts, Four),
            (Clubs, Four),
            (Diamonds, Four),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 532);
    }

    #[test]
    fn test_score_four_of_kind_fives_with_kicker() {
        let hand = cs(&[
            (Spades, Five),
            (Hearts, Five),
            (Clubs, Five),
            (Diamonds, Five),
            (Spades, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 560);
    }

    #[test]
    fn test_score_four_of_kind_jacks() {
        let hand = cs(&[
            (Spades, Jack),
            (Hearts, Jack),
            (Clubs, Jack),
            (Diamonds, Jack),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 700);
    }

    #[test]
    fn test_score_four_of_kind_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace), (Clubs, Ace), (Diamonds, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 728);
    }

    #[test]
    fn test_score_straight_flush_low() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Four),
            (Hearts, Five),
            (Hearts, Six),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 960);
    }

    #[test]
    fn test_score_straight_flush_mid() {
        let hand = cs(&[
            (Spades, Five),
            (Spades, Six),
            (Spades, Seven),
            (Spades, Eight),
            (Spades, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1080);
    }

    #[test]
    fn test_score_straight_flush_high() {
        let hand = cs(&[
            (Diamonds, Ten),
            (Diamonds, Jack),
            (Diamonds, Queen),
            (Diamonds, King),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1208);
    }

    #[test]
    fn test_score_empty_hand() {
        let hand = CardSet::empty();
        let score = score_hand(hand);
        assert_eq!(score, 0);
    }

    #[test]
    fn test_score_wheel_straight() {
        // A-2-3-4-5 wheel straight (Ace plays low)
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Two),
            (Clubs, Three),
            (Diamonds, Four),
            (Spades, Five),
        ]);
        let score = score_hand(hand);
        // Straight: base 30 chips, mult 4
        // Cards: A(11) + 2 + 3 + 4 + 5 = 25
        // Total: (30 + 25) * 4 = 220
        assert_eq!(score, 220);
    }

    #[test]
    fn test_score_wheel_straight_flush() {
        // A-2-3-4-5 wheel straight flush
        let hand = cs(&[
            (Hearts, Ace),
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Four),
            (Hearts, Five),
        ]);
        let score = score_hand(hand);
        // Straight flush: base 100 chips, mult 8
        // Cards: A(11) + 2 + 3 + 4 + 5 = 25
        // Total: (100 + 25) * 8 = 1000
        assert_eq!(score, 1000);
    }
}

#![allow(dead_code)]

use crate::hand_lut::{self, HandType};
use crate::low_level::CardSet;
use wyrand::WyRand;

pub enum Outcome {
    Win,
    Loss,
    Undecided,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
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

/// Result of single-pass hand analysis
#[derive(Clone, Copy)]
struct PlayAnalysis {
    dominated_play: Option<CardSet>,
    has_non_high_card: bool,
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
        let dominated_discard = self.dominated_discard();
        let analysis = self.analyze_plays();
        let hands = self.hand.hands();
        let discards_left = self.discards_left;
        hands.flat_map(move |hand| {
            let dominated_play = analysis.dominated_play;
            let has_non_high_card = analysis.has_non_high_card;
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

    /// Analyzes all possible plays in a single pass to find:
    /// - dominated_play: best straight-or-better hand (if any)
    /// - has_non_high_card: whether any non-high-card play exists
    fn analyze_plays(&self) -> PlayAnalysis {
        let mut best_straight_plus: Option<(CardSet, u16, HandType)> = None;
        let mut has_non_high_card = false;
        
        for hand in self.hand.hands() {
            let hand_type = hand_lut::lookup_hand_type(hand);
            
            // Track if any non-high-card exists
            if hand_type != HandType::HighCard {
                has_non_high_card = true;
            }
            
            // Track best straight-or-better
            if hand_type >= HandType::Straight {
                let score = score_hand(hand);
                if best_straight_plus.map_or(true, |(_, best_score, _)| score > best_score) {
                    best_straight_plus = Some((hand, score, hand_type));
                    
                    // Early exit: straight flush can't be beaten, stop searching
                    if hand_type == HandType::StraightFlush {
                        break;
                    }
                }
            }
        }
        
        PlayAnalysis {
            dominated_play: best_straight_plus.map(|(hand, _, _)| hand),
            has_non_high_card,
        }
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
                let remaining_hand = self.hand.remove_all(hand);
                // Draw as many cards as possible from deck (may be fewer than played)
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple(cards_to_draw, rng).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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
                let remaining_hand = self.hand.remove_all(hand);
                // Draw as many cards as possible from deck (may be fewer than discarded)
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple(cards_to_draw, rng).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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

    #[test]
    fn test_apply_move_with_empty_deck() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::empty(); // Empty deck
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        // Playing a card should work even with empty deck
        let play_move = BalatroMove::Play(cs(&[(Spades, Ace)]));
        let new_state = state.apply_move(play_move, &mut rng);
        
        // Hand should have one fewer card (no replacement drawn)
        assert_eq!(new_state.hand.len(), 1);
        assert_eq!(new_state.deck.len(), 0);
        assert!(new_state.score > 0);
    }

    #[test]
    fn test_apply_move_discard_with_empty_deck() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::empty();
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        // Discarding should work even with empty deck
        let discard_move = BalatroMove::Discard(cs(&[(Spades, Ace), (Hearts, King)]));
        let new_state = state.apply_move(discard_move, &mut rng);
        
        // Hand should have fewer cards (no replacement drawn)
        assert_eq!(new_state.hand.len(), 1);
        assert_eq!(new_state.discards_left, 2);
    }

    #[test]
    fn test_apply_move_partial_draw() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        // Deck has only 1 card, but we'll discard 2
        let deck = cs(&[(Diamonds, Two)]);
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        let discard_move = BalatroMove::Discard(cs(&[(Spades, Ace), (Hearts, King)]));
        let new_state = state.apply_move(discard_move, &mut rng);
        
        // Hand should have 2 cards: Queen + the one drawn
        assert_eq!(new_state.hand.len(), 2);
        assert_eq!(new_state.deck.len(), 0);
    }

    #[test]
    fn test_outcome_exact_target_score() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Score exactly equals target
        let state = BalatroState::new(100, 100, 3, 4, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Win));
    }

    #[test]
    fn test_outcome_one_below_target() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Score is one below target
        let state = BalatroState::new(100, 99, 3, 4, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Undecided));
    }

    #[test]
    fn test_outcome_no_hands_with_discards() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // No hands left but discards remaining - should be loss
        let state = BalatroState::new(100, 50, 3, 0, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Loss));
    }

    #[test]
    fn test_try_enumerate_finds_exact_winning_hand() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]); // Pair of aces = 64 points
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Need exactly 64 points to win
        let state = BalatroState::new(64, 0, 3, 4, hand, deck);
        
        let best_move = state.try_enumerate_best_move();
        assert!(best_move.is_some());
        if let Some(BalatroMove::Play(played)) = best_move {
            assert!(played.iter().filter(|c| c.rank() == Ace).count() >= 1);
        }
    }

    #[test]
    fn test_legal_moves_no_single_card_discard() {
        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        let state = BalatroState::new(1000, 0, 3, 4, hand, deck);
        
        // Check that no single-card discards are in legal moves
        for mv in state.legal_moves() {
            if let BalatroMove::Discard(cards) = mv {
                assert!(cards.len() > 1, "Single-card discard should not be allowed");
            }
        }
    }

    #[test]
    fn test_score_wheel_straight_flush_all_suits() {
        // Test wheel straight flush in all suits
        for suit in [Spades, Hearts, Clubs, Diamonds] {
            let hand = cs(&[
                (suit, Ace),
                (suit, Two),
                (suit, Three),
                (suit, Four),
                (suit, Five),
            ]);
            let score = score_hand(hand);
            // Straight flush: base 100 chips, mult 8
            // Cards: A(11) + 2 + 3 + 4 + 5 = 25
            // Total: (100 + 25) * 8 = 1000
            assert_eq!(score, 1000, "Wheel straight flush in {:?} should score 1000", suit);
        }
    }

    #[test]
    fn test_legal_moves_no_discards_when_zero() {
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Zero discards left
        let state = BalatroState::new(1000, 0, 0, 4, hand, deck);
        
        // Should have no discard moves
        for mv in state.legal_moves() {
            assert!(!matches!(mv, BalatroMove::Discard(_)), "Should have no discards when discards_left is 0");
        }
    }

    #[test]
    fn test_saturating_score() {
        // Test that score saturates instead of overflowing
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Start with score near u16::MAX
        let state = BalatroState::new(100, 65500, 3, 4, hand, deck);
        
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let play_move = BalatroMove::Play(cs(&[(Spades, Ace), (Hearts, Ace)]));
        let new_state = state.apply_move(play_move, &mut rng);
        
        // Score should saturate at u16::MAX, not wrap around
        assert!(new_state.score >= 65500, "Score should not wrap around");
    }

    #[test]
    fn test_try_enumerate_prefers_smaller_winning_hand() {
        // If multiple hands can win, prefer the one with fewer cards
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Ace),
            (Diamonds, King),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Target that can be met by single ace (16 pts) or pair (64 pts)
        let state = BalatroState::new(16, 0, 3, 4, hand, deck);
        
        let best_move = state.try_enumerate_best_move();
        assert!(best_move.is_some());
        if let Some(BalatroMove::Play(played)) = best_move {
            // Should play single ace (smaller hand), not pair
            assert_eq!(played.len(), 1, "Should prefer single-card winning hand");
        }
    }
}

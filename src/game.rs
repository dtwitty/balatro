#![allow(dead_code)]

use crate::hand_lut;
use crate::low_level::{CardSet, index_to_card, SuitPermutation};
use std::hash::Hash;
use wyrand::WyRand;

const MAX_SCORE: f64 = 3000.0;
const MAX_HANDS: f64 = 10.0;
const MAX_DISCARDS: f64 = 10.0;

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct BalatroState {
    pub target_score: u16,
    pub score: u16,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand: CardSet,
    pub deck: CardSet,
}

impl BalatroState {
    pub fn encode(&self) -> Vec<f64> {
        let mut encoding = Vec::with_capacity(107);

        // Push normalized score as fraction of target
        encoding.push(self.score as f64 / self.target_score as f64);

        // Push normalized hands left and discards left.
        encoding.push(self.hands_left as f64 / MAX_HANDS);
        encoding.push(self.discards_left as f64 / MAX_DISCARDS);

        // Encode deck
        for c in 0..52 {
            let card = index_to_card(c);
            if self.deck.contains(card) {
                encoding.push(1.0);
            } else {
                encoding.push(0.0);
            }
        }

        // Encode hand
        for c in 0..52 {
            let card = index_to_card(c);
            if self.hand.contains(card) {
                encoding.push(1.0);
            } else {
                encoding.push(0.0);
            }
        }

        encoding
    }

    /// Apply a suit permutation to this state (for data augmentation)
    pub fn permute_suits(&self, perm: &SuitPermutation) -> Self {
        BalatroState {
            target_score: self.target_score,
            score: self.score,
            discards_left: self.discards_left,
            hands_left: self.hands_left,
            hand: self.hand.permute_suits(perm),
            deck: self.deck.permute_suits(perm),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalatroMove {
    Play(CardSet),
    Discard(CardSet),
}

impl BalatroMove {
    pub fn encode(&self) -> Vec<f64> {
        let mut encoding = vec![0.0; 54]; // 1 for move type, 1 for hand score, 52 for cards
        
        // Maximum expected score for normalization (royal flush ~1200, but allow some headroom)
        const MAX_SCORE: f64 = 1500.0;

        match self {
            BalatroMove::Play(hand) => {
                encoding[0] = 1.0; // Move type: Play
                let score = score_hand(*hand) as f64;
                encoding[1] = score / MAX_SCORE; // Normalized hand score
                for c in 0..52 {
                    let card = index_to_card(c);
                    if hand.contains(card) {
                        encoding[c as usize + 2] = 1.0;
                    }
                }
            }
            BalatroMove::Discard(hand) => {
                encoding[0] = 0.0; // Move type: Discard
                encoding[1] = 0.0; // No score for discards
                for c in 0..52 {
                    let card = index_to_card(c);
                    if hand.contains(card) {
                        encoding[c as usize + 2] = 1.0;
                    }
                }
            }
        }

        encoding
    }

    /// Apply a suit permutation to this move (for data augmentation)
    pub fn permute_suits(&self, perm: &SuitPermutation) -> Self {
        match self {
            BalatroMove::Play(hand) => BalatroMove::Play(hand.permute_suits(perm)),
            BalatroMove::Discard(hand) => BalatroMove::Discard(hand.permute_suits(perm)),
        }
    }
}

pub struct Balatro {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    // The player has won.
    Win,

    // The player has lost.
    Loss,

    // The game is still ongoing.
    Undecided,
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

    pub fn legal_moves(&self) -> impl Iterator<Item = BalatroMove> + Clone + use<'_> {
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

    pub fn apply_move(&self, mv: BalatroMove, rng: &mut WyRand) -> BalatroState {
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

    pub fn terminal_reward(&self) -> f64 {
        let score_ratio = self.score as f64 / self.target_score as f64;

        // Base reward: 1 + tanh(score_ratio^2 - 1)
        // This gives ~0 for losses, ~1 for close calls, ~2 for wins
        let base_reward = 1.0 + (score_ratio * score_ratio - 1.0).tanh();
        
        // Penalize losing with remaining discards - should have tried to fish for better hands
        if score_ratio < 1.0 && self.discards_left > 0 {
            let discard_waste_penalty = (self.discards_left as f64 / MAX_DISCARDS) * 0.5;
            base_reward - discard_waste_penalty
        } else {
            base_reward
        }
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
    fn test_terminal_reward_exact_win() {
        let state = BalatroState {
            target_score: 300,
            score: 300,
            discards_left: 0,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio = 1.0, so (1.0^2 - 1.0).tanh() = 0.0
        // base_reward = 1.0 + 0.0 = 1.0
        assert!((reward - 1.0).abs() < 1e-6, "Expected reward ~1.0, got {}", reward);
    }

    #[test]
    fn test_terminal_reward_big_win() {
        let state = BalatroState {
            target_score: 300,
            score: 450,
            discards_left: 2,
            hands_left: 1,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio = 1.5, so (1.5^2 - 1.0).tanh() = (2.25 - 1.0).tanh() = 1.25.tanh() ≈ 0.848
        // base_reward = 1.0 + 0.848 ≈ 1.848
        let expected = 1.0 + (1.5_f64 * 1.5 - 1.0).tanh();
        assert!((reward - expected).abs() < 1e-6, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_close_loss() {
        let state = BalatroState {
            target_score: 300,
            score: 295,
            discards_left: 0,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio ≈ 0.983, so (0.983^2 - 1.0).tanh() ≈ (-0.033).tanh() ≈ -0.033
        // base_reward ≈ 1.0 - 0.033 ≈ 0.967
        let score_ratio = 295.0 / 300.0;
        let expected = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_complete_loss() {
        let state = BalatroState {
            target_score: 300,
            score: 0,
            discards_left: 0,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio = 0.0, so (0.0 - 1.0).tanh() = -1.0.tanh() ≈ -0.762
        // base_reward ≈ 1.0 - 0.762 ≈ 0.238
        let expected = 1.0 + (0.0_f64 * 0.0 - 1.0).tanh();
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_half_score() {
        let state = BalatroState {
            target_score: 300,
            score: 150,
            discards_left: 0,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio = 0.5, so (0.25 - 1.0).tanh() = -0.75.tanh() ≈ -0.635
        // base_reward ≈ 1.0 - 0.635 ≈ 0.365
        let score_ratio = 150.0 / 300.0;
        let expected = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_wasted_discards_penalty() {
        let state = BalatroState {
            target_score: 300,
            score: 200,
            discards_left: 3,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // score_ratio ≈ 0.667, base_reward ≈ 1.0 + (0.444 - 1.0).tanh() ≈ 1.0 - 0.505 ≈ 0.495
        // discard_waste_penalty = (3 / 10) * 0.5 = 0.15
        // total reward ≈ 0.495 - 0.15 ≈ 0.345
        let score_ratio = 200.0 / 300.0;
        let base_reward = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        let discard_waste_penalty = (3.0 / MAX_DISCARDS) * 0.5;
        let expected = base_reward - discard_waste_penalty;
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_no_wasted_discards_on_win() {
        let state = BalatroState {
            target_score: 300,
            score: 350,
            discards_left: 3,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // Win, so no discard penalty even with leftover discards
        let score_ratio = 350.0 / 300.0;
        let expected = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_wasted_all_discards() {
        let state = BalatroState {
            target_score: 300,
            score: 100,
            discards_left: 10,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // Maximum discard penalty
        let score_ratio = 100.0 / 300.0;
        let base_reward = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        let max_penalty = (10.0 / MAX_DISCARDS) * 0.5;
        let expected = base_reward - max_penalty;
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }

    #[test]
    fn test_terminal_reward_various_targets() {
        // Test that reward scales appropriately with different targets
        let targets = vec![100, 300, 500, 1000, 1500];
        
        for target in targets {
            // Win at exactly target
            let state = BalatroState {
                target_score: target,
                score: target,
                discards_left: 0,
                hands_left: 0,
                hand: CardSet::empty(),
                deck: CardSet::empty(),
            };
            let reward = state.terminal_reward();
            
            // Reward should be approximately 1.0 for exact win regardless of target
            assert!((reward - 1.0).abs() < 1e-6, 
                "Target {}: expected reward ~1.0, got {}", target, reward);
        }
    }

    #[test]
    fn test_terminal_reward_monotonic_in_score() {
        // Higher scores should give higher rewards (when below target)
        let target = 300;
        let scores = vec![50, 100, 150, 200, 250, 290];
        
        let mut prev_reward = -1.0;
        for score in scores {
            let state = BalatroState {
                target_score: target,
                score,
                discards_left: 0,
                hands_left: 0,
                hand: CardSet::empty(),
                deck: CardSet::empty(),
            };
            let reward = state.terminal_reward();
            
            assert!(reward > prev_reward, 
                "Reward should increase with score: score {} gave reward {}, previous was {}", 
                score, reward, prev_reward);
            prev_reward = reward;
        }
    }

    #[test]
    fn test_terminal_reward_edge_case_zero_target() {
        // Edge case: what if target is 0? (shouldn't happen in practice)
        let state = BalatroState {
            target_score: 1,
            score: 0,
            discards_left: 0,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        // Should not panic and should give a low reward
        assert!(reward < 1.0, "Zero score should give reward < 1.0, got {}", reward);
    }

    #[test]
    fn test_terminal_reward_exactly_one_discard_left() {
        let state = BalatroState {
            target_score: 300,
            score: 200,
            discards_left: 1,
            hands_left: 0,
            hand: CardSet::empty(),
            deck: CardSet::empty(),
        };
        let reward = state.terminal_reward();
        
        let score_ratio = 200.0 / 300.0;
        let base_reward = 1.0 + (score_ratio * score_ratio - 1.0_f64).tanh();
        let penalty = (1.0 / MAX_DISCARDS) * 0.5;
        let expected = base_reward - penalty;
        
        assert!((reward - expected).abs() < 1e-3, "Expected reward {}, got {}", expected, reward);
    }
}

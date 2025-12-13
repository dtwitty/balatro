use crate::low_level::CardSet;
use strum::IntoEnumIterator;

pub use crate::hand_lut::{self, HandType};

impl HandType {
    pub fn base_chips(&self) -> u32 {
        use HandType::*;
        match self {
            HighCard => 5,
            Pair => 10,
            TwoPair => 20,
            ThreeOfAKind => 30,
            Straight => 30,
            Flush => 35,
            FullHouse => 40,
            FourOfAKind => 60,
            StraightFlush => 100,
        }
    }

    pub fn base_mult(&self) -> u32 {
        use HandType::*;
        match self {
            HighCard => 1,
            Pair => 2,
            TwoPair => 2,
            ThreeOfAKind => 3,
            Straight => 4,
            Flush => 4,
            FullHouse => 4,
            FourOfAKind => 7,
            StraightFlush => 8,
        }
    }

    /// Returns the set of cards that would make this hand type from the given cards,
    /// or `None` if it's not possible.
    /// We assume that the hand contains at most 5 cards.
    pub fn matching_cards(&self, cards: CardSet) -> Option<CardSet> {
        use HandType::*;
        match self {
            HighCard => cards.iter().max_by_key(|c| c.rank()).map(|c| {
                let mut s = CardSet::empty();
                s = s.insert(c);
                s
            }),

            Pair => {
                for set in cards.combinations::<2>() {
                    let ranks: Vec<_> = set.iter().map(|c| c.rank()).collect();
                    if ranks.len() == 2 && ranks[0] == ranks[1] {
                        return Some(set);
                    }
                }
                None
            }
            TwoPair => {
                for set in cards.combinations::<4>() {
                    let mut ranks: Vec<_> = set.iter().map(|c| c.rank()).collect();
                    ranks.sort_unstable();
                    if ranks.len() == 4 && ranks[0] == ranks[1] && ranks[2] == ranks[3] && ranks[1] != ranks[2] {
                        return Some(set);
                    }
                }
                None
            }
            ThreeOfAKind => {
                for set in cards.combinations::<3>() {
                    let ranks: Vec<_> = set.iter().map(|c| c.rank()).collect();
                    if ranks.len() == 3 && ranks[0] == ranks[1] && ranks[1] == ranks[2] {
                        return Some(set);
                    }
                }
                None
            }
            Straight => {
                for set in cards.combinations::<5>() {
                    let hand_type = hand_lut::lookup_hand_type(set);
                    if hand_type == HandType::Straight || hand_type == HandType::StraightFlush {
                        return Some(set);
                    }
                }
                None
            }
            Flush => {
                for set in cards.combinations::<5>() {
                    let hand_type = hand_lut::lookup_hand_type(set);
                    if hand_type == HandType::Flush || hand_type == HandType::StraightFlush {
                        return Some(set);
                    }
                }
                None
            }
            FullHouse => {
                for set in cards.combinations::<5>() {
                    let hand_type = hand_lut::lookup_hand_type(set);
                    if hand_type == HandType::FullHouse {
                        return Some(set);
                    }
                }
                None
            }
            FourOfAKind => {
                for set in cards.combinations::<4>() {
                    let ranks: Vec<_> = set.iter().map(|c| c.rank()).collect();
                    if ranks.len() == 4 && ranks.iter().all(|&r| r == ranks[0]) {
                        return Some(set);
                    }
                }
                None
            }
            StraightFlush => {
                for set in cards.combinations::<5>() {
                    let hand_type = hand_lut::lookup_hand_type(set);
                    if hand_type == HandType::StraightFlush {
                        return Some(set);
                    }
                }
                None
            }
        }
    }

    pub fn classify_hand(cards: CardSet) -> HandType {
        HandType::iter()
            .filter(|ht| ht.matching_cards(cards).is_some())
            .next()
            .unwrap()
    }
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
    fn high_card_single() {
        let hand = cs(&[(Spades, Two)]);
        let got = HandType::HighCard.matching_cards(hand);
        assert_eq!(got, Some(hand));
    }

    #[test]
    fn high_card_multiple_cards() {
        let all = cs(&[(Spades, Two), (Hearts, Five), (Diamonds, Nine)]);
        let expected = cs(&[(Diamonds, Nine)]);
        let got = HandType::HighCard.matching_cards(all).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn high_card_with_ace() {
        let all = cs(&[(Clubs, Seven), (Hearts, Ace), (Spades, Three)]);
        let expected = cs(&[(Hearts, Ace)]);
        let got = HandType::HighCard.matching_cards(all).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn high_card_with_king() {
        let all = cs(&[(Diamonds, King), (Spades, Ten), (Hearts, Four)]);
        let expected = cs(&[(Diamonds, King)]);
        let got = HandType::HighCard.matching_cards(all).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn high_card_five_cards() {
        let all = cs(&[
            (Spades, Two),
            (Hearts, Four),
            (Clubs, Six),
            (Diamonds, Eight),
            (Spades, Jack),
        ]);
        let expected = cs(&[(Spades, Jack)]);
        let got = HandType::HighCard.matching_cards(all).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn high_card_face_cards() {
        let all = cs(&[(Hearts, Jack), (Clubs, Queen), (Diamonds, Ten)]);
        let expected = cs(&[(Clubs, Queen)]);
        let got = HandType::HighCard.matching_cards(all).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn high_card_classify() {
        let hand = cs(&[(Spades, Two), (Hearts, Five), (Diamonds, Nine)]);
        let hand_type = HandType::classify_hand(hand);
        assert_eq!(hand_type, HandType::HighCard);
    }

    #[test]
    fn pair_exact() {
        let hand = cs(&[(Spades, Two), (Hearts, Two)]);
        let got = HandType::Pair.matching_cards(hand).unwrap();
        assert_eq!(got, hand);
        assert_eq!(HandType::TwoPair.matching_cards(hand), None);
    }

    #[test]
    fn two_pair_exact() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Spades, Three),
            (Hearts, Three),
        ]);
        let got = HandType::TwoPair.matching_cards(hand).unwrap();
        assert_eq!(got, hand);
        assert_eq!(HandType::FullHouse.matching_cards(hand), None);
    }

    #[test]
    fn pair_with_kicker() {
        let all = cs(&[(Spades, Two), (Hearts, Two), (Diamonds, Five)]);
        let pair = cs(&[(Spades, Two), (Hearts, Two)]);
        let got = HandType::Pair.matching_cards(all).unwrap();
        assert_eq!(got, pair);
    }

    #[test]
    fn two_pair_with_kicker() {
        let all = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Spades, Three),
            (Hearts, Three),
            (Clubs, Four),
        ]);
        let twop = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Spades, Three),
            (Hearts, Three),
        ]);
        let got = HandType::TwoPair.matching_cards(all).unwrap();
        assert_eq!(got, twop);
    }

    #[test]
    fn trips_exact() {
        let hand = cs(&[(Spades, Four), (Hearts, Four), (Clubs, Four)]);
        let got = HandType::ThreeOfAKind.matching_cards(hand).unwrap();
        assert_eq!(got, hand);
    }

    #[test]
    fn trips_with_kickers() {
        let all = cs(&[
            (Spades, Four),
            (Hearts, Four),
            (Clubs, Four),
            (Diamonds, Seven),
            (Spades, Eight),
        ]);
        let trips = cs(&[(Spades, Four), (Hearts, Four), (Clubs, Four)]);
        let got = HandType::ThreeOfAKind.matching_cards(all).unwrap();
        assert_eq!(got, trips);
    }

    #[test]
    fn quads_exact() {
        let hand = cs(&[
            (Spades, Five),
            (Hearts, Five),
            (Clubs, Five),
            (Diamonds, Five),
        ]);
        let got = HandType::FourOfAKind.matching_cards(hand).unwrap();
        assert_eq!(got, hand);
    }

    #[test]
    fn full_house_exact() {
        let hand = cs(&[
            (Spades, Six),
            (Hearts, Six),
            (Clubs, Six),
            (Spades, Seven),
            (Hearts, Seven),
        ]);
        let got = HandType::FullHouse.matching_cards(hand).unwrap();
        assert_eq!(got, hand);
    }

    #[test]
    fn straight_mixed() {
        let hand = cs(&[
            (Spades, Five),
            (Clubs, Six),
            (Hearts, Seven),
            (Spades, Eight),
            (Diamonds, Nine),
        ]);
        assert!(HandType::Straight.matching_cards(hand).is_some());
        assert!(HandType::StraightFlush.matching_cards(hand).is_none());
    }

    #[test]
    fn straight_ten_to_ace() {
        let hand = cs(&[
            (Clubs, Ten),
            (Spades, Jack),
            (Hearts, Queen),
            (Clubs, King),
            (Diamonds, Ace),
        ]);
        assert!(HandType::Straight.matching_cards(hand).is_some());
    }

    #[test]
    fn flush_exact() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Five),
            (Hearts, Nine),
            (Hearts, Jack),
            (Hearts, King),
        ]);
        assert!(HandType::Flush.matching_cards(hand).is_some());
        assert!(HandType::StraightFlush.matching_cards(hand).is_none());
    }

    #[test]
    fn straight_flush_exact() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Four),
            (Hearts, Five),
            (Hearts, Six),
        ]);
        let got = HandType::StraightFlush.matching_cards(hand);
        assert!(got.is_some());
        assert_eq!(got.unwrap(), hand);
    }

    #[test]
    fn impossibles() {
        let not_pair = cs(&[(Spades, Two), (Hearts, Three)]);
        assert!(HandType::Pair.matching_cards(not_pair).is_none());

        let not_straight = cs(&[
            (Spades, Two),
            (Clubs, Three),
            (Hearts, Four),
            (Spades, Five),
            (Diamonds, Seven),
        ]);
        assert!(HandType::Straight.matching_cards(not_straight).is_none());

        let not_flush = cs(&[
            (Hearts, Two),
            (Clubs, Five),
            (Hearts, Nine),
            (Hearts, Jack),
            (Hearts, King),
        ]);
        assert!(HandType::Flush.matching_cards(not_flush).is_none());

        let not_full_house = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Clubs, Two),
            (Spades, Three),
            (Clubs, Four),
        ]);
        assert!(HandType::FullHouse.matching_cards(not_full_house).is_none());
    }
}

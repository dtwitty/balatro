//! Shared display formatting for human-facing output — the `balatro` and
//! `assist` advisors and the MCTS verbose logs. One place for poker-hand naming,
//! specific hand descriptions ("aces full of tens"), and thousands separators so
//! the program speaks with one voice.
//!
//! Machine-readable surfaces deliberately do NOT use this: `play-many`'s metrics
//! line (parsed by the byte-identity gate), `trace-games`' NDJSON, and
//! `bench-step`'s profiling output keep their stable, tooling-friendly formats.

use crate::card::{Rank, Suit};
use crate::low_level::CardSet;
use crate::played_hand::HandType;
use strum::VariantArray;

/// Group a non-negative integer with thousands separators: `1234567` →
/// `"1,234,567"`. Callers with `usize`/`u32` pass `n as u64`.
pub fn commas(n: u64) -> String {
    let s = n.to_string();
    let len = s.len();
    let mut out = String::with_capacity(len + len / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Lowercase coarse hand-type name for lists and mid-sentence use
/// ("full house"). Standard poker names, no slang, so the teaching output reads
/// the same everywhere.
pub fn hand_name(ht: HandType) -> &'static str {
    match ht {
        HandType::HighCard => "high card",
        HandType::Pair => "pair",
        HandType::TwoPair => "two pair",
        HandType::ThreeOfAKind => "three of a kind",
        HandType::Straight => "straight",
        HandType::Flush => "flush",
        HandType::FullHouse => "full house",
        HandType::FourOfAKind => "four of a kind",
        HandType::StraightFlush => "straight flush",
    }
}

/// Coarse hand-type name as a noun phrase with article, for sentences
/// ("fishing for a flush", "hunt a full house", "fishing for four of a kind").
pub fn hand_phrase(ht: HandType) -> &'static str {
    match ht {
        HandType::HighCard => "a high card",
        HandType::Pair => "a pair",
        HandType::TwoPair => "two pair",
        HandType::ThreeOfAKind => "three of a kind",
        HandType::Straight => "a straight",
        HandType::Flush => "a flush",
        HandType::FullHouse => "a full house",
        HandType::FourOfAKind => "four of a kind",
        HandType::StraightFlush => "a straight flush",
    }
}

/// Singular rank word: `King` → `"king"`, `Ten` → `"ten"`.
pub fn rank_word(r: Rank) -> &'static str {
    use Rank::*;
    match r {
        Two => "two", Three => "three", Four => "four", Five => "five",
        Six => "six", Seven => "seven", Eight => "eight", Nine => "nine",
        Ten => "ten", Jack => "jack", Queen => "queen", King => "king", Ace => "ace",
    }
}

/// Plural rank word: `King` → `"kings"`, `Six` → `"sixes"`.
pub fn rank_plural(r: Rank) -> &'static str {
    use Rank::*;
    match r {
        Two => "twos", Three => "threes", Four => "fours", Five => "fives",
        Six => "sixes", Seven => "sevens", Eight => "eights", Nine => "nines",
        Ten => "tens", Jack => "jacks", Queen => "queens", King => "kings", Ace => "aces",
    }
}

/// Singular suit word: `Hearts` → `"heart"`.
pub fn suit_word(s: Suit) -> &'static str {
    match s {
        Suit::Spades => "spade",
        Suit::Clubs => "club",
        Suit::Hearts => "heart",
        Suit::Diamonds => "diamond",
    }
}

/// The defining rank of a hand of type `ht` over its scoring cards — the rank a
/// reader would name it by (the quad rank, the trips rank of a full house, the
/// pair rank, the high card of a straight/flush). Used both to describe a played
/// hand and to annotate a goal in the advisor's breakdown.
pub fn primary_rank(ht: HandType, scoring: CardSet) -> Option<Rank> {
    let mut counts = [0u32; 13];
    for c in scoring.iter() {
        counts[c.rank() as usize] += 1;
    }
    let nth = |n: u32| (0..13).rev().find(|&i| counts[i] == n).map(|i| Rank::VARIANTS[i]);
    let high = || scoring.iter().map(|c| c.rank()).max();
    match ht {
        HandType::FourOfAKind => nth(4),
        HandType::FullHouse | HandType::ThreeOfAKind => nth(3),
        HandType::TwoPair | HandType::Pair => nth(2),
        HandType::Straight | HandType::StraightFlush | HandType::Flush | HandType::HighCard => high(),
    }
}

/// A specific hand in standard poker terms: "aces full of tens", "four sevens",
/// "queen-high straight", "heart flush", "two pair, kings and fives", "pair of
/// jacks", "ace high". Falls back to the coarse name if the defining ranks
/// can't be read (shouldn't happen for a real played hand).
pub fn describe_hand(cards: CardSet) -> String {
    let ht = HandType::classify_hand(cards);
    let scoring = ht.matching_cards(cards).unwrap_or(cards);
    let mut counts = [0u32; 13];
    for c in scoring.iter() {
        counts[c.rank() as usize] += 1;
    }
    let nth = |n: u32| (0..13).rev().find(|&i| counts[i] == n).map(|i| Rank::VARIANTS[i]);
    let nth_below = |n: u32, below: Rank| {
        (0..below as usize).rev().find(|&i| counts[i] == n).map(|i| Rank::VARIANTS[i])
    };
    let high = scoring.iter().map(|c| c.rank()).max();
    let suit = scoring.iter().next().map(|c| c.suit());
    let fallback = || hand_name(ht).to_string();
    match ht {
        HandType::HighCard => high.map_or_else(fallback, |r| format!("{} high", rank_word(r))),
        HandType::Pair => nth(2).map_or_else(fallback, |r| format!("pair of {}", rank_plural(r))),
        HandType::TwoPair => match (nth(2), nth(2).and_then(|hi| nth_below(2, hi))) {
            (Some(hi), Some(lo)) => format!("two pair, {} and {}", rank_plural(hi), rank_plural(lo)),
            _ => fallback(),
        },
        HandType::ThreeOfAKind => nth(3).map_or_else(fallback, |r| format!("three {}", rank_plural(r))),
        HandType::Straight => high.map_or_else(fallback, |r| format!("{}-high straight", rank_word(r))),
        HandType::Flush => suit.map_or_else(fallback, |s| format!("{} flush", suit_word(s))),
        HandType::FullHouse => match (nth(3), nth(2)) {
            (Some(t), Some(p)) => format!("{} full of {}", rank_plural(t), rank_plural(p)),
            _ => fallback(),
        },
        HandType::FourOfAKind => nth(4).map_or_else(fallback, |r| format!("four {}", rank_plural(r))),
        HandType::StraightFlush => match (high, suit) {
            (Some(r), Some(s)) => format!("{}-high {} straight flush", rank_word(r), suit_word(s)),
            _ => fallback(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Card;

    fn cs(cards: &[(Suit, Rank)]) -> CardSet {
        let mut s = CardSet::empty();
        for &(suit, rank) in cards {
            s = s.insert(Card::new(suit, rank));
        }
        s
    }

    #[test]
    fn commas_groups_thousands() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(42), "42");
        assert_eq!(commas(1000), "1,000");
        assert_eq!(commas(1234567), "1,234,567");
        assert_eq!(commas(1234567891), "1,234,567,891");
    }

    #[test]
    fn describe_hand_uses_poker_terms() {
        use Rank::*;
        use Suit::*;
        // Aces full of tens.
        assert_eq!(
            describe_hand(cs(&[(Spades, Ace), (Hearts, Ace), (Clubs, Ace), (Diamonds, Ten), (Hearts, Ten)])),
            "aces full of tens"
        );
        // Four sevens.
        assert_eq!(
            describe_hand(cs(&[(Spades, Seven), (Hearts, Seven), (Clubs, Seven), (Diamonds, Seven), (Hearts, Two)])),
            "four sevens"
        );
        // Heart flush.
        assert_eq!(
            describe_hand(cs(&[(Hearts, Two), (Hearts, Five), (Hearts, Eight), (Hearts, Jack), (Hearts, King)])),
            "heart flush"
        );
        // Queen-high straight.
        assert_eq!(
            describe_hand(cs(&[(Spades, Eight), (Hearts, Nine), (Clubs, Ten), (Diamonds, Jack), (Hearts, Queen)])),
            "queen-high straight"
        );
        // Two pair, kings and fives.
        assert_eq!(
            describe_hand(cs(&[(Spades, King), (Hearts, King), (Clubs, Five), (Diamonds, Five), (Hearts, Two)])),
            "two pair, kings and fives"
        );
        // Pair of jacks.
        assert_eq!(describe_hand(cs(&[(Spades, Jack), (Hearts, Jack), (Clubs, Three)])), "pair of jacks");
    }
}

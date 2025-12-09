use crate::played_hand::HandType::{
    Flush, FourOfAKind, FullHouse, HighCard, Pair, Straight, StraightFlush, ThreeOfAKind, TwoPair,
};
use crate::card::Card;
use arrayvec::ArrayVec;
use strum::{EnumIter, IntoEnumIterator};
use crate::low_level::CardSet;

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd, EnumIter)]
pub enum HandType {
    HighCard,
    Pair,
    TwoPair,
    ThreeOfAKind,
    Straight,
    Flush,
    FullHouse,
    FourOfAKind,
    StraightFlush,
}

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

    pub fn matching_cards(&self, cards: CardSet) -> Option<CardSet> {

    }
}


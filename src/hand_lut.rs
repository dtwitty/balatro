#![allow(dead_code)]

include!(concat!(env!("OUT_DIR"), "/hand_lut.rs"));

use crate::low_level::CardSet;
use strum::EnumIter;

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd, EnumIter)]
#[repr(u8)]
pub enum HandType {
    StraightFlush = 8,
    FourOfAKind = 7,
    FullHouse = 6,
    Flush = 5,
    Straight = 4,
    ThreeOfAKind = 3,
    TwoPair = 2,
    Pair = 1,
    HighCard = 0,
}

impl HandType {
    #[inline]
    fn from_u8(val: u8) -> Self {
        match val {
            0 => HandType::HighCard,
            1 => HandType::Pair,
            2 => HandType::TwoPair,
            3 => HandType::ThreeOfAKind,
            4 => HandType::Straight,
            5 => HandType::Flush,
            6 => HandType::FullHouse,
            7 => HandType::FourOfAKind,
            8 => HandType::StraightFlush,
            _ => unreachable!(),
        }
    }
}

const NUM_CARDS: usize = 52;
const HAND_SIZE: usize = 5;

const fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    if k == 0 || k == n {
        return 1;
    }
    let k = if k > n - k { n - k } else { k };
    let mut result = 1usize;
    let mut i = 0;
    while i < k {
        result = result * (n - i) / (i + 1);
        i += 1;
    }
    result
}

fn mask_to_index(mask: u64) -> usize {
    let mut cards = [0usize; HAND_SIZE];
    let mut count = 0;
    let mut bits = mask;
    
    while bits != 0 && count < HAND_SIZE {
        let card_idx = bits.trailing_zeros() as usize;
        cards[count] = card_idx;
        bits &= bits - 1;
        count += 1;
    }
    
    if count != HAND_SIZE {
        return 0;
    }
    
    let mut index = 0;
    for i in 0..HAND_SIZE {
        index += binomial(cards[i], i + 1);
    }
    index
}

pub fn lookup_hand_type(cards: CardSet) -> HandType {
    if cards.len() != HAND_SIZE {
        return HandType::HighCard;
    }
    
    let index = mask_to_index(cards.0);
    let hand_type_val = HAND_TYPES[index];
    HandType::from_u8(hand_type_val)
}

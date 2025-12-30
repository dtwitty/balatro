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

/// Precomputed binomial coefficients C(n, k) for n < 52, k <= 5
/// Only 2.5KB but eliminates loop in hot path
static BINOMIAL_LUT: [[usize; 6]; NUM_CARDS] = {
    let mut table = [[0usize; 6]; NUM_CARDS];
    let mut n = 0;
    while n < NUM_CARDS {
        table[n][0] = 1;
        let mut k = 1;
        while k <= 5 && k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
};

#[inline]
fn binomial(n: usize, k: usize) -> usize {
    if k > 5 || n >= NUM_CARDS {
        // Fallback for out-of-range (shouldn't happen in practice)
        if k > n { return 0; }
        if k == 0 || k == n { return 1; }
        let k = if k > n - k { n - k } else { k };
        let mut result = 1usize;
        for i in 0..k {
            result = result * (n - i) / (i + 1);
        }
        result
    } else {
        BINOMIAL_LUT[n][k]
    }
}

#[inline]
fn mask_to_index(mask: u64, hand_size: usize) -> usize {
    let mut cards = [0usize; 5];
    let mut count = 0;
    let mut bits = mask;
    
    while bits != 0 && count < hand_size {
        let card_idx = bits.trailing_zeros() as usize;
        cards[count] = card_idx;
        bits &= bits - 1;
        count += 1;
    }
    
    if count != hand_size {
        return 0;
    }
    
    let mut index = 0;
    for i in 0..hand_size {
        index += binomial(cards[i], i + 1);
    }
    index
}

#[inline]
pub fn lookup_hand_type(cards: CardSet) -> HandType {
    let len = cards.len();
    if len == 0 || len > 5 {
        return HandType::HighCard;
    }
    
    let index = mask_to_index(cards.0, len);
    let hand_type_val = match len {
        1 => HAND_TYPES_1[index],
        2 => HAND_TYPES_2[index],
        3 => HAND_TYPES_3[index],
        4 => HAND_TYPES_4[index],
        5 => HAND_TYPES_5[index],
        _ => unreachable!(),
    };
    HandType::from_u8(hand_type_val)
}

#[inline]
pub fn lookup_scoring_cards(cards: CardSet, _hand_type: HandType) -> Option<CardSet> {
    let len = cards.len();
    if len == 0 || len > 5 {
        return None;
    }
    
    let index = mask_to_index(cards.0, len);
    let scoring_mask = match len {
        1 => SCORING_MASKS_1[index],
        2 => SCORING_MASKS_2[index],
        3 => SCORING_MASKS_3[index],
        4 => SCORING_MASKS_4[index],
        5 => SCORING_MASKS_5[index],
        _ => unreachable!(),
    };
    
    if scoring_mask == 0 {
        None
    } else {
        Some(CardSet(scoring_mask))
    }
}

#[inline]
pub fn lookup_score(cards: CardSet) -> u16 {
    let len = cards.len();
    if len == 0 || len > 5 {
        return 0;
    }
    
    let index = mask_to_index(cards.0, len);
    match len {
        1 => SCORES_1[index],
        2 => SCORES_2[index],
        3 => SCORES_3[index],
        4 => SCORES_4[index],
        5 => SCORES_5[index],
        _ => unreachable!(),
    }
}

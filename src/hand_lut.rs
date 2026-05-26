include!(concat!(env!("OUT_DIR"), "/hand_lut.rs"));

use crate::low_level::CardSet;

pub use crate::hand_types::HandType;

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

#[inline(always)]
fn mask_to_index(mask: u64, hand_size: usize) -> usize {
    // Optimized: compute index directly without intermediate array
    let mut index = 0usize;
    let mut bits = mask;
    let mut i = 1usize;
    
    while bits != 0 && i <= hand_size {
        let card_idx = bits.trailing_zeros() as usize;
        index += BINOMIAL_LUT[card_idx][i];
        bits &= bits - 1;
        i += 1;
    }
    
    index
}

/// Look up the hand type for a card set. Panics if `cards` is empty or has
/// more than 5 cards — every caller in this crate constrains hand size to
/// 1..=5, so an out-of-range input means there's a real bug to fix, not a
/// case to silently degrade to HighCard.
#[inline(always)]
pub fn lookup_hand_type(cards: CardSet) -> HandType {
    let len = cards.len();
    assert!(
        (1..=5).contains(&len),
        "lookup_hand_type requires 1..=5 cards, got {}",
        len
    );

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

/// Look up the subset of `cards` that actually scores. Returns `None` only
/// when the LUT records no scoring cards for this combination; panics on
/// out-of-range hand sizes (see `lookup_hand_type`).
#[inline(always)]
pub fn lookup_scoring_cards(cards: CardSet, _hand_type: HandType) -> Option<CardSet> {
    let len = cards.len();
    assert!(
        (1..=5).contains(&len),
        "lookup_scoring_cards requires 1..=5 cards, got {}",
        len
    );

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

/// Look up the score for a hand. Panics on out-of-range hand sizes
/// (see `lookup_hand_type`).
#[inline(always)]
pub fn lookup_score(cards: CardSet) -> u16 {
    let len = cards.len();
    assert!(
        (1..=5).contains(&len),
        "lookup_score requires 1..=5 cards, got {}",
        len
    );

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

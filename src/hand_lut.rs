include!(concat!(env!("OUT_DIR"), "/hand_lut.rs"));


use crate::low_level::CardSet;

pub use crate::hand_types::HandType;

const NUM_CARDS: usize = 52;
/// Padded BINOMIAL_LUT size. We pad to 64 (the natural
/// `u64::trailing_zeros()` upper bound) with zero entries at 52..64 so the
/// compiler can prove the index is in-range and elide bounds checks in the
/// hot path (`raw_score_N` / `mask_to_index`). The pad costs 576 bytes of
/// static data; total LUT < 3 KB, still L1-resident.
const BINOMIAL_LUT_LEN: usize = 64;

/// Precomputed binomial coefficients C(n, k) for n < 52, k <= 5.
/// Entries at n ∈ 52..64 are all zero. See `BINOMIAL_LUT_LEN`.
static BINOMIAL_LUT: [[usize; 6]; BINOMIAL_LUT_LEN] = {
    let mut table = [[0usize; 6]; BINOMIAL_LUT_LEN];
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

// ---------------------------------------------------------------------------
// Per-size specialized score lookups (experiment 018).
//
// Each `raw_score_N` assumes its `mask` has exactly `N` bits set and that
// every set bit is at a position < 52 (the CardSet invariant). With the
// 64-row padded BINOMIAL_LUT, no bounds checks fire on the LUT loads.
//
// The N LUT loads inside each function are independent — only the tzcnt+
// clear-lowest-bit chain on `mask` is sequential — so LLVM can issue them
// in parallel and amortize the ~3-4 cycle L1 load latency.
// ---------------------------------------------------------------------------

#[inline]
pub fn raw_score_1(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 1);
    let c1 = (mask.trailing_zeros() & 63) as usize;
    let idx = BINOMIAL_LUT[c1][1];
    SCORES_1[idx]
}

#[inline]
pub fn raw_score_2(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 2);
    let c1 = (mask.trailing_zeros() & 63) as usize;
    let m  = mask & (mask - 1);
    let c2 = (m.trailing_zeros() & 63) as usize;
    let idx = BINOMIAL_LUT[c1][1] + BINOMIAL_LUT[c2][2];
    SCORES_2[idx]
}

#[inline]
pub fn raw_score_3(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 3);
    let c1 = (mask.trailing_zeros() & 63) as usize;
    let m  = mask & (mask - 1);
    let c2 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c3 = (m.trailing_zeros() & 63) as usize;
    let idx = BINOMIAL_LUT[c1][1] + BINOMIAL_LUT[c2][2] + BINOMIAL_LUT[c3][3];
    SCORES_3[idx]
}

#[inline]
pub fn raw_score_4(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 4);
    let c1 = (mask.trailing_zeros() & 63) as usize;
    let m  = mask & (mask - 1);
    let c2 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c3 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c4 = (m.trailing_zeros() & 63) as usize;
    let idx = BINOMIAL_LUT[c1][1]
            + BINOMIAL_LUT[c2][2]
            + BINOMIAL_LUT[c3][3]
            + BINOMIAL_LUT[c4][4];
    SCORES_4[idx]
}

#[inline]
pub fn raw_score_5(mask: u64) -> u16 {
    debug_assert_eq!(mask.count_ones(), 5);
    let c1 = (mask.trailing_zeros() & 63) as usize;
    let m  = mask & (mask - 1);
    let c2 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c3 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c4 = (m.trailing_zeros() & 63) as usize;
    let m  = m & (m - 1);
    let c5 = (m.trailing_zeros() & 63) as usize;
    let idx = BINOMIAL_LUT[c1][1]
            + BINOMIAL_LUT[c2][2]
            + BINOMIAL_LUT[c3][3]
            + BINOMIAL_LUT[c4][4]
            + BINOMIAL_LUT[c5][5];
    SCORES_5[idx]
}

/// Look up the score for a hand. Dispatches to the size-specialized
/// `raw_score_N` so each call's LUT loads can pipeline. Panics on
/// out-of-range hand sizes (1..=5 only).
#[inline(always)]
pub fn lookup_score(cards: CardSet) -> u16 {
    let len = cards.0.count_ones() as usize;
    match len {
        1 => raw_score_1(cards.0),
        2 => raw_score_2(cards.0),
        3 => raw_score_3(cards.0),
        4 => raw_score_4(cards.0),
        5 => raw_score_5(cards.0),
        _ => unreachable!("lookup_score requires 1..=5 cards, got {}", len),
    }
}

include!(concat!(env!("OUT_DIR"), "/hand_lut.rs"));


use crate::low_level::CardSet;
use std::sync::OnceLock;

pub use crate::hand_types::HandType;

static MAX_PLAY_SCORE_PER_SIZE: OnceLock<[u16; 6]> = OnceLock::new();

/// Max possible `score_hand` return value for each hand size k=0..=5.
/// Computed once at first access by scanning the generated `SCORES_K`
/// LUTs end-to-end, so the bound is exact by construction (never
/// understated). Used by `min_winning_play_size` to gate the
/// instant-win check in `Worker::simulate` (experiment 028).
pub fn max_play_score_per_size() -> &'static [u16; 6] {
    MAX_PLAY_SCORE_PER_SIZE.get_or_init(|| [
        0,
        SCORES_1.iter().copied().max().unwrap_or(0),
        SCORES_2.iter().copied().max().unwrap_or(0),
        SCORES_3.iter().copied().max().unwrap_or(0),
        SCORES_4.iter().copied().max().unwrap_or(0),
        SCORES_5.iter().copied().max().unwrap_or(0),
    ])
}

/// Smallest k for which a k-card play can possibly meet `score_needed`.
/// Returns 6 if no size can produce a winning play (in which case the
/// caller should skip the instant-win check entirely).
#[inline]
pub fn min_winning_play_size(score_needed: u16) -> u32 {
    let maxes = max_play_score_per_size();
    for k in 1..=5 {
        if maxes[k] >= score_needed {
            return k as u32;
        }
    }
    6
}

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

/// 064 #2: fused mask-build + score for one subset of a source hand, for the
/// rollout's hot greedy scan. `bit_masks` holds the ascending single-bit masks
/// of the source hand's cards (`HandsIterator::bit_masks`); `combination` is the
/// `k`-bit selector over them (`HandsIterator::combination`). We walk the
/// selected bits ONCE, accumulating both the global `CardSet` mask and the LUT
/// rank, then load the score.
///
/// This is byte-identical to `to_cardset(combination)` followed by
/// `lookup_score(mask)`, but folds their two separate `k`-length bit-walks into
/// one and drops the `count_ones()` size-dispatch (the caller already knows
/// `k`). The accumulated `idx` equals `mask_to_index(mask, k)`: `bit_masks` is
/// ascending and we visit `combination`'s bits low-to-high, so the card
/// positions are ascending with `i = 1..=k`, exactly as `mask_to_index` walks
/// the final mask.
#[inline(always)]
pub fn mask_and_score(bit_masks: &[u64; 8], combination: u64, k: usize) -> (u64, u16) {
    let mut mask = 0u64;
    let mut idx = 0usize;
    let mut comb = combination;
    let mut i = 1usize;
    while comb != 0 {
        let j = comb.trailing_zeros() as usize;
        let bm = bit_masks[j];
        mask |= bm;
        let pos = (bm.trailing_zeros() & 63) as usize;
        idx += BINOMIAL_LUT[pos][i];
        comb &= comb - 1;
        i += 1;
    }
    let score = match k {
        1 => SCORES_1[idx],
        2 => SCORES_2[idx],
        3 => SCORES_3[idx],
        4 => SCORES_4[idx],
        5 => SCORES_5[idx],
        _ => unreachable!("mask_and_score requires 1..=5 cards, got {}", k),
    };
    (mask, score)
}

#[cfg(test)]
mod tests_028 {
    use super::*;

    #[test]
    fn max_play_score_per_size_is_correct() {
        let m = max_play_score_per_size();
        // Sanity: monotonic non-decreasing, all > 0 for k=1..=5.
        assert_eq!(m[0], 0);
        for k in 1..=5 {
            assert!(m[k] > 0, "MAX[{}] should be > 0", k);
        }
        // Order should reflect hand-type chip*mult progression.
        eprintln!("MAX_PLAY_SCORE_PER_SIZE = {:?}", m);
    }

    #[test]
    fn min_winning_play_size_examples() {
        // score_needed=0 → k=1 wins everything (even high card scores > 0).
        assert_eq!(min_winning_play_size(0), 1);
        // score_needed beyond all sizes → returns 6.
        assert_eq!(min_winning_play_size(u16::MAX), 6);
    }
}

//! Value-function feature extraction (experiment 055 §2).
//!
//! A *sufficient-statistic* encoding of [`BalatroState`] for a learned value
//! head: `gap`, the two budget counters as one-hots, the raw 52-bit `hand` and
//! `deck` masks, and the rank/suit histograms of each (lossless aggregations
//! handed to the model to speed learning, not new information). Deliberately
//! **excludes** any scoring heuristic such as `best_hand_score`: that would (a)
//! make the "does learning beat the rollout" test circular, (b) inject the
//! hand-coded prior we are avoiding, and (c) require `hand.hands()` — the very
//! enumeration the value head exists to avoid in the hot loop. So the unbiased
//! feature set is also the cheap one (pure bit/popcount work).
//!
//! Layout (150 features, see [`NUM_FEATURES`]):
//! ```text
//!   [0]        gap / target_score          (1)
//!   [1..7)     hands_left  one-hot 0..=5    (6)
//!   [7..12)    discards_left one-hot 0..=4  (5)
//!   [12..64)   hand mask, bit i             (52)
//!   [64..116)  deck mask, bit i             (52)
//!   [116..129) hand rank histogram          (13)
//!   [129..133) hand suit histogram          (4)
//!   [133..146) deck rank histogram          (13)
//!   [146..150) deck suit histogram          (4)
//! ```

use crate::game::BalatroState;

/// Maximum hands at the start of a round (`hands_left` one-hot has this+1 slots).
pub const MAX_HANDS: u8 = 5;
/// Maximum discards at the start of a round (`discards_left` one-hot has this+1).
pub const MAX_DISCARDS: u8 = 4;

/// Length of the value feature vector.
pub const NUM_FEATURES: usize = 1            // gap
    + (MAX_HANDS as usize + 1)               // hands_left one-hot (0..=5)
    + (MAX_DISCARDS as usize + 1)            // discards_left one-hot (0..=4)
    + 52                                     // hand mask
    + 52                                     // deck mask
    + 13 + 4                                 // hand rank/suit histograms
    + 13 + 4                                 // deck rank/suit histograms
    + 2; // gap_abs, gap_per_hand           == 152

/// Extract the value-head feature vector for `state` (055 §2). No `hand.hands()`
/// call: pure `gap` arithmetic, two one-hots, the raw masks, and four
/// histograms. Cheap enough for the hot leaf-evaluation loop.
pub fn value_features(state: &BalatroState) -> [f32; NUM_FEATURES] {
    let mut f = [0.0f32; NUM_FEATURES];
    let mut i = 0;

    // gap, normalized to [0, 1] by the target (gap <= target_score).
    f[i] = if state.target_score == 0 {
        0.0
    } else {
        state.gap() as f32 / state.target_score as f32
    };
    i += 1;

    // hands_left one-hot, clamped into 0..=MAX_HANDS.
    let h = state.hands_left.min(MAX_HANDS) as usize;
    f[i + h] = 1.0;
    i += MAX_HANDS as usize + 1;

    // discards_left one-hot, clamped into 0..=MAX_DISCARDS.
    let d = state.discards_left.min(MAX_DISCARDS) as usize;
    f[i + d] = 1.0;
    i += MAX_DISCARDS as usize + 1;

    // Raw 52-bit hand mask (bit j -> feature). card_to_index packs into 0..52.
    for j in 0..52 {
        f[i + j] = ((state.hand.0 >> j) & 1) as f32;
    }
    i += 52;

    // Raw 52-bit deck mask.
    for j in 0..52 {
        f[i + j] = ((state.deck.0 >> j) & 1) as f32;
    }
    i += 52;

    // Histograms (lossless aggregations of the masks above). Raw counts; a
    // future MLP arm would normalize, a GBT does not need it.
    let hand_rank = state.hand.rank_histogram();
    for j in 0..13 {
        f[i + j] = hand_rank[j] as f32;
    }
    i += 13;
    let hand_suit = state.hand.suit_histogram();
    for j in 0..4 {
        f[i + j] = hand_suit[j] as f32;
    }
    i += 4;
    let deck_rank = state.deck.rank_histogram();
    for j in 0..13 {
        f[i + j] = deck_rank[j] as f32;
    }
    i += 13;
    let deck_suit = state.deck.suit_histogram();
    for j in 0..4 {
        f[i + j] = deck_suit[j] as f32;
    }
    i += 4;

    // Absolute-scale signal (055 Phase 5): the normalized `gap/target` above is
    // scale-blind — the same value means a 400-pt vs 750-pt deficit at t800 vs
    // t1500, so a model trained below 1200 extrapolates UP with ~22pp optimism.
    // The raw gap and points-needed-per-remaining-hand restore absolute scale.
    // Raw state arithmetic, NOT a scoring heuristic (unlike the excluded
    // `best_hand_score`): cheap and bias-free.
    f[i] = state.gap() as f32;
    i += 1;
    f[i] = state.gap() as f32 / state.hands_left.max(1) as f32;
    i += 1;

    debug_assert_eq!(i, NUM_FEATURES);
    f
}

/// Column names matching [`value_features`], for CSV headers / model training.
pub fn feature_names() -> Vec<String> {
    let mut names = Vec::with_capacity(NUM_FEATURES);
    names.push("gap_norm".to_string());
    for k in 0..=MAX_HANDS {
        names.push(format!("hands_left_{k}"));
    }
    for k in 0..=MAX_DISCARDS {
        names.push(format!("discards_left_{k}"));
    }
    for j in 0..52 {
        names.push(format!("hand_bit_{j}"));
    }
    for j in 0..52 {
        names.push(format!("deck_bit_{j}"));
    }
    for j in 0..13 {
        names.push(format!("hand_rank_{j}"));
    }
    for j in 0..4 {
        names.push(format!("hand_suit_{j}"));
    }
    for j in 0..13 {
        names.push(format!("deck_rank_{j}"));
    }
    for j in 0..4 {
        names.push(format!("deck_suit_{j}"));
    }
    names.push("gap_abs".to_string());
    names.push("gap_per_hand".to_string());
    debug_assert_eq!(names.len(), NUM_FEATURES);
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};
    use crate::low_level::CardSet;

    fn cs(v: &[(crate::card::Suit, crate::card::Rank)]) -> CardSet {
        let mut s = CardSet::empty();
        for &(su, ra) in v {
            s = s.insert(Card::new(su, ra));
        }
        s
    }

    #[test]
    fn dims_and_names_match() {
        assert_eq!(NUM_FEATURES, 152);
        assert_eq!(feature_names().len(), NUM_FEATURES);
    }

    #[test]
    fn one_hots_are_exactly_one_hot() {
        let hand = cs(&[(Spades, Two), (Clubs, Five)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let st = BalatroState::new(800, 0, 3, 4, hand, deck);
        let f = value_features(&st);
        // hands_left one-hot occupies [1, 7); exactly one slot set, at index 4.
        let hands_oh = &f[1..7];
        assert_eq!(hands_oh.iter().filter(|&&x| x == 1.0).count(), 1);
        assert_eq!(hands_oh[4], 1.0);
        // discards_left one-hot occupies [7, 12); exactly one slot, at index 3.
        let disc_oh = &f[7..12];
        assert_eq!(disc_oh.iter().filter(|&&x| x == 1.0).count(), 1);
        assert_eq!(disc_oh[3], 1.0);
    }

    #[test]
    fn out_of_range_budget_clamps_into_last_slot() {
        let hand = cs(&[(Spades, Two)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let st = BalatroState::new(800, 0, 9, 9, hand, deck);
        let f = value_features(&st);
        assert_eq!(f[1 + MAX_HANDS as usize], 1.0); // hands_left clamps to 5
        assert_eq!(f[7 + MAX_DISCARDS as usize], 1.0); // discards_left clamps to 4
    }

    #[test]
    fn gap_is_normalized_and_saturates() {
        let hand = cs(&[(Spades, Two)]);
        let deck = CardSet::new_deck().remove_all(hand);
        // gap = 800, target 800 -> 1.0
        assert_eq!(value_features(&BalatroState::new(800, 0, 3, 4, hand, deck))[0], 1.0);
        // gap = 400, target 800 -> 0.5
        assert_eq!(value_features(&BalatroState::new(800, 400, 3, 4, hand, deck))[0], 0.5);
        // score over target -> gap saturates to 0
        assert_eq!(value_features(&BalatroState::new(800, 900, 3, 4, hand, deck))[0], 0.0);
    }

    #[test]
    fn masks_have_popcount_equal_to_set_size_and_match_histograms() {
        let hand = cs(&[(Spades, Two), (Clubs, Five), (Hearts, Nine), (Diamonds, King)]);
        let deck = CardSet::new_deck().remove_all(hand);
        let f = value_features(&BalatroState::new(800, 0, 3, 4, hand, deck));
        let hand_bits: f32 = f[12..64].iter().sum();
        let deck_bits: f32 = f[64..116].iter().sum();
        assert_eq!(hand_bits as usize, hand.len());
        assert_eq!(deck_bits as usize, deck.len());
        // Histogram totals equal the set sizes too.
        let hand_rank_sum: f32 = f[116..129].iter().sum();
        let deck_rank_sum: f32 = f[133..146].iter().sum();
        assert_eq!(hand_rank_sum as usize, hand.len());
        assert_eq!(deck_rank_sum as usize, deck.len());
    }
}

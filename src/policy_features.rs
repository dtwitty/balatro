//! 058 Phase 3 — pure-Rust policy featurizer.
//!
//! Mirrors `experiments/scripts/058_train_policy.py::featurize()` EXACTLY (same
//! features, same column order) so the LightGBM policy model can be evaluated in
//! the MCTS root loop with no Python runtime. Cross-checked against lightgbm by
//! `policy_model::tests::parity_with_lightgbm` (raw-score match < 1e-4).
//!
//! Scoring-derived features (action_score / would_win / hand_type) are computed
//! with the SAME `score_hand` / `lookup_hand_type` the recorder used, so a served
//! position's features are bit-identical to the recorded training row's.
//!
//! Bit layout (src/low_level.rs): card index = rank*4 + suit.

use crate::game::{score_hand, BalatroMove, BalatroState};
use crate::hand_lut::lookup_hand_type;

pub const NUM_POLICY_FEATURES: usize = 42;

const fn suit_const(s: u32) -> u64 {
    let (mut m, mut i) = (0u64, 0u32);
    while i < 52 {
        if i % 4 == s {
            m |= 1u64 << i;
        }
        i += 1;
    }
    m
}
const fn rank_const(r: u32) -> u64 {
    let (mut m, mut i) = (0u64, 0u32);
    while i < 52 {
        if i / 4 == r {
            m |= 1u64 << i;
        }
        i += 1;
    }
    m
}

const SUIT_CONST: [u64; 4] = [suit_const(0), suit_const(1), suit_const(2), suit_const(3)];
const RANK_CONST: [u64; 13] = {
    let mut a = [0u64; 13];
    let mut r = 0;
    while r < 13 {
        a[r] = rank_const(r as u32);
        r += 1;
    }
    a
};

#[inline]
fn pc(x: u64) -> u32 {
    x.count_ones()
}

/// Feature vector for (state, move), in the exact Python `featurize()` order.
pub fn policy_features(state: &BalatroState, mv: &BalatroMove) -> [f32; NUM_POLICY_FEATURES] {
    let hand = state.hand.0;
    let deck = state.deck.0;
    let (is_play, mv_mask, cards) = match mv {
        BalatroMove::Play(cs) => (1u8, cs.0, *cs),
        BalatroMove::Discard(cs) => (0u8, cs.0, *cs),
    };
    let len = cards.len();
    let (action_score, hand_type) = if is_play == 1 && (1..=5).contains(&len) {
        (score_hand(cards), lookup_hand_type(cards) as u8)
    } else {
        (0u16, 255u8)
    };
    let would_win =
        (is_play == 1 && state.score.saturating_add(action_score) >= state.target_score) as u8;
    let hand_type_f = if hand_type == 255 { 9.0 } else { hand_type as f32 };

    // suit-aware histograms (these permute under a suit relabeling)
    let mut hand_suit = [0u32; 4];
    let mut deck_suit = [0u32; 4];
    let mut move_suit = [0u32; 4];
    for s in 0..4 {
        hand_suit[s] = pc(hand & SUIT_CONST[s]);
        deck_suit[s] = pc(deck & SUIT_CONST[s]);
        move_suit[s] = pc(mv_mask & SUIT_CONST[s]);
    }
    let kept_suit: [u32; 4] = std::array::from_fn(|s| hand_suit[s] - move_suit[s]);

    // rank histograms / derived (invariant)
    let mut hand_rank = [0u32; 13];
    let mut move_rank_max = 0u32;
    let mut move_rank_sum = 0u32;
    for r in 0..13 {
        hand_rank[r] = pc(hand & RANK_CONST[r]);
        let mr = pc(mv_mask & RANK_CONST[r]) * r as u32; // count[r] * rank_index
        if mr > move_rank_max {
            move_rank_max = mr;
        }
        move_rank_sum += mr;
    }
    let kept_max_suit = *kept_suit.iter().max().unwrap();

    let score_needed = state.target_score.saturating_sub(state.score) as f32;

    let mut f = [0f32; NUM_POLICY_FEATURES];
    let mut k = 0usize;
    let push = |v: f32, f: &mut [f32; NUM_POLICY_FEATURES], k: &mut usize| {
        f[*k] = v;
        *k += 1;
    };
    push(score_needed, &mut f, &mut k);
    push(state.hands_left as f32, &mut f, &mut k);
    push(state.discards_left as f32, &mut f, &mut k);
    push(pc(hand) as f32, &mut f, &mut k); // hand_size
    push(pc(deck) as f32, &mut f, &mut k); // deck_size
    for r in 0..13 {
        push(hand_rank[r] as f32, &mut f, &mut k);
    }
    push(is_play as f32, &mut f, &mut k);
    push(pc(mv_mask) as f32, &mut f, &mut k); // action_k
    push(action_score as f32, &mut f, &mut k);
    push(would_win as f32, &mut f, &mut k);
    push(hand_type_f, &mut f, &mut k);
    push(move_rank_max as f32, &mut f, &mut k);
    push(move_rank_sum as f32, &mut f, &mut k);
    push(kept_max_suit as f32, &mut f, &mut k);
    for s in 0..4 {
        push(hand_suit[s] as f32, &mut f, &mut k);
    }
    for s in 0..4 {
        push(deck_suit[s] as f32, &mut f, &mut k);
    }
    for s in 0..4 {
        push(move_suit[s] as f32, &mut f, &mut k);
    }
    for s in 0..4 {
        push(kept_suit[s] as f32, &mut f, &mut k);
    }
    debug_assert_eq!(k, NUM_POLICY_FEATURES);
    f
}

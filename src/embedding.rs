//! Card set encoding for neural network processing.
//!
//! This module provides simple binary encoding for card sets.
//! Each card set is represented as a 52-element binary vector where
//! element i is 1.0 if card i is present, 0.0 otherwise.

#![allow(dead_code)]

use crate::low_level::CardSet;

/// Dimension of card set encoding (one bit per card)
pub const CARD_SET_DIM: usize = 52;

/// Encode a CardSet as a 52-element binary vector.
///
/// Returns a Vec<f32> of length 52 where element i is 1.0 if card i is present.
pub fn encode_cardset_binary(cards: &CardSet) -> [f32; CARD_SET_DIM] {
    let mut result = [0.0f32; CARD_SET_DIM];
    let bits = cards.0;
    for i in 0..CARD_SET_DIM {
        if (bits >> i) & 1 != 0 {
            result[i] = 1.0;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};

    #[test]
    fn test_encode_empty_set() {
        let set = CardSet::empty();
        let encoded = encode_cardset_binary(&set);
        assert_eq!(encoded.len(), 52);
        assert!(encoded.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_encode_single_card() {
        let set = CardSet::empty().insert(Card::new(Suit::Spades, Rank::Two));
        let encoded = encode_cardset_binary(&set);
        assert_eq!(encoded.iter().filter(|&&x| x == 1.0).count(), 1);
    }

    #[test]
    fn test_encode_multiple_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Suit::Spades, Rank::Two))
            .insert(Card::new(Suit::Hearts, Rank::Ace))
            .insert(Card::new(Suit::Diamonds, Rank::King));
        let encoded = encode_cardset_binary(&set);
        assert_eq!(encoded.iter().filter(|&&x| x == 1.0).count(), 3);
    }

    #[test]
    fn test_encode_full_deck() {
        let deck = CardSet::new_deck();
        let encoded = encode_cardset_binary(&deck);
        assert_eq!(encoded.iter().filter(|&&x| x == 1.0).count(), 52);
    }
}

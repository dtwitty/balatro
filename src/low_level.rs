#![allow(dead_code)]
use crate::card::{Card, Rank, Suit};
use rand::Rng;
use strum::VariantArray;

/// Zobrist hashing table for CardSet.
/// Each card position has a random 64-bit value.
/// The hash of a CardSet is the XOR of all present card values.
mod zobrist {
    /// Pre-generated random values for each of the 52 card positions.
    /// Generated using a fixed seed for reproducibility.
    pub const CARD_KEYS: [u64; 52] = [
        0x9e3779b97f4a7c15, 0x6c62272e07bb0142, 0xbf58476d1ce4e5b9, 0x94d049bb133111eb,
        0xd6e8feb86659fd93, 0xcbf29ce484222325, 0x85ebca6b5a6e2d4e, 0xc2b2ae3577b4ebab,
        0x27d4eb2f165667c5, 0x165667b19e3779f9, 0xacd5ad43274593b9, 0x6eed0e9da4d94a4f,
        0x14057b7ef767814f, 0x7f4a7c15f39cc060, 0x9c4e9a5d17c0c7b1, 0xe7037ed1a0b428db,
        0x8ebc6af09c88c6e3, 0x589965cc75374cc3, 0x1d8e4e27c47d87c5, 0xde0b7a04069c774b,
        0x9fd353ab8c9b8d49, 0x4a7484aa2d73531f, 0x066b3fcb34f1c6ab, 0x84c87814a1f0ab72,
        0x8cc702081a6439ec, 0x90befffa3b1c0dc7, 0xa4506ceb80516deb, 0xbef9a3f7b2c67915,
        0xc67178f2e2b5a7ad, 0xca273eceeba26619, 0xd186b8c7676a2c0b, 0xeada7dd6d0e2e6d5,
        0xf57c0faf2dc6c7c1, 0x4f3affbf7b5d603b, 0x6b8d4571c4c23a57, 0x9a070203d6f9ba8d,
        0xa3f2453f7a0d92eb, 0xb5470917c8aa4c59, 0x8da6d7c3ed1f6a45, 0x12835b0182c7e6d7,
        0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2, 0x72be5d74f27b896f, 0x80deb1fe3b1696b1,
        0x9bdc06a725c71235, 0xc19bf1749c0e2d0b, 0xe49b69c1d08b05d5, 0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65, 0x2de92c6f592b0275, 0x4a7484aa6ea6e483,
    ];
}

/// Compute Zobrist hash for a card set.
/// This is O(popcount) but very fast due to simple XOR operations.
#[inline]
pub fn zobrist_hash(cards: CardSet) -> u64 {
    let mut hash = 0u64;
    let mut bits = cards.0;
    while bits != 0 {
        let bit_pos = bits.trailing_zeros() as usize;
        hash ^= zobrist::CARD_KEYS[bit_pos];
        bits &= bits - 1;
    }
    hash
}

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct CardSet(pub u64);

impl CardSet {
    pub fn empty() -> Self {
        CardSet(0)
    }

    pub fn new_deck() -> Self {
        let mut set = CardSet::empty();
        for suit in Suit::VARIANTS {
            for rank in Rank::VARIANTS {
                let card = Card::new(*suit, *rank);
                set = set.insert(card);
            }
        }
        set
    }

    pub fn insert(self, card: Card) -> Self {
        let index = card_to_index(card);
        let x = self.0 | 1 << index;
        CardSet(x)
    }

    pub fn insert_all(self, other: CardSet) -> Self {
        let x = self.0 | other.0;
        CardSet(x)
    }

    pub fn remove(self, card: Card) -> Self {
        let index = card_to_index(card);
        let x = self.0 & !(1 << index);
        CardSet(x)
    }

    pub fn remove_all(self, other: CardSet) -> Self {
        let x = self.0 & !other.0;
        CardSet(x)
    }

    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    pub fn iter(self) -> impl Iterator<Item = Card> + Clone {
        let mut x = self.0;
        std::iter::from_fn(move || {
            if x == 0 {
                return None;
            }
            let bit_pos = x.trailing_zeros();
            x &= !(1 << bit_pos);
            Some(index_to_card(bit_pos))
        })
    }

    /// Draw a single card from the set.
    pub fn draw(self, rng: &mut impl Rng) -> Option<(Card, Self)> {
        let num_cards = self.0.count_ones() as u64;
        if num_cards == 0 {
            return None;
        }

        let idx = rng.random_range(0..num_cards);
        let bit_pos = select(self.0, idx)?;
        let card = index_to_card(bit_pos);
        let x = self.0 & !(1 << bit_pos);
        Some((card, CardSet(x)))
    }

    /// Draw multiple cards from the set.
    /// Returns None if there are not enough cards.
    /// Returns a tuple of (drawn cards, remaining cards).
    pub fn draw_multiple(self, n: usize, rng: &mut impl Rng) -> Option<(Self, Self)> {
        if self.len() < n {
            return None;
        }

        let mut remaining = self;
        let mut drawn = CardSet::empty();
        for _ in 0..n {
            let (card, new_remaining) = remaining.draw(rng)?;
            drawn = drawn.insert(card);
            remaining = new_remaining;
        }
        Some((drawn, remaining))
    }

    pub fn combinations<const N: usize>(self) -> CombinationIterator {
        CombinationIterator::new(self.0, N)
    }

    pub fn hands(self) -> impl Iterator<Item = CardSet> + Clone {
        self.combinations::<1>()
            .chain(self.combinations::<2>())
            .chain(self.combinations::<3>())
            .chain(self.combinations::<4>())
            .chain(self.combinations::<5>())
    }

    // Returns a random hand of up to 5 cards from the set.
    pub fn random_hand(&self, rng: &mut impl Rng) -> Option<CardSet> {
        if self.len() == 0 {
            return None;
        }
        let hand_size = rng.random_range(1..=5).min(self.len());
        let (hand, _) = self.draw_multiple(hand_size, rng)?;
        Some(hand)
    }

    pub fn rank_histogram(self) -> [u8; 13] {
        let mut histogram = [0u8; 13];
        for card in self.iter() {
            let rank_index = card.rank() as usize;
            histogram[rank_index] += 1;
        }
        histogram
    }

    pub fn suit_histogram(self) -> [u8; 4] {
        let mut histogram = [0u8; 4];
        for card in self.iter() {
            let suit_index = card.suit() as usize;
            histogram[suit_index] += 1;
        }
        histogram
    }
}

#[derive(Debug, Clone)]
pub struct CombinationIterator {
    positions: [u32; 64],
    n: usize,
    k: usize,
    combination: u64,
    done: bool,
}

impl CombinationIterator {
    fn new(mask: u64, k: usize) -> Self {
        let n = mask.count_ones() as usize;
        
        if k == 0 || k > n {
            return Self {
                positions: [0; 64],
                n,
                k,
                combination: 0,
                done: true,
            };
        }

        let mut positions = [0u32; 64];
        let mut idx = 0;
        let mut bits = mask;
        while bits != 0 {
            let bit_pos = bits.trailing_zeros();
            positions[idx] = bit_pos;
            bits &= bits - 1;
            idx += 1;
        }

        let combination = (1u64 << k) - 1;

        Self {
            positions,
            n,
            k,
            combination,
            done: false,
        }
    }

    fn to_cardset(&self) -> CardSet {
        let mut result = 0u64;
        let mut comb = self.combination;
        let mut idx = 0;
        while comb != 0 {
            if comb & 1 != 0 {
                result |= 1u64 << self.positions[idx];
            }
            comb >>= 1;
            idx += 1;
        }
        CardSet(result)
    }
}

impl Iterator for CombinationIterator {
    type Item = CardSet;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let result = self.to_cardset();

        let smallest = self.combination & self.combination.wrapping_neg();
        let ripple = self.combination.wrapping_add(smallest);
        let ones = self.combination ^ ripple;
        let ones = (ones >> 2).wrapping_div(smallest);
        let next = ripple | ones;

        if next >= (1u64 << self.n) {
            self.done = true;
        } else {
            self.combination = next;
        }

        Some(result)
    }
}

fn index_to_card(index: u32) -> Card {
    let suit = Suit::VARIANTS[index as usize % 4];
    let rank = Rank::VARIANTS[index as usize / 4];
    Card::new(suit, rank)
}

fn card_to_index(card: Card) -> u32 {
    let suit_index = card.suit() as u32;
    let rank_index = card.rank() as u32;
    rank_index * 4 + suit_index
}

pub fn select(x: u64, n: u64) -> Option<u32> {
    if n >= x.count_ones() as u64 {
        return None;
    }

    let mut bits = x;
    let mut pos = 0u32;
    let mut target = n;

    // Binary search through bit positions using branchless selection
    // Process 32-bit chunks
    let lower32 = (bits & 0xFFFFFFFF).count_ones() as u64;
    let use_upper = (target >= lower32) as u64;
    pos += (use_upper * 32) as u32;
    bits >>= use_upper * 32;
    target -= use_upper * lower32;

    // Process 16-bit chunks
    let lower16 = (bits & 0xFFFF).count_ones() as u64;
    let use_upper = (target >= lower16) as u64;
    pos += (use_upper * 16) as u32;
    bits >>= use_upper * 16;
    target -= use_upper * lower16;

    // Process 8-bit chunks
    let lower8 = (bits & 0xFF).count_ones() as u64;
    let use_upper = (target >= lower8) as u64;
    pos += (use_upper * 8) as u32;
    bits >>= use_upper * 8;
    target -= use_upper * lower8;

    // Process 4-bit chunks
    let lower4 = (bits & 0xF).count_ones() as u64;
    let use_upper = (target >= lower4) as u64;
    pos += (use_upper * 4) as u32;
    bits >>= use_upper * 4;
    target -= use_upper * lower4;

    // Process 2-bit chunks
    let lower2 = (bits & 0x3).count_ones() as u64;
    let use_upper = (target >= lower2) as u64;
    pos += (use_upper * 2) as u32;
    bits >>= use_upper * 2;
    target -= use_upper * lower2;

    // Process final 2 bits
    let bit0 = (bits & 0x1) as u64;
    let use_bit1 = (target >= bit0) as u64;
    pos += use_bit1 as u32;

    Some(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank::*, Suit::*};
    use rand::SeedableRng;

    #[test]
    fn empty_set() {
        let set = CardSet::empty();
        assert_eq!(set.len(), 0);
        assert_eq!(set.0, 0);
    }

    #[test]
    fn new_deck_has_52_cards() {
        let deck = CardSet::new_deck();
        assert_eq!(deck.len(), 52);
    }

    #[test]
    fn new_deck_has_all_cards() {
        let deck = CardSet::new_deck();
        let mut count = 0;
        for suit in Suit::VARIANTS {
            for rank in Rank::VARIANTS {
                let card = Card::new(*suit, *rank);
                let idx = card_to_index(card);
                assert_eq!(deck.0 & (1 << idx), 1 << idx);
                count += 1;
            }
        }
        assert_eq!(count, 52);
    }

    #[test]
    fn insert_single_card() {
        let set = CardSet::empty();
        let card = Card::new(Spades, Ace);
        let set = set.insert(card);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn insert_idempotent() {
        let set = CardSet::empty();
        let card = Card::new(Hearts, King);
        let set = set.insert(card).insert(card).insert(card);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn insert_multiple_cards() {
        let set = CardSet::empty();
        let set = set
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn insert_all() {
        let set1 = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let set2 = CardSet::empty()
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five));
        let combined = set1.insert_all(set2);
        assert_eq!(combined.len(), 4);
    }

    #[test]
    fn insert_all_overlapping() {
        let set1 = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let set2 = CardSet::empty()
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Clubs, Five));
        let combined = set1.insert_all(set2);
        assert_eq!(combined.len(), 3);
    }

    #[test]
    fn remove_card() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let set = set.remove(Card::new(Spades, Two));
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn remove_nonexistent_card() {
        let set = CardSet::empty().insert(Card::new(Spades, Two));
        let set = set.remove(Card::new(Hearts, Three));
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn remove_all() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let to_remove = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let result = set.remove_all(to_remove);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn iter_empty() {
        let set = CardSet::empty();
        let cards: Vec<Card> = set.iter().collect();
        assert_eq!(cards.len(), 0);
    }

    #[test]
    fn iter_multiple_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, King))
            .insert(Card::new(Diamonds, Ace));
        let cards: Vec<Card> = set.iter().collect();
        assert_eq!(cards.len(), 3);
        assert!(cards.contains(&Card::new(Spades, Two)));
        assert!(cards.contains(&Card::new(Hearts, King)));
        assert!(cards.contains(&Card::new(Diamonds, Ace)));
    }

    #[test]
    fn draw_from_empty_set() {
        let set = CardSet::empty();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let result = set.draw(&mut rng);
        assert!(result.is_none());
    }

    #[test]
    fn draw_single_card() {
        let card = Card::new(Spades, Ace);
        let set = CardSet::empty().insert(card);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let result = set.draw(&mut rng);
        assert!(result.is_some());
        let (drawn, remaining) = result.unwrap();
        assert_eq!(drawn, card);
        assert_eq!(remaining.len(), 0);
    }

    #[test]
    fn draw_reduces_set_size() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let (_drawn, remaining) = set.draw(&mut rng).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn draw_multiple_success() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five));
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let result = set.draw_multiple(2, &mut rng);
        assert!(result.is_some());
        let (drawn, remaining) = result.unwrap();
        assert_eq!(drawn.len(), 2);
        assert_eq!(remaining.len(), 2);
    }

    #[test]
    fn draw_multiple_not_enough_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let result = set.draw_multiple(5, &mut rng);
        assert!(result.is_none());
    }

    #[test]
    fn draw_multiple_all_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let result = set.draw_multiple(3, &mut rng);
        assert!(result.is_some());
        let (drawn, remaining) = result.unwrap();
        assert_eq!(drawn.len(), 3);
        assert_eq!(remaining.len(), 0);
    }

    #[test]
    fn combinations_two_from_three() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let combos: Vec<CardSet> = set.combinations::<2>().collect();
        assert_eq!(combos.len(), 3);
        for combo in combos {
            assert_eq!(combo.len(), 2);
        }
    }

    #[test]
    fn combinations_one_from_five() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five))
            .insert(Card::new(Spades, Six));
        let combos: Vec<CardSet> = set.combinations::<1>().collect();
        assert_eq!(combos.len(), 5);
    }

    #[test]
    fn hands_from_three_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let all_hands: Vec<CardSet> = set.hands().collect();
        assert_eq!(all_hands.len(), 3 + 3 + 1);
    }

    #[test]
    fn random_hand_from_deck() {
        let deck = CardSet::new_deck();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let hand = deck.random_hand(&mut rng);
        assert!(hand.is_some());
        let hand = hand.unwrap();
        assert!(hand.len() >= 1);
        assert!(hand.len() <= 5);
    }

    #[test]
    fn random_hand_from_small_set() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let hand = set.random_hand(&mut rng);
        assert!(hand.is_some());
        let hand = hand.unwrap();
        assert!(hand.len() >= 1);
        assert!(hand.len() <= 2);
    }

    #[test]
    fn random_hand_from_empty() {
        let set = CardSet::empty();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let hand = set.random_hand(&mut rng);
        assert!(hand.is_none());
    }

    #[test]
    fn card_index_roundtrip() {
        for suit in Suit::VARIANTS {
            for rank in Rank::VARIANTS {
                let card = Card::new(*suit, *rank);
                let idx = card_to_index(card);
                let recovered = index_to_card(idx);
                assert_eq!(card, recovered);
            }
        }
    }

    #[test]
    fn select_function() {
        let bits = 0b1010101u64;
        assert_eq!(select(bits, 0), Some(0));
        assert_eq!(select(bits, 1), Some(2));
        assert_eq!(select(bits, 2), Some(4));
        assert_eq!(select(bits, 3), Some(6));
        assert_eq!(select(bits, 4), None);
    }

    #[test]
    fn select_out_of_bounds() {
        let bits = 0b111u64;
        assert_eq!(select(bits, 3), None);
        assert_eq!(select(bits, 100), None);
    }

    #[test]
    fn zobrist_hash_empty() {
        let set = CardSet::empty();
        assert_eq!(super::zobrist_hash(set), 0);
    }

    #[test]
    fn zobrist_hash_single_card() {
        let card = Card::new(Spades, Ace);
        let set = CardSet::empty().insert(card);
        let hash = super::zobrist_hash(set);
        // Should be non-zero for non-empty set
        assert_ne!(hash, 0);
    }

    #[test]
    fn zobrist_hash_order_independent() {
        // Inserting cards in different orders should give same hash
        let set1 = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, King))
            .insert(Card::new(Clubs, Queen));

        let set2 = CardSet::empty()
            .insert(Card::new(Hearts, King))
            .insert(Card::new(Clubs, Queen))
            .insert(Card::new(Spades, Ace));

        let set3 = CardSet::empty()
            .insert(Card::new(Clubs, Queen))
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, King));

        assert_eq!(super::zobrist_hash(set1), super::zobrist_hash(set2));
        assert_eq!(super::zobrist_hash(set2), super::zobrist_hash(set3));
    }

    #[test]
    fn zobrist_hash_different_sets_different_hashes() {
        let set1 = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, King));

        let set2 = CardSet::empty()
            .insert(Card::new(Spades, Ace))
            .insert(Card::new(Hearts, Queen));

        let set3 = CardSet::empty()
            .insert(Card::new(Diamonds, Ace))
            .insert(Card::new(Hearts, King));

        // Different sets should (almost certainly) have different hashes
        assert_ne!(super::zobrist_hash(set1), super::zobrist_hash(set2));
        assert_ne!(super::zobrist_hash(set1), super::zobrist_hash(set3));
        assert_ne!(super::zobrist_hash(set2), super::zobrist_hash(set3));
    }

    #[test]
    fn zobrist_hash_xor_property() {
        // Adding and removing the same card should return to original hash
        let card = Card::new(Spades, Ace);
        let set1 = CardSet::empty()
            .insert(Card::new(Hearts, King))
            .insert(Card::new(Clubs, Queen));

        let set2 = set1.insert(card);
        let set3 = set2.remove(card);

        assert_eq!(super::zobrist_hash(set1), super::zobrist_hash(set3));
        assert_ne!(super::zobrist_hash(set1), super::zobrist_hash(set2));
    }

    #[test]
    fn zobrist_hash_full_deck() {
        let deck = CardSet::new_deck();
        let hash = super::zobrist_hash(deck);
        // Full deck should have a valid hash
        assert_ne!(hash, 0);
    }
}

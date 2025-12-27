#![allow(dead_code)]
use crate::card::{Card, Rank, Suit};
use rand::Rng;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

/// Represents a permutation of the four suits.
/// Maps Spades -> perm[0], Clubs -> perm[1], Hearts -> perm[2], Diamonds -> perm[3]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuitPermutation {
    perm: [Suit; 4],
}

impl SuitPermutation {
    /// Create a new suit permutation
    pub fn new(spades_to: Suit, clubs_to: Suit, hearts_to: Suit, diamonds_to: Suit) -> Self {
        SuitPermutation {
            perm: [spades_to, clubs_to, hearts_to, diamonds_to],
        }
    }

    /// Identity permutation (no change)
    pub fn identity() -> Self {
        SuitPermutation::new(Suit::Spades, Suit::Clubs, Suit::Hearts, Suit::Diamonds)
    }

    /// Apply this permutation to a suit
    pub fn apply(&self, suit: Suit) -> Suit {
        match suit {
            Suit::Spades => self.perm[0],
            Suit::Clubs => self.perm[1],
            Suit::Hearts => self.perm[2],
            Suit::Diamonds => self.perm[3],
        }
    }

    /// Generate all 24 suit permutations
    pub fn all_permutations() -> Vec<SuitPermutation> {
        use Suit::*;
        let suits = [Spades, Clubs, Hearts, Diamonds];
        let mut result = Vec::with_capacity(24);

        // Generate all permutations using Heap's algorithm
        fn heap_permute(suits: &mut [Suit], k: usize, result: &mut Vec<SuitPermutation>) {
            if k == 1 {
                result.push(SuitPermutation::new(suits[0], suits[1], suits[2], suits[3]));
            } else {
                heap_permute(suits, k - 1, result);
                for i in 0..k - 1 {
                    if k % 2 == 0 {
                        suits.swap(i, k - 1);
                    } else {
                        suits.swap(0, k - 1);
                    }
                    heap_permute(suits, k - 1, result);
                }
            }
        }

        let mut suits_mut = suits;
        heap_permute(&mut suits_mut, 4, &mut result);
        result
    }
    
    /// Generate 6 representative suit permutations for faster training
    /// Provides good suit diversity with 4x less augmentation overhead
    pub fn reduced_permutations() -> Vec<SuitPermutation> {
        use Suit::*;
        vec![
            SuitPermutation::identity(),                              // Original
            SuitPermutation::new(Clubs, Diamonds, Spades, Hearts),   // Full rotation
            SuitPermutation::new(Hearts, Spades, Diamonds, Clubs),   // Double rotation
            SuitPermutation::new(Diamonds, Hearts, Clubs, Spades),   // Triple rotation
            SuitPermutation::new(Spades, Hearts, Clubs, Diamonds),   // Swap black/red
            SuitPermutation::new(Clubs, Spades, Diamonds, Hearts),   // Alternate pattern
        ]
    }
}

impl Card {
    /// Apply a suit permutation to this card
    pub fn permute_suit(self, perm: &SuitPermutation) -> Card {
        Card::new(perm.apply(self.suit()), self.rank())
    }
}

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Serialize, Deserialize)]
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

    pub fn contains(&self, card: Card) -> bool {
        let index = card_to_index(card);
        (self.0 & (1 << index)) != 0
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

    /// Apply a suit permutation to all cards in this set
    pub fn permute_suits(&self, perm: &SuitPermutation) -> CardSet {
        let mut result = CardSet::empty();
        for card in self.iter() {
            result = result.insert(card.permute_suit(perm));
        }
        result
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

pub fn index_to_card(index: u32) -> Card {
    let suit = Suit::VARIANTS[index as usize % 4];
    let rank = Rank::VARIANTS[index as usize / 4];
    Card::new(suit, rank)
}

pub fn card_to_index(card: Card) -> u32 {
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
    fn test_suit_permutation_identity() {
        let perm = SuitPermutation::identity();
        assert_eq!(perm.apply(Suit::Spades), Suit::Spades);
        assert_eq!(perm.apply(Suit::Clubs), Suit::Clubs);
        assert_eq!(perm.apply(Suit::Hearts), Suit::Hearts);
        assert_eq!(perm.apply(Suit::Diamonds), Suit::Diamonds);
    }

    #[test]
    fn test_suit_permutation_count() {
        let perms = SuitPermutation::all_permutations();
        assert_eq!(perms.len(), 24, "Should have exactly 24 permutations (4!)");
    }

    #[test]
    fn test_suit_permutation_uniqueness() {
        let perms = SuitPermutation::all_permutations();
        // Check all permutations are unique
        for i in 0..perms.len() {
            for j in (i + 1)..perms.len() {
                assert_ne!(perms[i], perms[j], "Permutations {} and {} should be different", i, j);
            }
        }
    }

    #[test]
    fn test_suit_permutation_is_valid() {
        let perms = SuitPermutation::all_permutations();
        // Each permutation should map to all 4 suits exactly once
        for perm in &perms {
            let mut mapped = vec![
                perm.apply(Suit::Spades),
                perm.apply(Suit::Clubs),
                perm.apply(Suit::Hearts),
                perm.apply(Suit::Diamonds),
            ];
            mapped.sort();
            let mut expected = vec![Suit::Spades, Suit::Clubs, Suit::Hearts, Suit::Diamonds];
            expected.sort();
            assert_eq!(mapped, expected, "Permutation should be a bijection");
        }
    }

    #[test]
    fn test_card_permute_suit() {
        let card = Card::new(Suit::Spades, Rank::Ace);
        let perm = SuitPermutation::new(Suit::Hearts, Suit::Diamonds, Suit::Clubs, Suit::Spades);
        let permuted = card.permute_suit(&perm);
        assert_eq!(permuted.suit(), Suit::Hearts);
        assert_eq!(permuted.rank(), Rank::Ace);
    }

    #[test]
    fn test_cardset_permute_suits() {
        let mut set = CardSet::empty();
        set = set.insert(Card::new(Suit::Spades, Rank::Ace));
        set = set.insert(Card::new(Suit::Spades, Rank::King));
        set = set.insert(Card::new(Suit::Hearts, Rank::Queen));

        let perm = SuitPermutation::new(Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts);
        let permuted = set.permute_suits(&perm);

        // Check that cards got remapped correctly
        assert!(permuted.contains(Card::new(Suit::Clubs, Rank::Ace)));
        assert!(permuted.contains(Card::new(Suit::Clubs, Rank::King)));
        assert!(permuted.contains(Card::new(Suit::Spades, Rank::Queen)));
        assert_eq!(permuted.len(), 3);
    }

    #[test]
    fn test_cardset_permute_preserves_size() {
        let deck = CardSet::new_deck();
        let perm = SuitPermutation::new(Suit::Diamonds, Suit::Hearts, Suit::Clubs, Suit::Spades);
        let permuted = deck.permute_suits(&perm);
        
        assert_eq!(deck.len(), 52);
        assert_eq!(permuted.len(), 52);
    }

    #[test]
    fn test_combinations_count_correct() {
        // Test that combinations produce the correct number of results
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five))
            .insert(Card::new(Spades, Six));
        
        // C(5,1) = 5
        let combos_1: Vec<_> = set.combinations::<1>().collect();
        assert_eq!(combos_1.len(), 5);
        
        // C(5,2) = 10
        let combos_2: Vec<_> = set.combinations::<2>().collect();
        assert_eq!(combos_2.len(), 10);
        
        // C(5,3) = 10
        let combos_3: Vec<_> = set.combinations::<3>().collect();
        assert_eq!(combos_3.len(), 10);
        
        // C(5,4) = 5
        let combos_4: Vec<_> = set.combinations::<4>().collect();
        assert_eq!(combos_4.len(), 5);
        
        // C(5,5) = 1
        let combos_5: Vec<_> = set.combinations::<5>().collect();
        assert_eq!(combos_5.len(), 1);
    }

    #[test]
    fn test_combinations_all_unique() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five));
        
        let combos: Vec<_> = set.combinations::<2>().collect();
        
        // Check all combinations are unique
        for i in 0..combos.len() {
            for j in (i + 1)..combos.len() {
                assert_ne!(combos[i].0, combos[j].0, 
                    "Combinations {} and {} should be different", i, j);
            }
        }
    }

    #[test]
    fn test_combinations_correct_size() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        
        let combos: Vec<_> = set.combinations::<2>().collect();
        
        // Each combination should have exactly 2 cards
        for combo in combos {
            assert_eq!(combo.len(), 2);
        }
    }

    #[test]
    fn test_combinations_contains_original_cards() {
        let card1 = Card::new(Spades, Two);
        let card2 = Card::new(Hearts, Three);
        let card3 = Card::new(Diamonds, Four);
        
        let set = CardSet::empty()
            .insert(card1)
            .insert(card2)
            .insert(card3);
        
        let combos: Vec<_> = set.combinations::<2>().collect();
        
        // Each combination should only contain cards from original set
        for combo in combos {
            for card in combo.iter() {
                assert!(card == card1 || card == card2 || card == card3,
                    "Combination contains unexpected card: {:?}", card);
            }
        }
    }

    #[test]
    fn test_combinations_specific_pairs() {
        let card1 = Card::new(Spades, Two);
        let card2 = Card::new(Hearts, Three);
        let card3 = Card::new(Diamonds, Four);
        
        let set = CardSet::empty()
            .insert(card1)
            .insert(card2)
            .insert(card3);
        
        let combos: Vec<_> = set.combinations::<2>().collect();
        
        // Expected pairs: {1,2}, {1,3}, {2,3}
        let expected_pairs = vec![
            CardSet::empty().insert(card1).insert(card2),
            CardSet::empty().insert(card1).insert(card3),
            CardSet::empty().insert(card2).insert(card3),
        ];
        
        assert_eq!(combos.len(), 3);
        for expected in &expected_pairs {
            assert!(combos.contains(expected), 
                "Missing expected combination");
        }
    }

    #[test]
    fn test_combinations_empty_set() {
        let set = CardSet::empty();
        let combos: Vec<_> = set.combinations::<1>().collect();
        assert_eq!(combos.len(), 0);
    }

    #[test]
    fn test_combinations_k_greater_than_n() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        
        let combos: Vec<_> = set.combinations::<5>().collect();
        assert_eq!(combos.len(), 0, "Should return empty when k > n");
    }

    #[test]
    fn test_combinations_single_card() {
        let card = Card::new(Spades, Ace);
        let set = CardSet::empty().insert(card);
        
        let combos: Vec<_> = set.combinations::<1>().collect();
        assert_eq!(combos.len(), 1);
        assert_eq!(combos[0].len(), 1);
        assert!(combos[0].contains(card));
    }

    #[test]
    fn test_hands_iterator_produces_all_sizes() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        
        let all_hands: Vec<_> = set.hands().collect();
        
        // Should have C(3,1) + C(3,2) + C(3,3) = 3 + 3 + 1 = 7
        assert_eq!(all_hands.len(), 7);
        
        // Check we have hands of each size
        let size_1 = all_hands.iter().filter(|h| h.len() == 1).count();
        let size_2 = all_hands.iter().filter(|h| h.len() == 2).count();
        let size_3 = all_hands.iter().filter(|h| h.len() == 3).count();
        
        assert_eq!(size_1, 3);
        assert_eq!(size_2, 3);
        assert_eq!(size_3, 1);
    }

    #[test]
    fn test_hands_from_full_deck() {
        let deck = CardSet::new_deck();
        let all_hands: Vec<_> = deck.hands().collect();
        
        // C(52,1) + C(52,2) + C(52,3) + C(52,4) + C(52,5)
        // = 52 + 1326 + 22100 + 270725 + 2598960 = 2893163
        let expected = 52 + 1326 + 22100 + 270725 + 2598960;
        assert_eq!(all_hands.len(), expected);
    }

    #[test]
    fn test_combinations_deterministic() {
        // Multiple runs should produce same order
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        
        let combos1: Vec<_> = set.combinations::<2>().collect();
        let combos2: Vec<_> = set.combinations::<2>().collect();
        
        assert_eq!(combos1.len(), combos2.len());
        for i in 0..combos1.len() {
            assert_eq!(combos1[i].0, combos2[i].0,
                "Order should be deterministic");
        }
    }
}

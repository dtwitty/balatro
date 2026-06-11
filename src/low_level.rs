use crate::card::{Card, Rank, Suit};
use rand::Rng;
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct CardSet(pub u64);

impl CardSet {
    #[inline(always)]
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

    #[inline(always)]
    pub fn insert(self, card: Card) -> Self {
        let index = card_to_index(card);
        let x = self.0 | 1 << index;
        CardSet(x)
    }

    #[inline(always)]
    pub fn insert_all(self, other: CardSet) -> Self {
        let x = self.0 | other.0;
        CardSet(x)
    }

    #[inline(always)]
    pub fn remove_all(self, other: CardSet) -> Self {
        let x = self.0 & !other.0;
        CardSet(x)
    }

    #[inline(always)]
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

    /// Draw multiple cards from the set.
    /// Returns None if there are not enough cards.
    /// Returns a tuple of (drawn cards, remaining cards).
    #[inline]
    pub fn draw_multiple(self, n: usize, rng: &mut impl Rng) -> Option<(Self, Self)> {
        let num_cards = self.0.count_ones() as usize;
        if num_cards < n {
            return None;
        }

        // Optimized: select n random bit positions directly
        let mut remaining = self.0;
        let mut drawn = 0u64;
        let mut cards_left = num_cards as u64;
        
        for _ in 0..n {
            let idx = rng.random_range(0..cards_left);
            let bit_pos = select(remaining, idx).unwrap();
            let bit = 1u64 << bit_pos;
            drawn |= bit;
            remaining &= !bit;
            cards_left -= 1;
        }
        
        Some((CardSet(drawn), CardSet(remaining)))
    }

    pub fn hands(self) -> HandsIterator {
        HandsIterator::new(self.0)
    }
}

/// Single-state-machine iterator over all 1-to-5 card subsets of a
/// `CardSet`, in ascending hand-size order. One `done` flag and one Gosper
/// state, rather than a 5-deep `Chain` of per-size combination iterators.
/// See experiment 011.
#[derive(Debug, Clone, Copy)]
pub struct HandsIterator {
    /// Precomputed single-bit masks for each set bit of the original input
    /// (in ascending position order). `bit_masks[i] = 1u64 << pos_i` where
    /// `pos_i` is the position of the i-th set bit. Sized for hands (≤8
    /// cards); see `HandsIterator::new` debug_assert.
    bit_masks: [u64; 8],
    n: u8,           // popcount of input mask, cached
    k: u8,           // current hand size (1..=5)
    combination: u64,
    done: bool,
}

impl HandsIterator {
    #[inline]
    fn new(mask: u64) -> Self {
        let n = mask.count_ones() as u8;
        debug_assert!(
            n <= 8,
            "HandsIterator only supports masks with up to 8 set bits, got {}",
            n
        );
        if n == 0 {
            return Self {
                bit_masks: [0; 8],
                n,
                k: 6,
                combination: 0,
                done: true,
            };
        }
        // Walk the set bits low-to-high. Each iter peels off the lowest
        // remaining bit. Done once at construction; amortized across
        // C(n,1..=5) `to_cardset` calls.
        let mut bit_masks = [0u64; 8];
        let mut m = mask;
        let mut i = 0;
        while m != 0 {
            let lowest = m & m.wrapping_neg();
            bit_masks[i] = lowest;
            m ^= lowest;
            i += 1;
        }
        Self {
            bit_masks,
            n,
            k: 1,
            combination: 1, // (1 << 1) - 1
            done: false,
        }
    }

    /// Map the current `combination` bits onto card positions from the
    /// original mask using the precomputed `bit_masks`. Iterates exactly k
    /// times (one per set bit of `combination`); the bit-mask loads are
    /// independent so LLVM can issue them in parallel — no serial dep
    /// through a `remaining_mask` chain (the old hot-path bottleneck).
    #[inline(always)]
    fn to_cardset(&self) -> CardSet {
        let mut result = 0u64;
        let mut comb = self.combination;
        while comb != 0 {
            let i = comb.trailing_zeros() as usize;
            result |= self.bit_masks[i];
            comb &= comb - 1;
        }
        CardSet(result)
    }

    /// Advance the Gosper state to the next combination, rolling over to the
    /// next hand size `k` (and setting `done`) when the current `k` is
    /// exhausted. Shared by `next` and `next_with_score`.
    #[inline(always)]
    fn advance(&mut self) {
        let smallest = self.combination & self.combination.wrapping_neg();
        let ripple = self.combination.wrapping_add(smallest);
        let ones = self.combination ^ ripple;
        let ones = (ones >> 2) / smallest;
        let next_comb = ripple | ones;

        if next_comb < (1u64 << self.n) {
            self.combination = next_comb;
        } else {
            // Current k exhausted — advance to the next valid k. We stop
            // at k > 5 (the game cap) or k > n (not enough cards left).
            self.k += 1;
            if self.k > 5 || self.k > self.n {
                self.done = true;
            } else {
                self.combination = (1u64 << self.k) - 1;
            }
        }
    }

    /// Like `next`, but returns the subset's score alongside it via the fused
    /// `mask_and_score` (064 #2): one bit-walk builds the `CardSet` and its LUT
    /// score together, vs `next()` + `score_hand()` walking the bits twice.
    /// Byte-identical to `(next(), score_hand(that))`. Used by the rollout's hot
    /// greedy scan.
    #[inline]
    pub fn next_with_score(&mut self) -> Option<(CardSet, u16)> {
        if self.done {
            return None;
        }
        let (mask, score) =
            crate::hand_lut::mask_and_score(&self.bit_masks, self.combination, self.k as usize);
        self.advance();
        Some((CardSet(mask), score))
    }
}

impl Iterator for HandsIterator {
    type Item = CardSet;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let result = self.to_cardset();
        self.advance();
        Some(result)
    }
}

#[inline(always)]
fn index_to_card(index: u32) -> Card {
    let suit = Suit::VARIANTS[index as usize % 4];
    let rank = Rank::VARIANTS[index as usize / 4];
    Card::new(suit, rank)
}

#[inline(always)]
fn card_to_index(card: Card) -> u32 {
    let suit_index = card.suit() as u32;
    let rank_index = card.rank() as u32;
    rank_index * 4 + suit_index
}

/// Returns the bit position of the `n`-th set bit of `x` (0-indexed), or
/// `None` if `x` has `≤ n` set bits. Branchless binary search over bit
/// chunks; internal helper for `draw_multiple`.
#[inline(always)]
fn select(x: u64, n: u64) -> Option<u32> {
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
    fn next_with_score_matches_next_plus_score_hand() {
        // 064 #2: the fused scored iterator must yield exactly the same
        // (CardSet, score) sequence as the plain iterator + score_hand, for
        // every hand size 1..=8 (the game's hand-size range).
        use crate::game::score_hand;
        let deck = CardSet::new_deck();
        let cards: Vec<_> = deck.iter().collect();
        for n in 1..=8usize {
            let mask = cards[..n]
                .iter()
                .fold(CardSet::empty(), |s, &c| s.insert(c));
            let plain: Vec<(CardSet, u16)> =
                mask.hands().map(|h| (h, score_hand(h))).collect();
            let mut it = mask.hands();
            let mut fused: Vec<(CardSet, u16)> = Vec::new();
            while let Some(pair) = it.next_with_score() {
                fused.push(pair);
            }
            assert_eq!(plain, fused, "mismatch for hand size {n}");
        }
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
    fn hands_from_three_cards() {
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four));
        let all_hands: Vec<CardSet> = set.hands().collect();
        assert_eq!(all_hands.len(), 3 + 3 + 1);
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
    fn select_full_u64() {
        // Test with all 52 card bits set
        let deck = CardSet::new_deck();
        // Select first, middle, and last card
        assert_eq!(select(deck.0, 0), Some(0));
        assert_eq!(select(deck.0, 25), Some(25));
        assert_eq!(select(deck.0, 51), Some(51));
        assert_eq!(select(deck.0, 52), None);
    }

    #[test]
    fn hands_five_card_count() {
        // 5 cards should have C(5,1) + C(5,2) + C(5,3) + C(5,4) + C(5,5) = 5+10+10+5+1 = 31 hands
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five))
            .insert(Card::new(Spades, Six));
        let all_hands: Vec<CardSet> = set.hands().collect();
        assert_eq!(all_hands.len(), 31);
    }

    #[test]
    fn hands_eight_card_count() {
        // 8 cards: C(8,1)+C(8,2)+C(8,3)+C(8,4)+C(8,5) = 8+28+56+70+56 = 218
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three))
            .insert(Card::new(Diamonds, Four))
            .insert(Card::new(Clubs, Five))
            .insert(Card::new(Spades, Six))
            .insert(Card::new(Hearts, Seven))
            .insert(Card::new(Diamonds, Eight))
            .insert(Card::new(Clubs, Nine));
        let all_hands: Vec<CardSet> = set.hands().collect();
        assert_eq!(all_hands.len(), 218);
    }

}

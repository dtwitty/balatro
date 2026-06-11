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
    pub fn remove(self, card: Card) -> Self {
        let index = card_to_index(card);
        let x = self.0 & !(1 << index);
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

    /// Draw a single card from the set.
    #[inline]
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

    /// 059 — Common-random-numbers draw. The cards drawn are a deterministic
    /// function of (`scenario`, deck contents) ONLY: independent of how the deck
    /// was reached and of how many cards were drawn before. So two moves drawing
    /// from the *same* deck under the *same* scenario see the same cards come out
    /// (a 3-card and a 5-card draw share the same prefix). Reusing this across a
    /// fixed pool of scenarios couples sibling-move value estimates at the root,
    /// collapsing the draw-luck variance that swamps the ~0.002 win-prob Q-gaps
    /// between good moves (see experiments/059-crn.md). Marginally over scenarios
    /// the draw is unbiased — it is the *same* sequential selection as
    /// `draw_multiple`, just from a stream re-seeded from (scenario, deck).
    #[inline]
    pub fn draw_multiple_crn(self, n: usize, scenario: u64) -> Option<(Self, Self)> {
        // splitmix64 finalizer over the deck bits, salted by the scenario, so
        // adjacent decks (differing by one card) give uncorrelated streams.
        let mut z = self.0.wrapping_add(scenario).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mut local = wyrand::WyRand::new(z);
        self.draw_multiple(n, &mut local)
    }

    pub fn combinations<const N: usize>(self) -> CombinationIterator {
        CombinationIterator::new(self.0, N)
    }

    pub fn hands(self) -> HandsIterator {
        HandsIterator::new(self.0)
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

/// Compact combination iterator. Stores the original mask and computes
/// positions on-the-fly via Gosper's hack on `combination`.
#[derive(Debug, Clone, Copy)]
pub struct CombinationIterator {
    mask: u64,        // Original card positions
    combination: u64, // Current selection (indices into popcount)
    n: u8,            // Number of cards in mask
    done: bool,
}

impl CombinationIterator {
    fn new(mask: u64, k: usize) -> Self {
        let n = mask.count_ones() as u8;

        if k == 0 || k as u8 > n {
            return Self {
                mask,
                combination: 0,
                n,
                done: true,
            };
        }

        Self {
            mask,
            combination: (1u64 << k) - 1,
            n,
            done: false,
        }
    }

    /// Convert combination bits to actual card positions
    /// Uses the mask to map selection indices to card bits
    #[inline(always)]
    fn to_cardset(&self) -> CardSet {
        let mut result = 0u64;
        let mut comb = self.combination;
        let mut remaining_mask = self.mask;
        
        while comb != 0 {
            // Extract the lowest set bit from remaining_mask
            let lowest_bit = remaining_mask & remaining_mask.wrapping_neg();
            
            // If this index is selected in combination, add to result
            // Use branchless selection: mask with -(comb & 1) which is all 1s or all 0s
            let select_mask = (comb & 1).wrapping_neg();
            result |= lowest_bit & select_mask;
            
            // Move to next card in mask and combination
            remaining_mask ^= lowest_bit;
            comb >>= 1;
        }
        
        CardSet(result)
    }
}

impl Iterator for CombinationIterator {
    type Item = CardSet;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let result = self.to_cardset();

        // Gosper's hack for next combination
        let smallest = self.combination & self.combination.wrapping_neg();
        if smallest == 0 {
            // Edge case: combination is 0, we're done
            self.done = true;
            return Some(result);
        }
        let ripple = self.combination.wrapping_add(smallest);
        let ones = self.combination ^ ripple;
        let ones = (ones >> 2) / smallest;
        let next = ripple | ones;

        if next >= (1u64 << self.n) {
            self.done = true;
        } else {
            self.combination = next;
        }

        Some(result)
    }
}

/// Single-state-machine iterator over all 1-to-5 card subsets of a
/// `CardSet`. Equivalent to `combinations::<1>().chain(<2>).chain(<3>)
/// .chain(<4>).chain(<5>)` but with one `done` flag and one Gosper
/// state instead of a 5-deep `Chain` type. See experiment 011.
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

#[inline(always)]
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

    // ---- 059 common-random-numbers draw ----

    #[test]
    fn crn_draw_is_deterministic_in_scenario_and_deck() {
        let deck = CardSet::new_deck();
        let a = deck.draw_multiple_crn(5, 12345).unwrap();
        let b = deck.draw_multiple_crn(5, 12345).unwrap();
        assert_eq!(a.0 .0, b.0 .0, "same (scenario, deck) ⇒ identical draw");
        assert_eq!(a.1 .0, b.1 .0);
    }

    #[test]
    fn crn_draw_couples_siblings_nested_prefix() {
        // The whole point of CRN: from the SAME deck under the SAME scenario, a
        // smaller draw is a SUBSET of a larger draw (the same cards come off the
        // top of the deck). This is what couples a 3-card play with a 5-card play.
        let deck = CardSet::new_deck();
        let (small, _) = deck.draw_multiple_crn(3, 999).unwrap();
        let (large, _) = deck.draw_multiple_crn(5, 999).unwrap();
        assert_eq!(small.len(), 3);
        assert_eq!(large.len(), 5);
        assert_eq!(small.0 & large.0, small.0, "3-card draw ⊆ 5-card draw");
    }

    #[test]
    fn crn_distinct_scenarios_generally_differ() {
        // Different scenarios should (almost always) draw different cards — this
        // is what makes a pool of M scenarios cover the draw distribution.
        let deck = CardSet::new_deck();
        let base = deck.draw_multiple_crn(5, 0).unwrap().0 .0;
        let differ = (1..32).any(|s| deck.draw_multiple_crn(5, s).unwrap().0 .0 != base);
        assert!(differ, "a pool of scenarios must not all draw identically");
    }

    #[test]
    fn crn_draw_count_and_partition_are_valid() {
        // Same invariants draw_multiple guarantees: exactly n drawn, drawn and
        // remaining partition the deck with no overlap.
        let deck = CardSet::new_deck();
        for n in 1..=8 {
            let (drawn, remaining) = deck.draw_multiple_crn(n, 7).unwrap();
            assert_eq!(drawn.len(), n);
            assert_eq!(drawn.0 & remaining.0, 0, "drawn ∩ remaining = ∅");
            assert_eq!(drawn.0 | remaining.0, deck.0, "drawn ∪ remaining = deck");
        }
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
    fn combinations_k_equals_n() {
        // When k == n, should yield exactly one combination (the full set)
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let combos: Vec<CardSet> = set.combinations::<2>().collect();
        assert_eq!(combos.len(), 1);
        assert_eq!(combos[0], set);
    }

    #[test]
    fn combinations_k_greater_than_n() {
        // When k > n, should yield no combinations
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two));
        let combos: Vec<CardSet> = set.combinations::<3>().collect();
        assert_eq!(combos.len(), 0);
    }

    #[test]
    fn combinations_k_zero() {
        // When k == 0, should yield no combinations
        let set = CardSet::empty()
            .insert(Card::new(Spades, Two))
            .insert(Card::new(Hearts, Three));
        let combos: Vec<CardSet> = set.combinations::<0>().collect();
        assert_eq!(combos.len(), 0);
    }

    #[test]
    fn combinations_empty_set() {
        let set = CardSet::empty();
        let combos: Vec<CardSet> = set.combinations::<1>().collect();
        assert_eq!(combos.len(), 0);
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

use crate::card::{Card, Rank, Suit};
use arrayvec::ArrayVec;
use itertools::Itertools;
use rand::Rng;
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct CardSet(pub u64);

impl CardSet {
    pub fn empty() -> Self {
        CardSet(0)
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
        let bit_pos = select(self.0, idx);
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

    pub fn combinations<const N: usize>(self) -> impl Iterator<Item = CardSet> + Clone {
        self.iter().array_combinations::<N>().map(|cards| {
            let mut set = CardSet::empty();
            for card in cards {
                set = set.insert(card);
            }
            set
        })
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
        let hand_size = rng.random_range(1..=5).min(self.len());
        let (hand, _) = self.draw_multiple(hand_size, rng)?;
        Some(hand)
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

pub fn select(x: u64, mut n: u64) -> u32 {
    // Masks used for parallel prefix sums
    const M1: u64 = 0x5555_5555_5555_5555;
    const M2: u64 = 0x3333_3333_3333_3333;
    const M4: u64 = 0x0f0f_0f0f_0f0f_0f0f;
    const M8: u64 = 0x00ff_00ff_00ff_00ff;
    const M16: u64 = 0x0000_ffff_0000_ffff;

    let v = x;

    // Parallel bitcount tree
    let c1 = v - ((v >> 1) & M1);
    let c2 = (c1 & M2) + ((c1 >> 2) & M2);
    let c4 = (c2 + (c2 >> 4)) & M4;
    let c8 = (c4 + (c4 >> 8)) & M8;
    let c16 = (c8 + (c8 >> 16)) & M16;
    let c32 = c16 + (c16 >> 32); // full prefix popcount per bit position

    // Now do a branchless binary search to find the bit where prefix > n
    let mut pos = 0u64;

    // test 32-bit half
    let t = ((c32 >> pos) & 0xFFFF_FFFF) as u64;
    let step = ((t <= n) as u64) * 32;
    pos += step;

    // test 16-bit quarter
    let t = ((c16 >> pos) & 0xFFFF) as u64;
    let step = ((t <= n) as u64) * 16;
    pos += step;

    // test 8-bit block
    let t = ((c8 >> pos) & 0xFF) as u64;
    let step = ((t <= n) as u64) * 8;
    pos += step;

    // test 4-bit block
    let t = ((c4 >> pos) & 0xF) as u64;
    let step = ((t <= n) as u64) * 4;
    pos += step;

    // test 2-bit block
    let t = ((c2 >> pos) & 0x3) as u64;
    let step = ((t <= n) as u64) * 2;
    pos += step;

    // final bit
    let t = ((v >> pos) & 1) as u64;
    let step = ((t <= n) as u64);
    pos += step;

    pos as u32
}

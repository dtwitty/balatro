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

pub fn select(x: u64, n: u64) -> Option<u32> {
    if n >= x.count_ones() as u64 {
        return None;
    }

    let mut count = 0;
    for i in 0..64 {
        if (x & (1 << i)) != 0 {
            if count == n {
                return Some(i as u32);
            }
            count += 1;
        }
    }

    None
}

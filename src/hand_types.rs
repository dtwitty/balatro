//! Shared definition of [`HandType`] and its associated chip/mult tables.
//!
//! Included by both `build.rs` (via `#[path]`) and the runtime crate (via
//! `mod hand_types;` in `main.rs`) so the enum's variants and discriminants
//! cannot drift between LUT generation and lookup. Keep this file
//! dependency-free (std + derive macros only) so it stays includable from
//! `build.rs`, which has no Cargo dependencies of its own.

#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum HandType {
    HighCard = 0,
    Pair = 1,
    TwoPair = 2,
    ThreeOfAKind = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    FourOfAKind = 7,
    StraightFlush = 8,
}

impl HandType {
    /// Inverse of `*self as u8`. Used by the runtime LUT loader, where the
    /// LUT stores `u8` discriminants. `#[allow(dead_code)]` because build.rs
    /// includes this same file but never calls this function (it only goes
    /// HandType→u8 during LUT generation).
    #[allow(dead_code)]
    #[inline]
    pub fn from_u8(val: u8) -> Self {
        match val {
            0 => HandType::HighCard,
            1 => HandType::Pair,
            2 => HandType::TwoPair,
            3 => HandType::ThreeOfAKind,
            4 => HandType::Straight,
            5 => HandType::Flush,
            6 => HandType::FullHouse,
            7 => HandType::FourOfAKind,
            8 => HandType::StraightFlush,
            _ => unreachable!(),
        }
    }

    /// Human-friendly name for display (advisor/teaching output). `Debug`
    /// gives `FullHouse`/`ThreeOfAKind`; this spaces them for readers.
    /// `#[allow(dead_code)]` because build.rs includes this file but never
    /// calls it (same reason as `from_u8`).
    #[allow(dead_code)]
    pub fn label(&self) -> &'static str {
        match self {
            HandType::HighCard => "High Card",
            HandType::Pair => "Pair",
            HandType::TwoPair => "Two Pair",
            HandType::ThreeOfAKind => "Three of a Kind",
            HandType::Straight => "Straight",
            HandType::Flush => "Flush",
            HandType::FullHouse => "Full House",
            HandType::FourOfAKind => "Four of a Kind",
            HandType::StraightFlush => "Straight Flush",
        }
    }

    pub fn base_chips(&self) -> u32 {
        match self {
            HandType::HighCard => 5,
            HandType::Pair => 10,
            HandType::TwoPair => 20,
            HandType::ThreeOfAKind => 30,
            HandType::Straight => 30,
            HandType::Flush => 35,
            HandType::FullHouse => 40,
            HandType::FourOfAKind => 60,
            HandType::StraightFlush => 100,
        }
    }

    pub fn base_mult(&self) -> u32 {
        match self {
            HandType::HighCard => 1,
            HandType::Pair => 2,
            HandType::TwoPair => 2,
            HandType::ThreeOfAKind => 3,
            HandType::Straight => 4,
            HandType::Flush => 4,
            HandType::FullHouse => 4,
            HandType::FourOfAKind => 7,
            HandType::StraightFlush => 8,
        }
    }
}

#![allow(dead_code)]

use crate::hand_lut;
use crate::low_level::{zobrist_hash, CardSet};
use wyrand::WyRand;

/// Additional Zobrist keys for non-card state components.
/// These are XORed with the card-based hash to create unique state identifiers.
mod state_zobrist {
    /// Keys for score values (we hash score / 16 to reduce table size)
    pub const SCORE_KEYS: [u64; 256] = [
        0x123456789abcdef0, 0x23456789abcdef01, 0x3456789abcdef012, 0x456789abcdef0123,
        0x56789abcdef01234, 0x6789abcdef012345, 0x789abcdef0123456, 0x89abcdef01234567,
        0x9abcdef012345678, 0xabcdef0123456789, 0xbcdef0123456789a, 0xcdef0123456789ab,
        0xdef0123456789abc, 0xef0123456789abcd, 0xf0123456789abcde, 0x0123456789abcdef,
        0x1032547698badcfe, 0x2143658709cbedaf, 0x32547698badcfe10, 0x43658709cbedef21,
        0x547698badcfe1032, 0x658709cbedef2143, 0x7698badcfe103254, 0x8709cbedef214365,
        0x98badcfe10325476, 0x09cbedef21436587, 0xbadcfe1032547698, 0xcbedef2143658709,
        0xdcfe103254769bad, 0xedef214365870cbe, 0xfe10325476980bad, 0xef21436587090cbe,
        0xf0e1d2c3b4a59687, 0x0f1e2d3c4b5a6978, 0x1e2d3c4b5a697800, 0x2d3c4b5a69780f1e,
        0x3c4b5a69780f1e2d, 0x4b5a69780f1e2d3c, 0x5a69780f1e2d3c4b, 0x69780f1e2d3c4b5a,
        0x780f1e2d3c4b5a69, 0x80f1e2d3c4b5a697, 0x0f1e2d3c4b5a6978, 0x1e2d3c4b5a69780f,
        0x2d3c4b5a69780f1e, 0x3c4b5a69780f1e2d, 0x4b5a69780f1e2d3c, 0x5a69780f1e2d3c4b,
        0xa1b2c3d4e5f60718, 0xb2c3d4e5f6071829, 0xc3d4e5f60718293a, 0xd4e5f60718293a4b,
        0xe5f60718293a4b5c, 0xf60718293a4b5c6d, 0x0718293a4b5c6d7e, 0x18293a4b5c6d7e8f,
        0x293a4b5c6d7e8f90, 0x3a4b5c6d7e8f90a1, 0x4b5c6d7e8f90a1b2, 0x5c6d7e8f90a1b2c3,
        0x6d7e8f90a1b2c3d4, 0x7e8f90a1b2c3d4e5, 0x8f90a1b2c3d4e5f6, 0x90a1b2c3d4e5f607,
        0xfedcba9876543210, 0xedcba9876543210f, 0xdcba9876543210fe, 0xcba9876543210fed,
        0xba9876543210fedc, 0xa9876543210fedcb, 0x9876543210fedcba, 0x876543210fedcba9,
        0x76543210fedcba98, 0x6543210fedcba987, 0x543210fedcba9876, 0x43210fedcba98765,
        0x3210fedcba987654, 0x210fedcba9876543, 0x10fedcba98765432, 0x0fedcba987654321,
        0xaaaaaaaaaaaaaaaa, 0xbbbbbbbbbbbbbbbb, 0xcccccccccccccccc, 0xdddddddddddddddd,
        0xeeeeeeeeeeeeeeee, 0xffffffffffffffff, 0x1111111111111111, 0x2222222222222222,
        0x3333333333333333, 0x4444444444444444, 0x5555555555555555, 0x6666666666666666,
        0x7777777777777777, 0x8888888888888888, 0x9999999999999999, 0x0000000000000001,
        0x1234567890abcdef, 0x2345678901abcdef, 0x3456789012abcdef, 0x4567890123abcdef,
        0x5678901234abcdef, 0x6789012345abcdef, 0x7890123456abcdef, 0x8901234567abcdef,
        0x9012345678abcdef, 0x0123456789abcdef, 0xfedcba0987654321, 0xedcba09876543210,
        0xdcba098765432100, 0xcba0987654321000, 0xba09876543210000, 0xa098765432100000,
        0x0987654321000000, 0x9876543210000000, 0x8765432100000000, 0x7654321000000000,
        0x6543210000000000, 0x5432100000000000, 0x4321000000000000, 0x3210000000000000,
        0x2100000000000000, 0x1000000000000000, 0x0000000000000000, 0xdeadbeefcafebabe,
        0xcafebabedeadbeef, 0xbeefcafedeadbabe, 0xbabedeadbeefcafe, 0xdeadbabecafebeef,
        0xbeefdead00000000, 0xcafebabe00000000, 0xdeadbeef00000000, 0x00000000deadbeef,
        0x00000000cafebabe, 0x00000000beefdead, 0x0123456789abcdef, 0xfedcba9876543210,
        0x0f1e2d3c4b5a6978, 0xf0e1d2c3b4a59687, 0x13579bdf2468ace0, 0x2468ace013579bdf,
        0x369cf258147ad0be, 0x48bf26d159e037ac, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x7cf2036ae49b158d, 0x8d03147bf5ac269e, 0x9e14258c06bd37af, 0xaf25369d17ce48b0,
        0xb03647ae28df59c1, 0xc14758bf39e06ad2, 0xd25869c04af17be3, 0xe3697ad15b028cf4,
        0xf47a8be26c139d05, 0x058b9cf37d24ae16, 0x169cad048e35bf27, 0x27adbe159f46c038,
        0x38becf26a057d149, 0x49cfd037b168e25a, 0x5ad0e148c279f36b, 0x6be1f259d38a047c,
        0x8e03258d17df49ae, 0x9f14369e28e05abf, 0xa02547af39f16bc0, 0xb13658b04a027cd1,
        0xc24769c15b138de2, 0xd3587ad26c249ef3, 0xe4698be37d35af04, 0xf57a9cf48e46b015,
        0x068badf59f57c126, 0x179cbef6a068d237, 0x28adcf07b179e348, 0x39bed018c28af459,
        0x4acfe129d39b056a, 0x5bd0f23ae4ac167b, 0x6ce1034bf5bd278c, 0x7df2145c06ce389d,
    ];

    /// Keys for hands_left (0-15)
    pub const HANDS_LEFT_KEYS: [u64; 16] = [
        0xf0f0f0f0f0f0f0f0, 0xe1e1e1e1e1e1e1e1, 0xd2d2d2d2d2d2d2d2, 0xc3c3c3c3c3c3c3c3,
        0xb4b4b4b4b4b4b4b4, 0xa5a5a5a5a5a5a5a5, 0x96969696969696, 0x8787878787878787,
        0x7878787878787878, 0x6969696969696969, 0x5a5a5a5a5a5a5a5a, 0x4b4b4b4b4b4b4b4b,
        0x3c3c3c3c3c3c3c3c, 0x2d2d2d2d2d2d2d2d, 0x1e1e1e1e1e1e1e1e, 0x0f0f0f0f0f0f0f0f,
    ];

    /// Keys for discards_left (0-15)
    pub const DISCARDS_LEFT_KEYS: [u64; 16] = [
        0x0a0a0a0a0a0a0a0a, 0x1b1b1b1b1b1b1b1b, 0x2c2c2c2c2c2c2c2c, 0x3d3d3d3d3d3d3d3d,
        0x4e4e4e4e4e4e4e4e, 0x5f5f5f5f5f5f5f5f, 0x6060606060606060, 0x7171717171717171,
        0x8282828282828282, 0x9393939393939393, 0xa4a4a4a4a4a4a4a4, 0xb5b5b5b5b5b5b5b5,
        0xc6c6c6c6c6c6c6c6, 0xd7d7d7d7d7d7d7d7, 0xe8e8e8e8e8e8e8e8, 0xf9f9f9f9f9f9f9f9,
    ];
}

pub enum Outcome {
    Win,
    Loss,
    Undecided,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct BalatroState {
    pub target_score: u16,
    pub score: u16,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand: CardSet,
    pub deck: CardSet,
    /// Precomputed Zobrist hash for fast equality checks and hash map lookups.
    /// This captures: hand cards, score bucket, hands_left, discards_left.
    /// Note: deck is intentionally NOT included - we only care about observable state.
    zobrist_hash: u64,
}

impl std::hash::Hash for BalatroState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.zobrist_hash.hash(state);
    }
}

impl BalatroState {
    /// Compute the Zobrist hash for this state.
    /// We hash: hand cards, score bucket, hands_left, discards_left.
    /// We intentionally exclude deck to allow transposition detection.
    fn compute_zobrist_hash(hand: CardSet, score: u16, hands_left: u8, discards_left: u8) -> u64 {
        let mut hash = zobrist_hash(hand);
        // Hash score in buckets of 16 to reduce sensitivity to exact score
        let score_bucket = (score / 16) as usize % 256;
        hash ^= state_zobrist::SCORE_KEYS[score_bucket];
        hash ^= state_zobrist::HANDS_LEFT_KEYS[(hands_left as usize) % 16];
        hash ^= state_zobrist::DISCARDS_LEFT_KEYS[(discards_left as usize) % 16];
        hash
    }

    /// Create a new BalatroState with precomputed Zobrist hash.
    pub fn new(
        target_score: u16,
        score: u16,
        discards_left: u8,
        hands_left: u8,
        hand: CardSet,
        deck: CardSet,
    ) -> Self {
        let zobrist_hash = Self::compute_zobrist_hash(hand, score, hands_left, discards_left);
        Self {
            target_score,
            score,
            discards_left,
            hands_left,
            hand,
            deck,
            zobrist_hash,
        }
    }

    /// Get the precomputed Zobrist hash.
    #[inline]
    pub fn zobrist(&self) -> u64 {
        self.zobrist_hash
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalatroMove {
    Play(CardSet),
    Discard(CardSet),
}

impl BalatroState {
    pub fn outcome(&self) -> Outcome {
        if self.score >= self.target_score {
            Outcome::Win
        } else if self.hands_left == 0 {
            Outcome::Loss
        } else {
            Outcome::Undecided
        }
    }

    pub fn legal_moves(&self) -> impl Iterator<Item = BalatroMove> + Clone {
        let hands = self.hand.hands();
        hands.flat_map(|hand| {
            [
                Some(BalatroMove::Play(hand)),
                if self.discards_left > 0 {
                    Some(BalatroMove::Discard(hand))
                } else {
                    None
                },
            ]
            .into_iter()
            .flatten()
        })
    }

    pub fn apply_move(&self, mv: BalatroMove, rng: &mut WyRand) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score.saturating_add(score_hand(hand));
                let hands_left = self.hands_left - 1;
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState::new(
                    self.target_score,
                    score,
                    self.discards_left,
                    hands_left,
                    new_hand,
                    new_deck,
                )
            }

            Discard(hand) => {
                let discards_left = self.discards_left - 1;
                let (new_cards, new_deck) = self.deck.draw_multiple(hand.len(), rng).unwrap();
                let new_hand = self.hand.remove_all(hand).insert_all(new_cards);
                BalatroState::new(
                    self.target_score,
                    self.score,
                    discards_left,
                    self.hands_left,
                    new_hand,
                    new_deck,
                )
            }
        }
    }

    pub fn terminal_reward(&self) -> f64 {
        if self.score >= self.target_score {
            1.0
        } else {
            0.0
        }
    }

    pub fn try_enumerate_best_move(&self) -> Option<BalatroMove> {
        let score_needed = self.target_score.saturating_sub(self.score);

        // If any hand wins immediately, play it
        for hand in self.hand.hands() {
            if score_hand(hand) >= score_needed {
                return Some(BalatroMove::Play(hand));
            }
        }

        None
    }
}

pub fn score_hand(hand: CardSet) -> u16 {
    hand_lut::lookup_score(hand)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank::*, Suit::*};

    fn cs(v: &[(crate::card::Suit, crate::card::Rank)]) -> CardSet {
        let mut s = CardSet::empty();
        for &(su, ra) in v {
            s = s.insert(Card::new(su, ra));
        }
        s
    }

    #[test]
    fn test_score_high_card_single() {
        let hand = cs(&[(Spades, Two)]);
        let score = score_hand(hand);
        assert_eq!(score, 7);
    }

    #[test]
    fn test_score_high_card_ace() {
        let hand = cs(&[(Hearts, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 16);
    }

    #[test]
    fn test_score_high_card_multiple() {
        let hand = cs(&[(Spades, Two), (Hearts, Five), (Diamonds, Nine)]);
        let score = score_hand(hand);
        assert_eq!(score, 14);
    }

    #[test]
    fn test_score_high_card_king() {
        let hand = cs(&[(Diamonds, King)]);
        let score = score_hand(hand);
        assert_eq!(score, 15);
    }

    #[test]
    fn test_score_high_card_five_cards() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Four),
            (Clubs, Six),
            (Diamonds, Eight),
            (Spades, Jack),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 15);
    }

    #[test]
    fn test_score_pair_twos() {
        let hand = cs(&[(Spades, Two), (Hearts, Two)]);
        let score = score_hand(hand);
        assert_eq!(score, 28);
    }

    #[test]
    fn test_score_pair_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 64);
    }

    #[test]
    fn test_score_pair_with_kicker() {
        let hand = cs(&[(Spades, Five), (Hearts, Five), (Diamonds, Nine)]);
        let score = score_hand(hand);
        assert_eq!(score, 40);
    }

    #[test]
    fn test_score_pair_kings() {
        let hand = cs(&[(Clubs, King), (Diamonds, King)]);
        let score = score_hand(hand);
        assert_eq!(score, 60);
    }

    #[test]
    fn test_score_two_pair_small() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Two),
            (Clubs, Three),
            (Diamonds, Three),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 60);
    }

    #[test]
    fn test_score_two_pair_with_kicker() {
        let hand = cs(&[
            (Spades, Four),
            (Hearts, Four),
            (Clubs, Seven),
            (Diamonds, Seven),
            (Spades, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 84);
    }

    #[test]
    fn test_score_two_pair_high() {
        let hand = cs(&[
            (Spades, Queen),
            (Hearts, Queen),
            (Clubs, King),
            (Diamonds, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 120);
    }

    #[test]
    fn test_score_three_of_kind_threes() {
        let hand = cs(&[(Spades, Three), (Hearts, Three), (Clubs, Three)]);
        let score = score_hand(hand);
        assert_eq!(score, 117);
    }

    #[test]
    fn test_score_three_of_kind_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace), (Clubs, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 189);
    }

    #[test]
    fn test_score_three_of_kind_with_kickers() {
        let hand = cs(&[
            (Spades, Six),
            (Hearts, Six),
            (Clubs, Six),
            (Diamonds, Two),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 144);
    }

    #[test]
    fn test_score_straight_low() {
        let hand = cs(&[
            (Spades, Two),
            (Hearts, Three),
            (Clubs, Four),
            (Diamonds, Five),
            (Spades, Six),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 200);
    }

    #[test]
    fn test_score_straight_mixed_suits() {
        let hand = cs(&[
            (Spades, Five),
            (Clubs, Six),
            (Hearts, Seven),
            (Spades, Eight),
            (Diamonds, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 260);
    }

    #[test]
    fn test_score_straight_high() {
        let hand = cs(&[
            (Clubs, Ten),
            (Spades, Jack),
            (Hearts, Queen),
            (Clubs, King),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 324);
    }

    #[test]
    fn test_score_flush_low_cards() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Five),
            (Hearts, Seven),
            (Hearts, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 244);
    }

    #[test]
    fn test_score_flush_high_cards() {
        let hand = cs(&[
            (Spades, Nine),
            (Spades, Ten),
            (Spades, Jack),
            (Spades, Queen),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1192);
    }

    #[test]
    fn test_score_flush_with_ace() {
        let hand = cs(&[
            (Diamonds, Two),
            (Diamonds, Five),
            (Diamonds, Nine),
            (Diamonds, Jack),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 288);
    }

    #[test]
    fn test_score_full_house_threes_over_twos() {
        let hand = cs(&[
            (Spades, Three),
            (Hearts, Three),
            (Clubs, Three),
            (Diamonds, Two),
            (Spades, Two),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 212);
    }

    #[test]
    fn test_score_full_house_aces_over_kings() {
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Ace),
            (Diamonds, King),
            (Spades, King),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 372);
    }

    #[test]
    fn test_score_full_house_sixes_over_sevens() {
        let hand = cs(&[
            (Spades, Six),
            (Hearts, Six),
            (Clubs, Six),
            (Spades, Seven),
            (Hearts, Seven),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 288);
    }

    #[test]
    fn test_score_four_of_kind_fours() {
        let hand = cs(&[
            (Spades, Four),
            (Hearts, Four),
            (Clubs, Four),
            (Diamonds, Four),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 532);
    }

    #[test]
    fn test_score_four_of_kind_fives_with_kicker() {
        let hand = cs(&[
            (Spades, Five),
            (Hearts, Five),
            (Clubs, Five),
            (Diamonds, Five),
            (Spades, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 560);
    }

    #[test]
    fn test_score_four_of_kind_jacks() {
        let hand = cs(&[
            (Spades, Jack),
            (Hearts, Jack),
            (Clubs, Jack),
            (Diamonds, Jack),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 700);
    }

    #[test]
    fn test_score_four_of_kind_aces() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace), (Clubs, Ace), (Diamonds, Ace)]);
        let score = score_hand(hand);
        assert_eq!(score, 728);
    }

    #[test]
    fn test_score_straight_flush_low() {
        let hand = cs(&[
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Four),
            (Hearts, Five),
            (Hearts, Six),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 960);
    }

    #[test]
    fn test_score_straight_flush_mid() {
        let hand = cs(&[
            (Spades, Five),
            (Spades, Six),
            (Spades, Seven),
            (Spades, Eight),
            (Spades, Nine),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1080);
    }

    #[test]
    fn test_score_straight_flush_high() {
        let hand = cs(&[
            (Diamonds, Ten),
            (Diamonds, Jack),
            (Diamonds, Queen),
            (Diamonds, King),
            (Diamonds, Ace),
        ]);
        let score = score_hand(hand);
        assert_eq!(score, 1208);
    }

    #[test]
    fn test_score_empty_hand() {
        let hand = CardSet::empty();
        let score = score_hand(hand);
        assert_eq!(score, 0);
    }

    #[test]
    fn test_score_wheel_straight() {
        // A-2-3-4-5 wheel straight (Ace plays low)
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Two),
            (Clubs, Three),
            (Diamonds, Four),
            (Spades, Five),
        ]);
        let score = score_hand(hand);
        // Straight: base 30 chips, mult 4
        // Cards: A(11) + 2 + 3 + 4 + 5 = 25
        // Total: (30 + 25) * 4 = 220
        assert_eq!(score, 220);
    }

    #[test]
    fn test_score_wheel_straight_flush() {
        // A-2-3-4-5 wheel straight flush
        let hand = cs(&[
            (Hearts, Ace),
            (Hearts, Two),
            (Hearts, Three),
            (Hearts, Four),
            (Hearts, Five),
        ]);
        let score = score_hand(hand);
        // Straight flush: base 100 chips, mult 8
        // Cards: A(11) + 2 + 3 + 4 + 5 = 25
        // Total: (100 + 25) * 8 = 1000
        assert_eq!(score, 1000);
    }
}

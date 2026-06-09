use crate::hand_lut;
use crate::low_level::{CardSet, HandsIterator};
use wyrand::WyRand;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Win,
    Loss,
    Undecided,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub struct BalatroState {
    pub target_score: u16,
    pub score: u16,
    pub discards_left: u8,
    pub hands_left: u8,
    pub hand: CardSet,
    pub deck: CardSet,
}

impl BalatroState {
    pub fn new(
        target_score: u16,
        score: u16,
        discards_left: u8,
        hands_left: u8,
        hand: CardSet,
        deck: CardSet,
    ) -> Self {
        Self {
            target_score,
            score,
            discards_left,
            hands_left,
            hand,
            deck,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BalatroMove {
    Play(CardSet),
    Discard(CardSet),
}

/// Variant A (card-major): yields `Play(h), Discard(h)` pairs per hand
/// in `HandsIterator` order. Iteration order matches the pre-021
/// `flat_map`+`flatten` exactly.
pub struct LegalMovesIter {
    hands: HandsIterator,
    pending_discard: Option<CardSet>,
    emit_discards: bool,
}

impl Iterator for LegalMovesIter {
    type Item = BalatroMove;

    #[inline]
    fn next(&mut self) -> Option<BalatroMove> {
        if let Some(hand) = self.pending_discard.take() {
            return Some(BalatroMove::Discard(hand));
        }
        let hand = self.hands.next()?;
        if self.emit_discards {
            self.pending_discard = Some(hand);
        }
        Some(BalatroMove::Play(hand))
    }
}

impl BalatroState {
    /// `#[inline(never)]` for profile clarity — called once at the top of
    /// every `Worker::simulate` invocation; folding it into simulate hides
    /// the outcome-check cost. Tiny body, so call overhead is the only
    /// extra cost.
    #[inline(never)]
    pub fn outcome(&self) -> Outcome {
        if self.score >= self.target_score {
            Outcome::Win
        } else if self.hands_left == 0 || self.hand.len() == 0 {
            // An empty hand has no legal moves: the deck is exhausted and we
            // can't play or discard, so the round is lost.
            Outcome::Loss
        } else {
            Outcome::Undecided
        }
    }

    /// `#[inline(never)]` for profile clarity — folds otherwise into
    /// `Worker::simulate`. The iterator returned is still inlined at each
    /// `.next()` call site; the never-inline only exposes the iterator
    /// *construction* (cheap) as a frame. Net perf impact is ~zero
    /// because the construction is one or two stack writes.
    ///
    /// Yields `Play(h0), Discard(h0), Play(h1), Discard(h1), …` (with
    /// the Discards omitted when `discards_left == 0`). Hand-rolled
    /// state machine (experiment 021) — the previous
    /// `flat_map(|h| [Some(Play), maybe Some(Discard)].into_iter()
    /// .flatten())` surfaced as `FlattenCompat::next` at 54–60% of
    /// step-mid self time after 020 exposed it.
    #[inline(never)]
    pub fn legal_moves(&self) -> LegalMovesIter {
        LegalMovesIter {
            hands: self.hand.hands(),
            pending_discard: None,
            emit_discards: self.discards_left > 0,
        }
    }

    pub fn apply_move(&self, mv: BalatroMove, rng: &mut WyRand) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score.saturating_add(score_hand(hand));
                let hands_left = self.hands_left.saturating_sub(1);
                let remaining_hand = self.hand.remove_all(hand);
                // Draw as many cards as possible from deck (may be fewer than played)
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple(cards_to_draw, rng).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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
                let discards_left = self.discards_left.saturating_sub(1);
                let remaining_hand = self.hand.remove_all(hand);
                // Draw as many cards as possible from deck (may be fewer than discarded)
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple(cards_to_draw, rng).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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

    /// 059 — `apply_move` with a common-random-numbers draw (see
    /// `CardSet::draw_multiple_crn`). Byte-for-byte identical to `apply_move`
    /// except the replacement cards are drawn deterministically from
    /// (`scenario`, deck) instead of the per-sim random stream, so sibling moves
    /// expanded from the same parent under the same scenario draw a coupled
    /// future. Used only INSIDE the search (simulate/playout); the outer game
    /// loop always uses the stochastic `apply_move`.
    pub fn apply_move_crn(&self, mv: BalatroMove, scenario: u64) -> BalatroState {
        use BalatroMove::*;
        match mv {
            Play(hand) => {
                let score = self.score.saturating_add(score_hand(hand));
                let hands_left = self.hands_left.saturating_sub(1);
                let remaining_hand = self.hand.remove_all(hand);
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple_crn(cards_to_draw, scenario).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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
                let discards_left = self.discards_left.saturating_sub(1);
                let remaining_hand = self.hand.remove_all(hand);
                let cards_to_draw = hand.len().min(self.deck.len());
                let (new_cards, new_deck) = if cards_to_draw > 0 {
                    self.deck.draw_multiple_crn(cards_to_draw, scenario).unwrap()
                } else {
                    (CardSet::empty(), self.deck)
                };
                let new_hand = remaining_hand.insert_all(new_cards);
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

    /// If any single play wins outright, return it. Any winning hand is fine;
    /// we don't prefer one over another.
    pub fn try_enumerate_best_move(&self) -> Option<BalatroMove> {
        let score_needed = self.target_score.saturating_sub(self.score);
        self.hand
            .hands()
            .find(|&hand| score_hand(hand) >= score_needed)
            .map(BalatroMove::Play)
    }

    /// Symmetric to `try_enumerate_best_move`: returns the highest-scoring play
    /// when the round is provably lost. The proof is only available at the
    /// terminal step (`hands_left == 1 && discards_left == 0`) because earlier
    /// states still admit random draws that could yield a winning hand. At the
    /// terminal step every legal move is a `Play` from the current hand, so if
    /// the max-scoring 5-card subset still misses the target the round must end
    /// in a loss. Returning the max play is cosmetic — game-wise any play loses.
    pub fn try_enumerate_definitive_loss(&self) -> Option<BalatroMove> {
        if self.hands_left != 1 || self.discards_left != 0 || self.score >= self.target_score {
            return None;
        }
        let score_needed = self.target_score - self.score;
        let mut best: Option<(CardSet, u16)> = None;
        for hand in self.hand.hands() {
            let s = score_hand(hand);
            if s >= score_needed {
                return None;
            }
            if best.map_or(true, |(_, bs)| s > bs) {
                best = Some((hand, s));
            }
        }
        best.map(|(h, _)| BalatroMove::Play(h))
    }

    /// The score gap to the target: `target_score - score`, saturating at 0
    /// once the target is met. `score`/`target_score` enter every decision
    /// only through this difference (scoring is independent of the running
    /// total), so it is the sufficient statistic the value head sees (055 §2).
    #[inline]
    pub fn gap(&self) -> u16 {
        self.target_score.saturating_sub(self.score)
    }

    /// Exact terminal value (probability of winning), available *only* at the
    /// last decision (`hands_left == 1 && discards_left == 0`): no draw remains,
    /// every legal move is a `Play` from the fixed hand, so the outcome is a
    /// deterministic `1.0` (some 5-card subset clears the gap) or `0.0`. This is
    /// the exact ground truth for the 055 gate-2 calibration check and the base
    /// case for backward-induction fitted value iteration (option B). Returns
    /// `None` whenever a future draw could still change the outcome.
    pub fn exact_value(&self) -> Option<f64> {
        match self.outcome() {
            Outcome::Win => return Some(1.0),
            Outcome::Loss => return Some(0.0),
            Outcome::Undecided => {}
        }
        if self.hands_left == 1 && self.discards_left == 0 {
            let needed = self.gap();
            let win = self.hand.hands().any(|h| score_hand(h) >= needed);
            Some(if win { 1.0 } else { 0.0 })
        } else {
            None
        }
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

    /// 055 §7 guard: `score`/`target_score` affect a state only through their
    /// difference (`gap`). Shifting both by the same offset must leave `gap`,
    /// `outcome`, and `exact_value` unchanged — the sufficient-statistic
    /// assumption the value head's feature vector relies on.
    #[test]
    fn test_gap_is_sufficient_statistic() {
        let hand = cs(&[(Spades, Two), (Clubs, Five), (Hearts, Nine)]);
        let deck = CardSet::new_deck().remove_all(hand);
        for &(score, target) in &[(0u16, 800u16), (300, 1100), (799, 1599)] {
            let base = BalatroState::new(target, score, 0, 1, hand, deck);
            // Same gap, shifted absolute totals.
            let shifted = BalatroState::new(target + 50, score + 50, 0, 1, hand, deck);
            assert_eq!(base.gap(), shifted.gap());
            assert_eq!(base.outcome(), shifted.outcome());
            assert_eq!(base.exact_value(), shifted.exact_value());
        }
    }

    /// `exact_value` is `Some(0/1)` exactly at the last decision and whenever the
    /// state is already terminal; `None` while a future draw could still matter.
    #[test]
    fn test_exact_value_only_at_terminal_decision() {
        let hand = cs(&[(Spades, Ace), (Clubs, Ace), (Hearts, Ace), (Diamonds, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        // Last decision, hand makes four-of-a-kind: exact win.
        let win = BalatroState::new(50, 0, 0, 1, hand, deck);
        assert_eq!(win.exact_value(), Some(1.0));
        // Last decision, target unreachable from this hand: exact loss.
        let loss = BalatroState::new(5000, 0, 0, 1, hand, deck);
        assert_eq!(loss.exact_value(), Some(0.0));
        // A discard remains, so a draw could still change things: not exact.
        let undecided = BalatroState::new(5000, 0, 1, 1, hand, deck);
        assert_eq!(undecided.exact_value(), None);
        // Already won: exact regardless of budget.
        let already = BalatroState::new(50, 100, 3, 4, hand, deck);
        assert_eq!(already.exact_value(), Some(1.0));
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
    #[should_panic]
    fn test_score_empty_hand_panics() {
        // Scoring an empty hand is a programmer error — the LUT only covers
        // 1..=5 card hands and we no longer silently coerce other sizes to a
        // zero / HighCard fallback. Empty plays aren't legal moves anyway.
        let _ = score_hand(CardSet::empty());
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

    #[test]
    fn test_apply_move_with_empty_deck() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::empty(); // Empty deck
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        // Playing a card should work even with empty deck
        let play_move = BalatroMove::Play(cs(&[(Spades, Ace)]));
        let new_state = state.apply_move(play_move, &mut rng);
        
        // Hand should have one fewer card (no replacement drawn)
        assert_eq!(new_state.hand.len(), 1);
        assert_eq!(new_state.deck.len(), 0);
        assert!(new_state.score > 0);
    }

    #[test]
    fn test_apply_move_discard_with_empty_deck() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::empty();
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        // Discarding should work even with empty deck
        let discard_move = BalatroMove::Discard(cs(&[(Spades, Ace), (Hearts, King)]));
        let new_state = state.apply_move(discard_move, &mut rng);
        
        // Hand should have fewer cards (no replacement drawn)
        assert_eq!(new_state.hand.len(), 1);
        assert_eq!(new_state.discards_left, 2);
    }

    #[test]
    fn test_apply_move_partial_draw() {
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        // Deck has only 1 card, but we'll discard 2
        let deck = cs(&[(Diamonds, Two)]);
        
        let state = BalatroState::new(100, 0, 3, 4, hand, deck);
        
        let discard_move = BalatroMove::Discard(cs(&[(Spades, Ace), (Hearts, King)]));
        let new_state = state.apply_move(discard_move, &mut rng);
        
        // Hand should have 2 cards: Queen + the one drawn
        assert_eq!(new_state.hand.len(), 2);
        assert_eq!(new_state.deck.len(), 0);
    }

    #[test]
    fn test_outcome_exact_target_score() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Score exactly equals target
        let state = BalatroState::new(100, 100, 3, 4, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Win));
    }

    #[test]
    fn test_outcome_one_below_target() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Score is one below target
        let state = BalatroState::new(100, 99, 3, 4, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Undecided));
    }

    #[test]
    fn test_outcome_empty_hand_is_loss() {
        // An empty hand with hands_left > 0 must still report Loss: there
        // are no legal moves once the deck is exhausted and the hand is empty.
        let state = BalatroState::new(100, 50, 3, 4, CardSet::empty(), CardSet::empty());
        assert!(matches!(state.outcome(), Outcome::Loss));
    }

    #[test]
    fn test_outcome_no_hands_with_discards() {
        let hand = cs(&[(Spades, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // No hands left but discards remaining - should be loss
        let state = BalatroState::new(100, 50, 3, 0, hand, deck);
        assert!(matches!(state.outcome(), Outcome::Loss));
    }

    #[test]
    fn test_try_enumerate_finds_exact_winning_hand() {
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]); // Pair of aces = 64 points
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Need exactly 64 points to win
        let state = BalatroState::new(64, 0, 3, 4, hand, deck);
        
        let best_move = state.try_enumerate_best_move();
        assert!(best_move.is_some());
        if let Some(BalatroMove::Play(played)) = best_move {
            assert!(played.iter().filter(|c| c.rank() == Ace).count() >= 1);
        }
    }

    #[test]
    fn test_legal_moves_includes_single_card_discard() {
        // 017: single-card-discard heuristic removed. Single-card discards
        // are now in the legal-move set whenever discards_left > 0.
        let hand = cs(&[(Spades, Ace), (Hearts, King)]);
        let deck = CardSet::new_deck().remove_all(hand);

        let state = BalatroState::new(1000, 0, 3, 4, hand, deck);

        let saw_single_discard = state.legal_moves().any(|mv| {
            matches!(mv, BalatroMove::Discard(cards) if cards.len() == 1)
        });
        assert!(saw_single_discard, "Single-card discards must be present after 017");
    }

    #[test]
    fn test_score_wheel_straight_flush_all_suits() {
        // Test wheel straight flush in all suits
        for suit in [Spades, Hearts, Clubs, Diamonds] {
            let hand = cs(&[
                (suit, Ace),
                (suit, Two),
                (suit, Three),
                (suit, Four),
                (suit, Five),
            ]);
            let score = score_hand(hand);
            // Straight flush: base 100 chips, mult 8
            // Cards: A(11) + 2 + 3 + 4 + 5 = 25
            // Total: (100 + 25) * 8 = 1000
            assert_eq!(score, 1000, "Wheel straight flush in {:?} should score 1000", suit);
        }
    }

    #[test]
    fn test_legal_moves_no_discards_when_zero() {
        let hand = cs(&[(Spades, Ace), (Hearts, King), (Clubs, Queen)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Zero discards left
        let state = BalatroState::new(1000, 0, 0, 4, hand, deck);
        
        // Should have no discard moves
        for mv in state.legal_moves() {
            assert!(!matches!(mv, BalatroMove::Discard(_)), "Should have no discards when discards_left is 0");
        }
    }

    #[test]
    fn test_saturating_score() {
        // Test that score saturates instead of overflowing
        let hand = cs(&[(Spades, Ace), (Hearts, Ace)]);
        let deck = CardSet::new_deck().remove_all(hand);
        
        // Start with score near u16::MAX
        let state = BalatroState::new(100, 65500, 3, 4, hand, deck);
        
        use rand::SeedableRng;
        let mut rng = wyrand::WyRand::seed_from_u64(42);
        
        let play_move = BalatroMove::Play(cs(&[(Spades, Ace), (Hearts, Ace)]));
        let new_state = state.apply_move(play_move, &mut rng);
        
        // Score should saturate at u16::MAX, not wrap around
        assert!(new_state.score >= 65500, "Score should not wrap around");
    }

    #[test]
    fn test_try_enumerate_returns_a_winning_hand() {
        // Any winning hand is acceptable; we just need to confirm one is found
        // and that it actually meets the score requirement.
        let hand = cs(&[
            (Spades, Ace),
            (Hearts, Ace),
            (Clubs, Ace),
            (Diamonds, King),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);

        let state = BalatroState::new(16, 0, 3, 4, hand, deck);

        let best_move = state.try_enumerate_best_move().expect("should find a winning hand");
        if let BalatroMove::Play(played) = best_move {
            assert!(score_hand(played) >= 16, "returned hand must meet the target");
        } else {
            panic!("try_enumerate_best_move should only return Play moves");
        }
    }

    #[test]
    fn test_definitive_loss_terminal_step_unwinnable() {
        // Hand can only make a Pair (~28 points) — nowhere near 1000.
        let hand = cs(&[
            (Spades, Two), (Hearts, Three), (Clubs, Four), (Diamonds, Five),
            (Spades, Six), (Hearts, Seven), (Clubs, Eight), (Diamonds, Two),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(1000, 0, 0, 1, hand, deck);

        let loss_move = state.try_enumerate_definitive_loss()
            .expect("provably lost terminal-step state should yield a move");
        if let BalatroMove::Play(played) = loss_move {
            let s = score_hand(played);
            assert!(s < 1000, "returned play scores {} which is below target", s);
            // Verify it's the highest-scoring play among all 5-card subsets.
            let max = hand.hands().map(score_hand).max().unwrap();
            assert_eq!(s, max, "should return the highest-scoring play");
        } else {
            panic!("try_enumerate_definitive_loss should only return Play moves");
        }
    }

    #[test]
    fn test_definitive_loss_returns_none_when_winnable() {
        // Three Aces in hand — Three-of-a-Kind clears a low target.
        let hand = cs(&[
            (Spades, Ace), (Hearts, Ace), (Clubs, Ace),
            (Diamonds, Two), (Spades, Three),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(100, 0, 0, 1, hand, deck);

        assert!(state.try_enumerate_definitive_loss().is_none(),
            "winnable terminal-step state must not be flagged as lost");
    }

    #[test]
    fn test_definitive_loss_returns_none_with_hands_remaining() {
        // hands_left=2, discards=0 — randomness from the next draw means we
        // can't prove loss even if the current hand scores poorly.
        let hand = cs(&[
            (Spades, Two), (Hearts, Three), (Clubs, Four),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(1000, 0, 0, 2, hand, deck);

        assert!(state.try_enumerate_definitive_loss().is_none(),
            "non-terminal-step state must not be flagged as lost");
    }

    #[test]
    fn test_definitive_loss_returns_none_with_discards_remaining() {
        // hands_left=1, discards=1 — a discard could draw a winning hand.
        let hand = cs(&[
            (Spades, Two), (Hearts, Three), (Clubs, Four),
        ]);
        let deck = CardSet::new_deck().remove_all(hand);
        let state = BalatroState::new(1000, 0, 1, 1, hand, deck);

        assert!(state.try_enumerate_definitive_loss().is_none(),
            "state with discards left must not be flagged as lost");
    }
}

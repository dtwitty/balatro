#![allow(dead_code)]
use crate::low_level::CardSet;

const TRIALS_PER_ACTION: usize = 10;

struct GameState {
    target_score: u32,
    score: u32,
    discards_left: u8,
    hands_left: u8,

    hand: CardSet,
    deck: CardSet,
}

impl GameState {
    pub fn play(&self, action: Action) -> GameState {
        use Action::*;
        todo!()
    }
    pub fn actions(&self) -> impl Iterator<Item = Action> + Clone {
        let discards_iter = if self.discards_left > 0 {
            Some(self.hand.hands().map(Action::Discard))
        } else {
            None
        };

        let plays_iter = self.hand.hands().map(Action::Play);
        discards_iter.into_iter().flatten().chain(plays_iter)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Action {
    Play(CardSet),
    Discard(CardSet),
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct Evaluation {
    trials: usize,
    wins: usize,
}

enum SearchResult {
    // There is no need to do anything because we've already won.
    AlreadyWon,

    // There is no need to do anything because we've already lost.
    AlreadyLost,

    // The searcher could not find a path to victory.
    DestinedToLose,

    // The searcher thinks this is the best action.
    BestAction(Action),
}

pub struct Searcher {}

impl Searcher {
    pub fn new() -> Self {
        Searcher {}
    }

    pub fn search(&self, state: &GameState) -> SearchResult {
        use SearchResult::*;
        // Base cases.
        if state.score >= state.target_score {
            return AlreadyWon;
        }

        if state.hands_left == 0 {
            return AlreadyLost;
        }

        todo!()
    }
}

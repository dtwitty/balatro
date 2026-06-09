//! 058 Phase 3 — pure-Rust evaluator for the LightGBM policy model.
//!
//! Loads the compact tree dump from `experiments/scripts/058_export_policy.py`
//! and predicts `raw ≈ log(1+visits)` per (state, move) over the policy feature
//! vector ([`crate::policy_features`]). Unlike the value model this is a
//! REGRESSION (no sigmoid): `raw = Σ_tree leaf_value`.
//!
//! Serving: [`PolicyModel::root_prior`] turns the per-move raws into a root PUCT
//! prior. With `raw ≈ log(1+visits)`, `weight = exp(temp·(raw − raw_max))` mirrors
//! `teacher-oracle`/`policy-headroom`'s `visits^temp` convention (the consumer in
//! mcts.rs floors missing/zero moves at 1e-6 and renormalizes ΣP=1), so a learned
//! prior is a drop-in for the teacher-search prior in the same harness.
//!
//! Format is identical to the value model (one block/tree; `x[f] <= t` → left):
//! ```text
//!   ntrees <N>
//!   tree <num_leaves>
//!   f <split_feature ints>   t <threshold floats>
//!   l <left ints>            r <right ints>   (negative child => leaf -idx-1)
//!   v <leaf_value floats>
//! ```

use crate::game::{BalatroMove, BalatroState};
use crate::policy_features::{policy_features, NUM_POLICY_FEATURES};
use rustc_hash::FxHashMap;

struct Tree {
    feature: Vec<u32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    leaf: Vec<f64>,
}

impl Tree {
    #[inline]
    fn eval(&self, x: &[f32; NUM_POLICY_FEATURES]) -> f64 {
        let mut node: i32 = 0;
        loop {
            let n = node as usize;
            let go_left = x[self.feature[n] as usize] as f64 <= self.threshold[n];
            let child = if go_left { self.left[n] } else { self.right[n] };
            if child < 0 {
                return self.leaf[(-child - 1) as usize];
            }
            node = child;
        }
    }
}

pub struct PolicyModel {
    trees: Vec<Tree>,
}

impl PolicyModel {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut trees = Vec::new();
        let mut lines = s.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or("empty model")?;
        let ntrees: usize = header
            .strip_prefix("ntrees ")
            .ok_or("missing ntrees header")?
            .trim()
            .parse()
            .map_err(|_| "bad ntrees")?;

        let parse_ints = |line: &str, tag: &str| -> Result<Vec<i32>, String> {
            line.strip_prefix(tag)
                .ok_or_else(|| format!("expected '{tag}' line"))?
                .split_whitespace()
                .map(|t| t.parse::<i32>().map_err(|_| format!("bad int in '{tag}'")))
                .collect()
        };
        let parse_floats = |line: &str, tag: &str| -> Result<Vec<f64>, String> {
            line.strip_prefix(tag)
                .ok_or_else(|| format!("expected '{tag}' line"))?
                .split_whitespace()
                .map(|t| t.parse::<f64>().map_err(|_| format!("bad float in '{tag}'")))
                .collect()
        };

        for _ in 0..ntrees {
            let tline = lines.next().ok_or("missing tree header")?;
            debug_assert!(tline.starts_with("tree "));
            let feature = parse_ints(lines.next().ok_or("eof")?, "f ")?
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let threshold = parse_floats(lines.next().ok_or("eof")?, "t ")?;
            let left = parse_ints(lines.next().ok_or("eof")?, "l ")?;
            let right = parse_ints(lines.next().ok_or("eof")?, "r ")?;
            let leaf = parse_floats(lines.next().ok_or("eof")?, "v ")?;
            trees.push(Tree { feature, threshold, left, right, leaf });
        }
        if trees.len() != ntrees {
            return Err(format!("expected {ntrees} trees, parsed {}", trees.len()));
        }
        Ok(PolicyModel { trees })
    }

    pub fn from_file(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::parse(&s)
    }

    /// Raw regression output `≈ log(1+visits)` for a precomputed feature vector.
    #[inline]
    pub fn raw(&self, x: &[f32; NUM_POLICY_FEATURES]) -> f64 {
        self.trees.iter().map(|t| t.eval(x)).sum()
    }

    /// Raw score for a (state, move).
    #[inline]
    pub fn score(&self, state: &BalatroState, mv: &BalatroMove) -> f64 {
        self.raw(&policy_features(state, mv))
    }

    /// Build a root PUCT prior over the legal moves of `state`: unnormalized
    /// weights `exp(temp·(raw − raw_max))` (∝ predicted `visits^temp`). The
    /// consumer (mcts `set_root_prior`) floors and renormalizes.
    pub fn root_prior(&self, state: &BalatroState, temp: f64) -> FxHashMap<BalatroMove, f32> {
        let scored: Vec<(BalatroMove, f64)> =
            state.legal_moves().map(|m| (m, self.score(state, &m))).collect();
        let max_raw = scored.iter().map(|(_, r)| *r).fold(f64::NEG_INFINITY, f64::max);
        let mut dist = FxHashMap::default();
        for (m, r) in scored {
            dist.insert(m, (temp * (r - max_raw)).exp() as f32);
        }
        dist
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::low_level::CardSet;

    const TREES: &str = "data/058/policy_r1.trees.txt";
    const REF: &str = "data/058/policy_r1.ref.csv";

    /// Rust featurizer + tree-walk must reproduce lightgbm's raw score on the
    /// exported reference rows. ref columns:
    ///   raw,target,score,hands_left,discards_left,hand,deck,is_play,move_mask
    /// (Rust rebuilds state+move from the raw fields and re-featurizes, so this
    /// tests the FEATURIZER and the tree-walk together.) Skips if artifacts absent.
    #[test]
    fn parity_with_lightgbm() {
        let model = match PolicyModel::from_file(TREES) {
            Ok(m) => m,
            Err(_) => {
                eprintln!("skipping policy parity: {TREES} not present");
                return;
            }
        };
        let ref_txt = match std::fs::read_to_string(REF) {
            Ok(s) => s,
            Err(_) => {
                eprintln!("skipping policy parity: {REF} not present");
                return;
            }
        };
        let mut lines = ref_txt.lines();
        lines.next(); // header
        let (mut n, mut max_err) = (0, 0.0f64);
        for line in lines {
            let c: Vec<&str> = line.split(',').collect();
            let raw_ref: f64 = c[0].parse().unwrap();
            let target: u16 = c[1].parse().unwrap();
            let score: u16 = c[2].parse().unwrap();
            let hands_left: u8 = c[3].parse().unwrap();
            let discards_left: u8 = c[4].parse().unwrap();
            let hand = CardSet(c[5].parse().unwrap());
            let deck = CardSet(c[6].parse().unwrap());
            let is_play: u8 = c[7].parse().unwrap();
            let mv_mask: u64 = c[8].parse().unwrap();
            let state = BalatroState::new(target, score, discards_left, hands_left, hand, deck);
            let mv = if is_play == 1 {
                BalatroMove::Play(CardSet(mv_mask))
            } else {
                BalatroMove::Discard(CardSet(mv_mask))
            };
            let got = model.score(&state, &mv);
            max_err = max_err.max((got - raw_ref).abs());
            n += 1;
        }
        assert!(n > 0, "no reference rows");
        eprintln!("policy parity rows={n} max_raw_err={max_err:.2e}");
        assert!(max_err < 1e-4, "raw score mismatch: {max_err}");
    }
}

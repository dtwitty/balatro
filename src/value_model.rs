//! Pure-Rust evaluator for the LightGBM value model (experiment 055 Phase 3a).
//!
//! Loads the compact tree dump written by `experiments/scripts/055_export_model.py`
//! and evaluates `P(win | state) = sigmoid(Σ_tree leaf_value)` over the 150-dim
//! feature vector from [`crate::features`]. Inference is a handful of comparisons
//! per tree — cheap enough for the MCTS leaf loop, and pure Rust so production
//! carries no Python/ML runtime.
//!
//! Format (one block per tree; arrays are whitespace-separated):
//! ```text
//!   ntrees <N>
//!   tree <num_leaves>
//!   f <split_feature ints>     (one per internal node, pre-order)
//!   t <threshold floats>
//!   l <left_child ints>        (negative => leaf, leaf_idx = -child-1)
//!   r <right_child ints>
//!   v <leaf_value floats>      (one per leaf)
//! ```
//! Split semantics (verified by [`tests::parity_with_lightgbm`]): a sample goes
//! left iff `x[feature] <= threshold`.

use crate::features::{value_features, NUM_FEATURES};
use crate::game::BalatroState;

/// One decision tree in flat form.
struct Tree {
    feature: Vec<u32>,
    threshold: Vec<f64>,
    left: Vec<i32>,
    right: Vec<i32>,
    leaf: Vec<f64>,
}

impl Tree {
    #[inline]
    fn eval(&self, x: &[f32; NUM_FEATURES]) -> f64 {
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

/// A leaf value estimator: `P(win | state)` ∈ [0, 1]. Implemented by the GBT
/// [`ValueModel`] and the cheap [`crate::cheap_model::CheapModel`] (linear/FM),
/// so MCTS option-D can hold any of them behind one `Arc<dyn LeafValue>`.
pub trait LeafValue: Send + Sync {
    fn leaf_value(&self, state: &BalatroState) -> f64;
}

/// A loaded gradient-boosted value model.
pub struct ValueModel {
    trees: Vec<Tree>,
}

impl LeafValue for ValueModel {
    #[inline]
    fn leaf_value(&self, state: &BalatroState) -> f64 {
        self.value(state)
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl ValueModel {
    /// Parse the compact tree dump (`*.trees.txt`).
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
        Ok(ValueModel { trees })
    }

    /// Load from a file path.
    pub fn from_file(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::parse(&s)
    }

    /// Raw score (logit): Σ over trees of the selected leaf value.
    #[inline]
    pub fn raw(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        self.trees.iter().map(|t| t.eval(x)).sum()
    }

    /// `P(win | state)` ∈ [0, 1].
    #[inline]
    pub fn predict(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        sigmoid(self.raw(x))
    }

    /// Convenience: feature-extract `state` and predict.
    #[inline]
    pub fn value(&self, state: &BalatroState) -> f64 {
        self.predict(&value_features(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Path is relative to the crate root (cargo sets CWD there for tests).
    const TREES: &str = "data/055/combined.model.trees.txt";
    const REF: &str = "data/055/combined.model.ref.csv";

    /// The Rust evaluator must reproduce lightgbm's raw score and probability on
    /// the exported reference rows (feature order = features.rs order). Skips
    /// gracefully if the data artifacts aren't present (they're gitignored).
    #[test]
    fn parity_with_lightgbm() {
        let model = match ValueModel::from_file(TREES) {
            Ok(m) => m,
            Err(_) => {
                eprintln!("skipping parity test: {TREES} not present");
                return;
            }
        };
        let ref_txt = std::fs::read_to_string(REF).expect("ref csv");
        let mut lines = ref_txt.lines();
        lines.next(); // header
        let mut n = 0;
        let mut max_raw_err = 0.0f64;
        let mut max_prob_err = 0.0f64;
        for line in lines {
            let cols: Vec<&str> = line.split(',').collect();
            let raw_ref: f64 = cols[0].parse().unwrap();
            let prob_ref: f64 = cols[1].parse().unwrap();
            let mut x = [0.0f32; NUM_FEATURES];
            for (i, c) in cols[2..].iter().enumerate() {
                x[i] = c.parse().unwrap();
            }
            max_raw_err = max_raw_err.max((model.raw(&x) - raw_ref).abs());
            max_prob_err = max_prob_err.max((model.predict(&x) - prob_ref).abs());
            n += 1;
        }
        assert!(n > 0, "no reference rows");
        eprintln!("parity rows={n} max_raw_err={max_raw_err:.2e} max_prob_err={max_prob_err:.2e}");
        assert!(max_raw_err < 1e-5, "raw score mismatch: {max_raw_err}");
        assert!(max_prob_err < 1e-6, "prob mismatch: {max_prob_err}");
    }
}

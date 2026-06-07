//! Cheap pure-Rust value leaves (055 Phase 5) — alternatives to the GBT whose
//! τ-decomposition showed the entire net-leaf tax is tree traversal. A linear or
//! factorization-machine eval is ~10-30× cheaper than 130 trees, making the net
//! leaf **cheaper than the rollout it replaces** (τ<1), which flips the
//! fixed-wall-clock break-even from "fewer sims" to "more sims".
//!
//! Both models consume the same [`crate::features`] vector as the GBT, apply the
//! training-time standardization (`z = (x − μ)/σ`), then score:
//!   - LINEAR: `bias + Σ wᵢ zᵢ`
//!   - FM:     `w0 + Σ wᵢ zᵢ + ½ Σ_f [ (Σ_i V_if zᵢ)² − Σ_i V_if² zᵢ² ]`
//! `P(win) = sigmoid(score)`. Distilled from the GBT logit by `055_export_cheap.py`.
//!
//! Text format (whitespace-separated arrays, one tag per line):
//! ```text
//!   linear | fm
//!   d <D>            (== features::NUM_FEATURES)
//!   k <K>            (fm only)
//!   bias <f>         (linear)   |   w0 <f> (fm)
//!   w  <D floats>
//!   mu <D floats>
//!   sigma <D floats>
//!   v  <D*K floats>  (fm only, feature-major: index i*K+f)
//! ```

use crate::features::{value_features, NUM_FEATURES};
use crate::game::BalatroState;
use crate::value_model::LeafValue;

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Parse a `tag <floats...>` line into a Vec<f64>.
fn floats(line: &str, tag: &str) -> Result<Vec<f64>, String> {
    line.strip_prefix(tag)
        .ok_or_else(|| format!("expected '{tag}' line, got '{line}'"))?
        .split_whitespace()
        .map(|t| t.parse::<f64>().map_err(|_| format!("bad float in '{tag}'")))
        .collect()
}

fn scalar(line: &str, tag: &str) -> Result<f64, String> {
    floats(line, tag)?
        .first()
        .copied()
        .ok_or_else(|| format!("empty '{tag}'"))
}

/// inv-σ with the same zero-variance guard sklearn StandardScaler uses (σ→1).
fn inv_sigmas(sigma: &[f64]) -> Vec<f64> {
    sigma
        .iter()
        .map(|&s| if s.abs() < 1e-12 { 1.0 } else { 1.0 / s })
        .collect()
}

/// Logistic-regression / ridge-distilled linear value model with folded scaling.
pub struct LinearModel {
    bias: f64,
    w: Vec<f64>,
    mu: Vec<f64>,
    inv_sigma: Vec<f64>,
}

impl LinearModel {
    #[inline]
    pub fn raw(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        let mut s = self.bias;
        for i in 0..NUM_FEATURES {
            let z = (x[i] as f64 - self.mu[i]) * self.inv_sigma[i];
            s += self.w[i] * z;
        }
        s
    }

    #[inline]
    pub fn predict(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        sigmoid(self.raw(x))
    }

    #[inline]
    pub fn value(&self, state: &BalatroState) -> f64 {
        self.predict(&value_features(state))
    }
}

/// Factorization machine (rank `k`) with folded scaling.
pub struct FmModel {
    w0: f64,
    w: Vec<f64>,
    /// Feature-major latent factors: `v[i*k + f]`.
    v: Vec<f64>,
    k: usize,
    mu: Vec<f64>,
    inv_sigma: Vec<f64>,
}

impl FmModel {
    #[inline]
    pub fn raw(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        // Standardize once.
        let mut z = [0.0f64; NUM_FEATURES];
        for i in 0..NUM_FEATURES {
            z[i] = (x[i] as f64 - self.mu[i]) * self.inv_sigma[i];
        }
        let mut s = self.w0;
        for i in 0..NUM_FEATURES {
            s += self.w[i] * z[i];
        }
        // ½ Σ_f [ (Σ_i V_if z_i)² − Σ_i (V_if z_i)² ]
        for f in 0..self.k {
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            for i in 0..NUM_FEATURES {
                let vz = self.v[i * self.k + f] * z[i];
                sum += vz;
                sum_sq += vz * vz;
            }
            s += 0.5 * (sum * sum - sum_sq);
        }
        s
    }

    #[inline]
    pub fn predict(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        sigmoid(self.raw(x))
    }

    #[inline]
    pub fn value(&self, state: &BalatroState) -> f64 {
        self.predict(&value_features(state))
    }
}

/// Either cheap model, parsed from the shared text format.
pub enum CheapModel {
    Linear(LinearModel),
    Fm(FmModel),
}

impl CheapModel {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut lines = s.lines().filter(|l| !l.trim().is_empty());
        let kind = lines.next().ok_or("empty model")?.trim().to_string();
        let d = scalar(lines.next().ok_or("eof d")?, "d ")? as usize;
        if d != NUM_FEATURES {
            return Err(format!("model d={d} but NUM_FEATURES={NUM_FEATURES}"));
        }
        match kind.as_str() {
            "linear" => {
                let bias = scalar(lines.next().ok_or("eof bias")?, "bias ")?;
                let w = floats(lines.next().ok_or("eof w")?, "w ")?;
                let mu = floats(lines.next().ok_or("eof mu")?, "mu ")?;
                let sigma = floats(lines.next().ok_or("eof sigma")?, "sigma ")?;
                check_len(&[&w, &mu, &sigma], d)?;
                Ok(CheapModel::Linear(LinearModel {
                    bias,
                    w,
                    mu,
                    inv_sigma: inv_sigmas(&sigma),
                }))
            }
            "fm" => {
                let k = scalar(lines.next().ok_or("eof k")?, "k ")? as usize;
                let w0 = scalar(lines.next().ok_or("eof w0")?, "w0 ")?;
                let w = floats(lines.next().ok_or("eof w")?, "w ")?;
                let mu = floats(lines.next().ok_or("eof mu")?, "mu ")?;
                let sigma = floats(lines.next().ok_or("eof sigma")?, "sigma ")?;
                let v = floats(lines.next().ok_or("eof v")?, "v ")?;
                check_len(&[&w, &mu, &sigma], d)?;
                if v.len() != d * k {
                    return Err(format!("v len {} != d*k {}", v.len(), d * k));
                }
                Ok(CheapModel::Fm(FmModel {
                    w0,
                    w,
                    v,
                    k,
                    mu,
                    inv_sigma: inv_sigmas(&sigma),
                }))
            }
            other => Err(format!("unknown cheap-model kind '{other}'")),
        }
    }

    pub fn from_file(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::parse(&s)
    }

    #[inline]
    pub fn raw(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        match self {
            CheapModel::Linear(m) => m.raw(x),
            CheapModel::Fm(m) => m.raw(x),
        }
    }

    #[inline]
    pub fn predict(&self, x: &[f32; NUM_FEATURES]) -> f64 {
        match self {
            CheapModel::Linear(m) => m.predict(x),
            CheapModel::Fm(m) => m.predict(x),
        }
    }
}

fn check_len(arrs: &[&Vec<f64>], d: usize) -> Result<(), String> {
    for a in arrs {
        if a.len() != d {
            return Err(format!("array len {} != d {}", a.len(), d));
        }
    }
    Ok(())
}

impl LeafValue for CheapModel {
    #[inline]
    fn leaf_value(&self, state: &BalatroState) -> f64 {
        match self {
            CheapModel::Linear(m) => m.value(state),
            CheapModel::Fm(m) => m.value(state),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Rust evaluator (which applies μ/σ itself) must reproduce the Python
    /// model's raw score & prob on UNSCALED reference rows. Skips if artifacts
    /// (gitignored) are absent.
    fn check_parity(model_path: &str, ref_path: &str) {
        let model = match CheapModel::from_file(model_path) {
            Ok(m) => m,
            Err(_) => {
                eprintln!("skipping cheap parity: {model_path} not present");
                return;
            }
        };
        let ref_txt = match std::fs::read_to_string(ref_path) {
            Ok(t) => t,
            Err(_) => {
                eprintln!("skipping cheap parity: {ref_path} not present");
                return;
            }
        };
        let mut lines = ref_txt.lines();
        lines.next(); // header
        let (mut n, mut max_raw, mut max_prob) = (0, 0.0f64, 0.0f64);
        for line in lines {
            let cols: Vec<&str> = line.split(',').collect();
            let raw_ref: f64 = cols[0].parse().unwrap();
            let prob_ref: f64 = cols[1].parse().unwrap();
            let mut x = [0.0f32; NUM_FEATURES];
            for (i, c) in cols[2..].iter().enumerate() {
                x[i] = c.parse().unwrap();
            }
            max_raw = max_raw.max((model.raw(&x) - raw_ref).abs());
            max_prob = max_prob.max((model.predict(&x) - prob_ref).abs());
            n += 1;
        }
        assert!(n > 0, "no reference rows in {ref_path}");
        eprintln!("{model_path}: rows={n} max_raw_err={max_raw:.2e} max_prob_err={max_prob:.2e}");
        assert!(max_raw < 1e-4, "raw mismatch {max_raw} in {model_path}");
        assert!(max_prob < 1e-5, "prob mismatch {max_prob} in {model_path}");
    }

    #[test]
    fn linear_parity_with_python() {
        check_parity("data/055/linear.cheap.txt", "data/055/linear.cheap.ref.csv");
    }

    #[test]
    fn fm_parity_with_python() {
        check_parity("data/055/fm.cheap.txt", "data/055/fm.cheap.ref.csv");
    }
}

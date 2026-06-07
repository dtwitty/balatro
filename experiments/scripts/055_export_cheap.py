#!/usr/bin/env python3
"""055 Phase 5 — export distilled cheap leaves (linear, FM) for the Rust engine.

Trains the GBT teacher on the full corpus (with abs-gap features, in features.rs
order: base150 + gap_abs + gap_per_hand), distills a linear (ridge-on-logit) and
an FM student from the teacher logit, and writes:
  - data/055/linear.cheap.txt , data/055/fm.cheap.txt   (cheap_model.rs format)
  - data/055/{linear,fm}.cheap.ref.csv                  (raw,prob,RAW feats ×152)
The ref rows hold UNSCALED features (what features.rs emits); the Rust model
applies the exported μ/σ itself, so parity confirms the whole pipeline.

Usage: .venv/bin/python 055_export_cheap.py [--trees 130] [--fm-rank 8] [--seed 0]
                                            [--ref-rows 4000]
"""
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]
SOURCES = [("broad", 0), ("t800", 100_000_000), ("t1200", 200_000_000), ("t800_ext", 300_000_000)]
DATA = "data/055"


def sigmoid(z):
    return 1.0/(1.0+np.exp(-np.clip(z, -30, 30)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1-eps)
    return np.log(p/(1-p))


class FM:
    """yhat = w0 + w·x + ½ Σ_f((Σ_i V_if x_i)² − Σ_i V_if² x_i²). Adam, MSE to target."""
    def __init__(self, d, k=8, lr=0.05, epochs=250, l2=1e-5, seed=0):
        rng = np.random.default_rng(seed)
        self.w0 = 0.0; self.w = np.zeros(d); self.V = 0.01*rng.standard_normal((d, k))
        self.k, self.lr, self.epochs, self.l2 = k, lr, epochs, l2

    def _raw(self, X):
        lin = self.w0 + X@self.w
        vx = X@self.V
        x2v2 = (X*X)@(self.V*self.V)
        return lin+0.5*np.sum(vx*vx-x2v2, axis=1), vx

    def fit(self, X, t):
        n = len(X); b1, b2, eps = 0.9, 0.999, 1e-8
        mw0 = vw0 = 0.0
        mw = np.zeros_like(self.w); vw = np.zeros_like(self.w)
        mV = np.zeros_like(self.V); vV = np.zeros_like(self.V)
        for ep in range(1, self.epochs+1):
            pred, vx = self._raw(X); g = (pred-t)/n
            gw0 = g.sum(); gw = X.T@g + self.l2*self.w
            gV = X.T@(g[:, None]*vx) - self.V*((X*X).T@g)[:, None] + self.l2*self.V
            mw0 = b1*mw0+(1-b1)*gw0; vw0 = b2*vw0+(1-b2)*gw0*gw0
            self.w0 -= self.lr*(mw0/(1-b1**ep))/(np.sqrt(vw0/(1-b2**ep))+eps)
            mw = b1*mw+(1-b1)*gw; vw = b2*vw+(1-b2)*gw*gw
            self.w -= self.lr*(mw/(1-b1**ep))/(np.sqrt(vw/(1-b2**ep))+eps)
            mV = b1*mV+(1-b1)*gV; vV = b2*vV+(1-b2)*gV*gV
            self.V -= self.lr*(mV/(1-b1**ep))/(np.sqrt(vV/(1-b2**ep))+eps)
        return self

    def raw(self, X):
        return self._raw(X)[0]


def fmt(a):
    return " ".join(f"{v:.8g}" for v in np.asarray(a).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=130)
    ap.add_argument("--fm-rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-rows", type=int, default=4000)
    a = ap.parse_args()

    frames = []
    for stem, off in SOURCES:
        try:
            d = pd.read_csv(f"{DATA}/{stem}.csv")
        except FileNotFoundError:
            continue
        d["game_id"] = d["game_id"].astype(np.int64)+off
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["gap_abs"] = (df["target"]-df["score"]).clip(lower=0).astype(np.float32)
    df["gap_per_hand"] = (df["gap_abs"]/df["hands_left"].clip(lower=1)).astype(np.float32)
    feats = [c for c in df.columns if c not in META]   # base150 + gap_abs + gap_per_hand
    d = len(feats)
    X = df[feats].to_numpy(np.float32); y = df["label"].to_numpy(float)
    print(f"corpus rows={len(df)} feats={d} (features.rs order)", flush=True)

    # Teacher GBT on all rows -> distillation target (teacher logit).
    cfg = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
               min_data_in_leaf=50, feature_fraction=1.0, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=0.0, seed=a.seed, verbose=-1)
    teach = lgb.train(cfg, lgb.Dataset(X, y, params={"feature_pre_filter": False}),
                      num_boost_round=a.trees)
    soft = logit(teach.predict(X))

    sc = StandardScaler().fit(X)
    Z = sc.transform(X).astype(np.float64)
    mu, sigma = sc.mean_, sc.scale_

    rng = np.random.default_rng(a.seed)
    ref_idx = rng.choice(len(df), size=min(a.ref_rows, len(df)), replace=False)

    # ---- linear (ridge distilled to teacher logit) ----
    rd = Ridge(alpha=1.0).fit(Z, soft)
    with open(f"{DATA}/linear.cheap.txt", "w") as f:
        f.write("linear\n")
        f.write(f"d {d}\n")
        f.write(f"bias {rd.intercept_:.10g}\n")
        f.write("w " + fmt(rd.coef_) + "\n")
        f.write("mu " + fmt(mu) + "\n")
        f.write("sigma " + fmt(sigma) + "\n")
    raw_lin = rd.intercept_ + Z@rd.coef_
    with open(f"{DATA}/linear.cheap.ref.csv", "w") as f:
        f.write("raw,prob," + ",".join(feats) + "\n")
        for i in ref_idx:
            f.write(f"{raw_lin[i]:.10g},{sigmoid(raw_lin[i]):.10g}," +
                    ",".join(f"{v:.8g}" for v in X[i]) + "\n")
    print(f"  wrote linear.cheap.txt + ref ({len(ref_idx)} rows)", flush=True)

    # ---- FM (distilled) ----
    fm = FM(d, k=a.fm_rank, epochs=250, seed=a.seed).fit(Z, soft)
    with open(f"{DATA}/fm.cheap.txt", "w") as f:
        f.write("fm\n")
        f.write(f"d {d}\n")
        f.write(f"k {a.fm_rank}\n")
        f.write(f"w0 {fm.w0:.10g}\n")
        f.write("w " + fmt(fm.w) + "\n")
        f.write("mu " + fmt(mu) + "\n")
        f.write("sigma " + fmt(sigma) + "\n")
        f.write("v " + fmt(fm.V) + "\n")     # feature-major i*k+f (V is (d,k) row-major)
    raw_fm = fm.raw(Z)
    with open(f"{DATA}/fm.cheap.ref.csv", "w") as f:
        f.write("raw,prob," + ",".join(feats) + "\n")
        for i in ref_idx:
            f.write(f"{raw_fm[i]:.10g},{sigmoid(raw_fm[i]):.10g}," +
                    ",".join(f"{v:.8g}" for v in X[i]) + "\n")
    print(f"  wrote fm.cheap.txt (k={a.fm_rank}) + ref ({len(ref_idx)} rows)", flush=True)


if __name__ == "__main__":
    main()

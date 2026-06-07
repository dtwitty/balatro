#!/usr/bin/env python3
"""055 Phase 5 — architecture sweep: cheap students vs the GBT teacher.

τ-decomposition showed the net-leaf tax is ~100% model eval (tree traversal),
~0% feature extraction. So the lever is a cheaper MODEL. This trains cheap dense
students and compares them to the 130-tree GBT on three axes:
  - AUC (overall + per-target bucket; ranking signal `b`)
  - ECE (calibration)
  - eval cost in MACs (speed proxy; a linear model ~ 152 MACs vs the GBT's
    branchy 130-tree walk measured at ~4143 ns by tau-profile)

Students, each trained two ways — on hard 0/1 labels AND DISTILLED from the
teacher's logit (the smooth target carries more signal than binary labels):
  - linear   (logistic / ridge-on-logit)
  - FM       (factorization machine, rank k — recovers pairwise interactions,
              the GBT's edge over linear, at near-linear cost)
  - MLP      (sklearn MLPRegressor/Classifier, 1 hidden layer)

Dense models get StandardScaler (raw histograms/gap_abs need it; GBT does not).
Corpus + abs-gap features identical to 055_broad_retrain.py.

Usage: .venv/bin/python 055_arch_sweep.py [--trees 130] [--seed 0] [--fm-rank 8]
                                          [--mlp-hidden 32]
"""
import argparse, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]
SOURCES = [("broad", 0), ("t800", 100_000_000), ("t1200", 200_000_000), ("t800_ext", 300_000_000)]
DATA = "data/055"
BUCKETS = [(300, 800), (800, 1200), (1200, 1501)]


def auc(p, y):
    o = np.argsort(p, kind="mergesort"); r = np.empty(len(p), float); r[o] = np.arange(1, len(p)+1)
    _, inv, c = np.unique(p, return_inverse=True, return_counts=True)
    s = np.zeros(len(c)); np.add.at(s, inv, r); r = (s/c)[inv]
    n1 = float(y.sum()); n0 = len(y)-n1
    return float("nan") if n1 == 0 or n0 == 0 else (r[y == 1].sum()-n1*(n1+1)/2)/(n1*n0)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins+1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins-1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean()*abs(y[m].mean()-p[m].mean())
    return e


def sigmoid(z):
    return 1.0/(1.0+np.exp(-np.clip(z, -30, 30)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1-eps)
    return np.log(p/(1-p))


class FM:
    """Minimal factorization machine: yhat = w0 + w·x + ½ Σ_f ((Σ_i v_if x_i)² −
    Σ_i v_if² x_i²). Trained by full-batch Adam to a real-valued target (logit
    for distillation, or 0/1). MACs ≈ d + 2·d·k."""
    def __init__(self, d, k=8, lr=0.05, epochs=200, l2=1e-5, seed=0):
        rng = np.random.default_rng(seed)
        self.w0 = 0.0; self.w = np.zeros(d)
        self.V = 0.01*rng.standard_normal((d, k))
        self.k, self.lr, self.epochs, self.l2 = k, lr, epochs, l2

    def _raw(self, X):
        lin = self.w0 + X@self.w
        vx = X@self.V                      # (n,k)
        x2v2 = (X*X)@(self.V*self.V)       # (n,k)
        inter = 0.5*np.sum(vx*vx-x2v2, axis=1)
        return lin+inter, vx

    def fit(self, X, t):
        n = len(X)
        mw0=mw=mV=vw0=vw=vV=0.0
        mw=np.zeros_like(self.w); vw=np.zeros_like(self.w)
        mV=np.zeros_like(self.V); vV=np.zeros_like(self.V)
        b1,b2,eps=0.9,0.999,1e-8
        for ep in range(1, self.epochs+1):
            pred, vx = self._raw(X)
            g = (pred-t)/n                  # MSE grad wrt pred
            gw0 = g.sum()
            gw = X.T@g + self.l2*self.w
            # dInter/dV_f = x_i*(Σ_j v_jf x_j) − v_if x_i²  → vectorized:
            gV = X.T@(g[:,None]*vx) - (self.V*((X*X).T@g)[:,None]) + self.l2*self.V
            for (p,gp,m,v) in [("w0",gw0,"mw0","vw0"),("w",gw,"mw","vw"),("V",gV,"mV","vV")]:
                pass
            # Adam updates (manual, three params)
            mw0=b1*mw0+(1-b1)*gw0; vw0=b2*vw0+(1-b2)*gw0*gw0
            self.w0-=self.lr*(mw0/(1-b1**ep))/(np.sqrt(vw0/(1-b2**ep))+eps)
            mw=b1*mw+(1-b1)*gw; vw=b2*vw+(1-b2)*gw*gw
            self.w-=self.lr*(mw/(1-b1**ep))/(np.sqrt(vw/(1-b2**ep))+eps)
            mV=b1*mV+(1-b1)*gV; vV=b2*vV+(1-b2)*gV*gV
            self.V-=self.lr*(mV/(1-b1**ep))/(np.sqrt(vV/(1-b2**ep))+eps)
        return self

    def raw(self, X):
        return self._raw(X)[0]


def load_corpus(seed):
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
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fm-rank", type=int, default=8)
    ap.add_argument("--mlp-hidden", type=int, default=32)
    a = ap.parse_args()

    df = load_corpus(a.seed)
    feats = [c for c in df.columns if c not in META] + []
    feats = [c for c in df.columns if c not in META]  # base150 + gap_abs + gap_per_hand
    d = len(feats)
    y = df["label"].to_numpy(float); tgt = df["target"].to_numpy()
    X = df[feats].to_numpy(np.float32)
    print(f"corpus rows={len(df)} feats={d} games={df['game_id'].nunique()}", flush=True)

    rng = np.random.default_rng(a.seed)
    games = df["game_id"].unique(); rng.shuffle(games)
    tr_g = set(games[:int(0.80*len(games))])
    tr = df["game_id"].isin(tr_g).to_numpy(); te = ~tr
    ytr, yte = y[tr], y[te]; ttgt = tgt[te]

    def line(name, p, macs):
        b = "  ".join(f"t[{lo}-{hi})={auc(p[(ttgt>=lo)&(ttgt<hi)], yte[(ttgt>=lo)&(ttgt<hi)]):.4f}"
                      for lo, hi in BUCKETS)
        print(f"  {name:28s} AUC={auc(p,yte):.4f} ECE={ece(p,yte):.4f} ~MACs={macs:>6}  [{b}]", flush=True)

    # ---- Teacher: GBT ----
    cfg = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
               min_data_in_leaf=50, feature_fraction=1.0, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=0.0, seed=a.seed, verbose=-1)
    t0 = time.time()
    teach = lgb.train(cfg, lgb.Dataset(X[tr], ytr, params={"feature_pre_filter": False}),
                      num_boost_round=a.trees)
    p_te = teach.predict(X[te])
    soft_tr = logit(teach.predict(X[tr]))     # distillation target (teacher logit)
    print(f"\n=== TEACHER (GBT {a.trees} trees, measured ~4143 ns/eval) [{time.time()-t0:.0f}s] ===", flush=True)
    line(f"GBT-{a.trees}", p_te, f"~{a.trees*6}cmp")

    # Scale features for dense models.
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]).astype(np.float32), sc.transform(X[te]).astype(np.float32)

    print("\n=== STUDENTS (dense; MACs = eval cost proxy) ===", flush=True)
    # Linear — hard labels
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    line("linear (hard labels)", lr.predict_proba(Xte)[:, 1], d)
    # Linear — distilled (ridge to teacher logit)
    rd = Ridge(alpha=1.0).fit(Xtr, soft_tr)
    line("linear (distilled)", sigmoid(rd.predict(Xte)), d)

    # FM — distilled and hard
    fm_d = FM(d, k=a.fm_rank, epochs=250, seed=a.seed).fit(Xtr, soft_tr)
    line(f"FM-k{a.fm_rank} (distilled)", sigmoid(fm_d.raw(Xte)), d+2*d*a.fm_rank)
    fm_h = FM(d, k=a.fm_rank, epochs=250, seed=a.seed).fit(Xtr, ytr*6-3)  # logit-ish target
    line(f"FM-k{a.fm_rank} (hard)", sigmoid(fm_h.raw(Xte)), d+2*d*a.fm_rank)

    # MLP — distilled (regress to logit) and hard
    h = a.mlp_hidden
    mlp_d = MLPRegressor(hidden_layer_sizes=(h,), activation="relu", alpha=1e-4,
                         max_iter=120, random_state=a.seed).fit(Xtr, soft_tr)
    line(f"MLP-{h} (distilled)", sigmoid(mlp_d.predict(Xte)), d*h+h)
    mlp_h = MLPRegressor(hidden_layer_sizes=(h,), activation="relu", alpha=1e-4,
                         max_iter=120, random_state=a.seed).fit(Xtr, ytr)
    line(f"MLP-{h} (hard prob)", np.clip(mlp_h.predict(Xte), 0, 1), d*h+h)


if __name__ == "__main__":
    main()

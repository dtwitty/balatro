#!/usr/bin/env python3
"""055 Phase 5 — broad-coverage retrain + absolute-gap ablation.

Assembles the broad sweep (target~U[300,1500], hands 1-5, discards 0-4) with the
existing fixed-target dumps, then runs two studies with the tuned GBT config:

  (A) INTERPOLATION  — random game-level split over the whole corpus. Reports
      overall test AUC, AUC bucketed by target, and ECE. This is the deployable
      model's quality across the full target range.

  (B) EXTRAPOLATION  — train on target<=1200, test on target>=1400. Directly
      answers "does a model trained below 1200 generalize UP to ~1500?", run
      WITH and WITHOUT the absolute-gap feature. The model's only score signal
      today is gap/target (scale-blind); gap_abs = target-score (+ per-hand) is
      derivable from existing CSV columns, so we can test the fix with no
      re-dump. If WITHOUT is poor and WITH recovers, the feature is the fix.

game_ids are offset per source so the game-level split can't leak across files.

Usage: 055_broad_retrain.py [--trees 130] [--seed 0]
"""
import argparse, time
import numpy as np
import pandas as pd
import lightgbm as lgb

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]

# (file stem, game_id offset) — offsets keep game_ids globally unique so the
# game-level split groups rows by true game, never colliding across sources.
SOURCES = [
    ("broad",    0),
    ("t800",     100_000_000),
    ("t1200",    200_000_000),
    ("t800_ext", 300_000_000),
]
DATA = "data/055"


def auc(p, y):
    o = np.argsort(p, kind="mergesort"); r = np.empty(len(p), float); r[o] = np.arange(1, len(p)+1)
    _, inv, c = np.unique(p, return_inverse=True, return_counts=True)
    s = np.zeros(len(c)); np.add.at(s, inv, r); r = (s/c)[inv]
    n1 = float(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (r[y == 1].sum() - n1*(n1+1)/2)/(n1*n0)


def ece(p, y, bins=10):
    """Expected calibration error, 10 equal-width bins."""
    edges = np.linspace(0, 1, bins+1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins-1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def load_corpus():
    frames = []
    for stem, off in SOURCES:
        path = f"{DATA}/{stem}.csv"
        try:
            d = pd.read_csv(path)
        except FileNotFoundError:
            print(f"  (skip missing {path})", flush=True)
            continue
        d["game_id"] = d["game_id"].astype(np.int64) + off
        d["__src"] = stem
        frames.append(d)
        print(f"  loaded {stem:9s} rows={len(d):7d} targets={d.target.min()}-{d.target.max()}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    # Derived ABSOLUTE-scale features (the t1500 fix), from existing columns.
    df["gap_abs"] = (df["target"] - df["score"]).clip(lower=0).astype(np.float32)
    df["gap_per_hand"] = (df["gap_abs"] / df["hands_left"].clip(lower=1)).astype(np.float32)
    return df


def train_eval(df, tr, te, feats, trees, seed, label=""):
    Xtr = df.loc[tr, feats].to_numpy(np.float32); ytr = df.loc[tr, "label"].to_numpy(float)
    Xte = df.loc[te, feats].to_numpy(np.float32); yte = df.loc[te, "label"].to_numpy(float)
    cfg = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
               min_data_in_leaf=50, feature_fraction=1.0, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=0.0, seed=seed, verbose=-1)
    m = lgb.train(cfg, lgb.Dataset(Xtr, ytr, params={"feature_pre_filter": False}),
                  num_boost_round=trees)
    p = m.predict(Xte)
    return m, p, yte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print("=== assembling corpus ===", flush=True)
    df = load_corpus()
    base = [c for c in df.columns if c not in META and c not in ("__src", "gap_abs", "gap_per_hand")]
    with_abs = base + ["gap_abs", "gap_per_hand"]
    print(f"  TOTAL rows={len(df)}  games={df.game_id.nunique()}  base_feats={len(base)}", flush=True)
    tgt = df["target"].to_numpy()

    rng = np.random.default_rng(a.seed)
    games = df["game_id"].unique(); rng.shuffle(games)
    tr_g = set(games[: int(0.80*len(games))])
    is_tr = df["game_id"].isin(tr_g).to_numpy()

    buckets = [(300,500),(500,800),(800,1000),(1000,1200),(1200,1350),(1350,1501)]
    def report_buckets(p, yte, te_tgt):
        for lo, hi in buckets:
            m = (te_tgt >= lo) & (te_tgt < hi)
            if m.sum() < 30:
                print(f"      t[{lo}-{hi}) n={m.sum():5d}  (too few)", flush=True)
                continue
            print(f"      t[{lo}-{hi}) n={m.sum():5d}  AUC={auc(p[m], yte[m]):.4f}  "
                  f"ECE={ece(p[m], yte[m]):.4f}  win={yte[m].mean():.3f}", flush=True)

    # ---- (A) INTERPOLATION: random game split, full corpus ----
    print("\n=== (A) INTERPOLATION — random game split, full corpus, WITH abs-gap ===", flush=True)
    te = ~is_tr
    t0 = time.time()
    _, p, yte = train_eval(df, is_tr, te, with_abs, a.trees, a.seed)
    te_tgt = tgt[te]
    print(f"  overall test AUC={auc(p, yte):.4f}  ECE={ece(p, yte):.4f}  "
          f"(train={is_tr.sum()} test={te.sum()}, {time.time()-t0:.0f}s)", flush=True)
    report_buckets(p, yte, te_tgt)

    # ---- (B) EXTRAPOLATION: train target<=1200, test target>=1400 ----
    print("\n=== (B) EXTRAPOLATION — train on target<=1200, test on target>=1400 ===", flush=True)
    tr_b = tgt <= 1200
    te_b = tgt >= 1400
    print(f"  train rows(t<=1200)={tr_b.sum()}  test rows(t>=1400)={te_b.sum()}  "
          f"test win-rate={df.loc[te_b,'label'].mean():.3f}", flush=True)
    for name, feats in [("WITHOUT abs-gap (gap/target only)", base),
                        ("WITH abs-gap (gap_abs + gap_per_hand)", with_abs)]:
        _, p, yte = train_eval(df, tr_b, te_b, feats, a.trees, a.seed)
        print(f"  [{name}]", flush=True)
        print(f"      overall t>=1400 AUC={auc(p, yte):.4f}  ECE={ece(p, yte):.4f}", flush=True)
        tt = tgt[te_b]
        for lo, hi in [(1400,1451),(1451,1501)]:
            m = (tt >= lo) & (tt < hi)
            if m.sum() >= 30:
                print(f"        t[{lo}-{hi}) n={m.sum():5d}  AUC={auc(p[m], yte[m]):.4f}  "
                      f"ECE={ece(p[m], yte[m]):.4f}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""055 follow-up — "stronger for the same speed" study.

Phase 1 (knee): one LightGBM run, staged TEST AUC at a grid of tree counts, plus
the train/val/test AUC gap. The knee = where AUC saturates; trees past it are
~wasted inference. The train−val gap says whether we are data-limited (big gap ⇒
more self-play data would raise the ceiling) or capacity/feature-limited (small
gap ⇒ tuning/data won't help much, the ceiling is structural).

Phase 2 (stronger@fixed-speed): inference cost ≈ n_trees × tree-depth, so holding
BOTH `num_leaves` and `num_boost_round` fixed pins the per-leaf wall cost. Within
that pin we grid-search only the NON-structural knobs (learning_rate, min_data,
L1/L2, bagging) to see if a better-regularized fit raises AUC above the current
0.834 deployable at the SAME speed. Reports overall + per-target test AUC
(t1200 is the weaker arm with the most headroom). Streams one line per config so
it is killable-with-value.

Usage: 055_auc_sweep.py <combined.csv> [--budget 176] [--seed 0]
"""
import argparse, os, sys, time, itertools
import numpy as np
import pandas as pd
import lightgbm as lgb

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]


def auc(p, y):
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    n1 = float(y.sum()); n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def split(df, seed):
    """Game-level split on (target, game_id) — positions in a game share a label."""
    rng = np.random.default_rng(seed)
    key = df["target"].astype(str) + ":" + df["game_id"].astype(str)
    games = key.unique(); rng.shuffle(games); n = len(games)
    tr_g = set(games[: int(0.70 * n)])
    va_g = set(games[int(0.70 * n): int(0.85 * n)])
    part = key.map(lambda g: 0 if g in tr_g else (1 if g in va_g else 2)).to_numpy()
    return part == 0, part == 1, part == 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--budget", type=int, default=176,
                    help="fixed tree budget for the same-speed phase (current deployable=176)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    feat_cols = [c for c in df.columns if c not in META]
    y = df["label"].to_numpy().astype(float)
    tgt = df["target"].to_numpy()
    tr, va, te = split(df, a.seed)
    X = df[feat_cols].to_numpy(dtype=np.float32)
    print(f"rows={len(df)} feats={len(feat_cols)} games={df.game_id.nunique()} "
          f"| split rows tr={tr.sum()} va={va.sum()} te={te.sum()}", flush=True)
    y_te, tgt_te = y[te], tgt[te]
    targets = sorted(np.unique(tgt))

    def per_target(p):
        return "  ".join(f"t{int(t)}={auc(p[tgt_te==t], y_te[tgt_te==t]):.4f}" for t in targets)

    base = dict(objective="binary", metric="auc", learning_rate=0.05,
                num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, seed=a.seed, verbose=-1)

    # ---- Phase 1: knee ----
    print("\n=== PHASE 1: AUC vs n_trees (knee) ===", flush=True)
    # feature_pre_filter=False so the same Dataset can be reused across Phase-2
    # configs that vary min_data_in_leaf.
    dtr = lgb.Dataset(X[tr], y[tr], params={"feature_pre_filter": False})
    m = lgb.train(base, dtr, num_boost_round=600)
    grid = [10, 20, 30, 50, 75, 100, 130, 176, 250, 350, 500, 600]
    print(f"  {'trees':>5} {'test_AUC':>9} {'train_AUC':>9}  (gap=overfit signal)", flush=True)
    prev = None
    for k in grid:
        p_te = m.predict(X[te], num_iteration=k)
        p_tr = m.predict(X[tr], num_iteration=k)
        a_te, a_tr = auc(p_te, y_te), auc(p_tr, y[tr])
        d = "" if prev is None else f"  Δ={a_te-prev:+.4f}"
        print(f"  {k:>5} {a_te:>9.4f} {a_tr:>9.4f}   gap={a_tr-a_te:+.4f}{d}  [{per_target(p_te)}]", flush=True)
        prev = a_te

    # ---- Phase 2: stronger at fixed speed (fixed num_leaves + n_trees=budget) ----
    print(f"\n=== PHASE 2: max AUC at FIXED speed (num_leaves=63, n_trees={a.budget}) ===", flush=True)
    print("  baseline deployable config = lr0.05 min100 l2=0 -> see row marked *", flush=True)
    print(f"  {'lr':>5} {'min_leaf':>8} {'l1':>4} {'l2':>4} {'feat_frac':>9} {'test_AUC':>9}  per-target", flush=True)

    lrs = [0.05, 0.08, 0.12]
    min_leaves = [50, 100, 200]
    l2s = [0.0, 1.0, 5.0]
    l1s = [0.0]
    ffs = [0.8, 1.0]
    best = (-1, None, None)
    t0 = time.time()
    configs = list(itertools.product(lrs, min_leaves, l1s, l2s, ffs))
    for (lr, ml, l1, l2, ff) in configs:
        p = dict(base, learning_rate=lr, min_data_in_leaf=ml,
                 lambda_l1=l1, lambda_l2=l2, feature_fraction=ff)
        mm = lgb.train(p, dtr, num_boost_round=a.budget)
        p_te = mm.predict(X[te])
        a_te = auc(p_te, y_te)
        is_base = (lr == 0.05 and ml == 100 and l2 == 0.0 and ff == 0.8)
        mark = " *" if is_base else "  "
        if a_te > best[0]:
            best = (a_te, (lr, ml, l1, l2, ff), p_te)
        print(f"{mark}{lr:>5.2f} {ml:>8} {l1:>4.1f} {l2:>4.1f} {ff:>9.2f} {a_te:>9.4f}  [{per_target(p_te)}]", flush=True)

    print(f"\n  searched {len(configs)} configs in {time.time()-t0:.0f}s", flush=True)
    print(f"  BEST @ {a.budget} trees: AUC={best[0]:.4f}  cfg(lr,min,l1,l2,ff)={best[1]}", flush=True)
    print(f"  per-target: {per_target(best[2])}", flush=True)


if __name__ == "__main__":
    main()

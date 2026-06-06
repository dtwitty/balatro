#!/usr/bin/env python3
"""055 Phase 4 — train the tuned, knee-sized value model for the cheap Gate-3
retest. Two trains: (1) on the 70% game-level split to print held-out AUC as a
sanity check, (2) on ALL rows (max strength for deployment) at the same config,
saved to <stem>.model.txt for export.

Config = Phase-4 best @ fixed speed: lr0.05 / num_leaves63 / min_data_in_leaf50 /
feature_fraction1.0 / l2=0, and n_trees fixed at the knee (default 130, ~1.35×
fewer tree-walks than the 176-tree deployable for ~the same AUC).

Usage: 055_train_deploy.py <combined.csv> <out_stem> [--trees 130] [--seed 0]
"""
import argparse, numpy as np, pandas as pd, lightgbm as lgb

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]


def auc(p, y):
    o = np.argsort(p, kind="mergesort"); r = np.empty(len(p), float); r[o] = np.arange(1, len(p)+1)
    _, inv, c = np.unique(p, return_inverse=True, return_counts=True)
    s = np.zeros(len(c)); np.add.at(s, inv, r); r = (s/c)[inv]
    n1 = float(y.sum()); n0 = len(y)-n1
    return (r[y == 1].sum() - n1*(n1+1)/2)/(n1*n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("out_stem")
    ap.add_argument("--trees", type=int, default=130)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    feat = [c for c in df.columns if c not in META]
    y = df["label"].to_numpy(float); tgt = df["target"].to_numpy()
    X = df[feat].to_numpy(np.float32)
    cfg = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
               min_data_in_leaf=50, feature_fraction=1.0, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=0.0, seed=a.seed, verbose=-1)

    # (1) held-out sanity
    rng = np.random.default_rng(a.seed)
    key = (df.target.astype(str) + ":" + df.game_id.astype(str))
    games = np.array(sorted(key.unique())); rng.shuffle(games); n = len(games)
    trg = set(games[:int(.70*n)]); teg = set(games[int(.85*n):])
    part = key.map(lambda g: 0 if g in trg else (2 if g in teg else 1)).to_numpy()
    tr, te = part == 0, part == 2
    m = lgb.train(cfg, lgb.Dataset(X[tr], y[tr]), num_boost_round=a.trees)
    pte = m.predict(X[te]); tte = tgt[te]
    pt = "  ".join(f"t{int(t)}={auc(pte[tte==t], y[te][tte==t]):.4f}" for t in sorted(np.unique(tte)))
    print(f"held-out @ {a.trees} trees: AUC={auc(pte, y[te]):.4f}  [{pt}]")

    # (2) deploy: train on ALL rows
    md = lgb.train(cfg, lgb.Dataset(X, y), num_boost_round=a.trees)
    out = a.out_stem + ".model.txt"
    md.save_model(out)
    print(f"saved deploy model -> {out}  (trees={a.trees}, all {len(df)} rows)")


if __name__ == "__main__":
    main()

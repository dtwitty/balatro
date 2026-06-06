#!/usr/bin/env python3
"""055 Gate 1 — does a learned value model beat a single greedy rollout offline?

Reads a dump-positions CSV, trains a LightGBM value model on the 150 features to
predict the realized 0/1 outcome, and compares it on a GAME-LEVEL held-out test
split against the baselines from 055 §4:

  - single greedy rollout   (the `rollout_pred` column — the thing it replaces)
  - gap-only logistic       (sanity floor: are the features used at all?)
  - base rate constant      (Brier floor)

GATE 1 PASSES iff  Brier(net) < Brier(rollout) - margin  AND  Brier(net) < Brier(gap-only).

Also prints a Gate-2 preview (reliability/ECE + the exact-row check) for free,
since the data is already loaded. Saves the model to <csv_dir>/<stem>.model.txt.

Usage: 055_gate1.py <dump.csv> [--margin 0.005] [--seed 0]
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y):
    # rank-based AUC; ties averaged. No sklearn import needed.
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    n1 = float(y.sum()); n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    rows = []
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        conf, acc, w = p[m].mean(), y[m].mean(), m.mean()
        e += w * abs(conf - acc)
        rows.append((b, int(m.sum()), conf, acc))
    return e, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    feat_cols = [c for c in df.columns if c not in META]
    assert len(feat_cols) == 150, f"expected 150 features, got {len(feat_cols)}"
    y_all = df["label"].to_numpy().astype(float)
    print(f"rows={len(df)}  features={len(feat_cols)}  "
          f"win_rate={y_all.mean():.4f}  games={df.game_id.nunique()}")

    # ---- GAME-LEVEL split (positions in a game share the label -> leak) ----
    # Group on (target, game_id) so concatenated multi-target dumps (which reuse
    # seeds 0..N per target) never collide across targets.
    rng = np.random.default_rng(a.seed)
    key = df["target"].astype(str) + ":" + df["game_id"].astype(str)
    games = key.unique()
    rng.shuffle(games)
    n = len(games)
    tr_g = set(games[: int(0.70 * n)])
    va_g = set(games[int(0.70 * n): int(0.85 * n)])
    te_g = set(games[int(0.85 * n):])
    part = key.map(lambda g: 0 if g in tr_g else (1 if g in va_g else 2)).to_numpy()
    tr, va, te = part == 0, part == 1, part == 2
    print(f"split games  train={len(tr_g)} val={len(va_g)} test={len(te_g)}  "
          f"rows train={tr.sum()} val={va.sum()} test={te.sum()}")

    X = df[feat_cols].to_numpy(dtype=np.float32)

    # ---- LightGBM value model ----
    dtr = lgb.Dataset(X[tr], y_all[tr])
    dva = lgb.Dataset(X[va], y_all[va], reference=dtr)
    params = dict(objective="binary", metric="binary_logloss",
                  learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  seed=a.seed, verbose=-1)
    model = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
    p_net = model.predict(X[te])

    # ---- baselines on the SAME test rows ----
    p_roll = df["rollout_pred"].to_numpy(dtype=float)[te]
    gap_idx = feat_cols.index("gap_norm")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X[tr][:, [gap_idx]], y_all[tr])
    p_gap = lr.predict_proba(X[te][:, [gap_idx]])[:, 1]
    p_base = np.full(te.sum(), y_all[tr].mean())
    y_te = y_all[te]

    def row(name, p):
        return f"  {name:<22} Brier={brier(p,y_te):.4f}  logloss={logloss(p,y_te):.4f}  AUC={auc(p,y_te):.4f}"

    print("\n=== GATE 1 (test split) ===")
    print(row("value-net (lgbm)", p_net))
    print(row("single greedy rollout", p_roll))
    print(row("gap-only logistic", p_gap))
    print(row("base-rate constant", p_base))

    b_net, b_roll, b_gap = brier(p_net, y_te), brier(p_roll, y_te), brier(p_gap, y_te)
    beats_roll = b_net < b_roll - a.margin
    beats_gap = b_net < b_gap
    verdict = "PASS" if (beats_roll and beats_gap) else "FAIL"
    print(f"\n  beats rollout by >{a.margin}: {beats_roll}  (Δ={b_roll-b_net:+.4f})")
    print(f"  beats gap-only:           {beats_gap}  (Δ={b_gap-b_net:+.4f})")
    print(f"  >>> GATE 1: {verdict} <<<")

    # ---- Gate-2 preview (free): calibration + exact-row ground truth ----
    e, rows = ece(p_net, y_te)
    print(f"\n=== GATE 2 preview ===\n  ECE={e:.4f}  (reliability deciles: bin n conf acc)")
    for b, cnt, conf, acc in rows:
        print(f"    bin{b} n={cnt:<5} conf={conf:.3f} acc={acc:.3f}")
    ex = df["exact"].to_numpy()
    em = te & ~np.isnan(ex)
    if em.any():
        ex_true = ex[em]
        ex_net = model.predict(X[em])
        print(f"  exact rows (test)={em.sum()}  "
              f"Brier(net vs exact)={brier(ex_net, ex_true):.4f}  "
              f"mean|net-exact|={np.mean(np.abs(ex_net-ex_true)):.4f}")
        # data-integrity: at a last decision the realized label should equal exact
        mism = int((df['label'].to_numpy()[em] != ex_true).sum())
        print(f"  data check: label==exact on exact rows: {em.sum()-mism}/{em.sum()}"
              + ("" if mism == 0 else f"  ** {mism} MISMATCH (bot blundered last decision?)"))

    out = os.path.join(os.path.dirname(a.csv) or ".",
                       os.path.splitext(os.path.basename(a.csv))[0] + ".model.txt")
    model.save_model(out, num_iteration=model.best_iteration)
    print(f"\nsaved model -> {out}  (best_iter={model.best_iteration})")


if __name__ == "__main__":
    main()

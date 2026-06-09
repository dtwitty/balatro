#!/usr/bin/env python3
"""058 Phase 3 — export the LightGBM policy model for the pure-Rust serving path.

Writes, next to <model.txt>:
  <stem>.trees.txt  — flat tree arrays (same format as 055; x[f] <= t -> left).
                      raw = Σ leaf_value (REGRESSION: no sigmoid).
  <stem>.ref.csv    — `raw,target,score,hands_left,discards_left,hand,deck,
                       is_play,move_mask` for K random recorded rows, so the Rust
                       featurizer+tree-walk can assert raw-score parity end-to-end
                       (Rust rebuilds state+move from the raw fields).

Usage: 058_export_policy.py <model.txt> <teacher.csv> [--k 256]
"""
import argparse, os, importlib.util
import numpy as np
import pandas as pd
import lightgbm as lgb

# import featurize() from the trainer so feature order is guaranteed identical
_spec = importlib.util.spec_from_file_location(
    "trainer", os.path.join(os.path.dirname(__file__), "058_train_policy.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)


def flatten(node):
    feat, thr, left, right, leaves = [], [], [], [], []
    node_id, leaf_id = [0], [0]

    def rec(nd):
        if "leaf_value" in nd:
            lid = leaf_id[0]; leaf_id[0] += 1
            leaves.append(nd["leaf_value"])
            return -(lid + 1)
        my = node_id[0]; node_id[0] += 1
        feat.append(nd["split_feature"]); thr.append(nd["threshold"])
        left.append(None); right.append(None)
        assert nd["decision_type"] == "<=", nd["decision_type"]
        lc = rec(nd["left_child"]); rc = rec(nd["right_child"])
        left[my], right[my] = lc, rc
        return my

    rec(node)
    return feat, thr, left, right, leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("csv")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    bst = lgb.Booster(model_file=a.model)
    trees = bst.dump_model()["tree_info"]
    stem = os.path.splitext(a.model)[0]

    with open(stem + ".trees.txt", "w") as fh:
        fh.write(f"ntrees {len(trees)}\n")
        for ti in trees:
            feat, thr, left, right, leaves = flatten(ti["tree_structure"])
            fh.write(f"tree {len(leaves)}\n")
            fh.write("f " + " ".join(map(str, feat)) + "\n")
            fh.write("t " + " ".join(repr(x) for x in thr) + "\n")
            fh.write("l " + " ".join(map(str, left)) + "\n")
            fh.write("r " + " ".join(map(str, right)) + "\n")
            fh.write("v " + " ".join(repr(x) for x in leaves) + "\n")
    print(f"wrote {stem}.trees.txt  ({len(trees)} trees)")

    df = pd.read_csv(a.csv)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(df), size=min(a.k, len(df)), replace=False)
    sub = df.iloc[idx].reset_index(drop=True)
    X, names, *_ = _trainer.featurize(sub)
    raw = bst.predict(X, raw_score=True)
    cols = ["target", "score", "hands_left", "discards_left", "hand", "deck", "is_play", "move_mask"]
    with open(stem + ".ref.csv", "w") as fh:
        fh.write("raw," + ",".join(cols) + "\n")
        for j in range(len(sub)):
            fh.write(f"{float(raw[j])!r}," + ",".join(str(int(sub[c][j])) for c in cols) + "\n")
    print(f"wrote {stem}.ref.csv  ({len(sub)} rows)  raw range [{raw.min():.3f},{raw.max():.3f}]")


if __name__ == "__main__":
    main()

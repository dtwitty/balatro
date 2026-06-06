#!/usr/bin/env python3
"""055 Phase 3a — export a LightGBM value model to a compact text format the Rust
hot loop can evaluate, plus a reference-prediction file for a parity unit test.

Output (next to the .model.txt):
  <stem>.trees.txt   — flat tree arrays:
      ntrees <N>
      tree <num_leaves>
      f  <split_feature ints>
      t  <threshold floats>
      l  <left_child ints>     (negative => leaf, leaf_idx = -child-1)
      r  <right_child ints>
      v  <leaf_value floats>
      ... (repeated per tree)
  <stem>.ref.csv     — `raw,prob,<150 features>` for K random rows, so the Rust
                       evaluator can assert raw_score parity vs lightgbm.

Eval semantics (verified by the parity test): raw = sum over trees of the
selected leaf_value; prob = sigmoid(raw). Numeric split: x[f] <= t -> left.
boost_from_average is folded into tree 0 by lightgbm, so there is no separate
init term.

Usage: 055_export_model.py <model.txt> <dump.csv> [--k 64]
"""
import argparse, os
import numpy as np
import pandas as pd
import lightgbm as lgb

META = ["game_id", "turn", "label", "target", "score",
        "discards_left", "hands_left", "hand", "deck", "rollout_pred", "exact"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("csv")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    bst = lgb.Booster(model_file=a.model)
    dump = bst.dump_model()
    trees = dump["tree_info"]
    stem = os.path.splitext(a.model)[0]

    def flatten(struct):
        """Flatten a lightgbm nested tree_structure into the text-format arrays.
        Internal nodes get sequential ids in pre-order; leaves are encoded as
        negative child = -(leaf_id+1)."""
        feat, thr, left, right, leaves = [], [], [], [], []
        node_id = [0]
        leaf_id = [0]

        def rec(node):
            if "leaf_value" in node:
                lid = leaf_id[0]; leaf_id[0] += 1
                leaves.append(node["leaf_value"])
                return -(lid + 1)
            my = node_id[0]; node_id[0] += 1
            feat.append(node["split_feature"])
            thr.append(node["threshold"])
            # reserve slots, fill after children known
            left.append(None); right.append(None)
            assert node["decision_type"] == "<=", node["decision_type"]
            lc = rec(node["left_child"])
            rc = rec(node["right_child"])
            left[my] = lc; right[my] = rc
            return my

        rec(struct)
        return feat, thr, left, right, leaves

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

    # Reference predictions for the Rust parity test.
    df = pd.read_csv(a.csv)
    feat_cols = [c for c in df.columns if c not in META]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(X), size=min(a.k, len(X)), replace=False)
    raw = bst.predict(X[idx], raw_score=True)
    prob = bst.predict(X[idx])
    with open(stem + ".ref.csv", "w") as fh:
        fh.write("raw,prob," + ",".join(feat_cols) + "\n")
        for j, i in enumerate(idx):
            fh.write(f"{float(raw[j])!r},{float(prob[j])!r}," +
                     ",".join(repr(float(v)) for v in X[i]) + "\n")
    print(f"wrote {stem}.ref.csv  ({len(idx)} rows)  raw range [{raw.min():.3f},{raw.max():.3f}]")


if __name__ == "__main__":
    main()

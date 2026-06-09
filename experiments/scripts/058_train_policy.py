#!/usr/bin/env python3
"""058 Phase 2 — featurize + train the ExIt policy prior.

Reads the Phase-1 teacher dump (record-policy CSV: one row per (position, legal
move) with raw masks + Rust-emitted scoring features + teacher visits/Q), builds
a pointwise (state, action) feature matrix, augments it over all 24 suit
permutations, and trains a LightGBM regressor to predict log(1+visits) — the
AlphaZero policy target. Reports NDCG@5 / top-1 vs the teacher on a BY-GAME
holdout (the Phase-0 fidelity axis), and exports the model.

Suit symmetry (S4): suits are an exact relabeling symmetry. The ONLY features
that vary under a suit permutation are the per-named-suit histograms (of hand,
deck, the move, and the kept hand) — 4 groups of 4 suit slots. Augmentation =
permuting those 16 slots by each σ ∈ S4; everything else (ranks, scores, hand
type) is invariant, and the target log(1+visits) is unchanged (move m's visits =
σ(m)'s visits in σ·state). So each base row → 24 rows; group id = (game,turn,σ).

Eval is on the IDENTITY permutation of held-out games only (real fidelity).

Usage:
  python3 058_train_policy.py --csv data/058/teacher_r1.csv \
      --out-model data/058/policy_r1.txt --max-base-rows 1500000
"""
import argparse
import itertools
import numpy as np
import pandas as pd
import lightgbm as lgb

# Bit layout (src/low_level.rs): index = rank*4 + suit; suit in 0..4, rank in 0..13.
SUIT_CONST = [sum(1 << i for i in range(52) if i % 4 == s) for s in range(4)]
RANK_CONST = [sum(1 << i for i in range(52) if i // 4 == r) for r in range(13)]
PERMS = list(itertools.permutations(range(4)))  # 24 suit relabelings


def popcount_by(mask, consts):
    """Return [n, len(consts)] uint8 histogram via vectorized popcount."""
    out = np.empty((len(mask), len(consts)), dtype=np.uint8)
    for j, c in enumerate(consts):
        out[:, j] = np.bitwise_count(mask & np.uint64(c)).astype(np.uint8)
    return out


def featurize(df):
    """Build the base feature matrix. Returns (X, names, y, visits, group_id,
    suit_groups) where suit_groups is a list of 4-tuples of column indices that
    permute together under a suit relabeling."""
    n = len(df)
    hand = df["hand"].to_numpy(np.uint64)
    deck = df["deck"].to_numpy(np.uint64)
    move = df["move_mask"].to_numpy(np.uint64)

    hand_suit = popcount_by(hand, SUIT_CONST)   # suit-AWARE
    deck_suit = popcount_by(deck, SUIT_CONST)   # suit-AWARE
    move_suit = popcount_by(move, SUIT_CONST)   # suit-AWARE
    kept_suit = hand_suit - move_suit           # suit-AWARE (cards kept in hand)
    hand_rank = popcount_by(hand, RANK_CONST)   # invariant (13)

    is_play = df["is_play"].to_numpy(np.float32)
    action_k = np.bitwise_count(move).astype(np.float32)
    hand_size = np.bitwise_count(hand).astype(np.float32)
    deck_size = np.bitwise_count(deck).astype(np.float32)
    target = df["target"].to_numpy(np.float32)
    score = df["score"].to_numpy(np.float32)
    score_needed = np.maximum(target - score, 0).astype(np.float32)
    action_score = df["action_score"].to_numpy(np.float32)
    would_win = df["would_win"].to_numpy(np.float32)
    hand_type = df["hand_type"].to_numpy(np.float32)  # 0..8, 255 = discard
    hand_type = np.where(hand_type == 255, 9.0, hand_type).astype(np.float32)
    hands_left = df["hands_left"].to_numpy(np.float32)
    discards_left = df["discards_left"].to_numpy(np.float32)

    # move rank stats (invariant)
    move_rank = popcount_by(move, RANK_CONST)
    rank_idx = np.arange(13, dtype=np.float32)
    move_rank_max = (move_rank * rank_idx).max(axis=1).astype(np.float32)
    move_rank_sum = (move_rank * rank_idx).sum(axis=1).astype(np.float32)
    kept_max_suit = kept_suit.max(axis=1).astype(np.float32)  # invariant flush signal

    cols, names = [], []
    def add(arr, nm):
        cols.append(arr.reshape(n, -1).astype(np.float32)); names.extend(nm if isinstance(nm, list) else [nm])

    add(score_needed, "score_needed"); add(hands_left, "hands_left"); add(discards_left, "discards_left")
    add(hand_size, "hand_size"); add(deck_size, "deck_size")
    add(hand_rank, [f"hand_rank_{r}" for r in range(13)])
    add(is_play, "is_play"); add(action_k, "action_k"); add(action_score, "action_score")
    add(would_win, "would_win"); add(hand_type, "hand_type")
    add(move_rank_max, "move_rank_max"); add(move_rank_sum, "move_rank_sum")
    add(kept_max_suit, "kept_max_suit")
    # suit-AWARE groups (these permute under σ) — keep each group's 4 cols contiguous
    suit_groups = []
    for arr, base in [(hand_suit, "hand_suit"), (deck_suit, "deck_suit"),
                      (move_suit, "move_suit"), (kept_suit, "kept_suit")]:
        start = sum(c.shape[1] for c in cols)
        add(arr, [f"{base}_{s}" for s in range(4)])
        suit_groups.append(tuple(range(start, start + 4)))

    X = np.concatenate(cols, axis=1)
    visits = df["visits"].to_numpy(np.float64)
    y = np.log1p(visits).astype(np.float32)
    # group id = position; encode (game_id,turn) compactly
    gid = (df["game_id"].to_numpy(np.int64) << 8) | df["turn"].to_numpy(np.int64)
    return X, names, y, visits, gid, suit_groups


def augment(X, y, visits, gid, suit_groups, perms):
    """Expand each row into len(perms) rows by permuting the suit-slot columns.
    Group ids are made unique per (position, σ)."""
    n, F = X.shape
    P = len(perms)
    Xa = np.empty((n * P, F), dtype=np.float32)
    for pi, perm in enumerate(perms):
        block = X.copy()
        for grp in suit_groups:
            cols = list(grp)
            block[:, cols] = X[:, [cols[perm[j]] for j in range(4)]]
        Xa[pi * n:(pi + 1) * n] = block
    ya = np.tile(y, P)
    va = np.tile(visits, P)
    # σ index folded into the group id so each permuted position is its own group
    ga = np.concatenate([(gid * np.int64(P)) + pi for pi in range(P)])
    return Xa, ya, va, ga


def ndcg_top1(pred, visits, gid):
    """Mean NDCG@5 and top-1 accuracy over groups (relevance = teacher visits)."""
    order = np.argsort(gid, kind="stable")
    pred, visits, gid = pred[order], visits[order], gid[order]
    bounds = np.flatnonzero(np.diff(gid)) + 1
    groups = np.split(np.arange(len(gid)), bounds)
    ndcgs, top1s = [], []
    disc = 1.0 / np.log2(np.arange(2, 7))  # positions 1..5
    for g in groups:
        if len(g) < 2:
            continue
        v = visits[g]; p = pred[g]
        if v.sum() == 0:
            continue
        po = np.argsort(-p, kind="stable")[:5]
        io = np.argsort(-v, kind="stable")[:5]
        dcg = (v[po] * disc[:len(po)]).sum()
        idcg = (v[io] * disc[:len(io)]).sum()
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        top1s.append(1.0 if v[np.argmax(p)] == v.max() else 0.0)
    return float(np.mean(ndcgs)), float(np.mean(top1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-model", default="data/058/policy_r1.txt")
    ap.add_argument("--max-base-rows", type=int, default=1_500_000,
                    help="subsample base rows before 24x augmentation (memory cap)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--num-leaves", type=int, default=255)
    ap.add_argument("--num-trees", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"loading {args.csv} ...", flush=True)
    df = pd.read_csv(args.csv)
    print(f"  {len(df):,} rows, {df[['game_id','turn']].drop_duplicates().shape[0]:,} positions", flush=True)

    X, names, y, visits, gid, suit_groups = featurize(df)
    games = df["game_id"].to_numpy(np.int64)

    # split BY GAME (positions in a game are correlated)
    uniq = np.unique(games)
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * args.val_frac))
    val_games = set(uniq[:n_val].tolist())
    is_val = np.array([g in val_games for g in games])
    print(f"  split: {len(uniq)-n_val} train games / {n_val} val games", flush=True)

    Xtr, ytr, vtr, gtr = X[~is_val], y[~is_val], visits[~is_val], gid[~is_val]
    Xva, yva, vva, gva = X[is_val], y[is_val], visits[is_val], gid[is_val]

    # memory cap: subsample TRAIN base rows before augmentation
    if len(Xtr) > args.max_base_rows:
        idx = rng.choice(len(Xtr), args.max_base_rows, replace=False)
        Xtr, ytr, vtr, gtr = Xtr[idx], ytr[idx], vtr[idx], gtr[idx]
        print(f"  capped train base rows to {len(Xtr):,}", flush=True)

    perms = [tuple(range(4))] if args.no_augment else PERMS
    Xtr_a, ytr_a, _, _ = augment(Xtr, ytr, vtr, gtr, suit_groups, perms)
    print(f"  train rows after {len(perms)}x aug: {len(Xtr_a):,}", flush=True)

    # hand_type stays NUMERIC/ordinal (0=HighCard..8=StraightFlush, 9=discard):
    # the Rust serving tree-walk only evaluates `x[f] <= threshold` splits, so we
    # avoid LightGBM categorical (bitset) splits entirely. is_play already
    # separates discards, and the play ordinal order is monotone-meaningful.
    dtr = lgb.Dataset(Xtr_a, label=ytr_a, feature_name=names)
    params = dict(objective="regression", metric="l2", num_leaves=args.num_leaves,
                  learning_rate=args.lr, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, min_data_in_leaf=100, verbose=-1, seed=args.seed)
    print("training ...", flush=True)
    model = lgb.train(params, dtr, num_boost_round=args.num_trees)

    # eval on identity-permutation val (real fidelity)
    pred = model.predict(Xva)
    ndcg, top1 = ndcg_top1(pred, vva, gva)
    base_ndcg, base_top1 = ndcg_top1(Xva[:, names.index("action_score")], vva, gva)
    print(f"\nVAL (by-game holdout, identity perm):")
    print(f"  NDCG@5 = {ndcg:.4f}   top-1 = {top1:.4f}   (val positions scored)")
    print(f"  baseline action_score-only: NDCG@5 = {base_ndcg:.4f}  top-1 = {base_top1:.4f}")
    print(f"  [033 reference: NDCG@5 0.74, top-1 0.27]")

    model.save_model(args.out_model)
    print(f"saved model -> {args.out_model}")
    imp = sorted(zip(names, model.feature_importance(importance_type="gain")),
                 key=lambda t: -t[1])[:12]
    print("top features (gain):", ", ".join(f"{n}={g:.0f}" for n, g in imp))


if __name__ == "__main__":
    main()

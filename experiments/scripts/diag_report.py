#!/usr/bin/env python3
"""Attribution report over a `trace-games` JSONL stream.

Usage: diag_report.py <trace.jsonl> [--blunder 0.05] [--unwinnable 0.10]

Answers three questions the bot's win rate alone can't:

  1. ATTRIBUTION — of the losses, how many are luck (unwinnable even for the
     high-budget oracle) vs. misplay (the bot conceded win-rate the oracle kept)?
  2. LOCALIZATION — where do blunders concentrate (game phase x move type)?
  3. SEARCH HEALTH — is the search starved (few visits/move, near-zero decision
     margins, dead-end-heavy rollouts), and where?

Oracle-dependent sections are skipped automatically if the trace was produced
without `--oracle-sims`. Stdlib only.
"""

import argparse
import json
import statistics as st
import sys
from collections import defaultdict


def load(path):
    decisions, games = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            (games if o.get("rec") == "game" else decisions).append(o)
    return decisions, games


def pct(x, n):
    return f"{100.0 * x / n:.1f}%" if n else "n/a"


def summarize(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    vals.sort()
    mean = sum(vals) / len(vals)
    med = vals[len(vals) // 2]
    return f"mean={mean:.3f} med={med:.3f} max={max(vals):.3f} n={len(vals)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--blunder", type=float, default=0.05,
                    help="q_gap >= this counts as a blunder")
    ap.add_argument("--unwinnable", type=float, default=0.10,
                    help="ply-0 oracle win-estimate < this => deal ~unwinnable")
    args = ap.parse_args()

    decisions, games = load(args.path)
    if not games:
        print("no game records found", file=sys.stderr)
        sys.exit(1)

    has_oracle = any(d.get("q_gap") is not None for d in decisions)
    by_seed = defaultdict(list)
    for d in decisions:
        by_seed[d["seed"]].append(d)

    # ---- 1. Outcomes -------------------------------------------------------
    n = len(games)
    wins = sum(1 for g in games if g["won"])
    losses = [g for g in games if not g["won"]]
    print(f"=== OUTCOMES (target={games[0]['target']}) ===")
    print(f"games={n}  wins={wins}  rate={pct(wins, n)}  losses={len(losses)}")
    plies = [g["plies"] for g in games]
    print(f"plies/game: {summarize(plies)}")
    print()

    # ---- 2. Loss attribution (oracle) -------------------------------------
    # NOTE: the oracle's *root Q* is NOT a winnability estimate — it is deflated
    # by the weak default rollout policy (the search underestimates its own win
    # prob because real play re-searches every step). So we attribute losses
    # only by observed BLUNDERS (q_gap), and report the root-Q-vs-realized
    # calibration gap separately. True winnability needs a playout-based oracle
    # (play the position out M times with the strong searcher), not root Q.
    if has_oracle:
        print("=== LOSS ATTRIBUTION (blunder-based) ===")
        cats = {"misplayed": 0, "no-clear-blunder": 0}
        rows = []
        for g in losses:
            ds = by_seed[g["seed"]]
            searched = [d for d in ds if d["forced"] == "none" and d["q_gap"] is not None]
            total_gap = sum(d["q_gap"] for d in searched)
            max_gap = max((d["q_gap"] for d in searched), default=0.0)
            cat = "misplayed" if max_gap >= args.blunder else "no-clear-blunder"
            cats[cat] += 1
            rows.append((g["seed"], total_gap, max_gap, cat))
        for k, v in cats.items():
            print(f"  {k:18s} {v:3d}  ({pct(v, len(losses))} of losses)")
        print(f"  blunder thresh={args.blunder}  (a loss is 'misplayed' iff some "
              f"decision conceded >= {args.blunder} oracle win-prob)")
        for seed, tg, mg, cat in sorted(
            [r for r in rows if r[3] == "misplayed"], key=lambda r: -r[2]
        )[:8]:
            print(f"    seed={seed:<5} total_gap={tg:.3f} max_gap={mg:.3f}")

        # Calibration: root Q vs realized win rate — the signal-compression check.
        ply0q = [next((d["oq_oracle"] for d in by_seed[g["seed"]]
                       if d["oq_oracle"] is not None), None) for g in games]
        ply0q = [q for q in ply0q if q is not None]
        if ply0q:
            print(f"  CALIBRATION: oracle mean ply-0 root-Q = {sum(ply0q)/len(ply0q):.3f} "
                  f"vs realized win rate = {wins/n:.3f}  "
                  f"-> root Q is deflated by the weak rollout (signal compression)")
        print()

        # ---- 3. Blunder localization --------------------------------------
        print("=== BLUNDER LOCALIZATION (searched decisions) ===")
        searched = [d for d in decisions if d["forced"] == "none" and d["q_gap"] is not None]
        disagree = sum(1 for d in searched if d["agree"] is False)
        print(f"searched decisions={len(searched)}  "
              f"oracle-disagreements={pct(disagree, len(searched))}  "
              f"mean q_gap={sum(d['q_gap'] for d in searched)/max(1,len(searched)):.4f}")

        def group(keyfn, label):
            buckets = defaultdict(list)
            for d in searched:
                buckets[keyfn(d)].append(d["q_gap"])
            print(f"  by {label}:")
            for k in sorted(buckets):
                gaps = buckets[k]
                bl = sum(1 for g in gaps if g >= args.blunder)
                print(f"    {label}={k!s:18s} n={len(gaps):4d}  mean_gap={sum(gaps)/len(gaps):.4f}  "
                      f"blunders={pct(bl, len(gaps))}")

        group(lambda d: (d["hands_left"], d["discards_left"]), "phase(H,D)")
        group(lambda d: d["move_kind"], "move_kind")
        group(lambda d: f"{d['move_kind']}-{d['move_size']}", "move")
        print()

    # ---- 4. Decision confidence + search health ---------------------------
    print("=== SEARCH HEALTH ===")
    searched_all = [d for d in decisions if d["forced"] == "none"]
    forced = [d for d in decisions if d["forced"] != "none"]
    print(f"forced moves: {pct(len(forced), len(decisions))} of decisions "
          f"({sum(1 for d in forced if d['forced']=='win')} win / "
          f"{sum(1 for d in forced if d['forced']=='loss')} loss shortcuts)")
    margins = [d["margin"] for d in searched_all if d["margin"] is not None]
    near_zero = sum(1 for m in margins if abs(m) < 0.01)
    print(f"decision margin (chosen_q - runner_q): {summarize(margins)}")
    print(f"  near-indifferent (|margin|<0.01): {pct(near_zero, len(margins))}  "
          f"-> search not discriminating moves")
    visits = [d["chosen_visits"] for d in searched_all if d["chosen_visits"] is not None]
    print(f"chosen-move visits: {summarize(visits)}  (low => budget starved at the root)")
    # dead-end pressure: instant_losses per decision, by phase
    print("  rollout dead-ends (instant_losses) + tree size by phase:")
    buckets = defaultdict(lambda: ([], [], []))
    for d in searched_all:
        if d["instant_losses"] is None:
            continue
        il, iw, tn = buckets[(d["hands_left"], d["discards_left"])]
        il.append(d["instant_losses"])
        iw.append(d["instant_wins"])
        tn.append(d["tree_nodes"])
    for k in sorted(buckets):
        il, iw, tn = buckets[k]
        print(f"    phase(H,D)={k!s:10s} n={len(il):4d}  "
              f"mean_instant_loss={sum(il)/len(il):8.0f}  "
              f"mean_instant_win={sum(iw)/len(iw):7.0f}  mean_nodes={sum(tn)/len(tn):8.0f}")


if __name__ == "__main__":
    main()

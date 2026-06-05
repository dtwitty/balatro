#!/usr/bin/env bash
# Aggregate search-headroom curve: win rate vs sim budget over a fixed seed set.
#
# If win rate keeps climbing with budget, search quality is the lever (better
# per-sim search has headroom). If it plateaus, the remaining losses are
# winnability/luck and we are near the ceiling. This is the attribution
# complement to per-decision blunder analysis (trace-games + diag_report.py).
#
# Usage:
#   budget_curve.sh <bindir> <target> <hands> <discards> [N] [budgets...]
# Example:
#   experiments/scripts/budget_curve.sh ./target/release 800 4 3 400 \
#       5000 20000 50000 200000 1000000
#
# Uses --single-threaded-mcts (deterministic, games parallelized across cores).

set -euo pipefail
BIN="${1:?bindir}"; T="${2:?target}"; H="${3:?hands}"; D="${4:?discards}"
N="${5:-400}"
shift 5 || true
BUDGETS=("$@")
[ ${#BUDGETS[@]} -eq 0 ] && BUDGETS=(5000 20000 50000 200000)

echo "# budget curve: target=$T hands=$H discards=$D N=$N"
echo "# sims    rate    wins/N        wall"
for s in "${BUDGETS[@]}"; do
  start=$(date +%s.%N)
  line=$("$BIN/play-many" --target-score "$T" --initial-hands "$H" \
    --initial-discards "$D" --num-simulations "$s" --num-seeds "$N" \
    --single-threaded-mcts)
  end=$(date +%s.%N)
  rate=$(echo "$line"  | grep -oE 'rate=[0-9.]+'  | cut -d= -f2)
  wins=$(echo "$line"  | grep -oE 'wins=[0-9]+'   | cut -d= -f2)
  printf "%-8s %-7s %-13s %.1fs\n" "$s" "$rate" "$wins/$N" "$(echo "$end-$start" | bc)"
done

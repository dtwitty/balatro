#!/usr/bin/env bash
# 056 D4 productionization: is the uniform-root win budget-robust? Production is
# time-based (~1M sims at 5s); the win comes from better ROOT allocation, which
# may shrink as budget grows and the forced ~436-move sweep becomes negligible.
set -euo pipefail
BIN=./target/release/play-many
mkdir -p data/056
out=data/056/uniform_budget.log
: > "$out"
run() { # sims c(0=off)
  local s=$1 c=$2 tag
  if [ "$c" = "0" ]; then tag="OFF "; else tag="uni8"; fi
  printf 't1200 sims=%-7s %s ' "$s" "$tag" | tee -a "$out"
  $BIN --target-score 1200 --num-simulations "$s" --num-seeds 300 \
    --single-threaded-mcts --threads 7 --uniform-root "$c" \
    | sed 's/^target[^ ]* //' | tee -a "$out"
}
run 60000 0;  run 60000 8.0
run 200000 0; run 200000 8.0
echo "ALL DONE" | tee -a "$out"

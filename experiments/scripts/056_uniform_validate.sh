#!/usr/bin/env bash
# 056 D4 productionization gate: does the teacher-LESS uniform-root PUCT+FPU
# reproduce the +5pp at t1200, and does it regress t300/t800 (ceiling-bound)?
# play-many is deterministic per seed, so on/off share deals (seed-level paired).
set -euo pipefail
BIN=./target/release/play-many
N=${1:-500}
mkdir -p data/056
out=data/056/uniform_validate.log
: > "$out"
run() { # target c_puct(0=off-UCB1)
  local t=$1 c=$2 tag
  if [ "$c" = "0" ]; then tag="OFF (UCB1)"; else tag="uniform_root c=$c"; fi
  printf 't=%-5s %-18s ' "$t" "$tag" | tee -a "$out"
  $BIN --target-score "$t" --num-simulations 20000 --num-seeds "$N" \
    --single-threaded-mcts --threads 7 --uniform-root "$c" \
    | sed 's/^target[^ ]* sims[^ ]* N[^ ]* //' | tee -a "$out"
}
# t1200: off + uniform c-sweep to find its optimum and confirm the win.
run 1200 0; run 1200 4.0; run 1200 8.0; run 1200 16.0
# Regression check at ceiling-bound targets (off vs best-looking c).
run 800 0;  run 800 8.0
run 300 0;  run 300 8.0
echo "ALL DONE" | tee -a "$out"

#!/usr/bin/env bash
# 056 follow-up: is the uniform-prior-PUCT lift just UCB1(c=0.5) under-exploring?
# Sweep the UCB1 exploration constant on PLAIN play (no prior, no teacher) at
# t1200/20K. If a higher c recovers the ~+6pp uniform-PUCT gain, that gain is
# exploration tuning (free, no learning); the teacher prior's real ExIt headroom
# is then its increment OVER a well-tuned baseline (~+3pp).
set -euo pipefail
BIN=./target/release/play-many
mkdir -p data/056
out=data/056/ucb_c_sweep_t1200.log
: > "$out"
for c in 0.5 1.0 2.0 4.0 8.0; do
  echo "--- c=$c ---" | tee -a "$out"
  $BIN --target-score 1200 --num-simulations 20000 --num-seeds 500 \
    --single-threaded-mcts --threads 7 --exploration-constant "$c" | tee -a "$out"
done
echo "ALL DONE" | tee -a "$out"

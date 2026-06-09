#!/usr/bin/env bash
# 057 — does the LEARNED policy-prior component survive at high sim counts?
# Two probes, run sequentially (shared 7-thread pool — never oversubscribe):
#   1. search-stats budget sweep: breadth headroom (perplexity/top-k) vs sims.
#   2. policy-headroom decomposition: structural vs learned lift at each budget,
#      teacher = 4*weak (relative-strength held constant — the generous bound).
# Streams to logs under data/057/; killable-with-value (append-only).
set -euo pipefail
cd "$(dirname "$0")/../.."
SS=./target/release/search-stats
PH=./target/release/policy-headroom
mkdir -p data/057
T=7

echo "########## PROBE 1: visit-concentration vs budget (search-stats) ##########"
for s in 20000 60000 200000; do
  echo "===== search-stats t1200 @ ${s} sims, N=100 ====="
  $SS --target 1200 --num-games 100 --num-simulations "$s" --threads $T \
    | tee -a data/057/search_stats_sweep.log
done

echo "########## PROBE 2: learned-vs-structural decomposition vs budget ##########"
# 20K anchor already captured (data/057/headroom_20k.log, N=48). Now the high end.
echo "===== policy-headroom weak=60K teacher=240K c=8 temp=2 N=140 ====="
$PH --target 1200 --weak-sims 60000 --teacher-sims 240000 \
  --c-puct 8.0 --prior-temp 2.0 --num-seeds 140 --report-every 14 --threads $T \
  --out data/057/headroom_60k.log

echo "===== policy-headroom weak=200K teacher=800K c=8 temp=2 N=120 ====="
$PH --target 1200 --weak-sims 200000 --teacher-sims 800000 \
  --c-puct 8.0 --prior-temp 2.0 --num-seeds 120 --report-every 10 --threads $T \
  --out data/057/headroom_200k.log

echo "########## ALL DONE ##########"

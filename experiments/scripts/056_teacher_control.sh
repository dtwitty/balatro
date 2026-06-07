#!/usr/bin/env bash
# 056 control: isolate the teacher's INFORMATION from the PUCT/FPU selection-rule
# change. prior_temp=0 ⇒ weight=visits^0=1 for every teacher-visited move ⇒ a
# (near-)UNIFORM prior carrying no move-preference info. If B_uniform ≈ A, the
# +9.8pp headline is the teacher's information, not just "PUCT beats UCB1".
set -euo pipefail
BIN=./target/release/teacher-oracle
mkdir -p data/056
echo "=== CONTROL t1200 c_puct=8.0 prior_temp=0.0 (uniform) N=500 ==="
$BIN --target 1200 --weak-sims 20000 --teacher-sims 80000 \
  --c-puct 8.0 --prior-temp 0.0 --num-seeds 500 --report-every 50 \
  --threads 7 --out data/056/control_t1200_c8.0_tp0.0_N500.log
echo "ALL DONE"

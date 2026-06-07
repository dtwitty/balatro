#!/usr/bin/env bash
# 056 teacher-visit oracle: c_puct sweep at t1200 (and t800), N per arg.
# Each config runs all three arms (A plain-weak, B weak+teacher, C plain-teacher)
# over identical seeds; streams running rates + McNemar(B vs A). Killable.
set -euo pipefail
BIN=./target/release/teacher-oracle
N=${1:-160}
REPORT=${2:-40}
THREADS=${3:-7}
mkdir -p data/056

run() { # target c_puct temp
  local t=$1 c=$2 tp=$3
  local out="data/056/teacher_t${t}_c${c}_tp${tp}.log"
  echo "=== t${t} c_puct=${c} prior_temp=${tp} (N=${N}) ==="
  $BIN --target "$t" --weak-sims 20000 --teacher-sims 80000 \
    --c-puct "$c" --prior-temp "$tp" --num-seeds "$N" --report-every "$REPORT" \
    --threads "$THREADS" --out "$out"
  echo
}

# t1200 c_puct sweep at the canonical temp=1 (match teacher visit shares).
run 1200 1.0 1.0
run 1200 2.0 1.0
run 1200 4.0 1.0
run 1200 8.0 1.0
# Prior-sharpness sensitivity at a mid c_puct.
run 1200 4.0 2.0
run 1200 4.0 0.5
echo "ALL DONE"

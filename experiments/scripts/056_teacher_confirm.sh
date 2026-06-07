#!/usr/bin/env bash
# 056 teacher-oracle high-N confirmation. The N=160 sweep showed a clean
# dose-response (B-A grows with c_puct AND prior sharpness), peaking ~+10pp but
# only p<0.10. Confirm the strongest settings at high N for p<0.05, and probe
# whether even-higher c_puct keeps climbing or turns over toward C (pure replay).
set -euo pipefail
BIN=./target/release/teacher-oracle
mkdir -p data/056
run() { # target c_puct temp N report
  local t=$1 c=$2 tp=$3 n=$4 r=$5
  local out="data/056/confirm_t${t}_c${c}_tp${tp}_N${n}.log"
  echo "=== CONFIRM t${t} c_puct=${c} prior_temp=${tp} N=${n} ==="
  $BIN --target "$t" --weak-sims 20000 --teacher-sims 80000 \
    --c-puct "$c" --prior-temp "$tp" --num-seeds "$n" --report-every "$r" \
    --threads 7 --out "$out"
  echo
}
run 1200 8.0  2.0 500 50   # headline: both levers maxed, high N
run 1200 16.0 2.0 300 50   # peak/turnover probe
echo "ALL DONE"

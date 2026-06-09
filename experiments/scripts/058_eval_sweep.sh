#!/usr/bin/env bash
# 058 E1 characterization: budget sensitivity + prior-sharpness sweep.
# 200K @ (c=8,temp=2) already = +0.0pp. Now: does the model help at LOW budget
# (where 057's structural win lives), and is temp the issue at high budget?
set -euo pipefail
cd "$(dirname "$0")/../.."
PE=./target/release/policy-eval
M=data/058/policy_r1.trees.txt
T=7
echo "######## budget sweep (c=8 temp=2) ########"
for s in 20000 60000; do
  echo "===== weak=$s ====="
  $PE --target 1200 --weak-sims $s --model $M --c-puct 8 --prior-temp 2 \
    --num-seeds 150 --report-every 25 --threads $T --out data/058/eval_b${s}.log
done
echo "######## sharpness sweep @ 200K (N=100) ########"
for tp in 1 4; do
  echo "===== 200K temp=$tp ====="
  $PE --target 1200 --weak-sims 200000 --model $M --c-puct 8 --prior-temp $tp \
    --num-seeds 100 --report-every 20 --threads $T --out data/058/eval_t${tp}.log
done
echo "######## SWEEP DONE ########"

#!/usr/bin/env bash
# 058 Phase 0 — lift sweep: does a teacher-of-budget-b prior lift a 200K search?
# Pairs with prior-fidelity (the x-axis: budget -> NDCG@5 vs an 800K reference).
# Composing the two gives lift-vs-fidelity; we read the realized lift at 033's
# achieved NDCG@5=0.74 (the Phase-0 gate).
#
# weak fixed at 200K (production-ish). teacher (= proxy net fidelity) swept LOW->HIGH.
# Anchors already known from 057: uniform prior -> -1.7pp; 800K teacher -> +10.8pp.
# These intermediate points map the break-even and bracket NDCG 0.74.
# Sequential, single 7-thread pool (never oversubscribe). Streaming, killable.
set -euo pipefail
cd "$(dirname "$0")/../.."
PH=./target/release/policy-headroom
mkdir -p data/058
T=7
N=100

for ts in 10000 40000 80000 200000; do
  echo "===== policy-headroom weak=200K teacher=${ts} c=8 temp=2 N=${N} ====="
  $PH --target 1200 --weak-sims 200000 --teacher-sims "$ts" \
    --c-puct 8.0 --prior-temp 2.0 --num-seeds "$N" --report-every 10 --threads $T \
    --out "data/058/lift_t${ts}.log"
done

echo "########## PHASE0 LIFT DONE ##########"

#!/bin/bash
# Byte-identity gate vs the 065 golden baseline. Usage: verify.sh [fast|full]
# fast = 20K tier only (catches reorg bugs in seconds-to-1min); full = 20K+200K.
set -e
export RAYON_NUM_THREADS=7
cd /Users/dtwitty/repos/balatro
PM=./target/release/play-many
TIER=${1:-fast}
# golden: "name sims expected_wins"
GOLDEN_20K="t300:300:1:3:131 t800:800:4:3:118 t1200:1200:4:4:72"
GOLDEN_200K="t300:300:1:3:130 t800:800:4:3:122 t1200:1200:4:4:86"
fail=0
run() {
  local sims=$1; shift
  for spec in $@; do
    IFS=: read name ts ih id exp <<< "$spec"
    got=$($PM --single-threaded-mcts --num-seeds 150 --target-score $ts --initial-hands $ih --initial-discards $id --num-simulations $sims 2>&1 | tail -1 | grep -oE 'wins=[0-9]+' | cut -d= -f2)
    if [ "$got" = "$exp" ]; then echo "  PASS $name/$sims  wins=$got"; else echo "  FAIL $name/$sims  wins=$got expected=$exp"; fail=1; fi
  done
}
echo "=== byte-identity vs golden ($TIER) ==="
run 20000 $GOLDEN_20K
[ "$TIER" = "full" ] && run 200000 $GOLDEN_200K
if [ $fail -eq 0 ]; then echo "=> ALL IDENTICAL"; else echo "=> MISMATCH (behavior changed!)"; exit 1; fi

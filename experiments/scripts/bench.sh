#!/usr/bin/env bash
# Locked benchmark runner for balatro MCTS experiments.
#
# Serializes via a system-wide directory lock so concurrent worktrees queue
# rather than fight for cores.
#
# Usage: bench.sh <target-dir> <tag> [scenario...]
#   <target-dir>  Directory containing the release binaries:
#                   balatro, bench-step, play-many
#                 (typically `./target/release` or
#                 `experiments/wt/NNN-slug/target/release`).
#   <tag>         Short identifier for result filenames
#                 (e.g. "baseline-eb90ab4" or "001-fooopt").
#   scenario      One or more scenario names from scenarios.sh, or `e1`
#                 to run the win-rate sweep across all three targets.
#                 Default: all S1/S2 scenarios plus e1.
#
# Output:
#   experiments/results/<tag>-<scenario>.json        (hyperfine JSON for S1/S2)
#   experiments/results/<tag>-e1.txt                 (one line per target for E1)

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <target-dir> <tag> [scenario...]" >&2
  exit 64
fi

TARGET_DIR="$1"; shift
TAG="$1"; shift

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="$REPO_ROOT/experiments/scripts"
RESULTS="$REPO_ROOT/experiments/results"
LOCKDIR=/tmp/balatro-bench.lockdir

# shellcheck disable=SC1091
source "$SCRIPTS_DIR/scenarios.sh"

if [[ $# -eq 0 ]]; then
  SETS=("${DEFAULT_SCENARIOS[@]}" e1)
else
  SETS=("$@")
fi

mkdir -p "$RESULTS"

BIN_MAIN="$TARGET_DIR/balatro"
BIN_STEP="$TARGET_DIR/bench-step"
BIN_PLAY="$TARGET_DIR/play-many"

for B in "$BIN_MAIN" "$BIN_STEP" "$BIN_PLAY"; do
  if [[ ! -x "$B" ]]; then
    echo "missing binary: $B (run \`cargo build --release\` in $TARGET_DIR/..)" >&2
    exit 66
  fi
done

WARMUP=3
RUNS=30

acquire_lock() {
  local waited=0
  until mkdir "$LOCKDIR" 2>/dev/null; do
    if [[ $waited -eq 0 ]]; then
      echo "[bench] waiting for $LOCKDIR ..."
    fi
    sleep 2
    waited=$((waited + 2))
    if [[ $waited -gt 60 ]]; then
      local age
      age=$(( $(date +%s) - $(stat -f %m "$LOCKDIR" 2>/dev/null || echo 0) ))
      if [[ $age -gt 3600 ]]; then
        echo "[bench] removing stale lock (age=${age}s)"
        rmdir "$LOCKDIR" 2>/dev/null || true
      fi
    fi
  done
}
trap 'rmdir "$LOCKDIR" 2>/dev/null || true' EXIT
acquire_lock
echo "[bench] lock acquired"

run_e1() {
  local out="$RESULTS/${TAG}-e1.txt"
  : >"$out"
  echo "[bench] $TAG :: e1 (sims=$BUDGET_E1_SIMS N=$BUDGET_E1_SEEDS)"
  for T in "${E1_TARGETS[@]}"; do
    echo "[bench]   target=$T"
    "$BIN_PLAY" \
      --target-score "$T" \
      --num-simulations "$BUDGET_E1_SIMS" \
      --num-seeds "$BUDGET_E1_SEEDS" \
      | tee -a "$out"
  done
}

run_hyperfine() {
  local scenario="$1"
  local args_var="SCENARIO_${scenario//-/_}"
  if [[ -z "${!args_var:-}" ]]; then
    echo "unknown scenario: $scenario" >&2
    exit 66
  fi
  local args="${!args_var}"
  local bin
  case "$scenario" in
    step-*) bin="$BIN_STEP" ;;
    game-*) bin="$BIN_MAIN" ;;
    *) echo "scenario $scenario has no binary mapping" >&2; exit 66 ;;
  esac
  local out="$RESULTS/${TAG}-${scenario}.json"
  echo "[bench] $TAG :: $scenario :: $bin $args"
  hyperfine -w "$WARMUP" -m "$RUNS" --export-json "$out" "$bin $args"
}

for SCENARIO in "${SETS[@]}"; do
  if [[ "$SCENARIO" == "e1" ]]; then
    run_e1
  else
    run_hyperfine "$SCENARIO"
  fi
done

echo "[bench] done"

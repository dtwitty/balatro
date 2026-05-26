#!/usr/bin/env bash
# Locked benchmark runner for balatro MCTS experiments.
#
# Serializes via a system-wide directory lock so concurrent worktrees queue
# rather than fight for cores.
#
# Usage: bench.sh <binary> <tag> [scenario...]
#   <binary>   Path to the balatro binary to benchmark.
#   <tag>      Short identifier for the result filenames (e.g. "baseline-eb90ab4").
#   scenario   One or more scenario names from experiments/scripts/scenarios.sh.
#              Default: all defined scenarios.
#
# Output: experiments/results/<tag>-<scenario>.json (hyperfine --export-json)

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <binary> <tag> [scenario...]" >&2
  exit 64
fi

BIN="$1"; shift
TAG="$1"; shift

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="$REPO_ROOT/experiments/scripts"
RESULTS="$REPO_ROOT/experiments/results"
LOCKDIR=/tmp/balatro-bench.lockdir

# shellcheck disable=SC1091
source "$SCRIPTS_DIR/scenarios.sh"

if [[ $# -eq 0 ]]; then
  SETS=("${DEFAULT_SCENARIOS[@]}")
else
  SETS=("$@")
fi

mkdir -p "$RESULTS"

if [[ ! -x "$BIN" ]]; then
  echo "binary not found or not executable: $BIN" >&2
  exit 66
fi

# Hyperfine settings: 3 warmups, 30 runs, JSON export.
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
    # Stale-lock recovery: if the lock is older than 1 hour, force-release.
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

for SCENARIO in "${SETS[@]}"; do
  ARGS_VAR="SCENARIO_${SCENARIO}"
  if [[ -z "${!ARGS_VAR:-}" ]]; then
    echo "unknown scenario: $SCENARIO" >&2
    exit 66
  fi
  ARGS="${!ARGS_VAR}"
  OUT="$RESULTS/${TAG}-${SCENARIO}.json"
  echo "[bench] $TAG :: $SCENARIO :: $ARGS"
  hyperfine -w "$WARMUP" -m "$RUNS" --export-json "$OUT" \
    "$BIN $ARGS"
done

echo "[bench] done"

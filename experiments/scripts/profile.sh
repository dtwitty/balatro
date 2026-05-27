#!/usr/bin/env bash
# samply-based profile runner for balatro MCTS experiments.
#
# Records a sampling profile of one bench scenario and writes a
# samply .json.gz that can be opened in the Firefox profiler UI (`samply
# load <file>`) or summarized in text (`samply_top.py <file>`).
#
# Usage: profile.sh <target-dir> <tag> <scenario> [--rate N] [--iterations N] [--open]
#   <target-dir>  Directory containing the profiling binaries (typically
#                 `./target/profiling` after `cargo build --profile profiling`).
#                 The binaries must contain debug-info — use `--profile
#                 profiling`, not `--release`, when building.
#   <tag>         Short identifier for the output filename.
#   <scenario>    Scenario name from scenarios.sh (step-easy / step-mid /
#                 step-hard / game-mid).
#   --rate N      Sampling rate in Hz (default 4000).
#   --iterations N Repeat the scenario this many times back-to-back to
#                  gather more samples (default 10). For step-mid at
#                  ~400 ms × 10 × 4000 Hz that's ~16k samples — plenty
#                  for percent-level resolution on the top frames.
#   --open        Open the profile in the Firefox profiler UI after
#                 recording. By default we only save the file.
#
# Output:
#   experiments/results/profile-<tag>-<scenario>.json.gz

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <target-dir> <tag> <scenario> [--rate N] [--iterations N] [--open]" >&2
  exit 64
fi

TARGET_DIR="$1"; shift
TAG="$1"; shift
SCENARIO="$1"; shift

RATE=4000
ITER=10
OPEN_AFTER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rate)        RATE="$2"; shift 2 ;;
    --iterations)  ITER="$2"; shift 2 ;;
    --open)        OPEN_AFTER=1; shift ;;
    *) echo "unknown flag: $1" >&2; exit 64 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPTS_DIR="$REPO_ROOT/experiments/scripts"
RESULTS="$REPO_ROOT/experiments/results"

# shellcheck disable=SC1091
source "$SCRIPTS_DIR/scenarios.sh"

ARGS_VAR="SCENARIO_${SCENARIO//-/_}"
if [[ -z "${!ARGS_VAR:-}" ]]; then
  echo "unknown scenario: $SCENARIO" >&2
  exit 66
fi
ARGS="${!ARGS_VAR}"

case "$SCENARIO" in
  step-*) BIN="$TARGET_DIR/bench-step" ;;
  game-*) BIN="$TARGET_DIR/balatro" ;;
  *) echo "scenario $SCENARIO has no binary mapping" >&2; exit 66 ;;
esac

if [[ ! -x "$BIN" ]]; then
  echo "missing binary: $BIN (run \`cargo build --profile profiling\` in $TARGET_DIR/..)" >&2
  exit 66
fi

if ! command -v samply >/dev/null; then
  echo "samply not found on PATH (install with: cargo install samply)" >&2
  exit 67
fi

mkdir -p "$RESULTS"
OUT="$RESULTS/profile-${TAG}-${SCENARIO}.json.gz"

OPEN_FLAGS=(--save-only --no-open)
if [[ $OPEN_AFTER -eq 1 ]]; then
  OPEN_FLAGS=()
fi

echo "[profile] $TAG :: $SCENARIO :: $BIN $ARGS (rate=${RATE}Hz iter=${ITER})"
# `--unstable-presymbolicate` writes a `<out>.syms.json` sidecar with
# symbol info baked in at record time — required for the text-summary
# tool (`samply_top.py`) to resolve frames without having to spin up
# the Firefox profiler UI.
# shellcheck disable=SC2086
samply record \
  --rate "$RATE" \
  --iteration-count "$ITER" \
  --unstable-presymbolicate \
  -o "$OUT" \
  "${OPEN_FLAGS[@]}" \
  -- "$BIN" $ARGS

echo "[profile] wrote $OUT"
echo "[profile] view in UI:        samply load $OUT"
echo "[profile] text top-frames:   experiments/scripts/samply_top.py $OUT"

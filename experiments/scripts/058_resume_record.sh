#!/usr/bin/env bash
# 058 — resume the 800K teacher recording after a pause.
# Evening run wrote data/058/teacher_r2.csv with seeds in [0,15000). rayon
# completes seeds OUT OF ORDER, so to guarantee NO game_id overlap we resume at
# seed_offset=20000 (above the whole evening range) into a SECOND file, then the
# trainer reads both concatenated.
#
# Usage: 058_resume_record.sh [num_seeds]   (default 12000 more games)
set -euo pipefail
cd "$(dirname "$0")/../.."
N="${1:-12000}"
nohup ./target/release/record-policy --target-min 400 --target-max 1200 \
  --num-seeds "$N" --seed-offset 20000 --positions-per-game 2 \
  --gen-sims 50000 --teacher-sims 800000 --threads 7 --progress-every 100 \
  > data/058/teacher_r2b.csv 2>data/058/teacher_r2b.progress &
echo "resumed recorder pid $! -> data/058/teacher_r2b.csv (seeds 20000..$((20000+N)))"

# To train on the combined dump later:
#   cat data/058/teacher_r2.csv <(tail -n +2 data/058/teacher_r2b.csv) > data/058/teacher_r2_all.csv
#   python3 experiments/scripts/058_train_policy.py --csv data/058/teacher_r2_all.csv ...

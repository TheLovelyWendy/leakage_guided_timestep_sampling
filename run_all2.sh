#!/bin/bash
# Tilt sweep. Needs run_all.sh results.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -f logs/run_all2.done
: > logs/results2_log.txt
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment2.py $ds $seed 2>&1 | grep -v Warning | tee -a logs/results2_log.txt
  done
done
touch logs/run_all2.done
echo ALL DONE | tee -a logs/results2_log.txt

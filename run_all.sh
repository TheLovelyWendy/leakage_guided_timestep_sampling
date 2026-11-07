#!/bin/bash
# Main grid, 2 datasets x 3 seeds.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -f logs/run_all.done
: > logs/results_log.txt
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment.py $ds $seed 2000 15000 2>&1 | grep -v Warning | tee -a logs/results_log.txt
  done
done
touch logs/run_all.done
echo ALL DONE | tee -a logs/results_log.txt

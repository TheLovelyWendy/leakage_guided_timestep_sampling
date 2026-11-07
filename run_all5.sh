#!/bin/bash
# Validation grid with g(t) from separate rows and the distance attack.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -f logs/run_all5.done
: > logs/results5_log.txt
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment5.py $ds $seed 2000 15000 2>&1 | grep -v Warning | tee -a logs/results5_log.txt
  done
done
touch logs/run_all5.done
echo ALL DONE | tee -a logs/results5_log.txt

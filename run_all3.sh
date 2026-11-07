#!/bin/bash
# Waits for run_all2.sh, then runs the online and per-component grid.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -f logs/run_all3.done
waited=0
until [ -f logs/run_all2.done ]; do
  sleep 60; waited=$((waited + 60))
  if [ "$waited" -ge 86400 ]; then echo "timed out waiting for run_all2" >&2; exit 1; fi
done
: > logs/results3_log.txt
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment3.py $ds $seed 2>&1 | grep -v Warning | tee -a logs/results3_log.txt
  done
done
touch logs/run_all3.done
echo ALL DONE | tee -a logs/results3_log.txt

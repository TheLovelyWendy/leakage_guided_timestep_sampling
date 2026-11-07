#!/bin/bash
# Waits for run_all3.sh, then runs the robustness grid.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
rm -f logs/run_all4.done
waited=0
until [ -f logs/run_all3.done ]; do
  sleep 60; waited=$((waited + 60))
  if [ "$waited" -ge 86400 ]; then echo "timed out waiting for run_all3" >&2; exit 1; fi
done
: > logs/results4_log.txt
for ds in adult default; do
  for seed in 0 1; do
    python experiment4.py $ds $seed 1000 15000 2>&1 | grep -v Warning | tee -a logs/results4_log.txt
    python experiment4.py $ds $seed 4000 15000 2>&1 | grep -v Warning | tee -a logs/results4_log.txt
    python experiment4.py $ds $seed 2000 30000 2>&1 | grep -v Warning | tee -a logs/results4_log.txt
  done
done
touch logs/run_all4.done
echo ALL DONE | tee -a logs/results4_log.txt

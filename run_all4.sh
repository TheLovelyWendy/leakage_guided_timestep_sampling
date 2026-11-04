#!/bin/bash
# waits for experiment3 (run_all3.sh) to finish, then runs the robustness grid
cd "$(dirname "$0")"
until grep -q "ALL DONE" results3_log.txt 2>/dev/null; do sleep 60; done
for ds in adult default; do
  for seed in 0 1; do
    python experiment4.py $ds $seed 1000 15000 2>&1 | grep -v Warning
    python experiment4.py $ds $seed 4000 15000 2>&1 | grep -v Warning
    python experiment4.py $ds $seed 2000 30000 2>&1 | grep -v Warning
  done
done
echo ALL DONE

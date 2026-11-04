#!/bin/bash
# waits for the tilt sweep (run_all2.sh) to finish, then runs experiment3 over the grid
cd "$(dirname "$0")"
until grep -q "ALL DONE" results2_log.txt 2>/dev/null; do sleep 60; done
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment3.py $ds $seed 2>&1 | grep -v Warning
  done
done
echo ALL DONE

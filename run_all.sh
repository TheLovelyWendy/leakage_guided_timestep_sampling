#!/bin/bash
# Full grid: 2 datasets x 3 seeds. ~45 min per (dataset, seed) on RTX 4070 laptop.
cd "$(dirname "$0")"
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment.py $ds $seed 2000 15000 2>&1 | grep -v Warning | tee -a results/log.txt
  done
done
echo ALL DONE >> results/log.txt

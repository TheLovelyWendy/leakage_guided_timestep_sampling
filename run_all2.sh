#!/bin/bash
cd "$(dirname "$0")"
for ds in adult default; do
  for seed in 0 1 2; do
    python experiment2.py $ds $seed 2>&1 | grep -v Warning
  done
done
echo ALL DONE

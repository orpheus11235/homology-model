#!/bin/sh
# Predictions 43 to 46: 20 runs, 8 at a time, about 50 minutes. Run from morse_homology/.
q() { for seed in $2; do echo "$1 --fact --seed $seed"; done; }
{ q "shared --start rare --empty --d 56" "0 1 2 3 4"; q "separate --start rare --empty" "5 6 7 8 9"
  q "separate --start usual --empty" "0 1 2 3 4"; q "separate --start rare" "0 1 2 3 4"; } |
xargs -P 8 -I{} sh -c 'n=$(echo "{}" | tr -d " -"); ../.venv315/bin/python -W ignore reuse_experiment.py run --threads 1 --weights {} > "sweeps/reuse/check_${n}_log.txt" 2>&1 || echo "FAILED {}"'

#!/bin/sh
# Predictions 47 and 48: 10 runs, 3 at a time, each started only when 3 GB of memory is free. Run from morse_homology/,
# after: reuse_experiment.py pieces-data
for d in 56 32; do for seed in 0 1 2 3 4; do echo "--d $d --seed $seed"; done; done |
xargs -P 3 -I{} sh -c 'n=$(echo "{}" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore reuse_experiment.py run --threads 1 --weights shared --start rare --empty --fact --pieces {} > "sweeps/reuse/pieces_${n}_log.txt" 2>&1 || echo "FAILED {}"'

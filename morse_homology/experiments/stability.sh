#!/bin/sh
# Predictions 62 to 71: is the assembled network a stable solution? Run from morse_homology/.   sh experiments/stability.sh [runs at once] [eps|slow]
# With "eps" as second argument, Adam takes small steps when gradients are tiny (predictions 67 to 69).
mkdir -p sweeps/stability
[ "$2" = eps ] && export EXTRA="--eps 1e-4 --tag _eps"
NOISE="0 0.1 0.3 1 0.6"
# "slow": ten times smaller learning rate, without noise 1 (predictions 70 and 71).
[ "$2" = slow ] && export EXTRA="--lr 1e-4 --tag _slow" && NOISE="0 0.1 0.3 0.6"
for seed in 0 1 2 3 4; do for noise in $NOISE; do echo "--noise $noise --seed $seed"; done; done |
xargs -P "${1:-5}" -I{} sh -c 'n=$(echo "{}$EXTRA" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore stability_experiment.py run {} $EXTRA > "sweeps/stability/${n}_log.txt" 2>&1 || echo "FAILED {}"'

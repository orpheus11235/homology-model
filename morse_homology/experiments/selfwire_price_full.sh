#!/bin/sh
# Predictions 59 to 61: the runs of selfwire_price.sh, trained to the end. Run from morse_homology/.   sh experiments/selfwire_price_full.sh [runs at once]
for cost in 0.2 0.05 0; do for seed in $(seq 5 24); do echo "--cost $cost --seed $seed"; done; done |
xargs -P "${1:-5}" -I{} sh -c 'n=$(echo "{}" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore selfwire_experiment.py run --wiring fixed --tag _pricefull {} > "sweeps/selfwire/pricefull_${n}_log.txt" 2>&1 || echo "FAILED {}"'

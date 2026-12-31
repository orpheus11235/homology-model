#!/bin/sh
# Predictions 56 to 58: does a price on parts cause reuse? Run from morse_homology/.   sh experiments/selfwire_price.sh [runs at once]
{ for seed in $(seq 5 24); do echo "--cost 0.05 --seed $seed"; echo "--cost 0 --seed $seed"; done; for seed in $(seq 5 24); do echo "--cost 0.2 --seed $seed"; done; } |
xargs -P "${1:-5}" -I{} sh -c 'n=$(echo "{}" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore selfwire_experiment.py run --wiring fixed --stop 4000 --tag _price {} > "sweeps/selfwire/price_${n}_log.txt" 2>&1 || echo "FAILED {}"'

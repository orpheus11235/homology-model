#!/bin/sh
# Predictions 49 to 51: 15 runs, 5 at a time, each started only when 3 GB of memory is free. Run from morse_homology/.
for seed in 0 1 2 3 4; do
  echo "--wiring fixed --cost 0.05 --seed $seed"; echo "--wiring fixed --cost 0 --seed $seed"
  echo "--wiring learned --cost 0.05 --policy-lr 0.005 --entropy 0.02 --seed $seed"
done | xargs -P 5 -I{} sh -c 'n=$(echo "{}" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore selfwire_experiment.py run {} > "sweeps/selfwire/${n}_log.txt" 2>&1 || echo "FAILED {}"'

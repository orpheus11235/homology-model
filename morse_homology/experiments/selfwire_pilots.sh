#!/bin/sh
# Pilots on spare seeds, stopped when the choices would be fixed. Run from morse_homology/.
for seed in 100 101; do
  echo "--reward joint --tag _pilotJ --seed $seed"
  echo "--teacher --tag _pilotT --seed $seed"
  echo "--teacher --own-count --tag _pilotTC --seed $seed"
  echo "--reward joint --teacher --own-count --tag _pilotJTC --seed $seed"
done | xargs -P 5 -I{} sh -c 'n=$(echo "{}" | tr -d " -"); while [ "$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)" -lt 3000 ]; do sleep 20; done
  ../.venv315/bin/python -W ignore selfwire_experiment.py run --cost 0.05 --policy-lr 0.005 --entropy 0.02 --stop 4000 {} > "sweeps/selfwire/pilot3_${n}_log.txt" 2>&1 || echo "FAILED {}"'

#!/bin/sh
# The small-hint runs of RESULTS.md, section 11: 20 runs, 8 at a time, about 50 minutes. Run from morse_homology/.
for flags in "shared --fact" "separate --fact" "shared --yesno" "shared --fact --yesno"; do
  for seed in 0 1 2 3 4; do echo "$flags --start rare --empty --seed $seed"; done
done | xargs -P 8 -I{} sh -c 'n=$(echo "{}" | tr -d " -"); ../.venv315/bin/python -W ignore reuse_experiment.py run --threads 1 --weights {} > "sweeps/reuse/hint_${n}_log.txt" 2>&1 || echo "FAILED {}"'

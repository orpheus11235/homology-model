# All six masks of one network at once (one thread each), then the comparison: sh experiments/learn_masks.sh CKPT TAG
for k in 0 1 2; do for s in 0 1; do ../.venv315/bin/python plain_masks.py learn $1 $2 $k $s > sweeps/masks_$2_H${k}_s$s.txt 2>&1 & done; done; wait
../.venv315/bin/python plain_masks.py compare $1 $2 > sweeps/masks_$2_compare.txt 2>&1
for s in 0 1; do ../.venv315/bin/python plain_masks.py neurons $1 $2 $s > sweeps/masks_$2_neurons_s$s.txt 2>&1 & done; wait
for s in 0 1; do ../.venv315/bin/python plain_masks.py content $1 $2 $s > sweeps/masks_$2_content_s$s.txt 2>&1 & done; wait

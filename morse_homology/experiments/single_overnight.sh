#!/bin/sh
# The handwired design as one network (predictions 78-79), then a deeper marked plain transformer (80). Run from morse_homology/.
export PYTHONDONTWRITEBYTECODE=1
PY="../.venv315/bin/python -W ignore -u"
L=sweeps/neural_single; mkdir -p $L
echo "boxes start $(date)"
$PY neural_single.py d16   --steps 30000 --batch 512 --lr 2e-3 --threads 2 > $L/d16_log.txt 2>&1 &
$PY neural_single.py links --width 32 --layers 4 --steps 30000 --threads 2 > $L/links_w32l4_log.txt 2>&1 &
$PY neural_single.py links --width 48 --layers 4 --steps 30000 --threads 2 > $L/links_w48l4_log.txt 2>&1 &
$PY neural_single.py graph --width 48 --layers 6 --steps 40000 --threads 3 > $L/graph_w48l6_log.txt 2>&1 &
$PY neural_single.py graph --width 64 --layers 8 --steps 40000 --threads 3 > $L/graph_w64l8_log.txt 2>&1 &
wait
echo "assemble $(date)"
for links in w32l4 w48l4; do for graph in w48l6 w64l8; do
  $PY neural_single.py assemble --links $links --graph $graph --threads 8 > $L/assemble_${links}_${graph}_log.txt 2>&1 || echo "FAILED assemble $links $graph"
done; done
echo "transformer $(date)"
T="plain_long.py train --input marked --name plain_marked_d128_L12 --layers 12 --threads 10"
$PY $T --max-steps 24000 > sweeps/plain_marked_d128_L12_console.txt 2>&1 || echo "FAILED transformer"
$PY $T --finish 6000 >> sweeps/plain_marked_d128_L12_console.txt 2>&1 || echo "FAILED transformer finish"
$PY - > $L/transformer_L12_test.txt 2>&1 <<'PYEND'
import torch
from plain_long import MarkedPlain
from plain_transformer import score
torch.set_num_threads(10)
torch.manual_seed(1)
net = MarkedPlain(128, 12)
net.load_state_dict(torch.load("runs/long/plain_marked_d128_L12_final.pt"))
net.eval()
data = torch.load("data/plain.pt")
print("parameters", sum(p.numel() for p in net.parameters()))
for split in ("test", "large"):
    print(split, "H0 H1 H2 all", score(net, *data[split]))
PYEND
echo "done $(date)"

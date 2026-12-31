"""Where does a plain transformer go wrong? Accuracy (H_0, H_1, H_2) by number of pieces with boundary.
    python plain_diagnose.py runs/long/plain_long_d128_L6.ckpt 128 4"""
import sys
import torch
from plain_transformer import DATA, Plain

torch.set_num_threads(2)
torch.manual_seed(0)
path, d, heads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s = torch.load(path)
net = Plain(d, 6, heads, strict=True)
net.load_state_dict(s.get("ema", s))
A, y = torch.load(DATA)["val"]
with torch.no_grad():
    P = torch.cat([torch.stack([o.argmax(-1) for o in net(a.float(), (a.sum(-1) > 0).float())], 1) for a in A.split(250)])
ok = (P == y).float()
print(path, "step", s.get("step"), "all", ok.mean(0).tolist())
for h in range(4):
    m = y[:, 0] - y[:, 2] == h
    print(f"  {h} pieces with boundary ({int(m.sum())}):", [round(v, 3) for v in ok[m].mean(0).tolist()])

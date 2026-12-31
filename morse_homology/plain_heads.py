"""Remove each attention head, and each whole feed-forward layer, from several solved networks.
    python plain_heads.py CKPT TAG
Which heads each Betti number's learned masks keep is shown next to it (needs plain_masks.py learn first)."""
import json
import sys
from pathlib import Path

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_masks import H, L, N, accuracy, averages
from plain_inspect import load, surfaces
from plain_transformer import DATA

torch.set_num_threads(4)
net = load(path)
A, y, closed = surfaces(1000)
means = averages(net, torch.load(DATA)["train"][0][:1500])
keep = {k: [torch.load(f"runs/long/mask_{tag}_H{k}_s{s}.pt")["mask"][0] for s in (0, 1)] for k in range(3)}
res = {}


def show(name, heads, neurons, note=""):
    r = accuracy(net, A, y, closed, [heads, neurons], means)
    res[name] = r
    print(f"{name:18s} closed " + " ".join(f"{v:5.1f}" for v in r["closed"]) + "  bounded " + " ".join(f"{v:5.1f}" for v in r["bounded"]), note, flush=True)


on, all_n = torch.ones(L, H), torch.ones(L, N)
show("intact", on, all_n)
for l in range(L):
    for h in range(H):
        g = on.clone(); g[l, h] = 0
        show(f"no head {l}.{h}", g, all_n, "kept by " + " ".join(f"H{k}:{int(sum(m[l, h] for m in keep[k]))}/2" for k in keep))
for l in range(L):
    n = all_n.clone(); n[l] = 0
    show(f"no neurons layer {l}", on, n)
show("no neurons at all", on, 0 * all_n)
for l in (1, 2, 3, 4):
    g, n = on.clone(), all_n.clone(); g[l:] = 0; n[l:] = 0
    show(f"only layers < {l}", g, n)
Path(f"sweeps/heads_{tag}.json").write_text(json.dumps(res))

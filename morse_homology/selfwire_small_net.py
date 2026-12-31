"""How much does a frozen submodule help a very small network to count pieces and loops of random graphs?
One hidden layer (width 16, 64 or 256) on top of: the raw graph (55 numbers) or a frozen submodule's inner vector (56 or 32 numbers).

    python selfwire_small_net.py PART OF [--steps N]      # one share of the inputs; prints one JSON line per network
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS, g_tests, held_out, load_g, random_graphs
from morse_model.morse_net import N_B0, N_B1, exact_ranks
from reuse_experiment import UPPER, GraphRankEmpty, start_rare

OUT = Path("sweeps/selfwire")
ap = argparse.ArgumentParser()
ap.add_argument("part", type=int)
ap.add_argument("of", type=int)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--only", default="")
a = ap.parse_args()
torch.set_num_threads(1)


@torch.no_grad()
def inner(g, node, adj):
    kept = []
    h = g.head.register_forward_pre_hook(lambda m, x: kept.append(x[0]))
    for n, e in zip(node.split(2000), adj.split(2000)):
        g(n, e)
    h.remove()
    return torch.cat(kept)


def small(x, y, xt, yt, width, seed):
    torch.manual_seed(seed)
    m, s = x.mean(0), x.std(0) + 1e-3
    x, xt = (x - m) / s, (xt - m) / s
    net = nn.Sequential(nn.Linear(x.shape[1], width), nn.GELU(), nn.Linear(width, N_B0 + N_B1))
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=a.steps, pct_start=0.1)
    for _ in range(a.steps):
        i = torch.randint(len(x), (512,))
        l0, l1 = net(x[i]).split([N_B0, N_B1], -1)
        loss = F.cross_entropy(l0, y[i, 0]) + F.cross_entropy(l1, y[i, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        l0, l1 = net(xt).split([N_B0, N_B1], -1)
        ok = torch.stack([l0.argmax(-1), l1.argmax(-1)], 1) == yt
    return [round(v, 4) for v in (*ok.float().mean(0).tolist(), ok.all(1).float().mean().item())], sum(p.numel() for p in net.parameters())


node, adj = random_graphs(70_000, torch.Generator().manual_seed(5))
keep = ~held_out(node, adj)
node, adj = node[keep], adj[keep]
nt, at = (x[:5000] for x in g_tests()["held_out"][:2])
y, yt = torch.stack(exact_ranks(node, adj), 1), torch.stack(exact_ranks(nt, at), 1)
raw = lambda n, e: torch.cat([n, e[:, UPPER[0], UPPER[1]]], 1)
jobs = [("pretrained", 0)] + [(k, s) for s in range(5) for k in ("raw", "untrained")]
jobs += [(k, 0) for k, v in json.loads((OUT / "as_g.json").read_text()).items() if k != "pretrained" and v["role"] == "all" and v["solved"]]
if a.only:
    jobs = [j for j in jobs if j[0] in a.only.split(",")]
for name, s in jobs[a.part::a.of]:
    if name == "raw":
        x, xt = raw(node, adj), raw(nt, at)
    else:
        if name == "pretrained":
            g = load_g(RUNS / "morse_g_d32_L2_s0.pt")
        else:
            torch.manual_seed(1000 + s)
            g = GraphRankEmpty(56, 2)
            if name == "untrained":
                start_rare(g)
            else:
                cost, seed, _ = name.split("_")
                f = f"blank_fixed_cost{cost}_{seed}_pricefull"
                m = json.loads((OUT / f"{f}.json").read_text())["choice"]["m_detect"]
                g.load_state_dict({k.split(".", 2)[2]: v for k, v in torch.load(RUNS / f"selfwire_{f}.pt").items() if k.startswith(f"bank.{m}.")})
        x, xt = inner(g, node, adj), inner(g, nt, at)
    for width in (16, 64, 256):
        acc, n = small(x, y, xt, yt, width, s)
        print(json.dumps({"input": name, "seed": s, "width": width, "acc": acc, "params": n, "steps": a.steps, "train": len(x)}), flush=True)

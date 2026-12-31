"""The small-network test of selfwire_small_net.py, on the parts of the ten solved runs of section 12.

    python reuse_small_net.py PART OF [--shared]      # one share of the 35 frozen parts; prints one JSON line per small network
"""
import json
import sys

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS, g_tests, held_out, random_graphs
from morse_model.morse_net import N_B0, N_B1, exact_ranks
from reuse_experiment import PARTS, GraphRankEmpty, build, start_rare

STEPS = 12000


@torch.no_grad()
def inner(g, node, adj):
    kept = []
    h = g.head.register_forward_pre_hook(lambda m, x: kept.append(x[0]))
    for n, e in zip(node.split(2000), adj.split(2000)):
        g(n, e)
    h.remove()
    return torch.cat(kept)


def small(x, y, xt, yt, width, seed):
    """Same small network and training as selfwire_small_net.small."""
    torch.manual_seed(seed)
    m, s = x.mean(0), x.std(0) + 1e-3
    x, xt = (x - m) / s, (xt - m) / s
    net = nn.Sequential(nn.Linear(x.shape[1], width), nn.GELU(), nn.Linear(width, N_B0 + N_B1))
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=STEPS, pct_start=0.1)
    for _ in range(STEPS):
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
    return [round(v, 4) for v in (*ok.float().mean(0).tolist(), ok.all(1).float().mean().item())]


if __name__ == "__main__":
    torch.set_num_threads(1)
    part, of = int(sys.argv[1]), int(sys.argv[2])
    node, adj = random_graphs(70_000, torch.Generator().manual_seed(5))
    keep = ~held_out(node, adj)
    node, adj = node[keep], adj[keep]
    nt, at = (x[:5000] for x in g_tests()["held_out"][:2])
    y, yt = torch.stack(exact_ranks(node, adj), 1), torch.stack(exact_ranks(nt, at), 1)
    if "--shared" in sys.argv:
        jobs = [(f"shared_rare_empty_fact{tag}", s) for tag in ("", "_d56", "_pieces", "_pieces_d56") for s in range(5)]
    else:
        jobs = [("untrained", s) for s in range(5)] + [(p, s) for s in range(10) for p in PARTS]
    for name, s in jobs[part::of]:
        if name == "untrained":
            torch.manual_seed(1000 + s)
            g = GraphRankEmpty(32, 2)
            start_rare(g)
        elif name.startswith("shared"):
            net = build("shared", "rare", True, d=56 if name.endswith("d56") else 32)
            net.load_state_dict(torch.load(RUNS / f"reuse_{name}_s{s}.pt"))
            g = net.detect
            with torch.no_grad():       # also the module's own answers, with nothing on top
                l0, l1 = (torch.cat(z) for z in zip(*[g(n, e) for n, e in zip(nt.split(2000), at.split(2000))]))
            own = ((l0.argmax(-1) == yt[:, 0]) & (l1.argmax(-1) == yt[:, 1])).float().mean().item()
            print(json.dumps({"input": name, "seed": s, "width": 0, "acc": [0, 0, round(own, 4)]}), flush=True)
        else:
            net = build("separate", "rare", True)
            net.load_state_dict(torch.load(RUNS / f"reuse_separate_rare_empty_fact_s{s}.pt"))
            g = getattr(net, name)
        x, xt = inner(g, node, adj), inner(g, nt, at)
        for width in (16, 64, 256):
            print(json.dumps({"input": name, "seed": s, "width": width, "acc": small(x, y, xt, yt, width, s), "steps": STEPS}), flush=True)

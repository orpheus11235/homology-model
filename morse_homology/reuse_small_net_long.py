"""Much longer training of the width-16 network on the shared module of section 12, with the same controls.

    python reuse_small_net_long.py PART OF
"""
import json
import sys

import torch

import reuse_small_net as sn
from morse_experiment import RUNS, g_tests, held_out, load_g, random_graphs
from morse_model.morse_net import exact_ranks
from reuse_experiment import UPPER, GraphRankEmpty, build, start_rare

SOLVED = [("shared_rare_empty_fact_pieces", 1)] + [("shared_rare_empty_fact_pieces_d56", s) for s in (0, 1, 2, 4)]

torch.set_num_threads(1)
part, of = int(sys.argv[1]), int(sys.argv[2])
node, adj = random_graphs(70_000, torch.Generator().manual_seed(5))
keep = ~held_out(node, adj)
node, adj = node[keep], adj[keep]
nt, at = (x[:5000] for x in g_tests()["held_out"][:2])
y, yt = torch.stack(exact_ranks(node, adj), 1), torch.stack(exact_ranks(nt, at), 1)
raw = lambda n, e: torch.cat([n, e[:, UPPER[0], UPPER[1]]], 1)
jobs = SOLVED + [("pretrained", 0)] + [(k, s) for s in range(5) for k in ("untrained", "raw")]
for name, s in jobs[part::of]:
    if name == "raw":
        x, xt = raw(node, adj), raw(nt, at)
    else:
        if name == "pretrained":
            g = load_g(RUNS / "morse_g_d32_L2_s0.pt")
        elif name == "untrained":
            torch.manual_seed(1000 + s)
            g = GraphRankEmpty(56, 2)
            start_rare(g)
        else:
            net = build("shared", "rare", True, d=56 if name.endswith("d56") else 32)
            net.load_state_dict(torch.load(RUNS / f"reuse_{name}_s{s}.pt"))
            g = net.detect
        x, xt = sn.inner(g, node, adj), sn.inner(g, nt, at)
    for steps in (48_000, 192_000):
        sn.STEPS = steps
        print(json.dumps({"input": name, "seed": s, "width": 16, "steps": steps, "acc": sn.small(x, y, xt, yt, 16, s)}), flush=True)

"""Runs the trained G on one small graph and saves every intermediate vector, for the diagram inside_g:
    python figures/g_example.py      (needs torch and morse_homology/runs/morse_g_d32_L2_s0.pt; writes figures/g_example.json)"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "morse_homology"))
from morse_model.morse_net import K, GraphRank

g = GraphRank(32, 2)
g.load_state_dict(torch.load(ROOT / "morse_homology/runs/morse_g_d32_L2_s0.pt")["state"])
g.eval()


def graph(n, edges):
    node, adj = torch.zeros(1, K), torch.zeros(1, K, K)
    node[0, :n] = 1
    for a, b in edges:
        adj[0, a, b] = adj[0, b, a] = 1
    return node, adj


MAIN = (5, [(0, 1), (1, 2), (0, 2), (3, 4)])
SMALL = {"empty": (0, []), "path": (3, [(0, 1), (1, 2)]), "points": (2, []), "ring": (4, [(0, 1), (1, 2), (2, 3), (3, 0)]), "main": MAIN}
with torch.no_grad():
    says = {k: [int(o.argmax(-1)) for o in g(*graph(*v))] for k, v in SMALL.items()}
    node, adj = graph(*MAIN)
    n = MAIN[0]
    row = torch.cat([torch.diag_embed(node), adj * node[..., None]], -1)
    x = g.embed(row)
    states, bias = [x], torch.log(node.clamp_min(1e-6))[:, None, None, :]
    for b in g.blocks:
        states.append(b(states[-1], bias))
    total = (g.norm(states[-1]) * node[..., None]).sum(1) / 4
    out = [o.softmax(-1)[0] for o in g(node, adj)]
    assert torch.allclose(torch.cat([o.softmax(-1) for o in g.head(total).split([K + 1, 37], -1)], -1)[0], torch.cat(out), atol=1e-6)
r = lambda t: [[round(v, 2) for v in q] for q in t.tolist()]
json.dump({"says": says, "input": r(row[0, :n]), "states": [r(s[0, :n]) for s in states], "sum": r(total), "pieces": [round(v, 5) for v in out[0].tolist()],
           "loops": [round(v, 5) for v in out[1].tolist()]}, open(ROOT / "figures/g_example.json", "w"))
print(says, [round(v, 4) for v in out[0].tolist()[:5]], [round(v, 4) for v in out[1].tolist()[:5]], [s.abs().max().item() for s in states], total.abs().max().item())

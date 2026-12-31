"""Ask the trained module G about a graph of your own (at most 10 vertices, numbered from 0).

    python try_g.py "0-1 1-2 2-0  3-4 4-5 5-3"       two triangles
    python try_g.py "0-1 1-2 2-3 3-4 4-5 5-0"        a hexagon
    python try_g.py "0-1" --vertices 4               one edge and two isolated vertices
"""
import argparse

import torch

from morse_experiment import RUNS, load_g
from morse_model.morse_net import K, exact_ranks

ap = argparse.ArgumentParser()
ap.add_argument("edges")
ap.add_argument("--vertices", type=int, help="how many vertices, if some are isolated")
a = ap.parse_args()
edges = [tuple(map(int, e.split("-"))) for e in a.edges.split()]
n = a.vertices or 1 + max(max(e) for e in edges)
if n > K or any(max(e) >= n or e[0] == e[1] for e in edges):
    raise SystemExit(f"G takes at most {K} vertices, numbered 0 to n-1, and no loops at a single vertex.")
node, adj = torch.zeros(1, K), torch.zeros(1, K, K)
node[0, :n] = 1
for i, j in edges:
    adj[0, i, j] = adj[0, j, i] = 1
with torch.no_grad():
    guess = load_g(RUNS / "morse_g_d32_L2_s0.pt")(node, adj)
print(f"{n} vertices, {int(adj.sum() / 2)} edges")
for name, scores, true in zip(("H_0", "H_1"), guess, exact_ranks(node, adj)):
    p, k = scores[0].softmax(-1).topk(3)
    print(f"rank of {name}:  G says {k[0]}   (" + ", ".join(f"{int(i)}: {100 * float(q):.2f}%" for q, i in zip(p, k)) + f")   truth: {int(true)}")

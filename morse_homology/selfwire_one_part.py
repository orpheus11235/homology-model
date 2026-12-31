"""The 25 solved self-wiring runs that use one submodule everywhere: is it G?   Every graph with 1-5 vertices, and 2,000 random ones for each of 6-10.

    python selfwire_one_part.py            # writes sweeps/selfwire/one_part_as_g.json.txt (needs as_g.json from selfwire_as_g.py)
"""
import json
from itertools import combinations
from pathlib import Path

import torch

from morse_experiment import RUNS, load_g
from morse_model.morse_net import exact_ranks
from reuse_experiment import GraphRankEmpty

OUT = Path("sweeps/selfwire")
torch.set_num_threads(3)
gen = torch.Generator().manual_seed(0)


def graphs(n):
    pairs = list(combinations(range(n), 2))
    if n <= 5:
        bits = (torch.arange(2 ** len(pairs))[:, None] >> torch.arange(len(pairs))) & 1 if pairs else torch.zeros(1, 0)
    else:
        bits = (torch.rand(2000, len(pairs), generator=gen) < torch.rand(2000, 1, generator=gen)).long()
    node, adj = torch.zeros(len(bits), 10), torch.zeros(len(bits), 10, 10)
    node[:, :n] = 1
    for k, (i, j) in enumerate(pairs):
        adj[:, i, j] = adj[:, j, i] = bits[:, k].float()
    return node, adj


@torch.no_grad()
def score(g, node, adj):
    b0, b1 = exact_ranks(node, adj)
    l0, l1 = g(node, adj)
    p, l, few = l0.argmax(-1) == b0, l1.argmax(-1) == b1, b1 <= 1
    m = lambda v: round(v.float().mean().item(), 4)
    return {"pieces": m(p), "loops": m(l), "both": m(p & l), "both, at most 1 loop": m((p & l)[few])}


sets = {n: graphs(n) for n in range(1, 11)}
old = json.loads((OUT / "as_g.json").read_text())
res = {"pretrained": {n: score(load_g(RUNS / "morse_g_d32_L2_s0.pt"), *x) for n, x in sets.items()}}
for k in (k for k, v in old.items() if k != "pretrained" and v["role"] == "all" and v["solved"]):
    cost, s, _ = k.split("_")
    name = f"blank_fixed_cost{cost}_{s}_pricefull"
    r = json.loads((OUT / f"{name}.json").read_text())
    state, g = torch.load(RUNS / f"selfwire_{name}.pt"), GraphRankEmpty(56, 2)
    g.load_state_dict({a.split(".", 2)[2]: v for a, v in state.items() if a.startswith(f"bank.{r['choice']['m_detect']}.")})
    res[k] = {n: score(g, *x) for n, x in sets.items()}
    print(k, "task", r["matched"], "| random, both", old[k]["random"][2], "| distinct links, both", old[k]["distinct_links"][2],
          "| all graphs of 4 / 5 vertices: pieces", res[k][4]["pieces"], res[k][5]["pieces"], "both, <=1 loop", res[k][4]["both, at most 1 loop"], res[k][5]["both, at most 1 loop"])
q = [v for k, v in res.items() if k != "pretrained"]
print(len(q), "submodules; mean (highest) by number of vertices, then pre-trained G")
for n in sets:
    print(n, len(sets[n][0]), {m: f"{sum(v[n][m] for v in q) / len(q):.3f} ({max(v[n][m] for v in q):.3f})" for m in q[0][n]}, list(res["pretrained"][n].values()))
(OUT / "one_part_as_g.json.txt").write_text(json.dumps(res, indent=1))

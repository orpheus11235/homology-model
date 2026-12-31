"""Did the parts of experiment C (separate, new start, repaired G, one fact; seeds 0-9, all solved) become G?

    python reuse_as_g.py            # writes sweeps/reuse/as_g.json.txt
"""
import json

import torch

from morse_experiment import DATA, RUNS, g_tests
from morse_model.morse_net import ExactG, MorseNet, exact_ranks
from reuse_experiment import OUT, PARTS, build


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    node, adj = (x[:4000] for x in g_tests()["held_out"][:2])
    links = MorseNet(ExactG(), ExactG(), ExactG())(torch.load(DATA)["test"][0][:500])["links"]
    flat = torch.cat([links[0], links[1].flatten(1)], 1).unique(dim=0)
    b0, b1 = exact_ranks(node, adj)
    few = (b0 <= 3, b1 <= 1)
    res = {}
    for s in range(10):
        net = build("separate", "rare", True)
        net.load_state_dict(torch.load(RUNS / f"reuse_separate_rare_empty_fact_s{s}.pt"))
        for p in PARTS:
            g, r = getattr(net, p), {}
            for name, (a, b) in {"random": (node, adj), "links": links, "distinct_links": (flat[:, :10], flat[:, 10:].view(-1, 10, 10))}.items():
                t0, t1 = exact_ranks(a, b)
                x = [g(u, v) for u, v in zip(a.split(2000), b.split(2000))]
                ok0, ok1 = torch.cat([o[0] for o in x]).argmax(-1) == t0, torch.cat([o[1] for o in x]).argmax(-1) == t1
                share = lambda q: round(q.float().mean().item(), 4)
                r[name] = [share(ok0), share(ok1), share(ok0 & ok1)]
                if name == "random":
                    r["random_small"] = [share(ok0[few[0]]), share(ok1[few[1]]), share((ok0 & ok1)[few[0] & few[1]])]
            res[f"s{s}_{p}"] = r
    for p in PARTS:
        print(f"\n{p}   [pieces, loops, both]")
        for k in ("random", "random_small", "links", "distinct_links"):
            t = torch.tensor([v[k] for n, v in res.items() if n.endswith(p)])
            print(f"  {k:15s} mean {[round(v, 3) for v in t.mean(0).tolist()]} lowest {[round(v, 3) for v in t.amin(0).tolist()]} highest {[round(v, 3) for v in t.amax(0).tolist()]}"
                  f"  both at least 99%: {int((t[:, 2] >= .99).sum())}")
    (OUT / "as_g.json.txt").write_text(json.dumps(res, indent=1))      # not *.json: reuse_experiment.py table reads those


main()

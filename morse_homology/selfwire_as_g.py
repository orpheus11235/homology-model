"""Did the submodules of the self-wiring runs (prices 0, 0.05, 0.2; seeds 5-24) become G, i.e. do they count pieces and loops of any graph?

    python selfwire_as_g.py            # writes sweeps/selfwire/as_g.json
"""
import json
from pathlib import Path

import torch

from morse_experiment import DATA, RUNS, g_tests, load_g
from morse_model.morse_net import N_B0, N_B1, ExactG, MorseNet, exact_ranks
from reuse_experiment import GraphRankEmpty

OUT = Path("sweeps/selfwire")


@torch.no_grad()
def score(g, node, adj, few=None):
    """Share of graphs with pieces right, loops right, both right."""
    b0, b1 = exact_ranks(node, adj)
    out = [g(a, b) for a, b in zip(node.split(2000), adj.split(2000))]
    p, l = (torch.cat([o[k] for o in out]).argmax(-1) for k in (0, 1))
    ok = torch.stack([p == b0, l == b1, (p == b0) & (l == b1)], 1).float()
    return [round(v, 4) for v in ok.mean(0).tolist()]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rand = tuple(x[:4000] for x in g_tests()["held_out"][:2])
    links = MorseNet(ExactG(), ExactG(), ExactG())(torch.load(DATA)["test"][0][:500])["links"]      # lower links of 500 test surfaces, as often as they occur
    flat = torch.cat([links[0], links[1].flatten(1)], 1).unique(dim=0)
    distinct = (flat[:, :10], flat[:, 10:].view(-1, 10, 10))                                       # each different link once
    sets = {"random": rand, "links": links, "distinct_links": distinct}
    b0, b1 = exact_ranks(*rand)
    print("random graphs: always the most common answer", [round((v == v.mode().values).float().mean().item(), 3) for v in (b0, b1)],
          "| links", len(links[0]), "distinct", len(flat), "| random graphs with at most 3 pieces", round((b0 <= 3).float().mean().item(), 3))
    res = {"pretrained": {k: score(load_g(RUNS / "morse_g_d32_L2_s0.pt"), *v) for k, v in sets.items()}}
    print("pretrained G", res["pretrained"])
    for cost in ("0", "0.05", "0.2"):
        for s in range(5, 25):
            r = json.loads((OUT / f"blank_fixed_cost{cost}_s{s}_pricefull.json").read_text())
            state = torch.load(RUNS / f"selfwire_blank_fixed_cost{cost}_s{s}_pricefull.pt")
            jobs = {}
            for place, m in r["choice"].items():
                if place.startswith("m_"):
                    jobs.setdefault(m, []).append(place[2:])
            for m, js in jobs.items():
                g = GraphRankEmpty(56, 2)
                g.load_state_dict({k.split(".", 2)[2]: v for k, v in state.items() if k.startswith(f"bank.{m}.")})
                role = {3: "all", 2: "counter", 1: "detector"}[len(js)]
                x = {k: score(g, *v) for k, v in sets.items()}
                res[f"{cost}_s{s}_{role}"] = {"solved": r["matched"] >= .99, "role": role, **x}
    for role in ("all", "detector", "counter"):
        q = [v for k, v in res.items() if k != "pretrained" and v["role"] == role and v["solved"]]
        print(f"\n{role}: {len(q)} submodules of solved runs   [pieces, loops, both]")
        for k in sets:
            t = torch.tensor([v[k] for v in q])
            print(f"  {k:15s} mean {[round(v, 3) for v in t.mean(0).tolist()]} lowest {[round(v, 3) for v in t.amin(0).tolist()]} highest {[round(v, 3) for v in t.amax(0).tolist()]}")
    (OUT / "as_g.json").write_text(json.dumps(res, indent=1))


main()

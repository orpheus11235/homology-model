"""Why do all five self-wiring runs choose the same wrong wiring for H_2, and why does it still work?

    python selfwire_inspect.py          # about a minute; writes sweeps/selfwire/inspect.json
"""

import json

import torch

from morse_experiment import DATA, RUNS
from morse_model.morse_net import ExactG, exact_ranks
from reuse_experiment import GraphRankEmpty
from selfwire_experiment import DESIGN, KINDS, OUT, SelfWire, answers, everywhere, kind


class BentG(torch.nn.Module):
    """Exact ranks, except that a graph with two or more components (a saddle) is also said to have a loop."""
    def forward(self, node, adj):
        a, b = ExactG()(node, adj)
        split = a.argmax(-1) >= 2
        loop = torch.full_like(b, -30.0)
        loop[:, 1] = 30.0
        return a, torch.where(split[:, None], loop, b)


@torch.no_grad()
def look(net, choice, t, y):
    ok, chi_ok, says, true = [], [], [], []
    for a, b in zip(t.split(250), y.split(250)):
        o = net(a, everywhere(choice, len(a)))
        ok.append(answers(o) == b)
        chi_ok.append((o["chi"] - (b[:, 0] - b[:, 1] + b[:, 2])).abs() < 0.5)
        l0, l1 = o["detect"]
        says.append(torch.stack([l0.softmax(-1)[:, 0], l0.softmax(-1)[:, 2:].sum(-1), 1 - l1.softmax(-1)[:, 0]], 1))
        true.append(kind(*exact_ranks(*o["links"])))
    ok, says, true = torch.cat(ok).float(), torch.cat(says), torch.cat(true)
    return {"H0_H1_H2": [round(v, 4) for v in ok.mean(0).tolist()], "chi_right": round(torch.cat(chi_ok).float().mean().item(), 4),
            "says_(none,split,loop)": {k: [round(v, 2) for v in says[true == j].mean(0).tolist()] for j, k in enumerate(KINDS)}}


if __name__ == "__main__":
    torch.set_num_threads(4)
    t, y = (x[:1000] for x in torch.load(DATA)["test"])
    one, res = dict(m_detect=0, m_h0=0, m_h2=0), {}
    found = {**one, **DESIGN, "h2_nodes": 0, "h2_joins": 2, "h2_side": 0, "h2_minus1": 1}
    res["found wiring, exact parts"] = look(SelfWire([ExactG()]), found, t, y)
    res["found wiring, saddles also called loops"] = look(SelfWire([ExactG(), BentG()]), {**found, "m_detect": 1}, t, y)
    for s in range(5):
        log = json.loads((OUT / f"blank_learned_cost0.05_s{s}.json").read_text())
        net = SelfWire([GraphRankEmpty(log["d"], 2) for _ in range(3)])
        net.load_state_dict(torch.load(RUNS / f"selfwire_blank_learned_cost0.05_s{s}.pt"))
        c = log["choice"]
        res[f"seed {s}, as learned"] = look(net, c, t, y)
        res[f"seed {s}, right H_1 formula"] = look(net, {**c, "formula": DESIGN["formula"]}, t, y)
        res[f"seed {s}, its counter with an exact detector and the right wiring"] = look(
            SelfWire([*net.bank, ExactG()]), {**c, **DESIGN, "m_detect": 3}, t, y)
    for k, v in res.items():
        print(k, v, flush=True)
    (OUT / "inspect.json").write_text(json.dumps(res, indent=1))

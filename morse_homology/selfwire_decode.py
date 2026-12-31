"""Are the submodules that do every job right up to a relabelling or a linear change of basis?   Decoders are fitted on some graphs and scored on others.

    python selfwire_decode.py PART OF       # one share of the submodules; prints one JSON line each
"""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from morse_experiment import DATA, RUNS, g_tests, load_g
from morse_model.morse_net import ExactG, MorseNet, exact_ranks
from reuse_experiment import GraphRankEmpty, start_rare

OUT = Path("sweeps/selfwire")
torch.set_num_threads(1)


@torch.no_grad()
def look(g, node, adj):
    """Answers (pieces, loops), the log-probabilities of all answers, and the vector before the last network."""
    kept = {}
    h = g.head.register_forward_pre_hook(lambda m, x: kept.setdefault("v", []).append(x[0]))
    out = [g(a, b) for a, b in zip(node.split(2000), adj.split(2000))]
    h.remove()
    l0, l1 = (torch.cat([o[k] for o in out]) for k in (0, 1))
    return torch.stack([l0.argmax(-1), l1.argmax(-1)], 1), torch.cat([l0.log_softmax(-1), l1.log_softmax(-1)], 1), torch.cat(kept["v"])


def relabel(said, true, fit):
    """Best dictionary from (pieces said, loops said) to (true pieces, true loops)."""
    s, t = said[:, 0] * 100 + said[:, 1], true[:, 0] * 100 + true[:, 1]
    guess = torch.full_like(t, t[fit].mode().values)
    for v in s[fit].unique():
        guess[s == v] = t[fit][s[fit] == v].mode().values
    return torch.stack([guess // 100, guess % 100], 1)


def linear(x, true, fit):
    """Linear readout (multinomial logistic regression, slightly regularized), one for pieces and one for loops."""
    x = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-3)
    ans = []
    for k in (0, 1):
        n = int(true[:, k].max()) + 1
        W = torch.zeros(x.shape[1] + 1, n, requires_grad=True)
        X = torch.cat([x, torch.ones(len(x), 1)], 1)
        opt = torch.optim.LBFGS([W], max_iter=150, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            v = F.cross_entropy(X[fit] @ W, true[fit, k]) + 1e-4 * W.pow(2).sum()
            v.backward()
            return v
        opt.step(loss)
        ans.append((X @ W).argmax(-1).detach())
    return torch.stack(ans, 1)


def share(a, true, test):
    ok = (a == true)[test]
    return [round(v, 4) for v in (*ok.float().mean(0).tolist(), ok.all(1).float().mean().item())]


rand = tuple(x[:9000] for x in g_tests()["held_out"][:2])
l = MorseNet(ExactG(), ExactG(), ExactG())(torch.load(DATA)["test"][0][:500])["links"]
flat = torch.cat([l[0], l[1].flatten(1)], 1).unique(dim=0)
sets = {"random": rand, "links": (flat[:, :10], flat[:, 10:].view(-1, 10, 10))}
jobs = [("pretrained", None)] + [("untrained", s) for s in range(5)]
jobs += [(k, None) for k, v in json.loads((OUT / "as_g.json").read_text()).items() if k != "pretrained" and v["role"] == "all"]
for name, s in jobs[int(sys.argv[1])::int(sys.argv[2])]:
    if name == "pretrained":
        g, solved = load_g(RUNS / "morse_g_d32_L2_s0.pt"), None
    else:
        torch.manual_seed(1000 + (s or 0))
        g, solved = GraphRankEmpty(56, 2), None
        if name == "untrained":
            start_rare(g)
        else:
            cost, seed, _ = name.split("_")
            f = f"blank_fixed_cost{cost}_{seed}_pricefull"
            r = json.loads((OUT / f"{f}.json").read_text())
            solved = r["matched"] >= .99
            g.load_state_dict({a.split(".", 2)[2]: v for a, v in torch.load(RUNS / f"selfwire_{f}.pt").items() if a.startswith(f"bank.{r['choice']['m_detect']}.")})
    res = {"name": name if s is None else f"{name}{s}", "solved": solved}
    for key, (node, adj) in sets.items():
        true = torch.stack(exact_ranks(node, adj), 1)
        order = torch.randperm(len(node), generator=torch.Generator().manual_seed(0))
        cut = 2 * len(node) // 3
        fit, test = order[:cut], order[cut:]
        said, logs, vec = look(g, node, adj)
        res[key] = {"literal": share(said, true, test), "relabelled": share(relabel(said, true, fit), true, test),
                    "linear, answers": share(linear(logs, true, fit), true, test), "linear, inside": share(linear(vec, true, fit), true, test)}
    print(json.dumps(res), flush=True)

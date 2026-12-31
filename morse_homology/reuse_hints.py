"""A closer look at the one-fact runs of reuse_experiment.py: which answers survive yes/no messages, which kinds of
lower link get the wrong label, and how each part does on its own.     python reuse_hints.py [--weights separate]"""
import argparse
import json
from collections import defaultdict

import torch

from morse_experiment import DATA, RUNS
from morse_model.morse_net import ExactG, MorseNet, exact_ranks, predict
from reuse_experiment import build


def kind(b0, b1):
    return torch.where(b1 > 0, 3, b0.clamp(max=2))


@torch.no_grad()
def look(net, t, y):
    acc = lambda n, hard: [round(v, 3) for v in torch.cat([predict(n(a, hard=hard)) == b for a, b in zip(t.split(250), y.split(250))]).float().mean(0).tolist()]
    r = {"soft": acc(net, False), "yes/no": acc(net, True)}
    said = defaultdict(lambda: defaultdict(int))
    for a in t.split(250):
        out = net(a)
        (l0, l1), (node, adj) = out["detect"], out["links"]
        b0, b1 = exact_ranks(node, adj)
        for n, x, z, u, v in zip(node.sum(-1).long().tolist(), b0.tolist(), b1.tolist(), l0.argmax(-1).tolist(), l1.argmax(-1).tolist()):
            said[f"{n} nodes, b0={x} b1={z}"][f"{u},{v}"] += 1
    r["answers"] = {k: dict(sorted(v.items(), key=lambda x: -x[1])[:3]) for k, v in sorted(said.items(), key=lambda x: -sum(x[1].values()))[:14]}
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="separate")
    ap.add_argument("--flags", default="empty_fact")
    ap.add_argument("--start", default="rare")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(4)
    t, y = (x[:a.n] for x in torch.load(DATA)["test"])
    res = {}
    for seed in range(5):
        net = build(a.weights, a.start, "empty" in a.flags)
        net.load_state_dict(torch.load(RUNS / f"reuse_{a.weights}_{a.start}_{a.flags}_s{seed}.pt"))
        r = res[seed] = look(net, t, y)
        print(f"\n{a.weights} s{seed}: H0,H1,H2 with probabilities {r['soft']}, with yes/no answers {r['yes/no']}")
        for k, v in r["answers"].items():
            print(f"   {k:22s} answered (b0,b1): {v}")
    json.dump(res, open(f"sweeps/reuse_hints_{a.weights}_{a.start}_{a.flags}.json", "w"), indent=1)

"""What do the detectors of reuse_experiment.py pass on at each kind of vertex, and can H_0 be fixed by
repairing only one signal?     python reuse_inspect.py [--empty]"""
import json
import sys

import torch

from morse_experiment import DATA, RUNS
from morse_model.morse_net import N_B0, N_B1, ExactG, MorseNet, exact_ranks, predict
from reuse_experiment import ARMS, KINDS, build


class Repaired(torch.nn.Module):
    """The trained detector, except that vertices of the given kinds get the exact answer."""

    def __init__(self, g, kinds):
        super().__init__()
        self.g, self.kinds = g, kinds

    def forward(self, node, adj):
        l0, l1 = self.g(node, adj)
        e0, e1 = ExactG()(node, adj)
        fix = torch.isin(kind(*exact_ranks(node, adj)), torch.tensor(self.kinds))[:, None]
        return torch.where(fix, e0, l0), torch.where(fix, e1, l1)


def kind(b0, b1):
    return torch.where(b1 > 0, 3, b0.clamp(max=2))


@torch.no_grad()
def main(empty):
    torch.set_num_threads(4)
    t, y = torch.load(DATA)["test"]
    t, y = t[:1000], y[:1000]
    acc = lambda net: [round(v, 3) for v in torch.cat([predict(net(a)) == b for a, b in zip(t.split(250), y.split(250))]).float().mean(0).tolist()]
    res = {}
    for w, s in ARMS:
        for seed in range(5):
            net = build(w, s, empty)
            net.load_state_dict(torch.load(RUNS / f"reuse_{w}_{s}{'_empty' * empty}_s{seed}.pt"))
            gates, n = torch.zeros(4, 5), torch.zeros(4)
            for a in t.split(250):
                out = net(a)
                (l0, l1), true = out["detect"], kind(*exact_ranks(*out["links"]))
                p0, p1 = l0.softmax(-1), l1.softmax(-1)
                e0, e1 = p0 @ torch.arange(N_B0).float(), p1 @ torch.arange(N_B1).float()
                gates.index_add_(0, true, torch.stack([p0[:, 0], p0[:, 2:].sum(-1), 1 - p1[:, 0], e0, e1], 1))
                n += torch.bincount(true, minlength=4)
            g = (gates / n[:, None]).mul(1000).round().div(1000).tolist()
            r = {"min_saddle_max_Eb0_Eb1": dict(zip(KINDS, g)), "b0_b1_b2": acc(net)}
            for name, ks in (("minima", [0]), ("saddles", [2])):
                r[f"exact_{name}"] = acc(MorseNet(Repaired(net.detect, ks), net.min_g, net.max_g))
                r[f"exact_{name}_and_counters"] = acc(MorseNet(Repaired(net.detect, ks), ExactG(), ExactG()))
            res[f"{w}_{s}_s{seed}"] = r
            print(f"{w} {s} s{seed} H0,H1,H2 {r['b0_b1_b2']} | exact at minima {r['exact_minima']}"
                  f" | + exact counters {r['exact_minima_and_counters']}")
            for k, v in zip(KINDS, g):
                print(f"    true {k:8s} P(min) {v[0]:.3f} P(saddle) {v[1]:.3f} P(max) {v[2]:.3f}  mean b0 {v[3]:.2f} mean b1 {v[4]:.2f}")
    json.dump(res, open(f"sweeps/reuse_gates{'_empty' * empty}.json", "w"), indent=1)


main("--empty" in sys.argv)

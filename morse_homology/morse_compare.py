"""Take the trained networks apart: does each part do the job it was designed for?

For every network: end-to-end accuracy, the detector's confusion matrix, and part-swapping
(one trained part in a network whose other parts are exact).    python morse_compare.py
"""
import json
import torch
from morse_model.morse_net import ExactG, GraphRank, MorseNet, exact_ranks, predict
from morse_experiment import DATA, RUNS, load_g

PARTS = ("detect", "min_g", "max_g")
KINDS = ("min", "regular", "saddle", "max")


def kind(b0, b1):
    return torch.where(b1 > 0, 3, b0.clamp(max=2))


@torch.no_grad()
def accuracy(net, t, y, hard):
    ok = [(predict(net(a, hard=hard)) == b) for a, b in zip(t.split(250), y.split(250))]
    return round(torch.cat(ok).all(1).float().mean().item(), 4)


@torch.no_grad()
def main():
    torch.set_num_threads(5)
    t, y = torch.load(DATA)["test"]
    g = load_g(RUNS / "morse_g_d32_L2_s0.pt")
    nets = {"assembled": MorseNet(g, g, g)}
    for name in ("finetune_s0", "regrow_s0", "scratch_s0", "scratch_s1",
                 "regrow_s0_long", "scratch_s0_long", "scratch_s1_long"):
        net = MorseNet(*[GraphRank(g.embed.out_features, len(g.blocks)) for _ in PARTS])
        net.load_state_dict(torch.load(RUNS / f"morse_{name}.pt"))
        nets[name] = net
    results = {}
    for name, net in nets.items():
        r = {"soft": accuracy(net, t, y, False), "hard": accuracy(net, t, y, True)}
        for p in PARTS:
            mixed = MorseNet(*[getattr(net, q) if q == p else ExactG() for q in PARTS])
            r[f"swap_{p}"] = {"soft": accuracy(mixed, t, y, False), "hard": accuracy(mixed, t, y, True)}
        conf, gates = torch.zeros(4, 4), torch.zeros(4, 3)
        for a in t.split(250):
            out = net(a)
            (l0, l1), (b0, b1) = out["detect"], exact_ranks(*out["links"])
            true, said = kind(b0, b1), kind(l0.argmax(-1), l1.argmax(-1))
            conf += torch.bincount(4 * true + said, minlength=16).view(4, 4)
            p0, p1 = l0.softmax(-1), l1.softmax(-1)
            # the three numbers the rest of the network actually receives
            gate = torch.stack([p0[:, 0], p0[:, 2:].sum(-1), 1 - p1[:, 0]], 1)
            gates.index_add_(0, true, gate)
        n = conf.sum(1, keepdim=True)
        r["confusion_true_by_said"] = (conf / n).mul(1000).round().div(1000).tolist()
        r["mean_gates_min_saddle_max"] = (gates / n).mul(1000).round().div(1000).tolist()
        results[name] = r
        print(f"\n{name}: soft {r['soft']} hard {r['hard']} | " + " ".join(f"{p} {r['swap_' + p]}" for p in PARTS))
        for i, k in enumerate(KINDS):
            print(f"  true {k:8s} labelled {dict(zip(KINDS, [round(x, 3) for x in r['confusion_true_by_said'][i]]))}"
                  f"  gates(min,saddle,max) {[round(x, 3) for x in r['mean_gates_min_saddle_max'][i]]}")
    with open("sweeps/morse_compare.json", "w") as f:
        json.dump(results, f, indent=1)


main()

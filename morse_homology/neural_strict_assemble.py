"""Connect the strict boxes (HYPOTHESES.md, 76-77).     python neural_strict_assemble.py
Needs runs/neural_strict_links.pt and runs/neural_strict_graph.pt from neural_strict.py. Trains the two small boxes
("label points", "compute H_1"), then each box gets exactly what the boxes before it gave out."""
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS, load_g
from morse_model.morse_net import K, N_B0, N_B1, OMEGA, unpack
from neural_steps import G
from neural_strict import N, SetToGraph, graph_inputs, star, targets


class Label(nn.Module):
    """D's answer at every point in; per point minimum/saddle/maximum out, and one number (chi) pooled over points."""

    def __init__(self, d=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N_B0 + N_B1 + 2, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.kind, self.share = nn.Linear(d, 3), nn.Linear(d, 1, bias=False)

    def forward(self, answers, present):
        last = torch.zeros_like(present)
        last[:, OMEGA] = 1
        h = self.body(torch.cat([answers, present[..., None], last[..., None]], -1))
        return self.kind(h), (self.share(h)[..., 0] * present).sum(1)


def surface(tris):
    there = torch.zeros(len(tris), N).scatter_(1, tris.clamp_min(0).flatten(1), 1.0)
    real = there.clone()
    real[:, OMEGA] = 0
    return there, real.nonzero(as_tuple=True)


def answers(g, node, adj):
    l0, l1 = g(node, adj)
    return torch.cat([l0.softmax(-1), l1.softmax(-1)], -1)


def yes_no_graph(logit_node, logit_adj):
    """The output layer of a graph-producing box: each node and edge is said to be there or not."""
    node = (logit_node > 0).float()
    return node, (logit_adj > 0).float() * node[:, :, None] * node[:, None, :] * (1 - torch.eye(K))


@torch.no_grad()
def lower_links(net, tris):
    there, (s, v) = surface(tris)
    out = []
    for c in torch.arange(len(s)).split(500):
        feats, edges, _, _ = star(tris[s[c]], v[c])
        out.append(yes_no_graph(*net(feats, edges)))
    return there, s, v, torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def main():
    torch.set_num_threads(3)
    torch.manual_seed(0)
    g = load_g(G).eval()
    links, graph = SetToGraph(3, layers=4), SetToGraph(4)
    links.load_state_dict(torch.load(RUNS / "neural_strict_links.pt"))
    data = torch.load("data/morse.pt")
    tris, y = (x[:6000] for x in data["train"])

    # "label points": taught from D's answers on the correct lower links
    inp = torch.zeros(len(tris), N, N_B0 + N_B1)
    kinds, pres = torch.zeros(len(tris), N, 3), torch.zeros(len(tris), N)
    with torch.no_grad():
        for at in torch.arange(len(tris)).split(500):
            there, (s, v) = surface(tris[at])
            _, _, node, adj = star(tris[at][s], v)
            inp[at[s], v] = answers(g, node, adj)
            _, mn, sd, mx, _ = targets(tris[at])
            kinds[at], pres[at] = torch.stack([mn, sd, mx], -1), there
    chi = (y[:, 0] - y[:, 1] + y[:, 2]).float()
    label = Label()
    opt = torch.optim.AdamW(label.parameters(), lr=1e-2, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=4000, pct_start=0.1)
    for _ in range(4000):
        i = torch.randint(len(tris), (128,))
        k, c = label(inp[i], pres[i])
        loss = (F.binary_cross_entropy_with_logits(k, kinds[i], reduction="none").mean(-1) * pres[i]).sum() / pres[i].sum() \
            + F.mse_loss(c, chi[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save(label.state_dict(), RUNS / "neural_strict_label.pt")

    # "compute H_1": one linear layer on D's two answers and chi, fitted by least squares
    n = 20000
    b0, b2, c = torch.randint(0, N_B0, (n,)), torch.randint(0, N_B0, (n,)), torch.randint(-60, 25, (n,))
    x = torch.cat([F.one_hot(b0, N_B0), F.one_hot(b2, N_B0), c[:, None], torch.ones(n, 1)], 1).double()
    sol = torch.linalg.lstsq(x, (b0 + b2 - c)[:, None].double(), driver="gelsd").solution.float()
    h1 = nn.Linear(2 * N_B0 + 1, 1)
    with torch.no_grad():
        h1.weight.copy_(sol[:-1].T)
        h1.bias.copy_(sol[-1])
    torch.save(h1.state_dict(), RUNS / "neural_strict_h1.pt")

    graph.load_state_dict(torch.load(RUNS / "neural_strict_graph.pt"))
    for m in (links, graph, label, h1):
        m.eval()
    tt, ty = data["test"]
    preds, t0 = [], time.time()
    with torch.no_grad():
        for t in tt.split(250):
            there, s, v, node, adj = lower_links(links, t)                       # build lower links
            said = torch.zeros(len(t), N, N_B0 + N_B1)
            said[s, v] = answers(g, node, adj)                                   # D
            k, c = label(said, there)                                            # label points
            flags = (k > 0).float() * there[..., None]
            edges = unpack(t).amax(-1)
            both = []
            for down in (True, False):                                           # build graph, then D
                way = torch.full((len(t),), down)
                both.append(answers(g, *yes_no_graph(*graph(*graph_inputs(edges, flags[..., 0], flags[..., 1], flags[..., 2], way))))[:, :N_B0])
            b1 = h1(torch.cat([both[0], both[1], c[:, None]], -1))[:, 0]         # compute H_1
            preds.append(torch.stack([both[0].argmax(-1), b1.round().long(), both[1].argmax(-1)], -1))
    ok = torch.cat(preds) == ty
    count = lambda m: sum(p.numel() for p in m.parameters())
    res = {"n": len(ok), "all": ok.all(1).float().mean().item(), "H0_H1_H2": ok.float().mean(0).tolist(),
           "params": {"links": count(links), "D": count(g), "label": count(label), "graph": count(graph), "h1": count(h1)}}
    print(res, f"{time.time() - t0:.0f}s")
    Path("sweeps/neural_strict.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

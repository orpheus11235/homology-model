"""One network per box of the diagram (HYPOTHESES.md, 74-75).

    python neural_boxes.py            # train, assemble, test (needs data/morse.pt, data/flag.pt)

The boxes: build lower links, D, label points, build graph (one network, used for minima and for maxima), compute H_1,
and a small step for surfaces with boundary. Each is taught its own job from correct answers. Written by hand: the
architecture of each network (which messages are multiplied and summed, in what order) and the wiring between boxes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS, load_g
from morse_model.morse_net import K, N_B0, N_B1, unpack
from neural_steps import G, NeuralMorseNet, answers, fit, mlp, near_bits, score

OUT, RESULTS = RUNS / "neural_boxes.pt", Path("sweeps/neural_boxes.json")


class Counter(nn.Module):
    """A recurrent network that reads the chosen points in order and puts the i-th one in D's i-th input slot."""

    def __init__(self):
        super().__init__()
        self.count = mlp(K + 2, K + 1, 64)         # (points so far, is this one chosen) -> points so far

    def forward(self, chosen, adj):
        M, n = chosen.shape
        table = torch.cat([torch.eye(K + 1).repeat(2, 1), torch.arange(2.).repeat_interleave(K + 1)[:, None]], 1)
        table = self.count(table).softmax(-1).view(2, K + 1, K + 1)
        c = F.one_hot(torch.zeros(M, dtype=torch.long), K + 1).float()
        P = []
        for i in range(n):
            p = chosen[:, i:i + 1]
            P.append(p * c[:, :K])
            c = (1 - p) * (c @ table[0]) + p * (c @ table[1])
        P = torch.stack(P, 1)
        return P.sum(1).clamp(0, 1), (P.transpose(1, 2) @ adj @ P).clamp(0, 1)


def heights(d):
    return torch.stack([d, d / 30], -1)


class LowerLinks(nn.Module):
    def __init__(self):
        super().__init__()
        self.is_lower = mlp(2, 1)
        self.slots = Counter()

    def lower(self, d):
        return torch.sigmoid(self.is_lower(heights(d)))[..., 0]


class LabelPoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind = mlp(N_B0 + N_B1, 3, 64)        # D's answer -> minimum, saddle, maximum
        self.chi = nn.Linear(N_B0 + N_B1, 1)       # D's answer -> this point's term of chi

    def forward(self, p):
        return torch.sigmoid(self.kind(p)), self.chi(p)[..., 0]


class BuildGraph(nn.Module):
    """Messages along edges: each point listens to the neighbour it scores highest (learned: the lowest one), over and over,
    until it holds the end of its steepest path. Saddles then pass on the ends they can reach."""

    def __init__(self):
        super().__init__()
        self.score = mlp(2, 1)                     # height difference -> how much to listen
        self.is_lower = mlp(2, 1)
        self.some = mlp(2, 1)                      # a sum of yes/no messages -> "was there at least one?"
        self.slots = Counter()

    def any(self, x):
        return torch.sigmoid(self.some(torch.stack([x, torch.log1p(x.clamp_min(0))], -1)))[..., 0]

    def forward(self, nbr, extremum, saddle, sign):
        """nbr: (B, N, N) edges, points numbered by height. sign: +1 walks down, -1 walks up."""
        B, N = extremum.shape
        h = torch.arange(N).float()
        d = sign * (h[None, :] - h[:, None])                     # d[v, u] = height of u minus height of v
        eye = torch.eye(N)
        listen = torch.where((nbr + eye) > 0.5, self.score(heights(d))[..., 0].expand(B, N, N), torch.tensor(-1e9))
        end = listen.softmax(-1)
        for _ in range(6):                                       # 2^6 steps: enough for 61 points
            end = end @ end
            end = end / end.sum(-1, keepdim=True)
        side = nbr * torch.sigmoid(self.is_lower(heights(d)))[..., 0]
        reach = self.any(side @ end)                             # (B, point, end)
        via = saddle[:, :, None] * reach
        joined = self.any(via.transpose(1, 2) @ reach) * (1 - eye)
        return self.slots(extremum, joined)


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.pick = mlp(3, 1)                      # (a, b, flag) -> a if the flag is off, b if on


class Boxes(nn.Module):
    def __init__(self):
        super().__init__()
        self.links, self.label, self.graph = LowerLinks(), LabelPoints(), BuildGraph()
        self.h1, self.boundary = nn.Linear(3, 1), Boundary()


def train(steps, seed=0):
    torch.manual_seed(seed)
    s = Boxes()
    bce = F.binary_cross_entropy_with_logits
    t0 = time.time()

    def differences():
        d = torch.where(torch.rand(512) < 0.5, torch.randint(-4, 5, (512,)), torch.randint(-64, 65, (512,))).float()
        return heights(d), (d < 0).float()[:, None]
    for net in (s.links.is_lower, s.graph.is_lower):
        fit(net, differences, bce, 2 * steps)

    def neighbours():
        """A point (difference 0) and some neighbours at distinct height differences: listen to the lowest."""
        width = int(torch.randint(2, 62, ()))
        d = torch.rand(256, 121).argsort(-1)[:, :12] - 60
        near = torch.rand(256) < 0.5
        d[near] = torch.rand(int(near.sum()), 9).argsort(-1).repeat(1, 2)[:, :12] - 4      # close calls
        here = torch.arange(12) < 1 + width % 11
        d = torch.where(here[None], d, 0)
        d[:, 0] = 0
        return d.float(), d.argmin(-1)
    pick = lambda logits, y: F.cross_entropy(logits, y)
    fit(nn.Sequential(Listen(s.graph.score)), neighbours, pick, 3 * steps)

    def sums():
        n = torch.where(torch.rand(512) < 0.6, torch.randint(0, 3, (512,)), torch.randint(0, 62, (512,))).float()
        x = (n + 0.2 * torch.rand(512) - 0.1).clamp_min(0)
        return torch.stack([x, torch.log1p(x)], -1), (n > 0).float()[:, None]
    fit(s.graph.some, sums, bce, 2 * steps)

    for slots in (s.links.slots, s.graph.slots):
        def counting():
            c, bit = torch.randint(0, K + 1, (512,)), torch.randint(0, 2, (512,))
            x = torch.cat([F.one_hot(c, K + 1).float(), bit[:, None].float()], 1)
            return x, (c + bit).clamp(max=K)
        fit(slots.count, counting, F.cross_entropy, steps)

    def labels():
        x, b0, b1 = answers(512)
        return x, torch.stack([b0 == 0, b0 >= 2, b1 >= 1], 1).float()
    fit(s.label.kind, labels, bce, 2 * steps)

    def triples():
        x, bit = near_bits(512, 3)
        return x, torch.where(bit[:, 2] > 0, bit[:, 1], bit[:, 0])[:, None]
    fit(s.boundary.pick, triples, bce, steps)

    def solve(layer, x, y):
        sol = torch.linalg.lstsq(torch.cat([x, torch.ones(len(x), 1)], 1).double(), y.double()).solution.float()
        with torch.no_grad():
            layer.weight.copy_(sol[:-1].T)
            layer.bias.copy_(sol[-1])
    b0, b1 = torch.randint(0, N_B0, (20000,)), torch.randint(0, N_B1, (20000,))
    solve(s.label.chi, torch.cat([F.one_hot(b0, N_B0), F.one_hot(b1, N_B1)], 1).float(), (1 - b0 + b1).float()[:, None])
    v = torch.stack([torch.randint(0, 11, (20000,)), torch.randint(0, 11, (20000,)), torch.randint(-60, 25, (20000,))], 1).float()
    solve(s.h1, v, (v[:, 0] + v[:, 1] - v[:, 2])[:, None])
    print(f"trained in {time.time() - t0:.0f}s")
    torch.save(s.state_dict(), OUT)
    return s


class Listen(nn.Module):
    def __init__(self, score):
        super().__init__()
        self.score = score

    def forward(self, d):
        return self.score(heights(d))[..., 0]


class BoxNet(NeuralMorseNet):
    """Inherits only the plain-graph input handling; every step below is one of the boxes."""

    def sweep(self, X, hard=False):
        s = self.s
        B, N = X.shape[:2]
        OMEGA = N - 1
        nbr = X.amax(-1)
        exists = nbr.amax(-1)
        real = exists.bool().clone()
        real[:, OMEGA] = False
        b, v = real.nonzero(as_tuple=True)

        h = torch.arange(N).float()
        low = nbr * s.links.lower(h[None, :] - h[:, None])                # box: build lower links
        node, adj = s.links.slots(low[b, v], X[b, v])
        l0, l1 = self.detect(node, adj)                                   # box: D
        lab, term = s.label(torch.cat([l0.softmax(-1), l1.softmax(-1)], -1))        # box: label points

        def spread(x):
            out = torch.zeros(B, N)
            out[b, v] = x
            return out
        omega = exists[:, OMEGA]
        is_min, saddle, is_max = spread(lab[:, 0]), spread(lab[:, 1]), spread(lab[:, 2])
        is_max[:, OMEGA] = omega
        chi = spread(term).sum(-1)

        min0, _ = self.min_g(*s.graph(nbr, is_min, saddle, 1))            # box: build graph, then D
        max0, _ = self.max_g(*s.graph(nbr, is_max, saddle, -1))
        q = max0.softmax(-1)
        up = torch.cat([q[:, 1:], torch.zeros(B, 1)], -1)
        q = torch.sigmoid(s.boundary.pick(torch.stack([q, up, omega[:, None].expand_as(q)], -1)))[..., 0]
        b2 = torch.log(q.clamp_min(1e-9))
        r = torch.arange(N_B0).float()
        ends = [min0.argmax(-1).float(), b2.argmax(-1).float()] if hard else [min0.softmax(-1) @ r, b2.softmax(-1) @ r]
        return {"b0": min0, "b2": b2, "b1": s.h1(torch.stack([*ends, chi], -1))[:, 0]}     # box: compute H_1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.load:
        boxes = Boxes()
        boxes.load_state_dict(torch.load(OUT))
    else:
        boxes = train(a.steps)
    boxes.eval()
    g = load_g(G)
    count = lambda m: sum(p.numel() for p in m.parameters())
    params = {"D": count(g), **{n: count(m) for n, m in boxes.named_children()}}
    params["total"] = sum(params.values())
    print(params, flush=True)
    net = BoxNet(g, boxes)
    morse, flag = torch.load("data/morse.pt"), torch.load("data/flag.pt")
    cut = lambda t: t[:a.limit] if a.limit else t
    t, y = morse["test"]
    t0 = time.time()
    res = {"params": params, "matched": score(lambda x: net.sweep(unpack(x)), cut(t), cut(y), 100)}
    print("matched", res["matched"], f"{time.time() - t0:.0f}s", flush=True)
    for split, n, batch in (("14-40 vertices", 500, 25), ("41-60 vertices", 300, 10)):
        d = flag[split]
        res[split] = score(net, cut(d["A"][:n].float()), cut(d["y"][:n]), batch)
        print(split, res[split], f"{time.time() - t0:.0f}s", flush=True)
    if not a.limit:
        RESULTS.write_text(json.dumps(res, indent=1))

"""Replace every by-hand step of the assembled network by small trained networks (HYPOTHESES.md, 67-68).

    python neural_steps.py            # train the small networks, assemble, test (needs data/morse.pt, data/flag.pt)

Each network is trained only on its own job. What is still written by hand: which entry feeds which network,
and pooling (max and sum) over vertices, as in any attention or graph network.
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
from morse_model.morse_net import K, N_B0, N_B1, GraphMorseNet, MorseNet, predict, unpack

OUT, RESULTS, G = RUNS / "neural_steps.pt", Path("sweeps/neural_steps.json"), RUNS / "morse_g_d32_L2_s0.pt"


def mlp(i, o, h=32):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class Steps(nn.Module):
    def __init__(self):
        super().__init__()
        self.lower = mlp(2, 1)                     # heights u, v -> is u lower than v?
        self.both = mlp(2, 1)                      # a and b
        self.but_not = mlp(2, 1)                   # a and not b
        self.label = mlp(N_B0 + N_B1, 3, 64)       # G's answer on a lower link -> minimum, saddle, maximum
        self.count = mlp(K + 2, K + 1, 64)         # (vertices so far, is this one present) -> vertices so far
        self.pick = mlp(3, 1)                      # (a, b, flag) -> a if the flag is off, b if on
        self.euler = nn.Linear(N_B0 + N_B1, 1)     # G's answer on a lower link -> its term of chi
        self.formula = nn.Linear(3, 1)             # b0, b2, chi -> b1

    # the networks, as functions of probabilities
    def is_lower(self, u, v):
        d = (u - v).float()
        return torch.sigmoid(self.lower(torch.stack([d, d / 30], -1)))[..., 0]

    def gate(self, net, a, b):
        a, b = torch.broadcast_tensors(a, b)
        return torch.sigmoid(net(torch.stack([a, b], -1)))[..., 0]

    def AND(self, a, b):
        return self.gate(self.both, a, b)

    def ANDNOT(self, a, b):
        return self.gate(self.but_not, a, b)


# ------------------------------------------------------------ training, one job at a time


def fit(net, batch, loss, steps, lr=1e-2):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        x, y = batch()
        l = loss(net(x), y)
        opt.zero_grad()
        l.backward()
        opt.step()
        sched.step()


def near_bits(n, k):
    """Inputs that are near 0 or near 1, and the bits they stand for."""
    bit = torch.randint(0, 2, (n, k)).float()
    return bit + (1 - 2 * bit) * 0.2 * torch.rand(n, k), bit


def answers(n):
    """G-like answers: probability vectors, almost all on one value of b0 and one of b1."""
    b0, b1 = torch.randint(0, N_B0, (n,)), torch.randint(0, N_B1, (n,))
    half = torch.rand(n) < 0.7                  # small answers are the common ones
    b0, b1 = torch.where(half, b0 % 4, b0), torch.where(half, b1 % 3, b1)
    sure = 1 - 0.1 * torch.rand(n, 1)
    mix = lambda b, k: sure * F.one_hot(b, k) + (1 - sure) * torch.rand(n, k).softmax(-1)
    return torch.cat([mix(b0, N_B0), mix(b1, N_B1)], 1), b0, b1


def train(steps, seed=0):
    torch.manual_seed(seed)
    s = Steps()
    bce = F.binary_cross_entropy_with_logits
    t0 = time.time()

    def heights():
        d = torch.where(torch.rand(512) < 0.5, torch.randint(-4, 5, (512,)), torch.randint(-64, 65, (512,))).float()
        return torch.stack([d, d / 30], -1), (d < 0).float()[:, None]
    fit(s.lower, heights, bce, 2 * steps)

    for net, f in ((s.both, lambda a, b: a * b), (s.but_not, lambda a, b: a * (1 - b))):
        def pairs(f=f):
            x, bit = near_bits(512, 2)
            return x, f(bit[:, 0], bit[:, 1])[:, None]
        fit(net, pairs, bce, steps)

    def triples():
        x, bit = near_bits(512, 3)
        return x, torch.where(bit[:, 2] > 0, bit[:, 1], bit[:, 0])[:, None]
    fit(s.pick, triples, bce, steps)

    def labels():
        x, b0, b1 = answers(512)
        return x, torch.stack([b0 == 0, b0 >= 2, b1 >= 1], 1).float()
    fit(s.label, labels, bce, 2 * steps)

    def counting():
        c, bit = torch.randint(0, K + 1, (512,)), torch.randint(0, 2, (512,))
        x = torch.cat([F.one_hot(c, K + 1).float(), bit[:, None].float()], 1)
        return x, (c + bit).clamp(max=K)
    fit(s.count, counting, F.cross_entropy, steps)

    # the two arithmetic steps are linear, so least squares finds them exactly
    def solve(layer, x, y):
        sol = torch.linalg.lstsq(torch.cat([x, torch.ones(len(x), 1)], 1).double(), y.double()).solution.float()
        with torch.no_grad():
            layer.weight.copy_(sol[:-1].T)
            layer.bias.copy_(sol[-1])
    b0, b1 = torch.randint(0, N_B0, (20000,)), torch.randint(0, N_B1, (20000,))
    solve(s.euler, torch.cat([F.one_hot(b0, N_B0), F.one_hot(b1, N_B1)], 1).float(), (1 - b0 + b1).float()[:, None])
    v = torch.stack([torch.randint(0, 11, (20000,)), torch.randint(0, 11, (20000,)), torch.randint(-60, 25, (20000,))], 1).float()
    solve(s.formula, v, (v[:, 0] + v[:, 1] - v[:, 2])[:, None])
    print(f"trained in {time.time() - t0:.0f}s, {sum(p.numel() for p in s.parameters())} parameters")
    torch.save(s.state_dict(), OUT)
    return s


# ------------------------------------------------------------ the assembly


class NeuralMorseNet(GraphMorseNet):
    """MorseNet.sweep with every by-hand operation on values replaced by a network of Steps."""

    def __init__(self, g, steps):
        super().__init__(g, g, g)
        self.s = steps

    def pack(self, score, adj):
        """Give the i-th present vertex slot i, using the counting network."""
        M, n = score.shape
        table = torch.cat([torch.eye(K + 1).repeat(2, 1), torch.arange(2.).repeat_interleave(K + 1)[:, None]], 1)
        table = self.s.count(table).softmax(-1).view(2, K + 1, K + 1)     # [present][count] -> count
        c = F.one_hot(torch.zeros(M, dtype=torch.long), K + 1).float()
        P = []
        for i in range(n):
            p = score[:, i:i + 1]
            P.append(p * c[:, :K])
            c = (1 - p) * (c @ table[0]) + p * (c @ table[1])
        P = torch.stack(P, 1)                                              # (M, vertex, slot)
        return P.sum(1).clamp(0, 1), (P.transpose(1, 2) @ adj @ P).clamp(0, 1)

    def sweep(self, X, hard=False):
        s = self.s
        B, N = X.shape[:2]
        OMEGA = N - 1
        nbr = X.amax(-1)
        exists = nbr.amax(-1)
        h = torch.arange(N)
        less = (s.is_lower(h[:, None], h[None, :]) > 0.5).float()         # less[u, v]: u is lower than v
        real = exists.bool().clone()
        real[:, OMEGA] = False

        low = s.AND(nbr, less.T.expand(B, N, N))                          # low[v, u]: neighbour u is lower
        high = s.AND(nbr, less.expand(B, N, N))
        b, v = real.nonzero(as_tuple=True)
        part = low[b, v]
        link = s.AND(X[b, v], s.AND(part[:, :, None], part[:, None, :]))
        node, adj = self.pack(part, link)
        l0, l1 = self.detect(node, adj)
        p = torch.cat([l0.softmax(-1), l1.softmax(-1)], -1)
        lab = torch.sigmoid(s.label(p))

        def spread(x):
            out = torch.zeros(B, N)
            out[b, v] = x
            return out
        omega = exists[:, OMEGA]
        is_min, saddle = spread(lab[:, 0]), spread(lab[:, 1])
        is_max = spread(lab[:, 2])
        is_max[:, OMEGA] = omega
        chi = spread(s.euler(p)[:, 0]).sum(-1)

        eye = torch.eye(N).expand(B, N, N)

        def route(side, order):
            """Where the steepest path from each vertex ends: (B, vertex, end)."""
            beaten = torch.cat([(side[i:i + 25, :, :, None] * order).amax(2) for i in range(0, B, 25)])
            step = s.ANDNOT(side, beaten)                                  # the neighbour with none better
            stay = s.ANDNOT(torch.ones(B, N), step.amax(-1))
            step = torch.maximum(step, eye * stay[:, :, None])
            for _ in range(6):                                             # 2^6 steps: enough for 61 vertices
                step = torch.cat([s.AND(step[i:i + 10, :, :, None], step[i:i + 10, None, :, :]).amax(2) for i in range(0, B, 10)])
            return step

        def saddle_graph(side, end):
            reach = s.AND(side[:, :, :, None], end[:, None, :, :]).amax(2)          # (B, saddle, end)
            via = s.AND(saddle[:, :, None], reach)
            joined = torch.cat([s.AND(via[i:i + 10, :, :, None], reach[i:i + 10, :, None, :]).amax(1) for i in range(0, B, 10)])
            return s.ANDNOT(joined, eye)

        min0, _ = self.min_g(*self.pack(is_min, saddle_graph(low, route(low, less))))
        max0, _ = self.max_g(*self.pack(is_max, saddle_graph(high, route(high, less.T))))
        q = max0.softmax(-1)
        up = torch.cat([q[:, 1:], torch.zeros(B, 1)], -1)                  # the answer one lower
        q = torch.sigmoid(s.pick(torch.stack([q, up, omega[:, None].expand_as(q)], -1)))[..., 0]
        b2 = torch.log(q.clamp_min(1e-9))
        r = torch.arange(N_B0).float()
        ends = [min0.argmax(-1).float(), b2.argmax(-1).float()] if hard else [min0.softmax(-1) @ r, b2.softmax(-1) @ r]
        b1 = s.formula(torch.stack([*ends, chi], -1))[:, 0]
        return {"b0": min0, "b2": b2, "b1": b1}


# ------------------------------------------------------------ tests


@torch.no_grad()
def score(net, x, y, batch):
    ok = []
    for xx, yy in zip(x.split(batch), y.split(batch)):
        ok.append(predict(net(xx)) == yy)
    ok = torch.cat(ok)
    return {"n": len(ok), "all": round(ok.all(1).float().mean().item(), 5), "each": [round(a, 5) for a in ok.float().mean(0).tolist()]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--load", action="store_true", help="test the saved networks, without training")
    ap.add_argument("--limit", type=int, default=0, help="test only this many surfaces (for a quick look)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.load:
        steps = Steps()
        steps.load_state_dict(torch.load(OUT))
    else:
        steps = train(a.steps)
    steps.eval()
    g = load_g(G)
    morse, flag = torch.load("data/morse.pt"), torch.load("data/flag.pt")
    cut = lambda t: t[:a.limit] if a.limit else t
    res = {}
    nets = {"by hand": (MorseNet(g, g, g), GraphMorseNet(g, g, g)), "neural": (NeuralMorseNet(g, steps), NeuralMorseNet(g, steps))}
    for name, (on_tris, on_graph) in nets.items():
        t, y = morse["test"]
        t0 = time.time()
        # NeuralMorseNet inherits the plain-graph forward, so triangle lists go through sweep directly
        res[name] = {"matched": score(lambda x, m=on_tris: m.sweep(unpack(x)), cut(t), cut(y), 100)}
        print(name, "matched", res[name]["matched"], f"{time.time() - t0:.0f}s", flush=True)
        for split, n, batch in (("14-40 vertices", 500, 25), ("41-60 vertices", 300, 10)):
            d = flag[split]                     # the first n graphs, for both versions: the large ones are slow
            res[name][split] = score(on_graph, cut(d["A"][:n].float()), cut(d["y"][:n]), batch)
            print(name, split, res[name][split], f"{time.time() - t0:.0f}s", flush=True)
    RESULTS.write_text(json.dumps(res, indent=1))

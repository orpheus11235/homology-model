"""Learn how to connect copies of a frozen graph module G.

What is given: G, a height order, and a menu. What is learned: every choice from the menu.

  3 channels   each marks some vertices: G looks at one graph around the vertex
               (lower / upper / all neighbours) and one yes/no question is asked of its answer.
  2 readouts   (H_0, H_2) build a graph and give it to G: which channel supplies the nodes, which
               channel supplies the connectors, walk down or up, subtract one if there is a boundary?
  H_1          a H_0 + b H_2 + sum over vertices of (c + d b_0 + e b_1) of one kind of
               neighbourhood graph, each coefficient in {-1, 0, 1}.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .morse_net import N_B0, _pack, distance_order

GRAPHS = ("lower", "upper", "all")
QUESTIONS = ("b0=0", "b0=1", "b0>=2", "b1=0", "b1>=1")
WALKS = ("down", "up")
SIGNS = (0.0, 1.0, -1.0)
SIZES = {f"ch{i}.{w}": n for i in range(3) for w, n in (("graph", 3), ("question", 5))}
SIZES |= {f"H{k}.{w}": n for k in (0, 2) for w, n in (("nodes", 3), ("connect", 3), ("walk", 2), ("minus", 2))}
SIZES |= {"H1.graph": 3} | {f"H1.{c}": 3 for c in ("H0", "H2", "one", "b0", "b1")}


@torch.no_grad()
def prepare(g, A, y, chunk=100):
    """Everything that does not depend on the wiring, including G's answers around every vertex."""
    out = []
    for A, y in zip(A.float().split(chunk), y.split(chunk)):
        B, n = A.shape[:2]
        idx = distance_order(A)
        A = A.gather(1, idx[..., None].expand(-1, -1, n)).gather(2, idx[:, None].expand(-1, n, -1))
        X = A[:, :, :, None] * A[:, :, None, :] * A[:, None, :, :]
        rim = (X.sum(-1) == 1).float()               # edges in exactly one triangle: the boundary
        X = F.pad(X, (0, 1, 0, 1, 0, 1))
        X[:, n, :n, :n] = X[:, :n, n, :n] = X[:, :n, :n, n] = rim
        N = n + 1
        nbr = X.amax(-1)
        exists = nbr.amax(-1)
        lower = torch.tril(torch.ones(N, N), -1)
        facts, sums = [], []
        real = exists.clone()
        real[:, n] = 0
        for side in (lower, lower.T, 1 - torch.eye(N)):
            node, adj = _pack(nbr * side, X * side[:, :, None] * side[:, None, :])
            l0, l1 = zip(*[g(a, b) for a, b in zip(node.flatten(0, 1).split(8192), adj.flatten(0, 1).split(8192))])
            b0, b1 = torch.cat(l0).argmax(-1).view(B, N), torch.cat(l1).argmax(-1).view(B, N)
            facts.append(torch.stack([b0 == 0, b0 == 1, b0 >= 2, b1 == 0, b1 >= 1], -1).float() * exists[..., None])
            sums.append(torch.stack([(b0 * real).sum(1), (b1 * real).sum(1)], -1))
        low, high, ids = nbr * lower, nbr * lower.T, torch.arange(N).expand(B, N)
        down = torch.where(low.amax(-1) > 0, low.argmax(-1), ids)
        up = torch.where(high.amax(-1) > 0, N - 1 - high.flip(-1).argmax(-1), ids)
        for _ in range(6):
            down, up = down.gather(1, down), up.gather(1, up)
        reach = [(s @ F.one_hot(e, N).float()).clamp(max=1) for s, e in ((low, down), (high, up))]
        out.append({"facts": torch.stack(facts, 2).to(torch.int8), "sums": torch.stack(sums, 1).float(),
                    "reach": torch.stack(reach, 1).to(torch.int8), "n": real.sum(1), "rim": exists[:, n], "y": y})
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def readout(g, nodes, connect, reach):
    keep = torch.log1p(-connect.clamp(max=1 - 1e-6))
    joined = 1 - torch.exp(torch.einsum("bsi,bsj,bs->bij", reach, reach, keep))
    return g(*_pack(nodes, joined * (1 - torch.eye(nodes.shape[1]))))[0]


def run(g, d, w):
    """w[name]: (B, #options) weights, one-hot for a definite wiring. Returns H_0, H_2 logits and H_1."""
    ch = torch.stack([torch.einsum("bvgq,bg,bq->bv", d["facts"].float(), w[f"ch{i}.graph"], w[f"ch{i}.question"])
                      for i in range(3)], 1)
    logits, value = {}, {}
    r = torch.arange(N_B0).float()
    for k in (0, 2):
        nodes = torch.einsum("bcv,bc->bv", ch, w[f"H{k}.nodes"])
        connect = torch.einsum("bcv,bc->bv", ch, w[f"H{k}.connect"])
        reach = torch.einsum("bdij,bd->bij", d["reach"].float(), w[f"H{k}.walk"])
        l = readout(g, nodes, connect, reach)
        shifted = torch.cat([l[:, 1:], torch.full((len(l), 1), -30.0)], -1)
        m = (w[f"H{k}.minus"][:, 1] * d["rim"])[:, None]
        logits[k] = (1 - m) * l + m * shifted
        value[k] = logits[k].softmax(-1) @ r
    s = torch.tensor(SIGNS)
    c = {n: w[f"H1.{n}"] @ s for n in ("H0", "H2", "one", "b0", "b1")}
    sums = torch.einsum("bgk,bg->bk", d["sums"], w["H1.graph"])
    h1 = lambda a, b: c["H0"] * a + c["H2"] * b + c["one"] * d["n"] + c["b0"] * sums[:, 0] + c["b1"] * sums[:, 1]
    hard = h1(logits[0].argmax(-1), logits[2].argmax(-1))
    return logits, h1(value[0], value[2]), hard


def correct(logits, h1_hard, y):
    return torch.stack([logits[0].argmax(-1) == y[:, 0], h1_hard.round() == y[:, 1], logits[2].argmax(-1) == y[:, 2]], 1)


def describe(choice):
    """The wiring in words, with channels replaced by what they compute."""
    ch = [f"[{GRAPHS[choice[f'ch{i}.graph']]} {QUESTIONS[choice[f'ch{i}.question']]}]" for i in range(3)]
    s = [f"H{k}: nodes {ch[choice[f'H{k}.nodes']]} joined by {ch[choice[f'H{k}.connect']]} walking "
         f"{WALKS[choice[f'H{k}.walk']]}{' minus rim' if choice[f'H{k}.minus'] else ''}" for k in (0, 2)]
    t = [f"{int(SIGNS[choice[f'H1.{n}']]):+d}*{n}" for n in ("H0", "H2", "one", "b0", "b1") if choice[f"H1.{n}"]]
    return s + [f"H1: {' '.join(t)} ({GRAPHS[choice['H1.graph']]})"]

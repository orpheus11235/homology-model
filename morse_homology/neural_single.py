"""The handwired design as ONE network with the same input as the marked plain transformer (HYPOTHESES.md, 78-79).

    python neural_single.py d16                       # D for graphs of up to 16 vertices
    python neural_single.py links --width 32 --layers 4
    python neural_single.py graph --width 48 --layers 6
    python neural_single.py assemble --links w32l4 --graph w48l6

Input: an adjacency matrix in random slots, with boundary edges marked. A vertex's slot number is its height. Every box is
a general network taught its own job; `Single` wires them together and the arrows only pass data on. Exact code is used
only to make the answers the boxes are taught from. Needs data/plain_long.pt and data/plain.pt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import morse_model.morse_data as md
from morse_experiment import RUNS
from morse_model.morse_net import Block, exact_ranks
from plain_long import LONG, unpack

SLOTS, KD = 60, 16                          # vertex slots of the input; slots of D's input
B0, B1 = KD + 1, 11                         # D's answers: pieces 0..16, loops 0..10 (more count as 10)
OUT = Path("sweeps/neural_single")
UP = torch.triu(torch.ones(KD, KD), 1).bool()


def weights(name):
    return RUNS / f"neural_single_{name}.pt"


# ---------------------------------------------------------------- input and correct answers


def arrange(A, gen=None):
    """Random slots, then list the vertices in slot order. Returns A, boundary edges, which rows are real, slot numbers."""
    B, n = A.shape[:2]
    present = A.sum(-1) > 0
    slot = torch.rand(B, SLOTS, generator=gen).argsort(-1)[:, :n]
    order = torch.where(present, slot, slot + SLOTS).argsort(-1)
    A = A.gather(1, order[..., None].expand(-1, -1, n)).gather(2, order[:, None].expand(-1, n, -1))
    single = A * ((A @ A) == 1)
    return A, single, present.gather(1, order).float(), slot.gather(1, order)


def first(chosen, adj):
    """The graph on the chosen vertices, in height order, in D's sixteen slots."""
    n = chosen.shape[1]
    if n < KD:
        chosen, adj = F.pad(chosen, (0, KD - n)), F.pad(adj, (0, KD - n, 0, KD - n))
        n = KD
    order = chosen.sort(dim=-1, descending=True, stable=True).indices[:, :KD]
    node = chosen.gather(1, order)
    a = adj.gather(1, order[..., None].expand(-1, -1, n)).gather(2, order[:, None].expand(-1, KD, -1))
    return node, a * node[:, :, None] * node[:, None, :]


def point_answers(A, b, v):
    """For point v[i] of surface b[i]: its lower link, i.e. the edges among its lower neighbours."""
    part = A[b, v] * (torch.arange(A.shape[1])[None] < v[:, None])
    return first(part, A[b])


def targets(A, single, present):
    """Exact labels of all points and the two graphs, for surfaces already listed in height order."""
    B, n = present.shape
    b, v = present.nonzero(as_tuple=True)
    b0, b1 = exact_ranks(*point_answers(A, b, v))

    def spread(x):
        out = torch.zeros(B, n)
        out[b, v] = x.float()
        return out
    is_min, saddle, is_max = spread(b0 == 0), spread(b0 >= 2), spread(b1 >= 1)
    below = torch.tril(torch.ones(n, n), -1)
    low, high = A * below, A * below.T
    ids = torch.arange(n).expand(B, n)
    down = torch.where(low.amax(-1) > 0, low.argmax(-1), ids)
    up = torch.where(high.amax(-1) > 0, n - 1 - high.flip(-1).argmax(-1), ids)
    piece = ((A + torch.eye(n)) > 0).float()
    for _ in range(6):
        down, up = down.gather(1, down), up.gather(1, up)
        piece = (piece @ piece).clamp(max=1)
    bounded = (piece @ single.amax(-1)[..., None])[..., 0] > 0           # in a piece with boundary
    graphs = []
    for side, end, extremum in ((low, down, is_min), (high, up, is_max * ~bounded)):
        reach = (side @ F.one_hot(end, n).float()).clamp(max=1)
        joined = ((reach * saddle[:, :, None]).transpose(1, 2) @ reach).clamp(max=1) * (1 - torch.eye(n))
        graphs.append(first(extremum, joined))
    return is_min, saddle, is_max, graphs


# ---------------------------------------------------------------- the networks


class Cross(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.self_block = Block(d, heads)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, q, memory, keys, absent):
        q = self.self_block(q, None)
        return q + self.att(self.n1(q), self.n2(memory), self.n2(memory), key_padding_mask=absent, need_weights=False)[0]


class GraphNet(nn.Module):
    """Vertices (slot number and a few flags) and edges in; a graph on at most sixteen nodes out. No algorithm built in."""

    def __init__(self, flags, kinds, d, layers, heads=4):
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(SLOTS + flags, d)
        self.edge = nn.Parameter(torch.zeros(layers, heads, kinds + 1))
        self.enc = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.query = nn.Parameter(torch.randn(KD, d) * 0.5)
        self.dec = nn.ModuleList(Cross(d, heads) for _ in range(3))
        self.out = nn.LayerNorm(d)
        self.node = nn.Linear(d, 1)
        self.pair = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))

    def forward(self, flags, edges, present, slot):
        B, n = present.shape
        x = self.embed(torch.cat([F.one_hot(slot, SLOTS).float(), flags], -1))
        kinds = torch.stack([*edges, torch.eye(n).expand(B, n, n)], 1)            # (B, kinds, n, n)
        hide = torch.where(present > 0, 0.0, -1e9)[:, None, None, :]
        for l, blk in enumerate(self.enc):
            x = blk(x, torch.einsum("hc,bcij->bhij", self.edge[l], kinds) * 3 + hide)
        q = self.query.expand(B, -1, -1)
        for blk in self.dec:
            q = blk(q, x, None, present == 0)
        q = self.out(q)
        qi, qj = q[:, :, None].expand(-1, -1, KD, -1), q[:, None].expand(-1, KD, -1, -1)
        return self.node(q)[..., 0], self.pair(torch.cat([qi + qj, qi * qj], -1))[..., 0]


class D16(nn.Module):
    """The 1D module again, for graphs of up to sixteen vertices: pieces and loops."""

    def __init__(self, d=48, layers=3, heads=4):
        super().__init__()
        self.embed = nn.Linear(2 * KD, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, B0 + B1))

    def forward(self, node, adj):
        x = self.embed(torch.cat([torch.diag_embed(node), adj * node[..., None]], -1))
        bias = torch.log(node.clamp_min(1e-6))[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, bias)
        return self.head((self.norm(x) * node[..., None]).sum(1) / 4).split([B0, B1], -1)


class Label(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(B0 + B1 + 1, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.kind, self.share = nn.Linear(d, 3), nn.Linear(d, 1, bias=False)

    def forward(self, answers, present):
        h = self.body(torch.cat([answers, present[..., None]], -1))
        return self.kind(h), (self.share(h)[..., 0] * present).sum(1)


def answers(d, node, adj):
    l0, l1 = d(node, adj)
    return torch.cat([l0.softmax(-1), l1.softmax(-1)], -1)


def yes_no(logit_node, logit_adj):
    node = (logit_node > 0).float()
    return node, (logit_adj > 0).float() * node[:, :, None] * node[:, None, :] * (1 - torch.eye(KD))


class Single(nn.Module):
    """The whole design as one network. Input: adjacency matrices. Output: H_0 (scores), H_1 (number), H_2 (scores)."""

    def __init__(self, links, d, label, graph):
        super().__init__()
        self.links, self.d, self.label, self.graph = links, d, label, graph
        self.h1 = nn.Linear(2 * B0 + 1, 1)

    def forward(self, A, gen=None):
        A, boundary, present, slot = arrange(A, gen)
        B, n = present.shape
        b, v = present.nonzero(as_tuple=True)
        out = []
        for c in torch.arange(len(b)).split(1024):                                    # build lower links, then D
            flags = torch.stack([F.one_hot(v[c], n).float(), A[b[c], v[c]]], -1)
            node, adj = yes_no(*self.links(flags, [A[b[c]]], present[b[c]], slot[b[c]]))
            out.append(answers(self.d, node, adj))
        said = torch.zeros(B, n, B0 + B1)
        said[b, v] = torch.cat(out)
        kind, chi = self.label(said, present)                                          # label points
        kind = (kind > 0).float() * present[..., None]
        ends = []
        for extremum, down in ((kind[..., 0], 1.0), (kind[..., 2], 0.0)):              # build graph, then D
            flags = torch.stack([extremum, kind[..., 1], torch.full((B, n), down)], -1)
            node, adj = yes_no(*self.graph(flags, [A, boundary], present, slot))
            ends.append(answers(self.d, node, adj)[:, :B0])
        h1 = self.h1(torch.cat([ends[0], ends[1], chi[:, None]], -1))[:, 0]             # compute H_1
        return ends[0], h1, ends[1]


# ---------------------------------------------------------------- training, one box at a time


def surfaces(data, i):
    return unpack(data["bits"][i], int(data["n"][i].max()))


def schedule(net, lr, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)


def step_on(net, opt, sched, loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()


def train_d(a):
    md.K = KD
    gen = torch.Generator().manual_seed(a.seed)
    net = D16()
    opt, sched = schedule(net, 2e-3, a.steps)

    def batch(size, g):
        node, adj = md.random_graphs(size, g)
        b0, b1 = exact_ranks(node, adj)
        return node.float(), adj.float(), b0, b1.clamp(max=B1 - 1)
    test = batch(4000, torch.Generator().manual_seed(10**6))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        node, adj, b0, b1 = batch(a.batch, gen)
        l0, l1 = net(node, adj)
        step_on(net, opt, sched, F.cross_entropy(l0, b0) + F.cross_entropy(l1, b1))
        if step % a.every == 0 or step == a.steps:
            with torch.no_grad():
                l0, l1 = net(test[0], test[1])
            print(f"step {step} pieces right {(l0.argmax(-1) == test[2]).float().mean().item():.4f} loops "
                  f"{(l1.argmax(-1) == test[3]).float().mean().item():.4f} {time.time() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), weights("d16"))


def graph_loss(pn, pa, node, adj):
    both = (node[:, :, None] * node[:, None, :]).bool() & UP
    loss = F.binary_cross_entropy_with_logits(pn, node)
    return loss + F.binary_cross_entropy_with_logits(pa[both], adj[both]) if both.any() else loss


def graph_scores(pn, pa, node, adj):
    n_, a_ = yes_no(pn, pa)
    exact = ((n_ == node).all(1) & (a_ == adj).flatten(1).all(1)).float().mean().item()
    pieces = (exact_ranks(n_, a_)[0] == exact_ranks(node, adj)[0]).float().mean().item()
    return exact, pieces


def links_batch(A, gen=None):
    """One random point of each surface."""
    A, _, present, slot = arrange(A, gen)
    B, n = present.shape
    v = torch.multinomial(present, 1, generator=gen)[:, 0]
    rows = torch.arange(B)
    flags = torch.stack([F.one_hot(v, n).float(), A[rows, v]], -1)
    node, adj = point_answers(A, rows, v)
    return (flags, [A], present, slot), node, adj


def graph_batch(A, down, gen=None):
    A, boundary, present, slot = arrange(A, gen)
    mn, sd, mx, graphs = targets(A, boundary, present)
    extremum = torch.where(down[:, None], mn, mx)
    flags = torch.stack([extremum, sd, down[:, None].expand(-1, present.shape[1]).float()], -1)
    node = torch.where(down[:, None], graphs[0][0], graphs[1][0])
    adj = torch.where(down[:, None, None], graphs[0][1], graphs[1][1])
    return (flags, [A, boundary], present, slot), node, adj


def train_box(a):
    data = torch.load(LONG)
    val = torch.load("data/plain.pt")["val"][0][:600].float()
    gen = torch.Generator().manual_seed(123)
    name = f"{a.cmd}_w{a.width}l{a.layers}"
    if a.cmd == "links":
        net = GraphNet(2, 1, a.width, a.layers)
        make = lambda A, g=None: links_batch(A, g)
    else:
        net = GraphNet(3, 2, a.width, a.layers)
        make = lambda A, g=None: graph_batch(A, torch.rand(len(A), generator=g) < 0.5, g)
    test = make(val, gen)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt, sched = schedule(net, a.lr, a.steps)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lo = torch.randint(len(data["y"]) - 4 * a.batch, ()).item()          # surfaces of nearly equal size
        i = lo + torch.randperm(4 * a.batch)[:a.batch]
        inp, node, adj = make(surfaces(data, i))
        step_on(net, opt, sched, graph_loss(*net(*inp), node, adj))
        if step % a.every == 0 or step == a.steps:
            with torch.no_grad():
                exact, pieces = graph_scores(*net(*test[0]), test[1], test[2])
            print(f"step {step} | graph exact {exact:.4f}, pieces right {pieces:.4f} | {time.time() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), weights(name))


def check(a):
    """Do the answers the boxes are taught from give the true Betti numbers?"""
    md.K = KD
    for split in ("test", "large"):
        A, y = torch.load("data/plain.pt")[split]
        ok = []
        for x, t in zip(A[:600].float().split(200), y[:600].split(200)):
            x, boundary, present, _ = arrange(x, torch.Generator().manual_seed(0))
            _, _, _, graphs = targets(x, boundary, present)
            ok.append(torch.stack([exact_ranks(*graphs[0])[0] == t[:, 0], exact_ranks(*graphs[1])[0] == t[:, 2]], 1))
        print(split, "correct answers give H_0, H_2 on", torch.cat(ok).float().mean(0).tolist())


def size(tag):
    w, l = tag[1:].split("l")
    return int(w), int(l)


def assemble(a):
    """Load the trained boxes, teach the two small ones, wire everything into one network and test it."""
    data = torch.load(LONG)
    d = D16()
    d.load_state_dict(torch.load(weights("d16")))
    links, graph = GraphNet(2, 1, *size(a.links)), GraphNet(3, 2, *size(a.graph))
    links.load_state_dict(torch.load(weights(f"links_{a.links}")))
    graph.load_state_dict(torch.load(weights(f"graph_{a.graph}")))
    for m in (d, links, graph):
        m.eval()

    gen = torch.Generator().manual_seed(5)
    cache = []                                          # "label points": taught from D's answers on correct lower links
    with torch.no_grad():
        for c in torch.arange(0, 8000, 250):
            i = torch.randperm(len(data["y"]), generator=gen)[:250]
            A, boundary, present, _ = arrange(surfaces(data, i), gen)
            b, v = present.nonzero(as_tuple=True)
            said = torch.zeros(*present.shape, B0 + B1)
            said[b, v] = answers(d, *point_answers(A, b, v))
            mn, sd, mx, _ = targets(A, boundary, present)
            y = data["y"][i]
            cache.append((said, present, torch.stack([mn, sd, mx], -1), (y[:, 0] - y[:, 1] + y[:, 2]).float()))
    label = Label()
    opt, sched = schedule(label, 1e-2, 6000)
    for _ in range(6000):
        said, present, kinds, chi = cache[int(torch.randint(len(cache), ()))]
        k, c = label(said, present)
        loss = (F.binary_cross_entropy_with_logits(k, kinds, reduction="none").mean(-1) * present).sum() / present.sum() \
            + F.mse_loss(c, chi)
        step_on(label, opt, sched, loss)

    net = Single(links, d, label, graph)
    m = 30000                                           # "compute H_1": linear, fitted by least squares
    b0, b2 = torch.randint(0, B0, (m,)), torch.randint(0, B0, (m,))
    chi = torch.randint(-80, 40, (m,))
    x = torch.cat([F.one_hot(b0, B0), F.one_hot(b2, B0), chi[:, None], torch.ones(m, 1)], 1).double()
    sol = torch.linalg.lstsq(x, (b0 + b2 - chi)[:, None].double(), driver="gelsd").solution.float()
    with torch.no_grad():
        net.h1.weight.copy_(sol[:-1].T)
        net.h1.bias.copy_(sol[-1])
    net.eval()
    name = f"single_{a.links}_{a.graph}"
    torch.save(net.state_dict(), weights(name))
    res = {"parameters": sum(p.numel() for p in net.parameters()),
           "by_box": {n: sum(p.numel() for p in m.parameters()) for n, m in net.named_children()}}
    for split in ("test", "large"):
        A, y = torch.load("data/plain.pt")[split]
        gen, ok = torch.Generator().manual_seed(1), []
        with torch.no_grad():
            for x, t in zip(A.split(100), y.split(100)):
                q0, q1, q2 = net(x.float(), gen)
                ok.append(torch.stack([q0.argmax(-1), q1.round().long(), q2.argmax(-1)], 1) == t)
        ok = torch.cat(ok)
        res[split] = {"n": len(ok), "H0_H1_H2": [round(v, 4) for v in ok.float().mean(0).tolist()],
                      "all": round(ok.all(1).float().mean().item(), 4)}
        print(split, res[split], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(res["parameters"], res["by_box"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "d16", "links", "graph", "assemble"])
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--links", default="w32l4")
    ap.add_argument("--graph", default="w48l6")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    {"check": check, "d16": train_d, "links": train_box, "graph": train_box, "assemble": assemble}[a.cmd](a)

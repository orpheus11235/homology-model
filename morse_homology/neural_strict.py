"""Strict version of "one network per box": each box is a general-purpose network and the arrows only pass data on.

    python neural_strict.py pilot      # can a general network learn the "build graph" box? (needs data/morse.pt)

No step of the algorithm is built into the network: it is a transformer over the surface's points, told which pairs share
an edge, followed by ten output slots. Exact code is used only to make the correct answers it is taught from.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS
from morse_model.morse_net import K, MAX_V, OMEGA, exact_ranks, unpack

N = MAX_V + 1


def targets(tris):
    """Exact answers for both "build graph" boxes: adjacency, min/saddle/max flags, and the two graphs in D's ten slots."""
    X = unpack(tris)
    B = len(X)
    nbr = X.amax(-1)
    below = torch.tril(torch.ones(N, N), -1)
    low, high = nbr * below, nbr * below.T
    real = nbr.amax(-1).bool()
    omega = real[:, OMEGA].clone()
    real[:, OMEGA] = False
    b, v = real.nonzero(as_tuple=True)
    part = low[b, v]
    link = X[b, v] * part[:, :, None] * part[:, None, :]
    order = part.sort(dim=-1, descending=True, stable=True).indices[:, :K]
    node = part.gather(1, order)
    adj = link.gather(1, order[..., None].expand(-1, -1, N)).gather(2, order[:, None].expand(-1, K, -1))
    b0, b1 = exact_ranks(node, adj)

    def spread(x):
        out = torch.zeros(B, N)
        out[b, v] = x.float()
        return out
    is_min, saddle, is_max = spread(b0 == 0), spread(b0 >= 2), spread(b1 >= 1)
    is_max[:, OMEGA] = omega.float()
    ids = torch.arange(N).expand(B, N)
    graphs = []
    for side, extremum, end in ((low, is_min, torch.where(low.amax(-1) > 0, low.argmax(-1), ids)),
                                (high, is_max, torch.where(high.amax(-1) > 0, N - 1 - high.flip(-1).argmax(-1), ids))):
        for _ in range(5):
            end = end.gather(1, end)
        reach = (side @ F.one_hot(end, N).float()).clamp(max=1)
        joined = ((reach * saddle[:, :, None]).transpose(1, 2) @ reach).clamp(max=1) * (1 - torch.eye(N))
        keep = extremum.clone()
        if len(graphs) == 1:                       # for H_2: leave out the whole piece that holds the boundary point
            seen = torch.zeros(B, N)
            seen[:, OMEGA] = omega.float()
            for _ in range(K):
                seen = torch.maximum(seen, (joined @ seen[:, :, None])[..., 0].clamp(max=1))
            keep = keep * (1 - seen)
        order = keep.sort(dim=-1, descending=True, stable=True).indices[:, :K]
        node = keep.gather(1, order)
        a = joined.gather(1, order[..., None].expand(-1, -1, N)).gather(2, order[:, None].expand(-1, K, -1))
        graphs.append((node, a * node[:, :, None] * node[:, None, :]))
    return nbr, is_min, saddle, is_max, graphs


class Block(nn.Module):
    def __init__(self, d, heads, cross=False):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True) if cross else None
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, bias=None, memory=None):
        y = self.n1(x)
        x = x + self.att(y, y, y, attn_mask=bias, need_weights=False)[0]
        if self.cross is not None:
            x = x + self.cross(self.n3(x), memory, memory, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class SetToGraph(nn.Module):
    """Points (with features) and edges in; a graph on at most ten nodes out. Nothing specific to any algorithm."""

    def __init__(self, features, d=64, layers=8, heads=4):
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(features + N, d)
        self.edge = nn.Parameter(torch.zeros(layers, heads))
        self.enc = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.query = nn.Parameter(torch.randn(K, d) * 0.5)
        self.dec = nn.ModuleList(Block(d, heads, cross=True) for _ in range(3))
        self.out = nn.LayerNorm(d)
        self.node = nn.Linear(d, 1)
        self.pair = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))

    def forward(self, feats, adj):
        B = len(feats)
        x = self.embed(torch.cat([torch.eye(N).expand(B, N, N), feats], -1))      # which point (their number is their height)
        a = adj + torch.eye(N)
        for l, blk in enumerate(self.enc):
            bias = (self.edge[l][None, :, None, None] * a[:, None] * 3).reshape(B * self.heads, N, N)
            x = blk(x, bias)
        q = self.query.expand(B, -1, -1)
        for blk in self.dec:
            q = blk(q, memory=x)
        q = self.out(q)
        qi, qj = q[:, :, None].expand(-1, -1, K, -1), q[:, None].expand(-1, K, -1, -1)
        return self.node(q)[..., 0], self.pair(torch.cat([qi + qj, qi * qj], -1))[..., 0]


def graph_inputs(nbr, is_min, saddle, is_max, down):
    """down: boolean per surface, True for the minima graph."""
    extremum = torch.where(down[:, None], is_min, is_max)
    flags = torch.stack([extremum, saddle, down[:, None].expand(-1, N).float(), nbr.amax(-1)], -1)
    return flags, nbr


UP = torch.triu(torch.ones(K, K), 1).bool()


def star(tris, v):
    """Input of "build lower links" for one point v per surface, and the correct output in D's ten slots."""
    X = unpack(tris)
    B = len(X)
    rows = torch.arange(B)
    nbr, edges = X.amax(-1), X[rows, v]                       # the surface's edges; the edges opposite v
    me = F.one_hot(v, N).float()
    part = nbr[rows, v] * (torch.arange(N)[None] < v[:, None])
    order = part.sort(dim=-1, descending=True, stable=True).indices[:, :K]
    node = part.gather(1, order)
    adj = edges.gather(1, order[..., None].expand(-1, -1, N)).gather(2, order[:, None].expand(-1, K, -1))
    feats = torch.stack([me, nbr[rows, v], nbr.amax(-1)], -1)
    return feats, edges, node, adj * node[:, :, None] * node[:, None, :]


def points(tris, gen=None):
    """One random point (not the boundary point) of each surface."""
    there = torch.zeros(len(tris), N)
    there.scatter_(1, tris.clamp_min(0).flatten(1), 1.0)
    there[:, OMEGA] = 0
    return torch.multinomial(there, 1, generator=gen)[:, 0]


def graph_loss(pn, pa, node, adj):
    both = (node[:, :, None] * node[:, None, :]).bool() & UP
    loss = F.binary_cross_entropy_with_logits(pn, node)
    return loss + F.binary_cross_entropy_with_logits(pa[both], adj[both]) if both.any() else loss


def links(a):
    """Pilot for "build lower links": the same general network, run once per point."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    d = torch.load("data/morse.pt")
    (tris, _), (tt, _) = d["train"], d["test"]
    test_tris = tt[:200]
    there = torch.zeros(len(test_tris), N).scatter_(1, test_tris.clamp_min(0).flatten(1), 1.0)
    there[:, OMEGA] = 0
    s, v = there.nonzero(as_tuple=True)                       # every point of 200 test surfaces
    tf, te, tn, ta = (torch.cat(x) for x in zip(*(star(test_tris[s[c]], v[c]) for c in torch.arange(len(s)).split(1000))))
    net = SetToGraph(3, d=a.width, layers=a.layers or 4)
    print("parameters", sum(p.numel() for p in net.parameters()), "| test points", len(s), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = torch.randint(len(tris), (a.batch,))
        feats, edges, node, adj = star(tris[i], points(tris[i]))
        loss = graph_loss(*net(feats, edges), node, adj)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.every == 0 or step == a.steps:
            with torch.no_grad():
                pn, pa = (torch.cat(x) for x in zip(*(net(tf[c], te[c]) for c in torch.arange(len(s)).split(500))))
            node_ = (pn > 0).float()
            adj_ = (pa > 0).float() * node_[:, :, None] * node_[:, None, :] * (1 - torch.eye(K))
            exact = (node_ == tn).all(1) & (adj_ == ta).flatten(1).all(1)
            same = (torch.stack(exact_ranks(node_, adj_)) == torch.stack(exact_ranks(tn, ta))).all(0)
            whole = torch.ones(len(test_tris)).scatter_reduce(0, s, same.float(), "amin")
            print(f"step {step} loss {loss.item():.4f} | points: graph exact {exact.float().mean().item():.4f}, "
                  f"same pieces and loops {same.float().mean().item():.4f} | surfaces with every point right {whole.mean().item():.3f} | {time.time() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), RUNS / f"neural_strict_links{a.tag}.pt")


def pilot(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    d = torch.load("data/morse.pt")
    sets = {}
    for split in ("train", "test"):
        tris, y = d[split]
        parts = [targets(t) for t in tris.split(2000)]
        nbr, mn, sd, mx = (torch.cat([p[i] for p in parts]) for i in range(4))
        g = [tuple(torch.cat([p[4][s][i] for p in parts]) for i in range(2)) for s in range(2)]
        sets[split] = (nbr, mn, sd, mx, g, y)
    for side, col in ((0, 0), (1, 2)):                      # the correct answers must give the known H_0 and H_2
        nbr, mn, sd, mx, g, y = sets["test"]
        b0, _ = exact_ranks(*g[side])
        print(f"check: exact graph {side} gives H_{col} right on {(b0 == y[:, col]).float().mean().item():.4f}", flush=True)
    net = SetToGraph(4, d=a.width, layers=a.layers or 8)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    nbr, mn, sd, mx, g, _ = sets["train"]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = torch.randint(len(nbr), (a.batch,))
        down = torch.rand(a.batch) < 0.5
        node = torch.where(down[:, None], g[0][0][i], g[1][0][i])
        adj = torch.where(down[:, None, None], g[0][1][i], g[1][1][i])
        pn, pa = net(*graph_inputs(nbr[i], mn[i], sd[i], mx[i], down))
        both = (node[:, :, None] * node[:, None, :]).bool() & UP
        loss = F.binary_cross_entropy_with_logits(pn, node)
        if both.any():
            loss = loss + F.binary_cross_entropy_with_logits(pa[both], adj[both])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.every == 0 or step == a.steps:
            with torch.no_grad():
                tn, tm, ts, tx, tg, y = sets["test"]
                line = []
                for side, col, name in ((0, 0, "min"), (1, 2, "max")):
                    n = 600
                    pn, pa = net(*graph_inputs(tn[:n], tm[:n], ts[:n], tx[:n], torch.full((n,), side == 0)))
                    node = (pn > 0).float()
                    adj = (pa > 0).float() * node[:, :, None] * node[:, None, :] * (1 - torch.eye(K))
                    exact = ((node == tg[side][0][:n]).all(1) & (adj == tg[side][1][:n]).flatten(1).all(1)).float().mean().item()
                    b0, _ = exact_ranks(node, adj)
                    line.append(f"{name}: graph exact {exact:.3f}, H_{col} right {(b0 == y[:n, col]).float().mean().item():.3f}")
            print(f"step {step} loss {loss.item():.4f} | {' | '.join(line)} | {time.time() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), RUNS / f"neural_strict_graph{a.tag}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "links"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--layers", type=int, default=0, help="encoder layers (default 8 for pilot, 4 for links)")
    ap.add_argument("--tag", default="", help="added to the name of the saved weights")
    a = ap.parse_args()
    (pilot if a.cmd == "pilot" else links)(a)

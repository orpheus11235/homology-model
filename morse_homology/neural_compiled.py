"""The smallest single network (neural_single.py) rewritten as transformer parts only (HYPOTHESES.md, 81-82).

    python neural_compiled.py heads     # retrain just the edge output of the two graph boxes, as an ordinary MLP
    python neural_compiled.py test      # build the transformer-parts version and compare

Tokens: one per ordered pair of vertices (v, u), sixteen output tokens per vertex and per graph box, and fixed "class"
tokens. After the input tokens are made, the only operations are attention (with fixed masks) and layers applied to one
token at a time. The glue between boxes is set by hand, not trained.

How attention is written here: tokens that may see each other sit along the second-to-last axis, so leading axes are the
fixed block-diagonal attention mask. Reserved parts of a token (its slot, its row of the adjacency matrix) never change.
"""
from __future__ import annotations

import argparse
import copy
import time

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import RUNS
from neural_single import (B0, B1, KD, LONG, SLOTS, D16, GraphNet, Label, Single, arrange, graph_batch, graph_scores,
                           links_batch, surfaces, weights, yes_no)

HEADS = RUNS / "neural_compiled_heads.pt"


class PairMLP(nn.Module):
    """Is there an edge between output tokens i and j? An ordinary MLP on the two tokens side by side, both orders."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, 4 * d), nn.GELU(), nn.Linear(4 * d, 1))

    def pairs(self, q):                                     # q: (B, 16, d)
        qi, qj = q[..., :, None, :].expand(*q.shape[:-1], q.shape[-2], -1), q[..., None, :, :].expand(*q.shape[:-2], q.shape[-2], -1, -1)
        return (self.net(torch.cat([qi, qj], -1)) + self.net(torch.cat([qj, qi], -1)))[..., 0] / 2


def body(net, flags, edges, present, slot):
    """GraphNet up to its output tokens."""
    B, n = present.shape
    x = net.embed(torch.cat([F.one_hot(slot, SLOTS).float(), flags], -1))
    kinds = torch.stack([*edges, torch.eye(n).expand(B, n, n)], 1)
    hide = torch.where(present > 0, 0.0, -1e9)[:, None, None, :]
    for l, blk in enumerate(net.enc):
        x = blk(x, torch.einsum("hc,bcij->bhij", net.edge[l], kinds) * 3 + hide)
    q = net.query.expand(B, -1, -1)
    for blk in net.dec:
        q = blk(q, x, None, present == 0)
    return net.out(q)


def smallest():
    net = Single(GraphNet(2, 1, 32, 4), D16(), Label(), GraphNet(3, 2, 48, 6))
    net.load_state_dict(torch.load(weights("single_w32l4_w48l6")))
    return net.eval()


def train_heads(a):
    net, data = smallest(), torch.load(LONG)
    val = torch.load("data/plain.pt")["val"][0][:600].float()
    out = {}
    for name, box, make in (("links", net.links, links_batch),
                            ("graph", net.graph, lambda A, g=None: graph_batch(A, torch.rand(len(A), generator=g) < 0.5, g))):
        for p in box.parameters():
            p.requires_grad_(False)
        head = PairMLP(box.query.shape[1])
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.steps, pct_start=0.1)
        test = make(val, torch.Generator().manual_seed(123))
        t0 = time.time()
        for step in range(1, a.steps + 1):
            lo = torch.randint(len(data["y"]) - 512, ()).item()
            inp, node, adj = make(surfaces(data, lo + torch.randperm(512)[:128]))
            with torch.no_grad():
                q = body(box, *inp)
            pa = head.pairs(q)
            both = (node[:, :, None] * node[:, None, :]).bool() & torch.triu(torch.ones(KD, KD), 1).bool()
            loss = F.binary_cross_entropy_with_logits(pa[both], adj[both])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % (a.steps // 5) == 0:
                with torch.no_grad():
                    q = body(box, *test[0])
                    exact, pieces = graph_scores(box.node(q)[..., 0], head.pairs(q), test[1], test[2])
                    old = graph_scores(*box(*test[0]), test[1], test[2])
                print(f"{name} step {step} | graph exact {exact:.4f} pieces {pieces:.4f} (old head {old[0]:.4f} {old[1]:.4f}) "
                      f"{time.time() - t0:.0f}s", flush=True)
        out[name] = head.state_dict()
        torch.save(out, HEADS)


# ------------------------------------------------------------ the three tools: attention, per-token layers, hand-set steps

SHARP = 1e4


def attend(q, k, v, bias=None):
    """softmax(q . k + bias) v"""
    s = q @ k.transpose(-1, -2)
    if bias is not None:
        s = s + bias
    return s.softmax(-1) @ v


def softmax_by_attention(logits):
    """Attention over one fixed token per class: key and value are that class's unit vector."""
    e = torch.eye(logits.shape[-1])
    return attend(logits, e, e)


def step(x):
    """1 if x > 0, else 0: a two-unit ReLU layer (exact unless 0 < x < 1e-4)."""
    return F.relu(SHARP * x) - F.relu(SHARP * x - 1)


def both(a, b):
    return F.relu(a + b - 1)


def gate(x, bit, big=1e4):
    """x if bit = 1, else 0, for bit in {0, 1}: a ReLU layer."""
    return F.relu(x - big * (1 - bit)) - F.relu(-x - big * (1 - bit))


def mean_of(values):
    """Attention with equal scores: the mean over the tokens in reach."""
    zero = torch.zeros(*values.shape[:-2], 1, 1)
    return attend(zero, torch.zeros(*values.shape[:-1], 1), values)[..., 0, :]


class Compiled(nn.Module):
    def __init__(self, net, heads):
        super().__init__()
        self.net = net
        self.pair_links, self.pair_graph = PairMLP(net.links.query.shape[1]), PairMLP(net.graph.query.shape[1])
        self.pair_links.load_state_dict(heads["links"])
        self.pair_graph.load_state_dict(heads["graph"])

    def graph_box(self, box, flags, rows, slot_onehot, present):
        """Tokens carry: flags, their adjacency rows (one per kind of edge) and their slot. Leading axes = attention mask."""
        x = box.embed(torch.cat([slot_onehot, flags], -1))
        lead, n = x.shape[:-2], x.shape[-2]
        hide = -1e9 * (1 - present)[..., None, None, :]                        # carried in the keys
        for l, blk in enumerate(box.enc):
            w = box.edge[l]                                                    # per head, per kind of edge
            q_extra = torch.stack([sum(3 * w[h, c] * r for c, r in enumerate([*rows, slot_onehot])) for h in range(box.heads)], -3)
            bias = q_extra @ slot_onehot[..., None, :, :].transpose(-1, -2) + hide     # extra query . key dimensions
            y = x.reshape(-1, n, x.shape[-1])
            x = blk(y, bias.reshape(-1, box.heads, n, n)).reshape(x.shape)
        x = x.reshape(-1, n, x.shape[-1])
        absent = present.reshape(-1, n) == 0
        q = box.query.expand(len(x), -1, -1)
        for blk in box.dec:
            q = blk(q, x, None, absent)
        return box.out(q).reshape(*lead, KD, -1)

    def graph_tokens(self, q, node_head, pair_head):
        """Sixteen output tokens -> each token now holds (is it a node, its row of yes/no edges)."""
        ident = torch.eye(KD).expand(*q.shape[:-2], KD, KD)                    # each output token knows its number
        others = torch.stack([attend(SHARP * torch.eye(KD)[j].expand(*q.shape[:-1], KD), ident, q) for j in range(KD)], -2)
        mine = q[..., :, None, :].expand(others.shape)                          # head j fetched token j
        logit = (pair_head.net(torch.cat([mine, others], -1)) + pair_head.net(torch.cat([others, mine], -1)))[..., 0] / 2
        node = step(node_head(q))[..., 0]
        theirs = mean_of(torch.diag_embed(node)) * KD                           # every token learns which tokens are nodes
        theirs = theirs[..., None, :].expand(logit.shape)
        row = both(both(step(logit), theirs), node[..., None].expand_as(logit))
        row = both(row, 1 - ident)
        return node, row

    def d_box(self, node, row):
        d = self.net.d
        ident = torch.eye(KD).expand(row.shape)
        x = d.embed(torch.cat([both(ident, node[..., None].expand_as(row)), row], -1))
        lead = x.shape[:-2]
        x = x.reshape(-1, KD, x.shape[-1])
        bias = torch.log(node.reshape(-1, KD).clamp_min(1e-6))[:, None, None, :]        # carried in the keys
        for blk in d.blocks:
            x = blk(x, bias)
        x = x.reshape(*lead, KD, x.shape[-1])
        pooled = mean_of(gate(d.norm(x), node[..., None])) * KD / 4
        l0, l1 = d.head(pooled).split([B0, B1], -1)
        return torch.cat([softmax_by_attention(l0), softmax_by_attention(l1)], -1)

    def forward(self, A, gen=None):
        A, boundary, present, slot = arrange(A, gen)                        # input tokens (random slots), nothing else
        B, n = present.shape
        net = self.net
        at = F.one_hot(slot, SLOTS).float()                                 # slot of each vertex
        rows = A @ at                                                       # adjacency row written by slot, as in the input
        marked = boundary @ at
        # ---- pair tokens (v, u): everything here is part of the input token
        u_at = at[:, None].expand(B, n, n, SLOTS)
        u_row = rows[:, None].expand(B, n, n, SLOTS)
        there = present[:, None, :] * present[:, :, None]
        flags = torch.stack([torch.eye(n).expand(B, n, n), A], -1)          # u = v?  u next to v?
        q = self.graph_box(net.links, flags, [u_row], u_at, there + (1 - present[:, :, None]))   # box: links
        node, row = self.graph_tokens(q, net.links.node, self.pair_links)
        said = self.d_box(node, row) * present[..., None]                   # box: D, on the same output tokens
        # ---- label points: a layer on the token (v, v)
        label = net.label
        h = label.body(torch.cat([said, present[..., None]], -1))
        kind = both(step(label.kind(h)), present[..., None].expand(B, n, 3))
        chi = mean_of(gate(label.share(h), present[..., None])) * n
        # ---- the two graph boxes on the vertex tokens, then D
        ends = []
        for c, down in ((0, 1.0), (2, 0.0)):
            flags = torch.stack([kind[..., c], kind[..., 1], torch.full((B, n), down)], -1)
            q = self.graph_box(net.graph, flags, [rows, marked], at, present)
            node, row = self.graph_tokens(q, net.graph.node, self.pair_graph)
            ends.append(self.d_box(node, row)[..., :B0])
        h1 = net.h1(torch.cat([ends[0], ends[1], chi], -1))[:, 0]
        return ends[0], h1, ends[1]


@torch.no_grad()
def test(a):
    heads = torch.load(HEADS)
    old = smallest()
    new = Compiled(smallest(), heads).eval()
    swapped = smallest()                                      # the old code with only the new edge output
    for box, name in ((swapped.links, "links"), (swapped.graph, "graph")):
        mlp = PairMLP(box.query.shape[1])
        mlp.load_state_dict(heads[name])

        def forward(flags, edges, present, slot, box=box, mlp=mlp):
            q = body(box, flags, edges, present, slot)
            return box.node(q)[..., 0], mlp.pairs(q)
        box.forward = forward
    for split in ("test", "large"):
        A, y = torch.load("data/plain.pt")[split]
        if a.limit:
            A, y = A[:a.limit], y[:a.limit]
        said = {}
        for name, net in (("before", old), ("new edge output, old code", swapped), ("transformer parts", new)):
            gen, out, t0 = torch.Generator().manual_seed(1), [], time.time()
            for x in A.split(20):
                q0, q1, q2 = net(x.float(), gen)
                out.append(torch.stack([q0.argmax(-1), q1.round().long(), q2.argmax(-1)], 1))
            said[name] = torch.cat(out)
            print(f"{split} {name}: all three right {(said[name] == y).all(1).float().mean().item():.4f}  {time.time() - t0:.0f}s", flush=True)
        same = (said["transformer parts"] == said["new edge output, old code"]).all(1).float().mean().item()
        print(f"{split}: transformer parts and old code give the same answer on {same:.4f} of {len(y)} surfaces", flush=True)
    unused = sum(p.numel() for box in (new.net.links, new.net.graph) for p in box.pair.parameters())    # the replaced outputs
    print("trained weights", sum(p.numel() for p in new.parameters()) - unused, "(each counted once)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["heads", "test"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    (train_heads if a.cmd == "heads" else test)(a)

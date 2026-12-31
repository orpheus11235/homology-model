"""Homology of a surface, computed by copies of one small graph module.

GraphRank (the module "G"):  graph on <= K nodes -> logits for b_0 and b_1.
MorseNet: three uses of G joined by fixed (not learned) routing.

  detect    G on the lower link of every vertex.  b_0 = 0: minimum,
            b_0 >= 2: saddle, b_1 >= 1: maximum, otherwise not critical.
  route     follow steepest paths down to minima / up to maxima (fixed).
  assemble  G on the graph (minima, saddles) -> b_0 of the surface,
            G on the graph (maxima, saddles) -> b_2,
            b_1 = b_0 + b_2 - chi, with chi = sum_v (1 - b_0 + b_1)(lower link).

Vertices are numbered by height, so "lower" just means "smaller index".
A surface with boundary gets one extra vertex OMEGA (the last index, so the
highest) coned over the boundary; then b_2 = #components of the maxima graph - 1.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

K = 10                       # most nodes G can take
N_B0 = K + 1                 # b_0 in 0..10
N_B1 = K * (K - 1) // 2 - K + 2   # b_1 in 0..36
MAX_V = 30                   # most surface vertices
OMEGA = MAX_V


def exact_ranks(node, adj):
    """b_0, b_1 of graphs; node (..., K) and adj (..., K, K) are 0/1."""
    k = node.shape[-1]
    n = node.bool()
    a = adj.bool() & n[..., None] & n[..., None, :]
    r = (a | (torch.eye(k, dtype=torch.bool) & n[..., None])).float()
    for _ in range(4):       # paths of length up to 16 >= K - 1
        r = ((r @ r) > 0).float()
    first = r.argmax(-1) == torch.arange(k)     # node is the lowest one in its component
    b0 = (first & n).sum(-1)
    return b0, a.sum((-1, -2)) // 2 - n.sum(-1) + b0


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, bias):
        b, k, d = x.shape
        q, key, v = self.qkv(self.n1(x)).view(b, k, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, key, v, attn_mask=bias)
        x = x + self.out(y.transpose(1, 2).reshape(b, k, d))
        return x + self.ff(self.n2(x))


class GraphRank(nn.Module):
    """One token per node: its own slot and its adjacency row. Node presence and
    edges may be fractional, so gradients can flow in through the input."""

    def __init__(self, d=64, layers=3, heads=4):
        super().__init__()
        self.embed = nn.Linear(2 * K, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, N_B0 + N_B1))

    def forward(self, node, adj):
        x = self.embed(torch.cat([torch.diag_embed(node), adj * node[..., None]], -1))
        bias = torch.log(node.clamp_min(1e-6))[:, None, None, :]   # absent nodes are not attended to
        for blk in self.blocks:
            x = blk(x, bias)
        pooled = (self.norm(x) * node[..., None]).sum(1) / 4
        return self.head(pooled).split([N_B0, N_B1], -1)


class ExactG(nn.Module):
    """Drop-in replacement for GraphRank that is always right (tests the wiring)."""

    def forward(self, node, adj):
        b0, b1 = exact_ranks(node > 0.5, adj > 0.5)
        return 50.0 * F.one_hot(b0, N_B0), 50.0 * F.one_hot(b1, N_B1)


def _pack(score, adj):
    """Move the K best-scoring nodes of each graph into slots 0, 1, ... (ties in height order).

    G was trained with its nodes in the first slots, so present nodes must come first;
    leaving gaps makes a perfectly good G fail."""
    idx = score.sort(dim=-1, descending=True, stable=True).indices[..., :K]
    node = score.gather(-1, idx)
    n = adj.shape[-1]
    adj = adj.gather(-2, idx[..., None].expand(*idx.shape, n))
    return node, adj.gather(-1, idx[..., None, :].expand(*idx.shape, K))


def unpack(tris):
    """(B, F, 3) triangle lists -> (B, N, N, N) triangle indicator."""
    B, N = tris.shape[0], MAX_V + 1
    X = torch.zeros(B, N, N, N)
    b, f = (tris[..., 0] >= 0).nonzero(as_tuple=True)
    t = tris[b, f]
    for i, j, k in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        X[b, t[:, i], t[:, j], t[:, k]] = 1
    return X


def distance_order(A):
    """Fixed Morse function on a graph: steps from vertex 0, ties broken by label.

    Vertices that vertex 0 cannot reach come last, in label order. (Giving each piece its own
    root would mean finding the pieces first, which is H_0: that would give away the answer.)"""
    B, N = A.shape[:2]
    dist = torch.full((B, N), float(N))
    dist[:, 0] = 0
    for _ in range(N):
        new = torch.minimum(dist, (dist[:, None, :] + 1 + 1e6 * (A == 0)).amin(-1))
        if torch.equal(new, dist):
            break
        dist = new
    return (dist * N + torch.arange(N)).argsort(-1)


class MorseNet(nn.Module):
    def __init__(self, detect, min_g, max_g):
        super().__init__()
        self.detect, self.min_g, self.max_g = detect, min_g, max_g

    def forward(self, tris, hard=False):
        """tris: (B, F, 3) vertex indices, padded with -1. hard: round the detector's
        answers to yes/no instead of passing probabilities on."""
        return self.sweep(unpack(tris), hard)

    def sweep(self, X, hard=False):
        """X[b, v, x, y] = 1 iff {v, x, y} is a triangle. The last index is OMEGA (may be absent)."""
        B, N = X.shape[:2]
        OMEGA = N - 1
        nbr = X.amax(-1)
        exists = nbr.amax(-1)
        below = torch.tril(torch.ones(N, N), -1)
        low, high = nbr * below, nbr * below.T
        real = exists.bool().clone()
        real[:, OMEGA] = False
        omega = exists[:, OMEGA]

        # --- detect: G on every lower link
        node, adj = _pack(low[real], (X * below[:, :, None] * below[:, None, :])[real])
        l0, l1 = self.detect(node, adj)
        p0, p1 = l0.softmax(-1), l1.softmax(-1)
        if hard:
            p0 = F.one_hot(p0.argmax(-1), N_B0).float()
            p1 = F.one_hot(p1.argmax(-1), N_B1).float()
        spread = lambda v: torch.zeros(B, N).masked_scatter(real, v)
        is_max = 1 - p1[:, 0]
        is_min = spread(p0[:, 0])
        saddle = spread(p0[:, 2:].sum(-1))
        is_max = spread(is_max) + F.one_hot(torch.tensor(OMEGA), N) * omega[:, None]
        chi = spread(1 - p0 @ torch.arange(N_B0).float() + p1 @ torch.arange(N_B1).float()).sum(-1)

        # --- route: steepest paths by pointer jumping (fixed)
        ids = torch.arange(N).expand(B, N)
        down = torch.where(low.amax(-1) > 0, low.argmax(-1), ids)            # lowest neighbour
        up = torch.where(high.amax(-1) > 0, N - 1 - high.flip(-1).argmax(-1), ids)
        for _ in range(5):
            down, up = down.gather(1, down), up.gather(1, up)

        def saddle_graph(side, end):
            """Join all the endpoints reached from the same saddle."""
            reach = (side @ F.one_hot(end, N).float()).clamp(max=1)          # (B, saddle, endpoint)
            keep = torch.log1p(-saddle.clamp(max=1 - 1e-6))
            joined = 1 - torch.exp(torch.einsum("bsi,bsj,bs->bij", reach, reach, keep))
            return joined * (1 - torch.eye(N))

        # --- assemble: G on the two saddle graphs
        min0, _ = self.min_g(*_pack(is_min, saddle_graph(low, down)))
        max0, _ = self.max_g(*_pack(is_max, saddle_graph(high, up)))
        # With a boundary, b_2 is one less than the number of components: shift the logits.
        shifted = torch.cat([max0[:, 1:], torch.full((B, 1), -30.0)], -1)
        b2 = torch.where(omega[:, None] > 0, shifted, max0)
        if hard:
            b1 = min0.argmax(-1) + b2.argmax(-1) - chi
        else:
            r = torch.arange(N_B0).float()
            b1 = min0.softmax(-1) @ r + b2.softmax(-1) @ r - chi
        return {"b0": min0, "b2": b2, "b1": b1, "detect": (l0, l1), "links": (node, adj), "chi": chi}


class GraphMorseNet(MorseNet):
    """Same three copies of G. Input: a plain adjacency matrix (B, N, N), every K3 filled in.
    The surface must be closed: each vertex's neighbours form a single ring."""

    def forward(self, A, hard=False, order=distance_order):
        idx = order(A)
        n = A.shape[-1]
        A = A.gather(1, idx[..., None].expand(-1, -1, n)).gather(2, idx[:, None].expand(-1, n, -1))
        A = nn.functional.pad(A, (0, 1, 0, 1))        # room for the unused OMEGA
        return self.sweep(A[:, :, :, None] * A[:, :, None, :] * A[:, None, :, :], hard)


def predict(out):
    return torch.stack([out["b0"].argmax(-1), out["b1"].round().long(), out["b2"].argmax(-1)], -1)

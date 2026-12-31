"""Training data for morse_net: random small graphs, and random surfaces with a height order."""

from __future__ import annotations

import random
from collections import Counter
from itertools import combinations

import torch

from homology_model.complexes import reduced_betti_z2
from homology_model.generators import disjoint_union, puncture, sphere, surface
from .morse_net import K, MAX_V, OMEGA

# ---------------------------------------------------------------- graphs


def random_graphs(count: int, gen: torch.Generator):
    """node (count, K), adj (count, K, K): a mixture of four families, randomly relabeled."""
    rand = lambda *s: torch.rand(*s, generator=gen)
    n = torch.randint(0, K + 1, (count,), generator=gen)
    kind = torch.randint(0, 4, (count,), generator=gen)
    idx = torch.arange(K)
    lower = idx[:, None] > idx[None, :]
    # 0: sparse random graph with mean degree 0..4
    p = rand(count, 1, 1) * 4 / n.clamp(min=1)[:, None, None]
    a = (rand(count, K, K) < p) & lower
    # 1: random forest, or 2: union of paths, plus 0-2 extra edges
    keep = rand(count, K) < 0.4 + 0.65 * rand(count, 1)
    parent = (rand(count, K) * idx).long()
    parent = torch.where((kind == 2)[:, None], (idx - 1).clamp(min=0), parent)
    f = torch.zeros(count, K, K, dtype=torch.bool)
    f.scatter_(2, parent[..., None], keep[..., None])
    extra = torch.randint(0, 3, (count,), generator=gen)
    noise = (rand(count, K, K) + 9 * ~(lower & (idx[:, None] < n[:, None, None]) & ~f)).flatten(1)
    rank = noise.argsort(-1).argsort(-1).view(count, K, K)
    f |= (rank < extra[:, None, None]) & (noise.view(count, K, K) < 1)
    # paths: half the time close up the last path-end with the first node, giving cycles
    close = (kind == 2) & (rand(count) < 0.5) & (n >= 3)
    f[close, n[close] - 1, 0] = True
    # 3: dense clusters
    c = (rand(count, K) * (1 + 5 * rand(count, 1))).long()
    d = (c[:, :, None] == c[:, None, :]) & (rand(count, K, K) < 0.3 + 0.7 * rand(count, 1, 1)) & lower
    k = kind[:, None, None]
    a = torch.where(k == 0, a, torch.where(k == 3, d, f & lower))
    present = idx < n[:, None]
    a = a & present[:, :, None] & present[:, None, :]
    a = a | a.transpose(1, 2)
    perm = (rand(count, K) + 9 * ~present).argsort(-1)      # shuffles the present slots only
    a = a.gather(1, perm[..., None].expand(-1, -1, K)).gather(2, perm[:, None].expand(-1, K, -1))
    return present.float(), a.float()


def held_out(node, adj):
    """A fixed 1/16 of labelled graphs (those with >= 5 nodes) that training never sees."""
    i, j = torch.triu_indices(K, K, 1)
    code = (adj[:, i, j].long() << torch.arange(len(i))).sum(-1)
    code = (code * 1000003 + node.sum(-1).long()) * 2654435761
    return (((code >> 20) & 15) == 0) & (node.sum(-1) >= 5)


# -------------------------------------------------------------- surfaces


MIN_SIZE = {"sphere": 4, "torus": 7, "rp2": 6}


def random_surface(rng: random.Random, max_pieces=3):
    """1-3 components (sphere, torus or RP^2), 40% of them punctured, 14-24 vertices in all.

    The total size is drawn first and then shared out, so the vertex count does not
    give away the number of components. With max_pieces > 3 the number of pieces is drawn first and kept,
    so that many pieces are not rejected for being too large."""
    fixed = rng.randint(1, max_pieces) if max_pieces > 3 else None
    while True:
        kinds = [rng.choice(list(MIN_SIZE)) for _ in range(fixed or rng.randint(1, 3))]
        spare = rng.randint(14, 24) - sum(MIN_SIZE[k] for k in kinds)
        if spare >= 0:
            break
    cuts = sorted(rng.randint(0, spare) for _ in kinds[1:])
    pieces = []
    for k, lo, hi in zip(kinds, [0] + cuts, cuts + [spare]):
        n = MIN_SIZE[k] + hi - lo
        t = sphere(n, rng) if k == "sphere" else surface(k, n, rng)
        if rng.random() < 0.4:
            t = [s for s in puncture(t, rng) if len(s) == 3]
        pieces.append(t)
    cx = pieces[0]
    for t in pieces[1:]:
        cx = disjoint_union(cx, t)
    return cx


def encode(tris, order):
    """Number vertices by height and cone off the boundary with OMEGA."""
    pos = {v: i for i, v in enumerate(order)}
    out = [tuple(sorted(pos[v] for v in t)) for t in tris]
    edges = Counter(e for t in out for e in combinations(t, 2))
    return sorted(out) + [e + (OMEGA,) for e, c in edges.items() if c == 1]


def surface_examples(args):
    """(count, seed[, max_pieces]) -> list of (triangles, (b0, b1, b2), counts). Labels by exact linear algebra."""
    count, seed, *more = args
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        cx = random_surface(rng, *more)
        order = sorted({v for t in cx for v in t})
        rng.shuffle(order)
        b = reduced_betti_z2(cx)
        enc = encode(cx, order)
        n_edges = len({e for t in cx for e in combinations(sorted(t), 2)})
        # too many minima, maxima or lower neighbours for G's K slots: skip
        nb = {v: set() for v in range(MAX_V + 1)}
        for t in enc:
            for v in t:
                nb[v] |= set(t)
        if sum(bool(s) and min(s) == v for v, s in nb.items()) > K or \
           sum(bool(s) and max(s) == v for v, s in nb.items()) > K or \
           any(sum(x < v for x in s) > K for v, s in nb.items() if v != OMEGA):
            continue
        out.append((enc, (b[0] + 1, b[1], b[2]), (len(order), n_edges, len(cx), len(enc) - len(cx))))
    return out


def to_tensors(examples):
    width = max(len(e[0]) for e in examples)
    tris = torch.full((len(examples), width, 3), -1)
    for i, (t, _, _) in enumerate(examples):
        tris[i, :len(t)] = torch.tensor(t)
    return tris, torch.tensor([e[1] for e in examples])

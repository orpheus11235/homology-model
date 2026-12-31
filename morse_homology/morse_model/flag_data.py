"""Graphs whose filled-in triangles form closed surfaces.

Such a graph is "locally cyclic": every vertex's neighbours form one ring (of length >= 4).
Small ones are found by shrinking a barycentric subdivision; random ones are grown from those by
edge subdivision (never creates an unwanted K3) and by edge flips that are checked."""

from __future__ import annotations

import random
from itertools import combinations

import torch

from homology_model.complexes import closure, reduced_betti_z2
from homology_model.generators import RP2_6, TETRA_BOUNDARY, TORUS_7
from .morse_net import K, distance_order

BASE = {"sphere": TETRA_BOUNDARY, "torus": TORUS_7, "rp2": RP2_6}


def is_ring(adj, nodes):
    nodes = set(nodes)
    if len(nodes) < 4 or any(len(adj[v] & nodes) != 2 for v in nodes):
        return False
    start = v = next(iter(nodes))
    prev, steps = None, 0
    while True:
        nxt = next(x for x in adj[v] & nodes if x != prev)
        prev, v, steps = v, nxt, steps + 1
        if v == start:
            return steps == len(nodes)


def barycentric(tris):
    faces = [f for fs in closure(tris).values() for f in fs]
    adj = {i: set() for i in range(len(faces))}
    for i, j in combinations(range(len(faces)), 2):
        a, b = set(faces[i]), set(faces[j])
        if a < b or b < a:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def shrink(adj, rng):
    """Contract edges at random while the graph stays locally cyclic."""
    while True:
        edges = [(a, b) for a in adj for b in adj[a] if a < b]
        rng.shuffle(edges)
        for a, b in edges:
            new = {v: set(s) for v, s in adj.items() if v != b}
            new[a] = (adj[a] | adj[b]) - {a, b}
            for x in adj[b] - {a}:
                new[x].discard(b)
                new[x].add(a)
            if is_ring(new, new[a]) and all(is_ring(new, new[x]) for x in new[a]):
                adj = new
                break
        else:
            names = {v: i for i, v in enumerate(adj)}
            return {names[v]: {names[x] for x in s} for v, s in adj.items()}


def grow(adj, n, rng):
    adj = {v: set(s) for v, s in adj.items()}
    pick = lambda: (lambda a: (a, rng.choice(sorted(adj[a]))))(rng.randrange(len(adj)))

    def cut(a, b):
        adj[a].discard(b)
        adj[b].discard(a)

    while len(adj) < n:
        a, b = pick()
        around = (adj[a] & adj[b]) | {a, b}
        cut(a, b)
        v = len(adj)
        adj[v] = around
        for x in around:
            adj[x].add(v)
    for _ in range(4 * n):
        a, b = pick()
        c, d = adj[a] & adj[b]
        if len(adj[a]) > 4 and len(adj[b]) > 4 and d not in adj[c] and adj[c] & adj[d] == {a, b}:
            cut(a, b)
            adj[c].add(d)
            adj[d].add(c)
    return adj


def puncture(adj, rng, holes):
    """Remove up to `holes` vertices (no two within two steps). Each leaves one boundary circle."""
    chosen = []
    for v in rng.sample(sorted(adj), len(adj)):
        near = adj[v] | {y for x in adj[v] for y in adj[x]}
        if len(chosen) < holes and not near & set(chosen):
            chosen.append(v)
    names = {v: i for i, v in enumerate(x for x in adj if x not in chosen)}
    return {names[v]: {names[x] for x in s if x in names} for v, s in adj.items() if v in names}


def triangles(A):
    n = len(A)
    nb = [{j for j in range(n) if A[i][j]} for i in range(n)]
    return [(a, b, c) for a in range(n) for b in nb[a] if b > a for c in nb[a] & nb[b] if c > b]


def fits(A, order):
    """At most K lower neighbours per vertex, K minima and K maxima (G's input size)."""
    pos = torch.empty_like(order).scatter_(0, order, torch.arange(len(order)))
    low = (A > 0) & (pos[None, :] < pos[:, None])
    deg, below = (A > 0).sum(1), low.sum(1)
    real = deg > 0
    return bool(below.max() <= K and (real & (below == 0)).sum() <= K and (real & (below == deg)).sum() <= K)


def examples(args):
    """(count, seed, smallest, largest total size[, boundary]) -> [(edges, n, betti)], number rejected.
    boundary: puncture half of the pieces, once or twice."""
    count, seed, lo, hi, *boundary = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    bases = {k: [shrink(barycentric(t), rng) for _ in range(4)] for k, t in BASE.items()}
    out, rejected = [], 0
    while len(out) < count:
        parts = [rng.choice(bases[rng.choice(list(BASE))]) for _ in range(rng.randint(1, 3))]
        spare = rng.randint(lo, hi) - sum(map(len, parts))
        if spare < 0:
            continue
        cuts = [0] + sorted(rng.randint(0, spare) for _ in parts[1:]) + [spare]
        edges, n = [], 0
        for p, a, b in zip(parts, cuts, cuts[1:]):
            g = grow(p, len(p) + b - a, rng)
            if boundary and boundary[0] and rng.random() < 0.5:
                g = puncture(g, rng, rng.choice([1, 2]))
            edges += [(n + x, n + y) for x in g for y in g[x] if x < y]
            n += len(g)
        perm = rng.sample(range(n), n)
        edges = sorted(tuple(sorted((perm[a], perm[b]))) for a, b in edges)
        A = to_adj([(edges, n, None)], n)
        if not fits(A[0], distance_order(A)[0]):
            rejected += 1
            continue
        b = reduced_betti_z2(triangles(A[0].int().tolist()))
        out.append((edges, n, (b[0] + 1, b[1], b[2])))
    return out, rejected


def to_adj(ex, n):
    A = torch.zeros(len(ex), n, n)
    for i, (edges, _, _) in enumerate(ex):
        e = torch.tensor(edges)
        A[i, e[:, 0], e[:, 1]] = A[i, e[:, 1], e[:, 0]] = 1
    return A

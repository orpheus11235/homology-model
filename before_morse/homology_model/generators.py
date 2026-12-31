"""Random simplicial complexes for training data.

The obvious random models have shortcuts: for random clique complexes the
homology concentrates in one degree set by the edge density (Kahle), and the
f-vector / Euler characteristic often pins down the answer. So we sample from
a *mixture* of families chosen so that complexes of the same size can have
different answers (spheres vs. disks vs. punctured surfaces vs. cones vs.
suspensions vs. random junk), and `dataset.py` then rebalances labels within
each f-vector bucket.

Every generator returns a list of simplices on vertices 0..k-1; `sample`
relabels them by a random injection into range(n_vertices).
"""

from __future__ import annotations

import random
from itertools import combinations
from typing import Callable

from .complexes import Simplex, closure, maximal_simplices

Complex = list[Simplex]

# ---------------------------------------------------------------- utilities


def relabel(cx: Complex, n_vertices: int, rng: random.Random) -> Complex:
    verts = sorted({v for s in cx for v in s})
    if len(verts) > n_vertices:
        raise ValueError("too many vertices")
    new = rng.sample(range(n_vertices), len(verts))
    m = dict(zip(verts, new))
    return [tuple(sorted(m[v] for v in s)) for s in cx]


def n_verts(cx: Complex) -> int:
    return len({v for s in cx for v in s})


def shift(cx: Complex, k: int) -> Complex:
    return [tuple(v + k for v in s) for s in cx]


def disjoint_union(a: Complex, b: Complex) -> Complex:
    return a + shift(b, max(v for s in a for v in s) + 1)


def wedge(a: Complex, b: Complex) -> Complex:
    """Disjoint union, then identify the last vertex of a with vertex 0 of b."""
    va = max(v for s in a for v in s)
    b2 = [tuple(va if v == 0 else v + va for v in s) for s in b]
    return a + b2


def cone(cx: Complex) -> Complex:
    apex = max(v for s in cx for v in s) + 1
    return [s + (apex,) for s in cx]


def suspension(cx: Complex) -> Complex:
    top = max(v for s in cx for v in s)
    return [s + (top + 1,) for s in cx] + [s + (top + 2,) for s in cx]


def _edges_of(triangles: list[Simplex]) -> set[Simplex]:
    return {e for t in triangles for e in combinations(t, 2)}


def stellar_subdivide(triangles: list[Simplex], rng: random.Random) -> list[Simplex]:
    """Insert a new vertex in the interior of a random triangle."""
    t = rng.choice(triangles)
    v = max(x for s in triangles for x in s) + 1
    a, b, c = t
    rest = [s for s in triangles if s != t]
    return rest + [(a, b, v), (a, c, v), (b, c, v)]


def random_flips(triangles: list[Simplex], n_flips: int, rng: random.Random) -> list[Simplex]:
    """Bistellar edge flips; they preserve the homeomorphism type of a surface."""
    tris = [tuple(sorted(t)) for t in triangles]
    for _ in range(n_flips):
        edges = sorted(_edges_of(tris))
        a, b = rng.choice(edges)
        nbrs = [t for t in tris if a in t and b in t]
        if len(nbrs) != 2:
            continue
        (c,) = set(nbrs[0]) - {a, b}
        (d,) = set(nbrs[1]) - {a, b}
        if tuple(sorted((c, d))) in edges:
            continue
        tris = [t for t in tris if t not in nbrs]
        tris += [tuple(sorted((a, c, d))), tuple(sorted((b, c, d)))]
    return tris


# ----------------------------------------------------------- graph families


def random_tree(n: int, rng: random.Random) -> Complex:
    if n == 1:
        return [(0,)]
    return [tuple(sorted((i, rng.randrange(i)))) for i in range(1, n)]


def random_forest(n: int, rng: random.Random) -> Complex:
    """A forest on n vertices with a uniformly random number of components."""
    k = rng.randint(1, n)
    sizes = [1] * k
    for _ in range(n - k):
        sizes[rng.randrange(k)] += 1
    cx = random_tree(sizes[0], rng)
    for s in sizes[1:]:
        cx = disjoint_union(cx, random_tree(s, rng))
    return cx


def random_graph(n: int, m: int, rng: random.Random) -> Complex:
    edges = rng.sample(list(combinations(range(n), 2)), min(m, n * (n - 1) // 2))
    return [(v,) for v in range(n)] + edges  # isolated vertices are kept


def tree_plus_edges(n: int, k: int, rng: random.Random) -> Complex:
    t = random_tree(n, rng)
    others = [e for e in combinations(range(n), 2) if e not in set(t)]
    return t + rng.sample(others, min(k, len(others)))


def cycle_graph(n: int) -> Complex:
    return [tuple(sorted((i, (i + 1) % n))) for i in range(n)]


def graph_sample(max_n: int, rng: random.Random) -> Complex:
    """A random graph on at most max_n vertices from a mixture of families."""
    kind = rng.randrange(5)
    n = rng.randint(1, max_n)
    if kind == 0:
        return random_tree(n, rng)
    if kind == 1:
        return random_forest(n, rng)
    if kind == 2:
        return random_graph(n, rng.randint(0, n + 1), rng)
    if kind == 3 and n >= 3:
        return tree_plus_edges(n, rng.randint(1, 2), rng)
    if n >= 3:
        cx = cycle_graph(rng.randint(3, n))
        if n_verts(cx) < n:
            # a forest next to a cycle has the same f-vector as a forest with fewer components
            cx = disjoint_union(cx, random_forest(n - n_verts(cx), rng)) if rng.random() < 0.5 \
                else wedge(cx, random_tree(n - n_verts(cx) + 1, rng))
        return cx
    return random_tree(n, rng)


# ------------------------------------------------------ 2-complex families

TORUS_7 = [tuple(sorted((i, (i + 1) % 7, (i + 3) % 7))) for i in range(7)] + [
    tuple(sorted((i, (i + 2) % 7, (i + 3) % 7))) for i in range(7)
]
RP2_6 = [tuple(v - 1 for v in t) for t in
         [(1, 2, 4), (1, 2, 6), (1, 3, 5), (1, 3, 6), (1, 4, 5),
          (2, 3, 4), (2, 3, 5), (2, 5, 6), (3, 4, 6), (4, 5, 6)]]
TETRA_BOUNDARY = list(combinations(range(4), 3))


def sphere(n: int, rng: random.Random) -> Complex:
    """A random triangulated 2-sphere with n >= 4 vertices."""
    tris = list(TETRA_BOUNDARY)
    while n_verts(tris) < n:
        tris = stellar_subdivide(tris, rng)
    return random_flips(tris, 3 * n, rng) if n >= 5 else tris


def surface(kind: str, n: int, rng: random.Random) -> Complex:
    base = {"torus": TORUS_7, "rp2": RP2_6}[kind]
    tris = list(base)
    while n_verts(tris) < n:
        tris = stellar_subdivide(tris, rng)
    return random_flips(tris, 3 * n, rng)


def puncture(triangles: Complex, rng: random.Random) -> Complex:
    """Remove the interior of one triangle (sphere -> disk, RP^2 -> Mobius band)."""
    t = rng.choice(triangles)
    return maximal_simplices([s for s in triangles if s != t] + list(combinations(t, 2)))


def linial_meshulam(n: int, p: float, rng: random.Random) -> Complex:
    """Complete graph on n vertices plus each triangle independently with prob. p."""
    edges = list(combinations(range(n), 2))
    tris = [t for t in combinations(range(n), 3) if rng.random() < p]
    return edges + tris


def random_2_complex(n: int, rng: random.Random) -> Complex:
    """Random triangles, random extra edges, random isolated vertices."""
    all_tris = list(combinations(range(n), 3))
    tris = rng.sample(all_tris, rng.randint(1, min(len(all_tris), 2 * n)))
    edges = rng.sample(list(combinations(range(n), 2)), rng.randint(0, n))
    return tris + edges + [(v,) for v in range(n) if rng.random() < 0.3]


def complex2_sample(max_n: int, rng: random.Random) -> Complex:
    """A random complex of dimension <= 2 on at most max_n (>= 7) vertices."""
    kind = rng.randrange(10)
    if kind == 0:
        return sphere(rng.randint(4, max_n), rng)
    if kind == 1:
        return puncture(sphere(rng.randint(4, max_n), rng), rng)  # disk: acyclic
    if kind == 2:
        return surface("torus", rng.randint(7, max_n), rng)
    if kind == 3:
        return surface("rp2", rng.randint(6, max_n), rng)
    if kind == 4:  # punctured torus / Mobius band: 2-dim but top degree 1
        s = rng.choice(["torus", "rp2"]) if max_n >= 7 else "rp2"
        return puncture(surface(s, rng.randint(7 if s == "torus" else 6, max_n), rng), rng)
    if kind == 5:  # cone over a graph: 2-dim, acyclic
        return cone(graph_sample(max_n - 1, rng))
    if kind == 6:  # suspension of a graph: top degree = top degree of graph + 1
        return suspension(graph_sample(max_n - 2, rng))
    if kind == 7:
        return linial_meshulam(rng.randint(3, max_n), rng.uniform(0.1, 0.6), rng)
    if kind == 8:  # sphere wedged or unioned with a small graph
        k = rng.randint(4, max_n - 1)
        g = graph_sample(max_n - k, rng)
        return wedge(sphere(k, rng), g) if rng.random() < 0.5 else disjoint_union(sphere(k, rng), g)
    return random_2_complex(rng.randint(3, max_n), rng)


SAMPLERS: dict[str, tuple[Callable[[int, random.Random], Complex], int]] = {
    # stage name -> (sampler, max dimension)
    "graph": (graph_sample, 1),
    "complex2": (complex2_sample, 2),
}


def sample(stage: str, n_vertices: int, rng: random.Random) -> Complex:
    """A random complex for `stage`, as maximal simplices, randomly relabeled."""
    sampler, _ = SAMPLERS[stage]
    while True:
        cx = sampler(n_vertices, rng)
        if 0 < n_verts(cx) <= n_vertices and closure(cx):
            return maximal_simplices(relabel(cx, n_vertices, rng))

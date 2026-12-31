"""Random simplicial complexes of dimension <= 5 with homology spread across degrees.

Pieces are built recursively under a vertex budget: spheres (randomly
subdivided), skeleta of simplices, Linial-Meshulam complexes, clique
complexes, small graphs and 2-complexes, surfaces; combined by joins,
suspensions, cones, wedges, disjoint unions; and perturbed by punctures and by
adding/removing random simplices. Joins are the main source of high-degree
homology on few vertices, since (over a field)
    H~_{k+1}(A * B) = sum_{i+j=k} H~_i(A) (x) H~_j(B).

Nothing here decides labels: every complex is labeled afterwards by exact
homology computation, so a generator only has to produce *variety*.
"""

from __future__ import annotations

import random
from itertools import combinations

from .complexes import Simplex, maximal_simplices
from .generators import (RP2_6, TORUS_7, cone, disjoint_union, graph_sample, random_2_complex,
                         suspension, wedge)

Complex = list[Simplex]
MAX_DIM = 5


def compact(cx: Complex) -> Complex:
    """Maximal simplices, relabeled to vertices 0..k-1."""
    cx = maximal_simplices(cx)
    verts = sorted({v for s in cx for v in s})
    m = {v: i for i, v in enumerate(verts)}
    return [tuple(m[v] for v in s) for s in cx]


def nv(cx: Complex) -> int:
    return len({v for s in cx for v in s})


def dim(cx: Complex) -> int:
    return max(len(s) for s in cx) - 1


def join(a: Complex, b: Complex) -> Complex:
    k = max(v for s in a for v in s) + 1
    return [s + tuple(v + k for v in t) for s in a for t in b]


def sphere_boundary(d: int) -> Complex:
    """S^d as the boundary of the (d+1)-simplex (d+2 vertices); S^0 is two points."""
    return list(combinations(range(d + 2), d + 1))


def stellar_subdivide(cx: Complex, rng: random.Random) -> Complex:
    """Stellar subdivision at a random face tau (|tau| >= 2): star(tau) -> v * d(tau) * link(tau).

    Preserves the homeomorphism type, adds one vertex.
    """
    big = [s for s in cx if len(s) >= 2]
    if not big:
        return cx
    sigma = rng.choice(big)
    tau = set(rng.sample(sigma, rng.randint(2, len(sigma))))
    v = max(x for s in cx for x in s) + 1
    out = []
    for s in cx:
        if tau <= set(s):
            rest = tuple(x for x in s if x not in tau)
            for t in tau:
                out.append(tuple(sorted(rest + tuple(tau - {t}) + (v,))))
        else:
            out.append(s)
    return out


def skeleton(m: int, k: int) -> Complex:
    """k-skeleton of the simplex on m vertices: H~_k has rank C(m-1, k+1)."""
    return list(combinations(range(m), k + 1))


def linial_meshulam(m: int, d: int, p: float, rng: random.Random) -> Complex:
    """Full (d-1)-skeleton on m vertices plus each d-face with probability p."""
    return skeleton(m, d - 1) + [s for s in combinations(range(m), d + 1) if rng.random() < p]


def clique_complex(m: int, p: float, rng: random.Random, max_size: int = MAX_DIM + 1) -> Complex:
    """Clique (flag) complex of G(m, p), truncated to simplices of <= max_size vertices."""
    adj = {v: set() for v in range(m)}
    for a, b in combinations(range(m), 2):
        if rng.random() < p:
            adj[a].add(b)
            adj[b].add(a)
    cliques: list[Simplex] = [(v,) for v in range(m)]
    frontier = cliques
    while frontier and len(frontier[0]) < max_size:
        nxt = []
        for c in frontier:
            common = set.intersection(*(adj[v] for v in c))
            nxt.extend(c + (w,) for w in common if w > c[-1])
        cliques += nxt
        frontier = nxt
    return cliques


def puncture_top(cx: Complex, rng: random.Random) -> Complex:
    """Remove the interior of a random top-dimensional maximal simplex."""
    top = [s for s in cx if len(s) == len(max(cx, key=len)) and len(s) >= 2]
    if not top:
        return cx
    t = rng.choice(top)
    return [s for s in cx if s != t] + list(combinations(t, len(t) - 1))


def perturb(cx: Complex, n_max: int, rng: random.Random) -> Complex:
    """Add a random simplex or delete a random maximal simplex (keeping its boundary)."""
    if rng.random() < 0.5 and len(cx) > 1:
        t = rng.choice(cx)
        rest = [s for s in cx if s != t]
        return rest + (list(combinations(t, len(t) - 1)) if len(t) >= 2 else [])
    verts = sorted({v for s in cx for v in s})
    pool = verts + ([max(verts) + 1] if len(verts) < n_max else [])
    k = rng.randint(1, min(MAX_DIM + 1, len(pool)))
    return cx + [tuple(sorted(rng.sample(pool, k)))]


# ------------------------------------------------------------------ pieces


def base_piece(budget: int, rng: random.Random) -> Complex:
    """A non-composite random complex on <= budget vertices."""
    kinds = ["point", "sphere", "skeleton", "graph", "complex2", "lm", "clique"]
    if budget >= 6:
        kinds.append("surface")
    kind = rng.choice(kinds)
    if kind == "point" or budget < 2:
        return [(0,)]
    if kind == "sphere":
        d = rng.randint(0, min(MAX_DIM, budget - 2))
        cx = sphere_boundary(d)
        for _ in range(rng.randint(0, budget - (d + 2))):
            cx = stellar_subdivide(cx, rng)
        return cx
    if kind == "skeleton":
        m = rng.randint(2, min(budget, 8))
        return skeleton(m, rng.randint(0, min(MAX_DIM, m - 2)))
    if kind == "graph":
        return graph_sample(min(budget, 7), rng)
    if kind == "complex2" and budget >= 3:
        return random_2_complex(rng.randint(3, min(budget, 7)), rng)
    if kind == "lm" and budget >= 3:
        m = rng.randint(3, min(budget, 8))
        return linial_meshulam(m, rng.randint(1, min(MAX_DIM, m - 2)), rng.uniform(0.1, 0.7), rng)
    if kind == "clique" and budget >= 3:
        return clique_complex(rng.randint(3, min(budget, 10)), rng.uniform(0.2, 0.8), rng)
    if kind == "surface":
        if budget >= 7 and rng.random() < 0.5:
            return list(TORUS_7)
        return list(RP2_6)
    return [(0,)]


def piece(budget: int, rng: random.Random, depth: int = 0) -> Complex:
    """A random complex on <= budget vertices, possibly built by combining pieces."""
    if depth >= 3 or budget < 2 or rng.random() < 0.3:
        return compact(base_piece(budget, rng))
    op = rng.choice(["join", "join", "join", "shift", "shift", "shift", "suspension", "cone",
                     "wedge", "union", "puncture", "perturb", "subdivide"])
    if op == "shift" and budget >= 3:
        # join with S^d (d+2 vertices): shifts all reduced homology up by d + 1
        d = rng.randint(0, min(2, budget - 3))
        return compact(join(piece(budget - d - 2, rng, depth + 1), sphere_boundary(d)))
    if op == "join" and budget >= 2:
        b1 = rng.randint(1, budget - 1)
        return compact(join(piece(b1, rng, depth + 1), piece(budget - b1, rng, depth + 1)))
    if op == "suspension" and budget >= 3:
        return compact(suspension(piece(budget - 2, rng, depth + 1)))
    if op == "cone":
        return compact(cone(piece(budget - 1, rng, depth + 1)))
    if op == "wedge" and budget >= 3:
        b1 = rng.randint(1, budget - 1)
        return compact(wedge(piece(b1, rng, depth + 1), piece(budget - b1 + 1, rng, depth + 1)))
    if op == "union":
        b1 = rng.randint(1, budget - 1)
        return compact(disjoint_union(piece(b1, rng, depth + 1), piece(budget - b1, rng, depth + 1)))
    if op == "puncture":
        return compact(puncture_top(piece(budget, rng, depth + 1), rng))
    if op == "perturb":
        cx = piece(budget, rng, depth + 1)
        for _ in range(rng.randint(1, 3)):
            cx = compact(perturb(cx, budget, rng))
        return cx
    cx = piece(budget - 1, rng, depth + 1)
    return compact(stellar_subdivide(cx, rng))


def sample_hd(n_vertices: int, rng: random.Random, max_tokens: int) -> Complex:
    """A random complex with dim <= 5, <= n_vertices vertices, <= max_tokens maximal
    simplices, randomly relabeled into range(n_vertices)."""
    while True:
        cx = piece(n_vertices, rng)
        if not cx or dim(cx) > MAX_DIM or nv(cx) > n_vertices or len(cx) > max_tokens:
            continue
        new = rng.sample(range(n_vertices), nv(cx))
        return sorted((tuple(sorted(new[v] for v in s)) for s in cx), key=lambda s: (len(s), s))


# ------------------------------------------- f-vector-preserving variants


def swap_move(cx: Complex, rng: random.Random, tries: int = 200) -> Complex | None:
    """Delete a maximal d-simplex sigma (keeping its boundary) and add a missing
    d-simplex tau whose boundary is already present.

    Both the f-vector and the number of maximal simplices in each dimension are
    preserved: sigma's facets must each lie in another d-simplex (so none becomes
    maximal), and tau's facets must each already lie in some d-simplex other than
    sigma (so none stops being maximal). Over Z/2 each half changes b~_d or
    b~_{d-1} by one, so the homology can change.
    """
    from collections import Counter as _C
    from .complexes import closure
    cl = closure(cx)
    faces = {d: set(fs) for d, fs in cl.items()}
    maximal = set(cx)
    verts = sorted(v for (v,) in faces[0])
    dims = [d for d in faces if d >= 1 and any(len(s) == d + 1 for s in maximal)]
    rng.shuffle(dims)
    for d in dims:
        cof = _C(f for s in faces[d] for f in combinations(s, d))  # (d-1)-face -> #d-cofaces
        removable = [s for s in maximal if len(s) == d + 1 and all(cof[f] >= 2 for f in combinations(s, d))]
        if not removable:
            continue
        lower = sorted(faces[d - 1])
        for _ in range(tries):
            sigma = rng.choice(removable)
            rho = rng.choice(lower)
            w = rng.choice(verts)
            if w in rho:
                continue
            tau = tuple(sorted(rho + (w,)))
            if tau in faces[d]:
                continue
            fs = [tau[:i] + tau[i + 1:] for i in range(d + 1)]
            if all(f in faces[d - 1] and cof[f] - (set(f) <= set(sigma)) >= 1 for f in fs):
                rest = [s for s in cx if s != sigma] + list(combinations(sigma, d))
                return compact_keep_labels(rest + [tau])
    return None


def compact_keep_labels(cx: Complex) -> Complex:
    return maximal_simplices(cx)


def family(n_vertices: int, rng: random.Random, max_tokens: int, n_variants: int = 6) -> list[Complex]:
    """A base complex and up to n_variants f-vector-preserving variants of it."""
    base = sample_hd(n_vertices, rng, max_tokens)
    out = [base]
    for _ in range(n_variants):
        cx = base
        for _ in range(rng.randint(1, 4)):
            nxt = swap_move(cx, rng)
            if nxt is None:
                break
            cx = nxt
        if cx is not base and len(cx) <= max_tokens and dim(cx) <= MAX_DIM:
            out.append(cx)
    return out


# ------------------------------------ families carried through constructions


def swap_family(cx: Complex, rng: random.Random, n_variants: int = 5) -> list[Complex]:
    """cx plus up to n_variants count-preserving swap variants (1-3 swaps each)."""
    out = [cx]
    for _ in range(n_variants):
        v = cx
        for _ in range(rng.randint(1, 3)):
            nxt = swap_move(v, rng)
            if nxt is None:
                break
            v = nxt
        if v is not cx:
            out.append(compact(v))
    return out


def piece_family(budget: int, rng: random.Random, depth: int = 0) -> list[Complex]:
    """Like `piece`, but returns a list of complexes that all share the f-vector and
    the number of maximal simplices per dimension (up to rare wedge-point effects,
    which the final f-vector balancing catches). Variants are made by swaps, at
    the leaves and after count-changing operations, and are carried unchanged
    through joins, suspensions, cones, wedges and disjoint unions, which preserve
    count-equality. So a difference in H~_1 between leaves becomes, e.g., a
    difference in H~_4 after joining with S^2."""
    if depth >= 3 or budget < 2 or rng.random() < 0.3:
        return swap_family(compact(base_piece(budget, rng)), rng)
    op = rng.choice(["join", "join", "join", "shift", "shift", "shift", "suspension", "cone",
                     "wedge", "union", "puncture", "perturb", "subdivide"])

    def lift(fam, f):
        return [compact(f(a)) for a in fam]

    def two(b1, b2, f):
        fa, fb = piece_family(b1, rng, depth + 1), piece_family(b2, rng, depth + 1)
        if rng.random() < 0.5:  # carry the left family, fix the right piece
            return lift(fa, lambda a: f(a, fb[0]))
        return lift(fb, lambda b: f(fa[0], b))

    if op == "shift" and budget >= 3:
        d = rng.randint(0, min(4, budget - 3))
        return lift(piece_family(budget - d - 2, rng, depth + 1), lambda a: join(a, sphere_boundary(d)))
    if op == "join" and budget >= 2:
        b1 = rng.randint(1, budget - 1)
        return two(b1, budget - b1, join)
    if op == "suspension" and budget >= 3:
        return lift(piece_family(budget - 2, rng, depth + 1), suspension)
    if op == "cone":
        return lift(piece_family(budget - 1, rng, depth + 1), cone)
    if op == "wedge" and budget >= 3:
        b1 = rng.randint(1, budget - 1)
        return two(b1, budget - b1 + 1, wedge)
    if op == "union":
        b1 = rng.randint(1, budget - 1)
        return two(b1, budget - b1, disjoint_union)
    # count-changing operations: apply to one representative, then re-branch by swaps
    base = piece_family(budget - (op == "subdivide"), rng, depth + 1)[0]
    if op == "puncture":
        cx = compact(puncture_top(base, rng))
    elif op == "perturb":
        cx = base
        for _ in range(rng.randint(1, 3)):
            cx = compact(perturb(cx, budget, rng))
    else:
        cx = compact(stellar_subdivide(base, rng))
    return swap_family(cx, rng)


def family(n_vertices: int, rng: random.Random, max_tokens: int, n_variants: int = 3) -> list[Complex]:
    """A count-matched family of complexes (dim <= 5, <= n_vertices vertices,
    <= max_tokens maximal simplices), relabeled by one random injection."""
    while True:
        fam = piece_family(n_vertices, rng)
        # extra swaps on the final complexes
        fam = [v for a in fam for v in swap_family(a, rng, n_variants=1)]
        fam = [a for a in fam if dim(a) <= MAX_DIM and nv(a) <= n_vertices and len(a) <= max_tokens]
        if not fam:
            continue
        seen, uniq = set(), []
        for a in fam:
            if frozenset(a) not in seen:
                seen.add(frozenset(a))
                uniq.append(a)
        k = max(nv(a) for a in uniq)
        new = rng.sample(range(n_vertices), k)
        return [sorted((tuple(sorted(new[v] for v in s)) for s in a), key=lambda s: (len(s), s))
                for a in uniq[:8]]

"""Exact check, no learning: (1) the critical-point pipeline gives the right Betti numbers;
(2) circle counts of level sets do not determine them.   python experiments/level_set_check.py"""
import random, sys
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import morse_model
from homology_model.complexes import closure, reduced_betti_z2, maximal_simplices
from homology_model.generators import sphere, surface, disjoint_union, puncture, stellar_subdivide, random_flips, TORUS_7

SIZES = defaultdict(Counter)
def G(name, nodes, edges):
    """THE module: graph -> (b0, b1). Exact here; would be the trained net."""
    nodes = list(nodes); SIZES[name][len(nodes)] += 1
    p = {v: v for v in nodes}
    def f(a):
        while p[a] != a: a = p[a]
        return a
    b1 = 0
    for a, b in edges:           # multigraph: loops / parallel edges allowed
        a, b = f(a), f(b)
        if a == b: b1 += 1
        else: p[a] = b
    comp = {v: f(v) for v in nodes}
    return len(set(comp.values())), b1, comp

def betti(tris):
    b = reduced_betti_z2(tris); return (b[0]+1, b[1], b[2])

def cone_boundary(tris):
    cnt = Counter(e for t in tris for e in combinations(sorted(t), 2))
    return [e for e, c in cnt.items() if c == 1]

def pipeline(tris, h, w=None):
    """h: height (injective). Returns (b0,b1,b2) using only G + gradient routing."""
    V = sorted({v for t in tris for v in t})
    bd = cone_boundary(tris); T = [tuple(t) for t in tris]
    if bd:                       # cone off boundary with a vertex at height +inf
        T += [e + ('w',) for e in bd]; h = dict(h); h['w'] = 1e9
    allV = V + (['w'] if bd else [])
    link = {v: [tuple(x for x in t if x != v) for t in T if v in t] for v in allV}
    nb = {v: {x for e in link[v] for x in e} for v in allV}
    lo = {v: min(nb[v], key=h.get) for v in allV}
    hi = {v: max(nb[v], key=h.get) for v in allV}
    def flow(v, nxt, better):
        while better(nxt[v], v): v = nxt[v]
        return v
    down = lambda v: flow(v, lo, lambda a, b: h[a] < h[b])
    up = lambda v: flow(v, hi, lambda a, b: h[a] > h[b])
    c = [0, 0, 0]; mins, maxs, E0, E2 = [], [], [], []
    for v in allV:
        if v == 'w': maxs.append(v); continue
        L = [x for x in nb[v] if h[x] < h[v]]; U = [x for x in nb[v] if h[x] > h[v]]
        if not L: c[0] += 1; mins.append(v); continue
        b0, b1, cl = G('lower link', L, [e for e in link[v] if set(e) <= set(L)])
        if b1: c[2] += 1; maxs.append(v); continue
        c[1] += b0 - 1
        reps = list({r: x for x, r in cl.items()}.values())
        E0 += [(down(a), down(b)) for a, b in zip(reps, reps[1:])]
        _, _, cu = G('upper link', U, [e for e in link[v] if set(e) <= set(U)])
        reps = list({r: x for x, r in cu.items()}.values())
        E2 += [(up(a), up(b)) for a, b in zip(reps, reps[1:])]
    B0 = G('min graph', mins, E0)[0]
    B2 = G('max graph', maxs, E2)[0] - (1 if bd else 0)
    return (B0, B0 + B2 - (c[0] - c[1] + c[2]), B2), tuple(c)

def level_circles(tris, h):
    """# circles of each regular level set (one per gap between vertices)."""
    order = sorted(h, key=h.get); out = []
    for i in range(len(order) - 1):
        lo = set(order[:i+1])
        cut = lambda e: (e[0] in lo) != (e[1] in lo)
        E = [tuple(e for e in combinations(sorted(t), 2) if cut(e)) for t in tris]
        E = [e for e in E if e]
        out.append(G('level', {x for e in E for x in e}, E)[1])
    return tuple(out)

def rand_surface(rng, closed=False):
    def one():
        k = rng.choice(['s', 'torus', 'rp2']); n = rng.randint(7, 10)
        t = sphere(rng.randint(4, 10), rng) if k == 's' else surface(k, n, rng)
        if not closed and rng.random() < .4: t = [s for s in puncture(t, rng) if len(s) == 3]
        return t
    t = one()
    for _ in range(rng.choice([0, 0, 1, 2])): t = disjoint_union(t, one())
    return t

rng = random.Random(0)
# 1. does the pipeline agree with exact linear algebra?
bad = 0; N = 4000; seen = Counter()
for _ in range(N):
    t = rand_surface(rng); V = sorted({v for s in t for v in s})
    p = V[:]; rng.shuffle(p); h = {v: p.index(v) for v in V}
    got, _ = pipeline(t, h); truth = betti(t); bad += got != truth; seen[truth] += 1
print('pipeline mismatches', bad, 'of', N, '| distinct Betti triples', len(seen))
for k, c in SIZES.items():
    s = sorted(c.elements()); print(f'  {k:11s} nodes: median {s[len(s)//2]}, 99% {s[int(.99*len(s))]}, max {s[-1]}')
# 2. do per-slice ranks determine the answer? same circle counts, different homology
def key(seq):  # drop repeats (non-critical slabs)
    return tuple(x for i, x in enumerate(seq) if i == 0 or x != seq[i-1])
by_level, by_both = defaultdict(set), defaultdict(set)
for _ in range(20000):
    t = rand_surface(rng, closed=True); V = sorted({v for s in t for v in s})
    p = V[:]; rng.shuffle(p)
    if rng.random() < .7:  # smoother heights -> fewer critical points
        nb = defaultdict(set)
        for s in t:
            for a in s: nb[a] |= set(s)
        x = {v: rng.random() for v in V}
        for _ in range(3): x = {v: sum(x[u] for u in nb[v]) / len(nb[v]) + 1e-6*rng.random() for v in V}
        p = sorted(V, key=x.get)
    h = {v: i for i, v in enumerate(p)}
    k = key(level_circles(t, h)); b, c = pipeline(t, h)
    by_level[k].add(b); by_both[(k, c)].add(b)
for name, d in (('circle counts', by_level), ('circle counts + index totals', by_both)):
    amb = {k: v for k, v in d.items() if len(v) > 1}
    print(f'{name}: {len(amb)} of {len(d)} patterns are ambiguous; shortest:')
    for k in sorted(amb, key=lambda k: len(k[0]) if isinstance(k[0], tuple) else len(k))[:3]: print('   ', k, '->', sorted(amb[k]))

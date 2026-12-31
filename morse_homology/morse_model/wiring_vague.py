"""A much vaguer menu than wiring.py. G is still frozen; every connection is learned.

  channel (x3)  which neighbours of v to show G: for each of 4 features of a neighbour x, require it,
                forbid it, or ignore it (81 rules). Then any yes/no test of G's answer: a subset of the
                6 cases (0 / 1 / 2+ pieces) x (loops or not).
  readout       nodes and connectors from channels, one of 6 walks, minus one for a boundary or not.
  H_1           as before, but the neighbourhood graph is one of the channels' own.

Features: x is above v by distance, by degree, by label (ties by label); x has an even label (junk).
"lower neighbours" is not an option by name: it is the rule (forbid, ignore, ignore, ignore)."""

from __future__ import annotations

from itertools import product

import torch
from torch.nn import functional as F

from .morse_net import N_B0, _pack, distance_order
from .wiring import SIGNS, readout

FEATURES = ("above by distance", "above by degree", "above by label", "even label")
RULES = list(product(range(3), repeat=4))        # per feature: 0 ignore, 1 require, 2 forbid
CASES = ("0 pieces", "0 pieces+loop", "1 piece", "1 piece+loop", "2+ pieces", "2+ pieces+loop")
WALKS = [f"{d} by {o}" for o in ("distance", "degree", "label") for d in ("down", "up")]
SIZES = {f"ch{i}.f{j}": 3 for i in range(3) for j in range(4)} | {f"ch{i}.c{j}": 2 for i in range(3) for j in range(6)}
SIZES |= {f"H{k}.{w}": n for k in (0, 2) for w, n in (("nodes", 3), ("connect", 3), ("walk", 6), ("minus", 2))}
SIZES |= {"H1.graph": 3} | {f"H1.{c}": 3 for c in ("H0", "H2", "one", "b0", "b1")}
H1 = [n for n in SIZES if n.startswith("H1")]
# which outputs (H_0, H_1, H_2) a decision can influence
AFFECTS = {n: [0, 1, 2] if n.startswith("ch") else [0, 1] if n.startswith("H0") else [2, 1] if n.startswith("H2.") else [1] for n in SIZES}


@torch.no_grad()
def prepare(g, A, y, chunk=50):
    out = []
    for A, y in zip(A.float().split(chunk), y.split(chunk)):
        B, n = A.shape[:2]
        N = n + 1
        X = A[:, :, :, None] * A[:, :, None, :] * A[:, None, :, :]
        rim = (X.sum(-1) == 1).float()
        X = F.pad(X, (0, 1, 0, 1, 0, 1))
        X[:, n, :n, :n] = X[:, :n, n, :n] = X[:, :n, :n, n] = rim
        nbr = X.amax(-1)
        exists = nbr.amax(-1).bool()
        label = torch.arange(n).expand(B, n)
        dist = torch.empty_like(label).scatter_(1, distance_order(A), label)
        degree = (A.sum(-1) * n + label).argsort(-1).argsort(-1)
        ranks = [F.pad(r, (0, 1), value=n) for r in (dist, degree, label)]      # the cap is on top
        above = [(r[:, None, :] > r[:, :, None]).float() for r in ranks]
        even = F.pad((label % 2 == 0).float(), (0, 1))[:, None, :].expand(B, N, N)
        feats = above + [even]
        case = torch.full((B, N, len(RULES)), -1, dtype=torch.int8)
        sums = torch.zeros(B, len(RULES), 2)
        real = exists.clone()
        real[:, n] = False
        Xe, ne = X[exists], nbr[exists]
        for r, rule in enumerate(RULES):
            side = torch.ones(B, N, N)
            for f, want in zip(feats, rule):
                side = side * (f if want == 1 else 1 - f if want == 2 else 1)
            s = side[exists]
            l0, l1 = g(*_pack(ne * s, Xe * s[:, :, None] * s[:, None, :]))
            b0, b1 = l0.argmax(-1), l1.argmax(-1)
            case[..., r][exists] = (2 * b0.clamp(max=2) + (b1 > 0)).to(torch.int8)
            for j, b in enumerate((b0, b1)):
                full = torch.zeros(B, N)
                full[exists] = b.float()
                sums[:, r, j] = (full * real).sum(1)
        reach = []
        for r, up in zip(ranks, above):
            for sign, side in ((1, 1 - up), (-1, up)):
                key = sign * r[:, None, :].float() + 1e6 * (nbr * side == 0)
                best = key.min(-1)
                end = torch.where(best.values < 1e5, best.indices, torch.arange(N).expand(B, N))
                for _ in range(6):
                    end = end.gather(1, end)
                reach.append(((nbr * side) @ F.one_hot(end, N).float()).clamp(max=1))
        out.append({"case": case, "sums": sums, "reach": torch.stack(reach, 1).to(torch.int8), "n": real.sum(1),
                    "rim": exists[:, n].float(), "y": y})
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def rule_index(c, i):
    return sum(c[f"ch{i}.f{j}"] * 3 ** (3 - j) for j in range(4))


@torch.no_grad()
def answers(g, d, c):
    """c[name]: (B,) chosen options, one wiring per graph. Returns predicted H_0 and H_2."""
    B = torch.arange(len(d["y"]))
    marks = []
    for i in range(3):
        case = d["case"][B, :, rule_index(c, i)].long()
        test = torch.stack([c[f"ch{i}.c{j}"] for j in range(6)], 1).float()
        marks.append(test.gather(1, case.clamp(min=0)) * (case >= 0))
    marks = torch.stack(marks, 1)
    res = []
    for k in (0, 2):
        l = readout(g, marks[B, c[f"H{k}.nodes"]], marks[B, c[f"H{k}.connect"]], d["reach"][B, c[f"H{k}.walk"]].float())
        res.append(l.argmax(-1) - c[f"H{k}.minus"] * d["rim"].long())
    return res


def h1_answer(d, c, h0, h2):
    B = torch.arange(len(d["y"]))
    rule = torch.stack([rule_index(c, i) for i in range(3)], 1).gather(1, c["H1.graph"][:, None])[:, 0]
    s = {n: torch.tensor(SIGNS)[c[f"H1.{n}"]] for n in ("H0", "H2", "one", "b0", "b1")}
    b = d["sums"][B, rule]
    return s["H0"] * h0 + s["H2"] * h2 + s["one"] * d["n"] + s["b0"] * b[:, 0] + s["b1"] * b[:, 1]


def describe(c):
    def channel(i):
        rule = [("" if c[f"ch{i}.f{j}"] == 1 else "not ") + FEATURES[j] for j in range(4) if c[f"ch{i}.f{j}"]]
        return f"[neighbours: {' & '.join(rule) or 'all'} | {', '.join(CASES[j] for j in range(6) if c[f'ch{i}.c{j}']) or 'never'}]"
    s = [f"H{k}: nodes {channel(c[f'H{k}.nodes'])} joined by {channel(c[f'H{k}.connect'])} walking "
         f"{WALKS[c[f'H{k}.walk']]}{' minus rim' if c[f'H{k}.minus'] else ''}" for k in (0, 2)]
    t = " ".join(f"{int(SIGNS[c[f'H1.{n}']]):+d}*{n}" for n in ("H0", "H2", "one", "b0", "b1") if c[f"H1.{n}"])
    return s + [f"H1: {t} of {channel(c['H1.graph'])}"]

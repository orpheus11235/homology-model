"""Vertices carry shares that add up to H_0, H_1 and H_2 (plain_shares.py). Does the network use them?

    python plain_shares_use.py CKPT TAG      # writes sweeps/shares_use_TAG.json

push    add a direction to every vertex, total weight 1 or 2 spread evenly; a network that sums the shares should answer 1 or 2 more.
        The direction for one share = change of the vector per unit of that share with the other two held fixed (regression on all three).
erase   remove everything a linear formula can read of one share (rank-one projection), keeping the rest as close as possible.
Fitted on training surfaces, measured on validation surfaces. "after 3" acts on the states after layer 3, "after 6" at the end."""
import json
import sys

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, facts, load, run, surfaces
from plain_transformer import DATA

torch.set_num_threads(2)
torch.manual_seed(0)
NAMES = ("H_0", "H_1", "H_2")


def shares(A):
    same, edge, there = facts(A)
    a = A.float()
    deg, tri = a.sum(-1), torch.einsum("bij,bjk,bik->bi", a, a, a) / 2
    mine = (same & there[:, None]).float()
    one = 1 / mine.sum(-1).clamp_min(1) * there
    closed = one * ~(same & edge[:, None] & there[:, None]).any(-1)
    h1 = one + closed - one * torch.einsum("bij,bj->bi", mine, (1 - deg / 2 + tri / 3) * there)
    return torch.stack([one, h1, closed], -1), deg, there


net = load(path)
T = torch.load(DATA)["train"][0][:3000]
S, deg, there = shares(T)
A, y, _ = surfaces(500)
SA, _, _ = shares(A)
assert ((SA.sum(1) - y) .abs() < 1e-2).all()
states = {}
run(net, T, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()) if l in (3, 6) else None)
base = torch.stack([o.argmax(-1) for o in run(net, A)], -1)
res = {"accuracy": (base == y).float().mean(0).tolist()}


def outcome(l, change):
    def watch(k, x, node, start):
        if k == l:
            x += change(x, node)
    return torch.stack([o.argmax(-1) for o in run(net, A, watch=watch)], -1)


for l in (3, 6):
    X = torch.cat(states[l])[there]
    mu = X.mean(0)
    X, Z = X - mu, S[there] - S[there].mean(0)
    joint = torch.linalg.solve(Z.T @ Z, Z.T @ X)                                    # (3, D): change per unit of each share
    d = deg[there] - deg[there].mean()
    side = d @ X / (d @ d)
    for i, n in enumerate(NAMES):
        size = joint[i].norm()
        ways = {"own": joint[i], "neighbours": side / side.norm() * size,
                **{f"random {r}": (lambda u: u / u.norm() * size)(torch.randn(D)) for r in range(4)}}
        for name, u in ways.items():
            for dose in (-1, 1, 2) if name == "own" else (2,):
                o = outcome(l, lambda x, node: dose * u * (node / node.sum(1, keepdim=True))[..., None]) - base
                res[f"push {n} {dose:+d} after {l}, {name}"] = {"up": (o > 0).float().mean(0).tolist(), "down": (o < 0).float().mean(0).tolist(),
                                                              "by the dose": (o == dose).float().mean(0).tolist(), "mean": o.float().mean(0).tolist()}
    C = X.T @ X / len(X) + 1e-4 * torch.eye(D)
    targets = {**{n: Z[:, i] for i, n in enumerate(NAMES)}, "neighbours": d, **{f"random {r}": X @ torch.randn(D) for r in range(4)}}
    for n, z in targets.items():
        c = X.T @ z / len(X)
        w = torch.linalg.solve(C, c)
        w, u = w / (w @ c), c
        left = 1 - ((X - (X @ w)[:, None] * u) @ torch.linalg.lstsq(X - (X @ w)[:, None] * u, z[:, None]).solution[:, 0] - z).var() / z.var()
        o = outcome(l, lambda x, node: -((x - mu) @ w)[..., None] * u * node[..., None])
        res[f"erase {n} after {l}"] = {"accuracy": (o == y).float().mean(0).tolist(), "still readable": left.item()}
json.dump(res, open(f"sweeps/shares_use_{tag}.json", "w"), indent=1)

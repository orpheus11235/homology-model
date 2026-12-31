"""Is the H_1 share only the number of neighbours in disguise? Push each of four signals (three shares, number of neighbours) with the OTHER THREE held fixed.

    python plain_shares_degree.py CKPT TAG    # follow-up to plain_shares_use.py; writes sweeps/shares_degree_TAG.json"""
import json
import sys

import torch

path, tag = sys.argv[1:3]
src = open("plain_shares_use.py").read().split("res = {")[0]            # same data, network and helper functions
exec(compile(src, "plain_shares_use.py", "exec"))
finals = []
run(net, A, watch=lambda l, x, node, start: finals.append((x.clone(), node)) if l == 6 else None)
X = torch.cat(states[6])[there]
Z = torch.cat([S[there], deg[there][:, None]], 1)
X, Z = X - X.mean(0), Z - Z.mean(0)
U = torch.linalg.solve(Z.T @ Z, Z.T @ X)
old = torch.linalg.solve(Z[:, :3].T @ Z[:, :3], Z[:, :3].T @ X)
side = Z[:, 3] @ X / (Z[:, 3] @ Z[:, 3])
cos = lambda a, b: (a @ b / a.norm() / b.norm()).item()
res = {"cosine of H_1 direction (3 signals) with neighbours direction": cos(old[1], side), "same, each with the others fixed": cos(U[1], U[3]),
       "lengths": U.norm(dim=1).tolist()}


def answer(push):
    return torch.stack([torch.cat(o) for o in zip(*[[p.argmax(-1) for p in net.head((net.norm(x + push * (n / n.sum(1, keepdim=True))[..., None]) * n[..., None]).sum(1) / 16).split((SPLIT), -1)] for x, n in finals])], -1)


from plain_inspect import SIZES as SPLIT
with torch.no_grad():
    base = answer(torch.zeros(D))
    for i, n in enumerate((*NAMES, "neighbours")):
        for dose in (1, 2, 3):
            u = U[i] if i < 3 else U[3] / U[3].norm() * U[1].norm()        # neighbours: same length as the H_1 push
            res[f"{n} +{dose}"] = ((answer(dose * u) - base) > 0).float().mean(0).tolist()
    for r in range(4):
        u = torch.randn(D)
        res[f"random {r} +2"] = ((answer(2 * u / u.norm() * U[1].norm()) - base) > 0).float().mean(0).tolist()
json.dump(res, open(f"sweeps/shares_degree_{tag}.json", "w"), indent=1)
print(tag, {k: ([round(x, 2) for x in v] if isinstance(v, list) else round(v, 2)) for k, v in res.items()}, flush=True)

"""1/(size of my piece) adds up to H_0. Do vertices also carry shares that add up to H_1 and H_2?

    python plain_shares.py CKPT TAG        # about a minute; writes sweeps/inspect_shares_TAG.json

Linear readout (fitted on 70% of the surfaces, scored on the rest) of four numbers per vertex:
    H_0 share   1/size                     H_2 share   1/size if my piece is closed, else 0
    H_1 share   (H_1 of my piece)/size     curvature   1 - edges/2 + triangles/3 at the vertex; adds up to the Euler characteristic
"known" = the same readout, given only 1/size, number of neighbours and whether the vertex is on the boundary, instead of the vector."""
import json
import sys

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, H, L, MarkedPlain, facts, load, run, surfaces

torch.set_num_threads(2)
A, y, _ = surfaces(1000)
o = torch.randperm(len(A), generator=torch.Generator().manual_seed(1))
A, y = A[o], y[o]
same, edge, there = facts(A)
a = A.float()
deg, tri = a.sum(-1), torch.einsum("bij,bjk,bik->bi", a, a, a) / 2
mine = (same & there[:, None]).float()
one = 1 / mine.sum(-1).clamp_min(1) * there
closed = one * ~(same & edge[:, None] & there[:, None]).any(-1)
curve = (1 - deg / 2 + tri / 3) * there
h1 = one + closed - one * torch.einsum("bij,bj->bi", mine, curve)
goals = {"H_0 share": one, "H_1 share": h1, "H_2 share": closed, "curvature": curve}
for k, g in (("H_0 share", y[:, 0]), ("H_1 share", y[:, 1]), ("H_2 share", y[:, 2]), ("curvature", y[:, 0] - y[:, 1] + y[:, 2])):
    assert ((goals[k].sum(-1) - g).abs() < 1e-2).all(), k          # the shares really add up to the labels
fit = torch.arange(len(A)) < 1400


def score(X):
    X = (X - X[there].mean(0)) / X[there].std(0).clamp_min(1e-6)
    p, t = there & fit[:, None], there & ~fit[:, None]
    P = torch.cat([X[p], torch.ones(int(p.sum()), 1)], 1)
    G = torch.stack(list(goals.values()), -1)
    w = torch.linalg.solve(P.T @ P + 10 * torch.eye(P.shape[1]), P.T @ G[p])
    r = 1 - ((X[t] @ w[:-1] + w[-1] - G[t]) ** 2).mean(0) / G[t].var(0)
    return {k: round(v, 3) for k, v in zip(goals, r.tolist())}


res = {"known": score(torch.stack([one, deg, edge.float()], -1))}
torch.manual_seed(5)
for name, net in (("untrained", MarkedPlain(D, L, H)), ("trained", load(path))):
    states = {}
    run(net, A, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
    for l in range(L + 1):
        res[f"{name} {l}"] = score(torch.cat(states[l]))
for k, v in res.items():
    print(tag, k, v, flush=True)
json.dump(res, open(f"sweeps/inspect_shares_{tag}.json", "w"), indent=1)

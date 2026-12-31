"""Which parts of a trained transformer does each Betti number need? Learned masks, after Csordas et al. 2021.

    python plain_masks.py learn CKPT TAG K SEED     # smallest set of parts that keeps H_K right
    python plain_masks.py neurons CKPT TAG SEED     # the same removal test with neurons only and stricter controls
    python plain_masks.py content CKPT TAG SEED     # which facts disappear from the vertex states with each set
    python plain_masks.py compare CKPT TAG          # overlaps, and what breaks when a set is removed

Parts = 24 attention heads + 1536 feed-forward neurons. A part that is off gives its average output.
Two masks for the same K (seeds 0 and 1) show how much overlap to expect when the job is the same."""
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from plain_inspect import D, H, L, auc, facts, load, surfaces
from plain_transformer import DATA, SIZES, SLOTS

N = 2 * D
torch.set_num_threads(1)


def forward(net, a, gates=None, means=None, collect=None):
    """gates = (heads (L, H), neurons (L, N)), each 1 = on, 0 = replaced by its average."""
    a = a.float()
    node = (a.sum(-1) > 0).float()
    B, n = node.shape
    slot = torch.rand(B, SLOTS).argsort(-1)[:, :n]
    place = lambda M: torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), M)
    x = net.embed(torch.cat([F.one_hot(slot, SLOTS).float(), place(a)], -1) * node[..., None])
    if hasattr(net, "mark"):
        x = x + net.mark(place(a * ((a @ a) == 1)))
    bias = torch.log(node)[:, None, None]
    for l, b in enumerate(net.blocks):
        q, k, v = b.qkv(b.n1(x)).view(B, n, 3, H, -1).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, n, D)
        if collect is not None:
            collect[0][l] += (z * node[..., None]).sum((0, 1))
        if gates:
            z = means[0][l] + (z - means[0][l]) * gates[0][l].repeat_interleave(D // H)
        x = x + b.out(z)
        f = b.ff[1](b.ff[0](b.n2(x)))
        if collect is not None:
            collect[1][l] += (f * node[..., None]).sum((0, 1))
        if gates:
            f = means[1][l] + (f - means[1][l]) * gates[1][l]
        x = x + b.ff[2](f)
    return net.head((net.norm(x) * node[..., None]).sum(1) / 16).split(SIZES, -1)


@torch.no_grad()
def averages(net, A):
    c = [torch.zeros(L, D), torch.zeros(L, N)]
    for a in A.split(250):
        forward(net, a, collect=c)
    total = (A.sum(-1) > 0).sum()
    return [t / total for t in c]


def learn(path, tag, k, seed, steps=900, batch=64, weight=4.0):
    torch.manual_seed(100 * seed + k)
    net = load(path)
    for p in net.parameters():
        p.requires_grad_(False)
    A, y = torch.load(DATA)["train"]
    size = (A.sum(-1) > 0).sum(-1)
    order = size.argsort()
    A, y, size = A[order], y[order], size[order]
    means = averages(net, A[torch.randperm(len(A))[:1500]])
    s = [torch.full((L, H), 2.0, requires_grad=True), torch.full((L, N), 2.0, requires_grad=True)]
    opt = torch.optim.Adam(s, lr=0.1)
    t0 = time.time()
    for step in range(steps):
        lo = torch.randint(len(A) - 4 * batch, ()).item()
        i = lo + torch.randperm(4 * batch)[:batch]
        n = int(size[i].max())
        gates = []
        for t in s:
            u = torch.rand_like(t).clamp(1e-6, 1 - 1e-6)
            soft = torch.sigmoid((t + torch.log(u) - torch.log1p(-u)) / 0.5)
            gates.append((soft > 0.5).float() + soft - soft.detach())
        out = forward(net, A[i][:, :n, :n], gates, means)
        w = weight * min(1.0, step / 200)
        loss = F.cross_entropy(out[k], y[i, k]) + w * sum(torch.sigmoid(t).mean() for t in s) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 100 == 0:
            print(f"H_{k} seed {seed} step {step + 1} loss {loss.item():.3f} heads {int((s[0] > 0).sum())} neurons {int((s[1] > 0).sum())} {time.time() - t0:.0f}s", flush=True)
    mask = [(t > 0).float() for t in s]
    V, vy, closed = surfaces(1000)
    acc = accuracy(net, V, vy, closed, mask, means)
    print(f"H_{k} seed {seed}: kept heads {int(mask[0].sum())}/24 neurons {int(mask[1].sum())}/1536 accuracy with only these {acc}", flush=True)
    torch.save({"mask": mask, "means": means, "acc": acc}, f"runs/long/mask_{tag}_H{k}_s{seed}.pt")


@torch.no_grad()
def accuracy(net, A, y, closed, gates, means):
    torch.manual_seed(0)
    o = [forward(net, a, gates, means) for a in A.split(250)]
    ok = torch.stack([torch.cat([p[k] for p in o]).argmax(-1) == y[:, k] for k in range(3)], 1).float()
    return {n: [round(100 * v, 1) for v in ok[m].mean(0).tolist()] for n, m in (("closed", closed), ("bounded", ~closed))}


def compare(path, tag):
    net = load(path)
    A, y, closed = surfaces(1000)
    M = {(k, s): torch.load(f"runs/long/mask_{tag}_H{k}_s{s}.pt") for k in range(3) for s in range(2)}
    means = M[0, 0]["means"]
    m = {k: v["mask"] for k, v in M.items()}
    res = {"alone": {f"H{k} s{s}": v["acc"] for (k, s), v in M.items()}, "overlap": {}, "removed": {}}
    for part, name in ((0, "heads"), (1, "neurons")):
        print(f"-- {name}: shared / smaller set, and what chance gives with the same number per layer")
        keys = list(m)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                p, q = m[a][part], m[b][part]
                small = max(1.0, min(p.sum().item(), q.sum().item()))
                share, chance = (p * q).sum().item() / small, (p.sum(1) * q.sum(1) / p.shape[1]).sum().item() / small
                res["overlap"][f"{name} H{a[0]}s{a[1]} H{b[0]}s{b[1]}"] = [share, chance]
                print(f"   H{a[0]} s{a[1]} ({int(p.sum())}) & H{b[0]} s{b[1]} ({int(q.sum())}): {share:.2f}  chance {chance:.2f}")
        print("   kept per layer", {f"H{k}": m[k, 0][part].sum(1).int().tolist() for k in range(3)})
    gen = torch.Generator().manual_seed(3)

    def remove(name, sets):
        r = accuracy(net, A, y, closed, [1 - t for t in sets], means)
        rnd = [torch.stack([(torch.rand(t.shape[1], generator=gen).argsort() < int(row.sum())).float() for row in t]) for t in sets]
        c = accuracy(net, A, y, closed, [1 - t for t in rnd], means)
        size = [int(t.sum()) for t in sets]
        res["removed"][name] = {"size": size, "result": r, "random same size per layer": c}
        print(f"remove {name:22s} {size}: {r}\n   random, same size:              {c}", flush=True)

    for s in range(2):
        for a, b in ((0, 2), (2, 0), (0, 1), (1, 0), (1, 2), (2, 1)):
            remove(f"H{a} not H{b} (s{s})", [p * (1 - q) for p, q in zip(m[a, s], m[b, s])])
        remove(f"H0 and H2 (s{s})", [p * q for p, q in zip(m[0, s], m[2, s])])
    Path(f"sweeps/masks_{tag}.json").write_text(json.dumps(res))


def strength(net, A, means):
    """Per neuron: how much it moves the vertex states (its variance times the size of its output weights)."""
    got = torch.zeros(L, N)
    hooks = [b.ff[1].register_forward_hook(lambda m, i, o, l=l: got[l].add_((((o - means[1][l]) ** 2) * live[0][..., None]).sum((0, 1)).detach()))
             for l, b in enumerate(net.blocks)]
    live = [None]
    with torch.no_grad():
        for a in A.split(250):
            live[0] = (a.float().sum(-1) > 0).float()
            forward(net, a)
    for h in hooks:
        h.remove()
    return got * torch.stack([(b.ff[2].weight ** 2).sum(0) for b in net.blocks])


def neurons(path, tag, seed, draws=5):
    """Remove neurons only. Controls, averaged over draws: random neurons of the same layers, and random neurons
    outside the set with the nearest strength in the same layer."""
    net, seed = load(path), int(seed)
    A, y, closed = surfaces(1000)
    f = {k: torch.load(f"runs/long/mask_{tag}_H{k}_s{seed}.pt") for k in range(3)}
    means, m = f[0]["means"], {k: v["mask"][1] for k, v in f.items()}
    power, gen, on, res = strength(net, A, means), torch.Generator().manual_seed(seed), torch.ones(L, H), {}

    def uniform(S):
        return torch.stack([(torch.rand(N, generator=gen).argsort() < int(r.sum())).float() for r in S])

    def matched(S):
        out = torch.zeros_like(S)
        for l in range(L):
            rank = power[l].argsort().argsort().float()
            free = S[l] == 0
            for i in S[l].nonzero()[:, 0][torch.randperm(int(S[l].sum()), generator=gen)]:
                if not free.any():
                    break
                j = ((rank - rank[i]).abs() + 8 * torch.rand(N, generator=gen) + 1e6 * ~free).argmin()
                out[l, j], free[j] = 1, False
        return out

    share = lambda S: round(((S * power).sum(1) / power.sum(1)).mean().item(), 2)
    for name, S in (("needed for H0, not H2", m[0] * (1 - m[2])), ("needed for H2, not H0", m[2] * (1 - m[0])),
                    ("needed for both H0 and H2", m[0] * m[2]), ("needed for H1 only", m[1] * (1 - m[0]) * (1 - m[2]))):
        rows = {"set": [S], "random": [uniform(S) for _ in range(draws)], "same strength": [matched(S) for _ in range(draws)]}
        for kind, sets in rows.items():
            r = [accuracy(net, A, y, closed, [on, 1 - q], means) for q in sets]
            t = torch.tensor([[v["closed"], v["bounded"]] for v in r])
            res[f"{name} | {kind}"] = {"size": int(S.sum()), "strength": share(sets[0]), "runs": t.tolist()}
            sd = t.std(0) if len(sets) > 1 else torch.zeros(2, 3)
            show = lambda i: " ".join(f"{t.mean(0)[i, k]:5.1f}" + (f"±{sd[i, k]:4.1f}" if len(sets) > 1 else "") for k in range(3))
            print(f"{name:26s} {int(S.sum()):4d} {kind:14s} strength {share(sets[0]):.2f}  closed {show(0)}  bounded {show(1)}", flush=True)
    Path(f"sweeps/masks_{tag}_neurons_s{seed}.json").write_text(json.dumps(res))


def content(path, tag, seed):
    """What is lost from the final vertex states when a set of neurons is removed? Readers are refitted each time,
    on 700 surfaces with boundary and tested on 300 others. "many neighbours" (6 or more) is the unrelated fact."""
    net, seed = load(path), int(seed)
    A, y, closed = surfaces(1000)
    A, y = A[~closed], y[~closed]
    f = {k: torch.load(f"runs/long/mask_{tag}_H{k}_s{seed}.pt") for k in (0, 2)}
    means, a, b, on = f[0]["means"], f[0]["mask"][1], f[2]["mask"][1], torch.ones(L, H)
    same, edge, there = facts(A)
    touches, big, fit = (same & edge[:, None]).any(-1), A.sum(-1) >= 6, torch.arange(len(A)) < 700
    gen, box, res = torch.Generator().manual_seed(seed), [], {}
    net.norm.register_forward_hook(lambda m, i, o: box.append(i[0]))
    pairs = (there[:, :, None] & there[:, None] & ~torch.eye(40, dtype=bool) & (A == 0) & (y[:, 0] > 1)[:, None, None]).nonzero()
    tr, te = pairs[pairs[:, 0] < 700], pairs[pairs[:, 0] >= 700]
    te = te[torch.randperm(len(te), generator=gen)[:20000]]
    rnd = lambda S: torch.stack([(torch.rand(N, generator=gen).argsort() < int(r.sum())).float() for r in S])
    both, two = a * b, b * (1 - a)
    for name, S in (("nothing", 0 * a), ("needed for both H0 and H2", both), ("  random, same size", rnd(both)), ("needed for H2, not H0", two), ("  random, same size", rnd(two))):
        box.clear()
        torch.manual_seed(0)
        with torch.no_grad():
            for q in A.split(250):
                forward(net, q, [on, 1 - S], means)
        X = torch.cat(box)
        X = (X - X[there].mean(0)) / X[there].std(0).clamp_min(1e-6)
        row = {}
        for label, fact, use in (("piece has boundary", touches, y[:, 2] > 0), ("on boundary", edge, y[:, 0] > 0), ("many neighbours", big, y[:, 0] > 0)):
            p, t = there & (fit & use)[:, None], there & (~fit & use)[:, None]
            P = torch.cat([X[p], torch.ones(int(p.sum()), 1)], 1)
            w = torch.linalg.solve(P.T @ P + 10 * torch.eye(D + 1), P.T @ (fact[p].float() * 2 - 1))
            row[label] = auc(X[t] @ w[:-1], fact[t])
        p, t = there & fit[:, None], there & ~fit[:, None]            # numbers: share of variance explained
        P = torch.cat([X[p], torch.ones(int(p.sum()), 1)], 1)
        for label, goal in (("1/size of piece", 1 / (same & there[:, None]).sum(-1).clamp_min(1)), ("number of neighbours", A.float().sum(-1))):
            w = torch.linalg.solve(P.T @ P + 10 * torch.eye(D + 1), P.T @ goal[p])
            row[label] = 1 - ((X[t] @ w[:-1] + w[-1] - goal[t]) ** 2).mean().item() / goal[t].var().item()
        W, c = (torch.randn(D, 32) / 32).requires_grad_(), torch.zeros(2, requires_grad=True)
        opt = torch.optim.Adam([W, c], lr=3e-3)
        sim = lambda p: ((X[p[:, 0], p[:, 1]] @ W) * (X[p[:, 0], p[:, 2]] @ W)).sum(-1) * c[1].exp() + c[0]
        for _ in range(400):
            p = tr[torch.randint(len(tr), (2048,))]
            loss = F.binary_cross_entropy_with_logits(sim(p), same[p[:, 0], p[:, 1], p[:, 2]].float())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            row = {"same piece": auc(sim(te), same[te[:, 0], te[:, 1], te[:, 2]]), **row}
        res[f"{len(res)} {name.strip()}"] = row
        print(f"remove {name:26s} {int(S.sum()):4d}  " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
    Path(f"sweeps/masks_{tag}_content_s{seed}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    if sys.argv[1] == "learn":
        path, tag, k, seed = sys.argv[2:6]
        sys.argv = sys.argv[:1]
        learn(path, tag, int(k), int(seed))
    elif sys.argv[1] == "neurons":
        neurons(*sys.argv[2:5])
    elif sys.argv[1] == "content":
        content(*sys.argv[2:5])
    else:
        compare(*sys.argv[2:4])

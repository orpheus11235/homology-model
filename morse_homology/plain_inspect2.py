"""Follow-ups to plain_inspect.py.

    python plain_inspect2.py late CKPT     # switch off all attention (or feed-forward) from layer k to the end
    python plain_inspect2.py reuse CKPT TAG LAYER    # erase it round by round until it cannot be read
    python plain_inspect2.py erase CKPT    # erase the "which piece am I in" signal from the vertex states

The piece signal = the 32 directions that best tell whether two non-neighbours share a piece, learned on
training surfaces. Controls: 32 random directions, and the 32 directions of largest variance."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from plain_inspect import D, L, TAG, auc, facts, load, run, surfaces
from plain_transformer import DATA

path = sys.argv[2]
torch.set_num_threads(2)
torch.manual_seed(5)
net = load(path)
A, y, closed = surfaces(1000)
total, count, res = {}, {}, {}


def collect(kind, l, t, node):
    total[kind, l] = total.get((kind, l), 0) + (t * node[..., None]).sum((0, 1))
    count[kind, l] = count.get((kind, l), 0) + node.sum()
    return t


def report(name, o, extra=""):
    acc = torch.stack([p.argmax(-1) == y[:, k] for k, p in enumerate(o)], 1).float()
    res[name] = {n: acc[m].mean(0).tolist() for n, m in (("closed", closed), ("bounded", ~closed))}
    print(f"{name:32s}", "  ".join(n + " " + " ".join(f"{100 * v:5.1f}" for v in r) for n, r in res[name].items()), extra, flush=True)


def late():
    report("intact", run(net, A, collect))
    mean = {k: total[k] / count[k] for k in total}
    for kind in ("att", "ff"):
        for k in range(L - 1, 0, -1):
            report(f"no {kind} from layer {k} on", run(net, A, lambda q, l, t, node: mean[q, l].expand_as(t) if q == kind and l >= k else t))


def erase():
    TA, ty = torch.load(DATA)["train"]
    i = (ty[:, 0] > 1).nonzero()[:700, 0]
    TA = TA[i]
    same, _, there = facts(TA)
    states = {}
    run(net, TA, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
    pairs = (there[:, :, None] & there[:, None] & ~torch.eye(40, dtype=bool) & (TA == 0)).nonzero()
    report("intact", run(net, A))
    for l in (2, 3, 4):
        X = torch.cat(states[l])
        mu = X[there].mean(0)
        C = torch.cov(X[there].T)
        W, c = (torch.randn(D, 32) / 32).requires_grad_(), torch.zeros(2, requires_grad=True)
        opt = torch.optim.Adam([W, c], lr=3e-3)
        Z = (X - mu) / X[there].std()
        for _ in range(500):
            p = pairs[torch.randint(len(pairs), (2048,))]
            s = ((Z[p[:, 0], p[:, 1]] @ W) * (Z[p[:, 0], p[:, 2]] @ W)).sum(-1) * c[1].exp() + c[0]
            loss = F.binary_cross_entropy_with_logits(s, same[p[:, 0], p[:, 1], p[:, 2]].float())
            opt.zero_grad(); loss.backward(); opt.step()
        rand = lambda: torch.linalg.qr(torch.randn(D, 32))[0]
        for name, Q in (("piece signal", torch.linalg.qr(W.detach())[0]), ("random a", rand()), ("random b", rand()),
                        ("largest variance", torch.linalg.eigh(C)[1][:, -32:])):
            share = (torch.trace(Q.T @ C @ Q) / torch.trace(C)).item()
            report(f"before layer {l}: {name}", run_erased(l, Q, mu), f"variance removed {share:.2f}")


def run_erased(layer, Q, mu):
    """Change the state entering `layer` in place, through the watch hook."""
    def watch(l, x, node, start):
        if l == layer:
            x -= ((x - mu) @ Q @ Q.T) * node[..., None]
    return run(net, A, watch=watch)


def reuse():
    """Erase "same piece" 16 directions at a time, refitting the reader after each round, and watch H_0 and H_2.
    Control at each size: PCA directions chosen at random to remove about the same variance."""
    TA, ty = torch.load(DATA)["train"]
    TA = TA[(ty[:, 0] > 1).nonzero()[:900, 0]]
    same, _, there = facts(TA)
    states = {}
    run(net, TA, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
    pairs = (there[:, :, None] & there[:, None] & ~torch.eye(40, dtype=bool) & (TA == 0)).nonzero()
    fit, held = pairs[pairs[:, 0] < 600], pairs[pairs[:, 0] >= 600]
    held = held[torch.randperm(len(held))[:20000]]
    truth = same[held[:, 0], held[:, 1], held[:, 2]]
    report("intact", run(net, A))
    l = int(sys.argv[4])
    X = torch.cat(states[l])
    mu = X[there].mean(0)
    X = (X - mu) * there[..., None]
    C = torch.cov(X[there].T)
    vals, vecs = torch.linalg.eigh(C)

    def reader(Q):
        """Best 16-dimensional reader of "same piece" after Q is erased, in whitened coordinates."""
        P = torch.eye(D) - Q @ Q.T
        e, V = torch.linalg.eigh(P @ C @ P)
        keep = e > 1e-5 * e.max()
        S = V[:, keep] / e[keep].sqrt()
        Z = X @ P @ S
        W, c = (torch.randn(S.shape[1], 16) / 10).requires_grad_(), torch.zeros(2, requires_grad=True)
        opt = torch.optim.Adam([W, c], lr=1e-2)
        sim = lambda p: ((Z[p[:, 0], p[:, 1]] @ W) * (Z[p[:, 0], p[:, 2]] @ W)).sum(-1) * c[1].exp() + c[0]
        for _ in range(400):
            p = fit[torch.randint(len(fit), (2048,))]
            loss = F.binary_cross_entropy_with_logits(sim(p), same[p[:, 0], p[:, 1], p[:, 2]].float())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            return P @ S @ W, auc(sim(held), truth)

    Q = torch.zeros(D, 0)
    W, score = reader(Q)
    print(f"layer {l}: same-piece readable at start {score:.3f}", flush=True)
    for k in range(1, 7):
        Q = torch.linalg.qr(torch.cat([Q, W], 1))[0]
        share = (torch.trace(Q.T @ C @ Q) / torch.trace(C)).item()
        W, score = reader(Q)
        report(f"L{l} piece signal, {16 * k} dims", run_erased(l, Q, mu), f"variance removed {share:.2f}  still readable {score:.3f}")
        picks = torch.stack([torch.randperm(D)[:16 * k] for _ in range(5000)])
        got = vals[picks].sum(1) / vals.sum()
        for c, j in enumerate((got - share).abs().argsort()[:2].tolist()):
            R = vecs[:, picks[j]]
            report(f"L{l} control {c}, {16 * k} dims", run_erased(l, R, mu), f"variance removed {got[j]:.2f}  still readable {reader(R)[1]:.3f}")


{"late": late, "erase": erase, "reuse": reuse}[sys.argv[1]]()
Path(f"sweeps/inspect_{sys.argv[1]}{TAG}.json").write_text(json.dumps(res))

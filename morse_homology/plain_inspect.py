"""Look inside a trained plain transformer for modular structure.

    python plain_inspect.py ablate CKPT      # switch off one head / feed-forward layer at a time
    python plain_inspect.py size CKPT        # does each vertex carry 1/(size of its piece)?
    python plain_inspect.py probe CKPT       # what can be read off each vertex, against an untrained network

"Switch off" = replace the part's output by its average over real vertices of all inspected surfaces.
Control: a random 32-dimensional slice of the same layer's attention output instead of a head."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from plain_long import MarkedPlain
from plain_transformer import DATA, SLOTS, SIZES, Plain

L, H, D = 6, 4, 128
TAG = "_" + sys.argv[3] if len(sys.argv) > 3 else ""      # optional third argument: label for the output file


def load(path):
    if path == "untrained":
        return Plain(D, L, H, strict=True).eval()
    s = torch.load(path)
    s = s.get("ema", s)
    net = (MarkedPlain(D, L, H) if "mark.weight" in s else Plain(D, L, H, strict=True)).eval()
    net.load_state_dict(s)
    return net


@torch.no_grad()
def run(net, A, edit=None, watch=None, seed=0):
    """Plain.forward written out. edit(kind, layer, tensor, node) may change a part's output:
    kind 'att' = the heads' outputs side by side (B, n, 128), kind 'ff' = feed-forward output.
    watch(layer, x, node, start) sees the vertex states before layer 0..L-1 and at the end."""
    gen, outs = torch.Generator().manual_seed(seed), []
    for start in range(0, len(A), 250):
        a = A[start:start + 250].float()
        node = (a.sum(-1) > 0).float()
        B, n = node.shape
        slot = torch.rand(B, SLOTS, generator=gen).argsort(-1)[:, :n]
        row = torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), a)
        x = net.embed(torch.cat([F.one_hot(slot, SLOTS).float(), row], -1) * node[..., None])
        if hasattr(net, "mark"):
            single = a * ((a @ a) == 1)
            x = x + net.mark(torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), single))
        bias = torch.log(node)[:, None, None]
        for l, b in enumerate(net.blocks):
            if watch:
                watch(l, x, node, start)
            q, k, v = b.qkv(b.n1(x)).view(B, n, 3, H, -1).permute(2, 0, 3, 1, 4)
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, n, D)
            x = x + b.out(edit("att", l, z, node) if edit else z)
            f = b.ff(b.n2(x))
            x = x + (edit("ff", l, f, node) if edit else f)
        if watch:
            watch(L, x, node, start)
        outs.append(net.head((net.norm(x) * node[..., None]).sum(1) / 16))
    return torch.cat(outs).split(SIZES, -1)


def surfaces(per_kind):
    A, y = torch.load(DATA)["val"]
    closed = y[:, 0] == y[:, 2]
    i = torch.cat([closed.nonzero()[:per_kind, 0], (~closed).nonzero()[:per_kind, 0]])
    return A[i], y[i], closed[i]


def ablate(path):
    net = load(path)
    A, y, closed = surfaces(1000)
    total, count = {}, {}

    def collect(kind, l, t, node):
        total[kind, l] = total.get((kind, l), 0) + (t * node[..., None]).sum((0, 1))
        count[kind, l] = count.get((kind, l), 0) + node.sum()
        return t

    def measure(edit):
        o = run(net, A, edit)
        acc = torch.stack([p.argmax(-1) == y[:, k] for k, p in enumerate(o)], 1).float()
        ce = torch.stack([F.cross_entropy(p, y[:, k], reduction="none") for k, p in enumerate(o)], 1)
        return {n: {"acc": acc[m].mean(0).tolist(), "loss": ce[m].mean(0).tolist()} for n, m in (("closed", closed), ("bounded", ~closed))}

    res = {"intact": measure(collect)}
    ref = run(net, A[:250], None)
    torch.manual_seed(0)
    direct = [net(A[:250].float(), (A[:250].sum(-1) > 0).float()) for _ in range(1)][0]
    print("rewritten forward vs original, share of equal answers (slots differ):",
          [round((a.argmax(-1) == b.argmax(-1)).float().mean().item(), 3) for a, b in zip(ref, direct)])
    mean = {k: total[k] / count[k] for k in total}

    def off(kind, layer, basis):                   # remove the part of the output lying in `basis`
        def edit(k, l, t, node):
            return t - (t - mean[k, l]) @ basis @ basis.T if (k, l) == (kind, layer) else t
        return edit

    eye, gen = torch.eye(D), torch.Generator().manual_seed(1)
    for l in range(L):
        for h in range(H):
            res[f"L{l}H{h}"] = measure(off("att", l, eye[:, h * 32:(h + 1) * 32]))
        for r in range(2):
            q = torch.linalg.qr(torch.randn(D, D, generator=gen))[0][:, :32]
            res[f"L{l}random{r}"] = measure(off("att", l, q))
        res[f"L{l}ff"] = measure(off("ff", l, eye))
    show = lambda r: "  ".join(n + " " + " ".join(f"{100 * v:5.1f}" for v in r[n]["acc"]) for n in ("closed", "bounded"))
    for k, r in res.items():
        print(f"{k:11s}", show(r), flush=True)
    Path(f"sweeps/inspect_ablate{TAG}.json").write_text(json.dumps(res))


def facts(A):
    """Per surface: piece label of each vertex, and whether it is on the boundary (its neighbours form a path)."""
    a = A.float()
    n = a.shape[-1]
    reach = ((a + torch.eye(n)) > 0).float()
    for _ in range(6):
        reach = ((reach @ reach) > 0).float()
    deg, inner = a.sum(-1), torch.einsum("bij,bjk,bik->bi", a, a, a) / 2
    return reach.bool(), inner < deg, deg > 0


def auc(s, t):
    r = torch.empty(len(s)).scatter_(0, s.argsort(), torch.arange(1, len(s) + 1.0))
    p = t.sum().item()
    return ((r[t].sum() - p * (p + 1) / 2) / (p * (len(t) - p))).item()


def probe(path):
    A, y, closed = surfaces(1000)
    A, y = A[~closed], y[~closed]
    same, edge, there = facts(A)
    # a piece's own label, and check the facts against the independently computed answers
    pieces = torch.stack([torch.unique(same[i][there[i]].long(), dim=0).shape[0] * torch.ones(()) for i in range(len(A))])
    bordered = torch.stack([torch.unique(same[i][there[i] & edge[i]].long(), dim=0).shape[0] * torch.ones(()) for i in range(len(A))])
    print("facts agree with labels:", (pieces == y[:, 0]).float().mean().item(), (bordered == y[:, 0] - y[:, 2]).float().mean().item())
    touches = (same & edge[:, None]).any(-1)       # my piece has a boundary somewhere
    many = y[:, 0] > 1
    res = {}
    for name in (path, "untrained"):
        torch.manual_seed(5)
        states = {}
        run(load(name), A, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
        for l in range(L + 1):
            X = torch.cat(states[l])
            X = (X - X[there].mean(0)) / X[there].std(0).clamp_min(1e-6)
            fit = torch.arange(len(A)) < 700
            row = []
            for fact, use in ((edge, torch.ones(len(A), dtype=bool)), (touches, y[:, 2] > 0)):     # ridge regression, tested on other surfaces
                tr, te = there & (fit & use)[:, None], there & (~fit & use)[:, None]
                P = torch.cat([X[tr], torch.ones(int(tr.sum()), 1)], 1)
                w = torch.linalg.solve(P.T @ P + 10 * torch.eye(D + 1), P.T @ (fact[tr].float() * 2 - 1))
                row.append(auc(X[te] @ w[:-1], fact[te]))
            # are two vertices in the same piece? learned 32-d projection, similarity = dot product
            ids = lambda s: (there[:, :, None] & there[:, None] & ~torch.eye(40, dtype=bool) & (A == 0) & (many & s)[:, None, None]).nonzero()
            tr, te = ids(fit), ids(~fit)
            te = te[torch.randperm(len(te))[:20000]]
            W = (torch.randn(D, 32) / 32).requires_grad_()
            c = torch.zeros(2, requires_grad=True)
            opt = torch.optim.Adam([W, c], lr=3e-3)
            sim = lambda p: ((X[p[:, 0], p[:, 1]] @ W) * (X[p[:, 0], p[:, 2]] @ W)).sum(-1) * c[1].exp() + c[0]
            for _ in range(300):
                p = tr[torch.randint(len(tr), (2048,))]
                loss = F.binary_cross_entropy_with_logits(sim(p), same[p[:, 0], p[:, 1], p[:, 2]].float())
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                row.append(auc(sim(te), same[te[:, 0], te[:, 1], te[:, 2]]))
            res[f"{'trained' if name == path else name} before layer {l}"] = row
            print(f"{'trained' if name == path else name:9s} after {l} layers: on boundary {row[0]:.3f}  piece has boundary {row[1]:.3f}  same piece (non-neighbours) {row[2]:.3f}", flush=True)
    Path(f"sweeps/inspect_probe{TAG}.json").write_text(json.dumps(res))


def size(path):
    """After each layer: how well a linear readout of a vertex gives 1/(size of its piece). The sum is the number of pieces."""
    A, y, closed = surfaces(1000)
    A = A[~closed]
    same, _, there = facts(A)
    goal, fit = 1 / (same & there[:, None]).sum(-1).clamp_min(1), torch.arange(len(A)) < 700
    torch.manual_seed(5)
    for name, net in (("untrained", MarkedPlain(D, L, H)), ("trained", load(path))):
        states = {}
        run(net, A, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
        for l in range(L + 1):
            X = torch.cat(states[l])
            X = (X - X[there].mean(0)) / X[there].std(0).clamp_min(1e-6)
            p, t = there & fit[:, None], there & ~fit[:, None]
            P = torch.cat([X[p], torch.ones(int(p.sum()), 1)], 1)
            w = torch.linalg.solve(P.T @ P + 10 * torch.eye(D + 1), P.T @ goal[p])
            r2 = 1 - ((X[t] @ w[:-1] + w[-1] - goal[t]) ** 2).mean() / goal[t].var()
            print(f"{name:9s} after {l} layers: 1/(size of piece), share of variation explained {r2:.3f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    {"ablate": ablate, "probe": probe, "size": size}[sys.argv[1]](sys.argv[2])

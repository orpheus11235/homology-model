"""Is the design inside the two 12-layer transformers (HYPOTHESES.md, 84-86)?

    python plain_probe.py probes pairs|vertex     # what can a linear readout recover, trained against untrained
    python plain_probe.py heads  pairs|vertex     # which answers need which attention head

Heights are the slot numbers, which the input carries, so the design's labels are defined for whatever slots are drawn.
Uses the validation surfaces of data/plain.pt (14-40 vertices).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from neural_single import SLOTS, arrange, targets
from plain_long import MarkedPlain
from plain_pairs import PairPlain

OUT = Path("sweeps/plain_probe")


def load(kind, trained):
    torch.manual_seed(7)
    net = PairPlain(64, 12) if kind == "pairs" else MarkedPlain(128, 12)
    if trained:
        name = "plain_pairs_d64_L12" if kind == "pairs" else "plain_marked_d128_L12"
        net.load_state_dict(torch.load(f"runs/long/{name}_final.pt"))
    return net.eval()


def states(net, kind, A, boundary, present, slot):
    """The networks' own forward passes with the slots given, keeping the tokens after every layer."""
    B, n = present.shape
    at = F.one_hot(slot, SLOTS).float()
    if kind == "pairs":
        x = net.embed(torch.cat([at[:, :, None].expand(B, n, n, SLOTS), at[:, None].expand(B, n, n, SLOTS),
                                 A[..., None], boundary[..., None], torch.eye(n).expand(B, n, n)[..., None]], -1))
        out = [x]
        for layer in net.layers:
            x = layer(x, present > 0)
            out.append(x)
        pooled = (net.norm(x[:, range(n), range(n)]) * present[..., None]).sum(1) / 16
    else:
        place = lambda M: torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), M)
        x = net.embed(torch.cat([at, place(A)], -1) * present[..., None]) + net.mark(place(boundary))
        out = [x]
        bias = torch.log(present)[:, None, None]
        for block in net.blocks:
            x = block(x, bias)
            out.append(x)
        pooled = (net.norm(x) * present[..., None]).sum(1) / 16
    return out, [o.argmax(-1) for o in net.head(pooled).split((5, 20, 5), -1)]


def batches(count, start=0, size=20):
    """Validation surfaces of similar size together, in the slots used for every model."""
    A, y = torch.load("data/plain.pt")["val"]
    pick = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[start:start + count]
    pick = pick[(A[pick].sum(-1) > 0).sum(-1).argsort()]
    gen = torch.Generator().manual_seed(1)
    for i in pick.split(size):
        yield (*arrange(A[i].float(), gen), y[i])


def quantities(A, boundary, present):
    """Vertex quantities (B, n) and pair quantities as (values (B, n, n), which pairs are compared)."""
    B, n = present.shape
    is_min, saddle, is_max, _ = targets(A, boundary, present)
    eye = torch.eye(n)
    piece = ((A + eye) > 0).float()
    for _ in range(6):
        piece = (piece @ piece).clamp(max=1)
    piece = piece * present[:, :, None] * present[:, None, :]
    size = piece.sum(-1).clamp(min=1)
    low = A * torch.tril(torch.ones(n, n), -1)
    end = torch.where(low.amax(-1) > 0, low.argmax(-1), torch.arange(n).expand(B, n))
    for _ in range(6):
        end = end.gather(1, end)
    is_end = F.one_hot(end, n).float()
    reach = (low @ is_end).clamp(max=1)
    joined = ((reach * saddle[:, :, None]).transpose(1, 2) @ reach).clamp(max=1) * (1 - eye)
    # per piece: chi = sum of (1 - pieces of lower link + loops); H_2 = closed; H_1 = 1 + H_2 - chi
    from neural_single import exact_ranks, point_answers
    b, v = present.nonzero(as_tuple=True)
    b0, b1 = exact_ranks(*point_answers(A, b, v))
    term = torch.zeros(B, n)
    term[b, v] = (1 - b0 + b1).float()
    chi = (piece @ term[..., None])[..., 0]
    closed = 1 - ((piece @ boundary.amax(-1)[..., None])[..., 0] > 0).float()
    vertex = {"is a minimum": is_min, "is a saddle": saddle, "is a maximum": is_max, "is on the boundary": boundary.amax(-1),
              "share of H_0 (1/size)": 1 / size, "share of H_1": (1 + closed - chi) / size, "share of H_2": closed / size}
    both = present[:, :, None] * present[:, None, :] * (1 - eye)
    mins = is_min[:, :, None] * is_min[:, None, :]
    pair = {"same piece": (piece, both), "w is a lower neighbour of v": ((low > 0).float(), both),
            "v's steepest path ends at w (among minima of v's piece)": (is_end, both * piece * is_min[:, None, :] * (1 - is_min[:, :, None])),
            "a saddle joins minima v and w (same piece)": (joined, both * piece * mins)}
    return vertex, pair


def auc(score, truth):
    order = score.argsort()
    rank = torch.empty_like(score, dtype=torch.double)
    rank[order] = torch.arange(1, len(score) + 1, dtype=torch.double)
    pos = truth.sum().item()
    return ((rank[truth > 0].sum() - pos * (pos + 1) / 2) / max(1, pos * (len(truth) - pos))).item()


def readout(x, y, xt, yt, binary):
    """A linear readout fitted on (x, y), scored on (xt, yt): area under the curve, or share of variation explained."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x, xt = (x - mean) / std, (xt - mean) / std
    x, xt = torch.cat([x, torch.ones(len(x), 1)], 1), torch.cat([xt, torch.ones(len(xt), 1)], 1)
    if binary:
        w = torch.zeros(x.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(x @ w, y) + 1e-4 * w @ w
            loss.backward()
            return loss
        opt.step(closure)
        return auc((xt @ w).detach(), yt)
    w = torch.linalg.solve(x.T @ x + 1e-2 * torch.eye(x.shape[1]), x.T @ y)
    return (1 - ((xt @ w - yt) ** 2).mean() / yt.var()).item()


@torch.no_grad()
def collect(net, kind, count, start, per_surface=60):
    """Tokens after every layer, with their quantities: all vertex tokens, and a sample of the pairs each question compares."""
    gen = torch.Generator().manual_seed(start + 5)
    X, Y, right = {}, {}, []
    for A, boundary, present, slot, y in batches(count, start):
        out, said = states(net, kind, A, boundary, present, slot)
        right.append(torch.stack(said, 1) == y)
        vertex, pair = quantities(A, boundary, present)
        b, v = present.nonzero(as_tuple=True)
        where = {"vertex": (b, v, v)}
        if kind == "pairs":
            for name, (_, among) in pair.items():
                w = torch.rand(among.shape, generator=gen) * among
                top = w.flatten(1).topk(per_surface).indices
                keep = w.flatten(1).gather(1, top) > 0
                rows = torch.arange(len(y))[:, None].expand_as(top)[keep]
                top = top[keep]
                where[name] = (rows, top // present.shape[1], top % present.shape[1])
        for name, (i, j, k) in where.items():
            tokens = torch.stack([o[i, j, k] if kind == "pairs" else o[i, j] for o in out], 1)
            X.setdefault(name, []).append(tokens)
            if name == "vertex":
                for q, t in vertex.items():
                    Y.setdefault(q, []).append(t[i, j])
            else:
                Y.setdefault(name, []).append(pair[name][0][i, j, k])
    return ({k: torch.cat(v) for k, v in X.items()}, {k: torch.cat(v) for k, v in Y.items()},
            torch.cat(right).float())


def probes(kind):
    res = {}
    for trained in (True, False):
        net = load(kind, trained)
        X, Y, right = collect(net, kind, 400, 0)
        Xt, Yt, _ = collect(net, kind, 200, 400)
        if trained:
            print("accuracy on these surfaces (H_0, H_1, H_2):", [round(v, 3) for v in right.mean(0).tolist()], flush=True)
        for q, y in Y.items():
            key = q if q in X else "vertex"
            binary = bool(((y == 0) | (y == 1)).all()) and "share" not in q
            scores = [readout(X[key][:, l], y, Xt[key][:, l], Yt[q], binary) for l in range(X[key].shape[1])]
            r = res.setdefault(q, {"measure": "AUC" if binary else "variation explained", "examples": len(y)})
            r["trained" if trained else "untrained"] = [round(s, 3) for s in scores]
            best = max(range(len(scores)), key=scores.__getitem__)
            print(f"{'trained  ' if trained else 'untrained'} {q}: best {scores[best]:.3f} after layer {best}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"probes_{kind}.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------ switching heads off


def heads_of(net, kind):
    if kind == "pairs":
        return {f"layer {l + 1} {name}": getattr(layer, name) for l, layer in enumerate(net.layers) for name in ("row", "col", "diag")}
    return {f"layer {l + 1}": block for l, block in enumerate(net.blocks)}


def switch_off(module, kind, which):
    """Replace the output of the given heads of one attention module by their average over the batch's tokens."""
    def forward(x, mask):
        g, k, d = x.shape
        inp = module.norm(x) if kind == "pairs" else module.n1(x)
        q, key, v = module.qkv(inp).view(g, k, 3, module.heads, -1).permute(2, 0, 3, 1, 4)
        if kind == "pairs":
            exists = mask
            attn = torch.where(mask, 0.0, -1e9)[:, None, None, :]
        else:
            exists, attn = mask[:, 0, 0] > -1e8, mask
        y = F.scaled_dot_product_attention(q, key, v, attn_mask=attn)
        w = exists.float()[:, None, :, None]
        mean = (y * w).sum((0, 2), keepdim=True) / w.sum()
        y = y.clone()
        for h in which:
            y[:, h] = mean[:, h]
        y = module.out(y.transpose(1, 2).reshape(g, k, d))
        if kind == "pairs":
            return y
        x = x + y
        return x + module.ff(module.n2(x))
    module.forward = forward


@torch.no_grad()
def heads(kind, count=200):
    net = load(kind, True)
    data = list(batches(count, 0))

    def accuracy():
        ok = [torch.stack(states(net, kind, A, bd, pr, sl)[1], 1) == y for A, bd, pr, sl, y in data]
        return torch.cat(ok).float().mean(0).tolist()
    base = accuracy()
    print("nothing off:", [round(v, 3) for v in base], flush=True)
    res = {"nothing": base}
    for name, module in heads_of(net, kind).items():
        for which in [(0, 1, 2, 3), (0,), (1,), (2,), (3,)]:
            switch_off(module, kind, which)
            label = f"{name} all heads" if len(which) > 1 else f"{name} head {which[0] + 1}"
            res[label] = accuracy()
            del module.forward
            drop = [b - a for a, b in zip(res[label], base)]
            if max(drop) > 0.02:
                print(f"{label}: loses {[round(100 * v) for v in drop]} points (H_0, H_1, H_2)", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"heads_{kind}.json").write_text(json.dumps(res, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probes", "heads"])
    ap.add_argument("kind", choices=["pairs", "vertex"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    (probes if a.cmd == "probes" else heads)(a.kind)

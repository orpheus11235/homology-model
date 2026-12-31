"""A plain transformer with the same kind of tokens as neural_compiled.py, trained on the final answers only
(HYPOTHESES.md, 83). Safe to stop and rerun: it continues from its last checkpoint.

    python plain_pairs.py train
    python plain_pairs.py test

One token per ordered pair of vertices (u, w), in random slots: the two slot numbers, whether u and w share an edge,
whether that edge is on the boundary, and whether u = w. Fixed attention masks: a token attends to the pairs with the same
u, to the pairs with the same w, and the vertex tokens (u, u) also to each other. Same training surfaces and test sets as
the marked plain transformer (plain_long.py).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from plain_long import LONG, unpack
from plain_transformer import DATA, SIZES, SLOTS

OUT = Path("runs/long")


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x, keys):
        """x: (groups, tokens, d); tokens see each other within a group. keys: which tokens exist."""
        g, k, d = x.shape
        q, key, v = self.qkv(self.norm(x)).view(g, k, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, key, v, attn_mask=torch.where(keys, 0.0, -1e9)[:, None, None, :])
        return self.out(y.transpose(1, 2).reshape(g, k, d))


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.row, self.col, self.diag = Attention(d, heads), Attention(d, heads), Attention(d, heads)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, present):
        B, n, _, d = x.shape
        keys = present[:, None, :].expand(B, n, n).reshape(B * n, n)
        x = x + self.row(x.reshape(B * n, n, d), keys).view(B, n, n, d)
        x = x + self.col(x.transpose(1, 2).reshape(B * n, n, d), keys).view(B, n, n, d).transpose(1, 2)
        i = torch.arange(n)
        vertex = x[:, i, i]
        x = x.clone()
        x[:, i, i] = vertex + self.diag(vertex, present)
        return x + self.ff(x)


class PairPlain(nn.Module):
    def __init__(self, d=64, layers=8, heads=4):
        super().__init__()
        self.embed = nn.Linear(2 * SLOTS + 3, d)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, sum(SIZES)))

    def forward(self, A):
        B, n = A.shape[:2]
        present = A.sum(-1) > 0
        boundary = A * ((A @ A) == 1)
        slot = torch.rand(B, SLOTS).argsort(-1)[:, :n]
        at = F.one_hot(slot, SLOTS).float()
        x = self.embed(torch.cat([at[:, :, None].expand(B, n, n, SLOTS), at[:, None].expand(B, n, n, SLOTS),
                                  A[..., None], boundary[..., None], torch.eye(n).expand(B, n, n)[..., None]], -1))
        for layer in self.layers:
            x = layer(x, present)
        i = torch.arange(n)
        pooled = (self.norm(x[:, i, i]) * present[..., None]).sum(1) / 16
        return self.head(pooled).split(SIZES, -1)


@torch.no_grad()
def score(net, A, y, batch=50):
    ok = torch.cat([torch.stack([o.argmax(-1) == b[:, k] for k, o in enumerate(net(a.float()))], 1)
                    for a, b in zip(A.split(batch), y.split(batch))])
    return [round(v, 4) for v in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]


def train(a):
    torch.manual_seed(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt, log = OUT / f"{a.name}.ckpt", Path(f"sweeps/{a.name}_log.jsonl")
    d, val = torch.load(LONG), tuple(x[:600] for x in torch.load(DATA)["val"])
    net = PairPlain(a.d, a.layers)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    step = 0
    if ckpt.exists():
        s = torch.load(ckpt)
        net.load_state_dict(s["net"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
    torch.manual_seed(1_000_003 * a.seed + step)
    begin, t0, losses = step, time.time(), []
    while step < a.max_steps:
        for p in opt.param_groups:
            p["lr"] = a.lr * min(1.0, (step - begin + 1) / 300)
        lo = torch.randint(len(d["y"]) - 4 * a.batch, ()).item()            # surfaces of nearly equal size
        i = lo + torch.randperm(4 * a.batch)[:a.batch]
        y = d["y"][i]
        loss = sum(F.cross_entropy(o, y[:, k]) for k, o in enumerate(net(unpack(d["bits"][i], int(d["n"][i].max())))))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, max(0.001, 1 - (step + 1) / (step + 10)))
        losses.append(loss.item())
        step += 1
        if step % a.every == 0 or step == a.max_steps:
            rec = {"step": step, "loss": round(sum(losses) / len(losses), 4), "val": score(ema, *val),
                   "sec_per_step": round((time.time() - t0) / (step - begin), 3), "clock": time.strftime("%m-%d %H:%M")}
            losses = []
            print(json.dumps(rec), flush=True)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
            os.replace(tmp, ckpt)
            torch.save(ema.state_dict(), OUT / f"{a.name}_final.pt")
            if rec["val"][3] >= 0.995:
                break


def test(a):
    torch.manual_seed(1)
    net = PairPlain(a.d, a.layers)
    net.load_state_dict(torch.load(OUT / f"{a.name}_final.pt"))
    net.eval()
    data = torch.load(DATA)
    res = {"parameters": sum(p.numel() for p in net.parameters())}
    for split in ("test", "large"):
        res[split] = score(net, *data[split], batch=25)
        print(split, "H0 H1 H2 all", res[split], flush=True)
    Path(f"sweeps/{a.name}_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test"])
    ap.add_argument("--name", default="plain_pairs_d64_L8")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    (train if a.cmd == "train" else test)(a)

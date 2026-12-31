"""Train the plain transformer until it solves the task (final answers only). Safe to stop and rerun:
it continues from its last checkpoint.

    python plain_long.py data
    python plain_long.py train --init runs/plain_d128_L6_s0.pt --threads 8
    python plain_long.py triangles && python plain_long.py train --input triangles --name plain_tri_d128_L6
    python plain_long.py train --finish 10000        # last phase: learning rate falls to zero

The learning rate is constant, so no run length has to be fixed in advance; scores are for a running
average of the weights. Stops by itself at 99.5% on validation surfaces (never looks at the test set)."""
import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_model.flag_data import examples
from plain_transformer import DATA, SIZES, SLOTS, Plain, score

LONG, OUT = Path("data/plain_long.pt"), Path("runs/long")
SEEDS = range(600_000, 600_600)      # separate from the seeds of every other data set


def pack(args):
    """Bit-packed adjacency matrices: 200 bytes a graph."""
    ex, _ = examples((*args, 14, 40, True))
    A = torch.zeros(len(ex), 1600, dtype=torch.uint8)
    for i, (edges, _, _) in enumerate(ex):
        e = torch.tensor(edges)
        A[i, e[:, 0] * 40 + e[:, 1]] = A[i, e[:, 1] * 40 + e[:, 0]] = 1
    bits = (A.view(len(ex), 200, 8) << torch.arange(8, dtype=torch.uint8)).sum(-1).to(torch.uint8)
    return bits.numpy(), [e[1] for e in ex], [e[2] for e in ex]


def make_data(workers):
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(pack, [(500, s) for s in SEEDS], chunksize=2)
    bits = torch.cat([torch.from_numpy(p[0]) for p in parts])
    n = torch.tensor([v for p in parts for v in p[1]])
    y = torch.tensor([v for p in parts for v in p[2]])
    order = n.argsort(stable=True)                 # similar sizes together: less padding, faster
    LONG.parent.mkdir(exist_ok=True)
    torch.save({"bits": bits[order], "n": n[order], "y": y[order]}, LONG)
    print(len(y), "surfaces saved")


def unpack(bits, n):
    A = (bits[..., None] >> torch.arange(8, dtype=torch.uint8)) & 1
    return A.view(-1, 40, 40)[:, :n, :n].float()


TRI = Path("data/plain_long_tri.pt")


def list_triangles(A, width):
    """(B, n, n) adjacency -> (B, width, 3) vertex triples a < b < c, padded with 255, and their number."""
    n = A.shape[-1]
    up = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    E = A.bool() & up
    b, i, j, k = (E[:, :, :, None] & E[:, None, :, :] & E[:, :, None, :]).nonzero(as_tuple=True)
    count = torch.bincount(b, minlength=len(A))
    place = torch.arange(len(b)) - (count.cumsum(0) - count)[b]
    out = torch.full((len(A), width, 3), 255, dtype=torch.uint8)
    out[b, place] = torch.stack([i, j, k], 1).to(torch.uint8)
    return out, count


def make_triangles(threads, width=100):
    torch.set_num_threads(threads)
    d, small = torch.load(LONG), torch.load(DATA)
    parts = [list_triangles(unpack(b, 40), width) for b in d["bits"].split(500)]
    tris, count = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    order = count.argsort(stable=True)
    out = {"tris": tris[order], "n": count[order], "y": d["y"][order]}
    for k, w in (("val", width), ("test", width), ("large", 140)):
        A, y = small[k]
        parts = [list_triangles(x, w) for x in A.split(250)]
        out[k] = (torch.cat([p[0] for p in parts]), y)
    TRI.parent.mkdir(exist_ok=True)
    torch.save(out, TRI)
    print("most triangles", int(count.max()), "saved", len(count))


class TrianglePlain(Plain):
    """One token per triangle: which three vertices it has (random slots). Nothing else is given."""

    def __init__(self, d, layers, heads=4):
        super().__init__(d, layers, heads, strict=True)
        self.embed = nn.Linear(SLOTS, d)

    def forward(self, tris):
        B = len(tris)
        there = tris[..., 0] != 255
        slot = torch.rand(B, SLOTS).argsort(-1)
        t = slot.gather(1, tris.long().clamp(max=SLOTS - 1).flatten(1)).view(B, -1, 3)
        x = self.embed(torch.zeros(B, t.shape[1], SLOTS).scatter_(2, t, 1.0) * there[..., None])
        bias = torch.log(there.float())[:, None, None]
        for b in self.blocks:
            x = b(x, bias)
        return self.head((self.norm(x) * there[..., None]).sum(1) / 16).split(SIZES, -1)


class MarkedPlain(Plain):
    """Neighbour lists in which each edge also says whether it lies in one triangle (boundary) or two.
    The new weights start at zero, so a trained Plain can be continued without disturbing it."""

    def __init__(self, d, layers, heads=4):
        super().__init__(d, layers, heads, strict=True)
        self.mark = nn.Linear(SLOTS, d, bias=False)
        nn.init.zeros_(self.mark.weight)

    def forward(self, A, node):
        B, n = node.shape
        single = A * ((A @ A) == 1)
        slot = torch.rand(B, SLOTS).argsort(-1)[:, :n]
        place = lambda M: torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), M)
        x = self.embed(torch.cat([F.one_hot(slot, SLOTS).float(), place(A)], -1) * node[..., None]) + self.mark(place(single))
        bias = torch.log(node)[:, None, None]
        for b in self.blocks:
            x = b(x, bias)
        return self.head((self.norm(x) * node[..., None]).sum(1) / 16).split(SIZES, -1)


@torch.no_grad()
def score_triangles(net, tris, y):
    ok = torch.cat([torch.stack([o.argmax(-1) == b[:, k] for k, o in enumerate(net(t))], 1) for t, b in zip(tris.split(250), y.split(250))])
    return [round(v, 4) for v in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)                      # different starting weights for each seed
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt, log = OUT / f"{a.name}.ckpt", Path(f"sweeps/{a.name}_log.jsonl")
    if a.input == "triangles":
        d = small = torch.load(TRI)
        net, judge = TrianglePlain(a.d, a.layers, a.heads), score_triangles
        inputs = lambda i: (d["tris"][i, :int(d["n"][i].max())],)
    else:
        d, small = torch.load(LONG), torch.load(DATA)
        net = MarkedPlain(a.d, a.layers, a.heads) if a.input == "marked" else Plain(a.d, a.layers, a.heads, strict=True)
        judge = score

        def inputs(i):
            x = unpack(d["bits"][i], int(d["n"][i].max()))
            return x, (x.sum(-1) > 0).float()
    if a.init and not ckpt.exists():
        s = torch.load(a.init)
        missing, extra = net.load_state_dict(s.get("ema", s), strict=False)
        assert not extra and set(missing) <= {"mark.weight"}, (missing, extra)
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    step, finish_from = 0, None
    if ckpt.exists():
        s = torch.load(ckpt)
        net.load_state_dict(s["net"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, finish_from = s["step"], s["finish_from"]
        print("continuing from step", step, flush=True)
    torch.manual_seed(1_000_003 * a.seed + step)
    begin, t0, losses = step, time.time(), []
    if a.finish and finish_from is None:
        finish_from = step

    def save():
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "finish_from": finish_from}, tmp)
        os.replace(tmp, ckpt)

    while True:
        rate = min(1.0, (step - begin + 1) / 300)
        if a.finish:
            rate *= max(0.0, 1 - (step - finish_from) / a.finish)
        for p in opt.param_groups:
            p["lr"] = a.lr * rate
        lo = torch.randint(len(d["y"]) - 4 * a.batch, ()).item()        # random graphs of nearly equal size
        i = lo + torch.randperm(4 * a.batch)[:a.batch]
        y = d["y"][i]
        loss = sum(F.cross_entropy(o, y[:, k]) for k, o in enumerate(net(*inputs(i))))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - min(0.999, (step - begin + 1) / (step - begin + 10)) if begin == 0 else 0.001)
        losses.append(loss.item())
        step += 1
        done = bool(a.finish) and step >= finish_from + a.finish
        if step % a.every == 0 or done or step - begin == a.max_steps:
            rec = {"step": step, "loss": round(sum(losses) / len(losses), 4), "val": judge(ema, *small["val"]),
                   "sec_per_step": round((time.time() - t0) / (step - begin), 3), "clock": time.strftime("%m-%d %H:%M")}
            losses = []
            print(json.dumps(rec), flush=True)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            save()
            if step % (10 * a.every) == 0 or done:
                torch.save(ema.state_dict(), OUT / f"{a.name}_step{step}.pt")
            if done or rec["val"][3] >= 0.995 or step - begin == a.max_steps:
                torch.save(ema.state_dict(), OUT / f"{a.name}_final.pt")
                print("finished", rec, flush=True)
                return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "triangles", "train"])
    ap.add_argument("--name", default="plain_long_d128_L6")
    ap.add_argument("--init", default="")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--input", choices=["neighbours", "triangles", "marked"], default="neighbours")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--finish", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps in this session")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    {"data": lambda: make_data(a.threads), "triangles": lambda: make_triangles(a.threads), "train": lambda: train(a)}[a.cmd]()

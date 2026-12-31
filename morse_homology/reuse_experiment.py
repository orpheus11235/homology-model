"""Fixed wiring, nothing pre-trained: does using ONE module in all three places make it learn its job?

Crosses  weights: separate | shared   with   start: usual | rare  (rare = G begins by answering
"one component, no loops", so critical points start out rare). --empty repairs G's blind spot for empty graphs. Trained on the Betti numbers only.

    python reuse_experiment.py run --weights shared --start rare --seed 0
    python reuse_experiment.py all --seeds 0 1 2 3 4 --jobs 8      # the whole grid, in parallel
    python reuse_experiment.py table
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import DATA, RUNS, evaluate, g_tests
from morse_model.morse_data import surface_examples, to_tensors
from morse_model.morse_net import N_B0, N_B1, ExactG, K, GraphRank, MorseNet, predict

OUT = Path("sweeps/reuse")
UPPER = torch.triu_indices(K, K, 1)
PARTS = ("detect", "min_g", "max_g")
KINDS = ("min", "regular", "saddle", "max")
FLAGS = ("empty", "fact", "yesno", "pieces")
PIECES = Path("data/reuse_pieces.pt")
ARMS = [(w, s) for w in ("separate", "shared") for s in ("usual", "rare")]


class GraphRankEmpty(GraphRank):
    """G with a learned vector standing in for the sum over nodes when there are none. Without it, an
    empty graph (the lower link of a minimum) can only be answered through biases shared by all graphs."""

    def __init__(self, d=64, layers=3, heads=4):
        super().__init__(d, layers, heads)
        self.empty = nn.Parameter(torch.randn(d))

    def forward(self, node, adj):
        x = self.embed(torch.cat([torch.diag_embed(node), adj * node[..., None]], -1))
        bias = torch.log(node.clamp_min(1e-6))[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, bias)
        pooled = (self.norm(x) * node[..., None]).sum(1) / 4
        none = (1 - node).prod(-1, keepdim=True)              # probability that no node is present
        return self.head(pooled + none * self.empty).split([N_B0, N_B1], -1)


def one_answer(logits):
    """Forward: all probability on the most likely answer. Backward: as if the probabilities had been passed on."""
    p = logits.softmax(-1)
    hard = F.one_hot(p.argmax(-1), p.shape[-1]).float()
    return torch.log(hard + p - p.detach() + 1e-9)


def empty_fact(net):
    """Loss for the one fact: an empty graph has 0 components and 0 loops. Told to every distinct module."""
    node, adj, zero = torch.zeros(1, K), torch.zeros(1, K, K), torch.zeros(1, dtype=torch.long)
    return sum(F.cross_entropy(l, zero) for g in {id(g): g for g in (net.detect, net.min_g, net.max_g)}.values()
               for l in g(node, adj))


class Once(nn.Module):
    """G, run once per distinct input graph instead of once per vertex. Same answers and gradients, less work:
    most lower links are among a few small graphs."""

    def __init__(self, g):
        super().__init__()
        self.g, self.yesno = g, False

    def forward(self, node, adj):
        assert ((node == 0) | (node == 1)).all() and ((adj == 0) | (adj == 1)).all(), "Once is only for yes/no graphs"
        bits = torch.cat([node, adj[:, UPPER[0], UPPER[1]]], -1).long()        # K + K(K-1)/2 = 55 yes/no values
        key, back = (bits << torch.arange(bits.shape[-1])).sum(-1).unique(return_inverse=True)
        first = torch.empty(len(key), dtype=torch.long).scatter_(0, back, torch.arange(len(back)))
        l0, l1 = self.g(node[first], adj[first])
        if self.yesno:
            l0, l1 = one_answer(l0), one_answer(l1)
        return l0[back], l1[back]


def start_rare(g, p=0.95):
    """Shift the output biases so that G begins at b_0 = 1 and b_1 = 0, each with probability about p."""
    odds = p / (1 - p)
    with torch.no_grad():
        g.head[-1].bias[1] += math.log(odds * (N_B0 - 1))
        g.head[-1].bias[N_B0] += math.log(odds * (N_B1 - 1))


def build(weights, start, empty=False, d=32, layers=2):
    parts = [(GraphRankEmpty if empty else GraphRank)(d, layers) for _ in range(3 if weights == "separate" else 1)]
    if start == "rare":
        for g in parts:
            start_rare(g)
    return MorseNet(*(parts if weights == "separate" else parts * 3))


@torch.no_grad()
def swaps(net, tris, y):
    """Accuracy of each part inside an otherwise exact network, detector rounded to yes/no."""
    res = {}
    for p in PARTS:
        mixed = MorseNet(*[getattr(net, q) if q == p else ExactG() for q in PARTS])
        ok = [(predict(mixed(t, hard=True)) == a).all(1) for t, a in zip(tris.split(250), y.split(250))]
        res[p] = round(torch.cat(ok).float().mean().item(), 4)
    return res


def make_pieces(a):
    """Half of the usual training surfaces, and as many again with 1 to 6 pieces, shuffled."""
    with mp.get_context("fork").Pool(4) as pool:
        ex = [e for part in pool.map(surface_examples, [(500, 50_000 + i, 6) for i in range(30)], chunksize=1) for e in part]
    (t1, y1), (t2, y2) = torch.load(DATA)["train"], to_tensors(ex)
    width = max(t1.shape[1], t2.shape[1])
    tris = torch.cat([F.pad(t, (0, 0, 0, width - t.shape[1]), value=-1) for t in (t1[:15000], t2)])
    y = torch.cat([y1[:15000], y2])
    p = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    print("pieces in training:", torch.bincount(y[:, 0]).tolist())
    PIECES.parent.mkdir(exist_ok=True)
    torch.save((tris[p], y[p]), PIECES)


def run_name(weights, start, a, seed):
    return f"{weights}_{start}" + "".join(f"_{k}" for k in FLAGS if getattr(a, k)) + (f"_d{a.d}" if a.d != 32 else "") + f"_s{seed}"


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    name = run_name(a.weights, a.start, a, a.seed) + a.tag
    net = build(a.weights, a.start, a.empty, d=a.d)
    d = torch.load(DATA)
    (tris, y), (tt, ty) = torch.load(PIECES) if a.pieces else d["train"], d["test"]
    graphs = tuple(x[:4000] for x in g_tests()["held_out"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)     # shared weights are listed once
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    fast = MorseNet(Once(net.detect), net.min_g, net.max_g)
    t0, seen, history = time.time(), [], []
    for step in range(1, a.steps + 1):
        i = torch.randint(len(y), (a.batch,))
        fast.detect.yesno = a.yesno and step % 2 == 0
        out = fast(tris[i])
        loss = (F.cross_entropy(out["b0"], y[i, 0]) + F.cross_entropy(out["b2"], y[i, 2])
                + F.smooth_l1_loss(out["b1"], y[i, 1].float()))
        if a.fact:
            loss = loss + empty_fact(net)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        seen.append(loss.item())
        if step % max(1, a.steps // 20) == 0:
            r = evaluate(net, tris[-500:], y[-500:], graphs)       # training surfaces: the test set is kept for the end
            history.append({"step": step, "loss": sum(seen[-50:]) / len(seen[-50:]),
                            **{k: r[k] for k in ("soft", "hard", "detector_recall")}})
            print(f"[{name}] {step} loss {history[-1]['loss']:.4f} soft {r['soft']} hard {r['hard']} "
                  f"recall {r['detector_recall']} {time.time() - t0:.0f}s", flush=True)
    log = {"weights": a.weights, "start": a.start, **{k: getattr(a, k) for k in FLAGS}, "d": a.d, "seed": a.seed, "steps": a.steps,
           "params": sum(p.numel() for p in net.parameters()), **evaluate(net, tt, ty, graphs),
           "swap_hard": swaps(net, tt, ty), "history": history, "seconds": round(time.time() - t0)}
    log["found"] = log["hard"] >= 0.95 and min(log["detector_recall"].values()) >= 0.95
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), RUNS / f"reuse_{name}.pt")
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    print("final", {k: v for k, v in log.items() if k != "history"}, flush=True)


def run_all(a):
    OUT.mkdir(parents=True, exist_ok=True)

    def one(job):
        (w, s), seed = job
        name = run_name(w, s, a, seed)
        if (OUT / f"{name}.json").exists():
            return
        with (OUT / f"{name}_log.txt").open("w") as f:
            code = subprocess.call([sys.executable, __file__, "run", "--weights", w, "--start", s, "--seed", str(seed),
                                    "--steps", str(a.steps), "--threads", "1"] + [f"--{k}" for k in FLAGS if getattr(a, k)], stdout=f, stderr=subprocess.STDOUT)
        print(name, "done" if code == 0 else f"FAILED ({code})", flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(one, [(arm, seed) for arm in sorted(ARMS, key=lambda x: x[1])
                            if arm[0] in a.weights and arm[1] in a.start for seed in a.seeds]))
    table(a)


def table(a):
    runs = defaultdict(list)
    for p in sorted(OUT.glob("*.json")):
        r = json.loads(p.read_text())
        runs[(r["weights"], r["start"], *[r.get(k, False) for k in FLAGS], r.get("d", 32))].append(r)
    for arm in sorted(runs, key=lambda k: (k[2:], k[:2])):
        rs = runs[arm]
        if not rs:
            continue
        soft = [r["soft"] for r in rs]
        print(f"\n{arm[0]} weights, {arm[1]} start{', repaired G' * arm[2]}{', one fact' * arm[3]}{', yes/no messages' * arm[4]}{', more pieces' * arm[5]}, width {arm[6]}: found {sum(r['found'] for r in rs)} of {len(rs)}, mean matched {sum(soft) / len(soft):.3f}")
        for r in rs:
            print(f"  s{r['seed']} matched {r['soft']:.3f} yes/no {r['hard']:.3f} b0,b1,b2 {r['soft_b0_b1_b2']} "
                  f"recall {[r['detector_recall'][k] for k in KINDS]} swap {list(r['swap_hard'].values())} "
                  f"random graphs {[r['copies_on_random_graphs'][p] for p in PARTS]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--weights", choices=["separate", "shared"], required=True)
    p.add_argument("--start", choices=["usual", "rare"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--tag", default="")
    q = sub.add_parser("all")
    q.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    q.add_argument("--jobs", type=int, default=8)
    q.add_argument("--weights", nargs="+", default=["separate", "shared"])
    q.add_argument("--start", nargs="+", default=["usual", "rare"])
    for x in (p, q):
        x.add_argument("--d", type=int, default=32, help="width of G")
        x.add_argument("--fact", action="store_true", help="also tell G that an empty graph has 0 components and 0 loops")
        x.add_argument("--pieces", action="store_true", help="half of the training surfaces have 1 to 6 pieces")
        x.add_argument("--yesno", action="store_true", help="on half of the batches the detector passes on yes/no answers only")
        x.add_argument("--steps", type=int, default=8000)
        x.add_argument("--empty", action="store_true", help="repaired G: a learned vector for the empty graph")
    sub.add_parser("table")
    sub.add_parser("pieces-data")
    a = ap.parse_args()
    {"run": run, "all": run_all, "table": table, "pieces-data": make_pieces}[a.cmd](a)

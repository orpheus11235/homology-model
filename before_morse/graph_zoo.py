"""AlgZoo-style heatmaps for two graph tasks: "is G connected?" and "does G have a cycle?".

Rows: hidden size of the model. Columns: number of vertices n. Cell: balanced
accuracy on held-out graphs (best of the seeds, as in AlgZoo; the mean is
saved too).

Count-matching. Every example comes in a pair (positive, negative) with the same
number of vertices, edges and isolated vertices, so any function of those counts
scores exactly 50%. The two graphs of a pair are one *edge move* apart
(delete one edge, add another):

  connected:  C = random spanning tree + k extra edges
              D = C - (a bridge) + (an edge inside one side)        -> 2 components
              C' = D - (an edge on a cycle) + (an edge across)        -> connected
              pair (C', D)
  has cycle:  F = random forest
              G = F - (an edge) + (an edge closing a cycle)           -> one cycle
              F' = G - (an edge on the cycle) + (an edge across)      -> forest
              pair (G, F')

As a stronger baseline we also train an MLP on the sorted degree sequence
(plus counts): it sees local information the counts don't.

    python graph_zoo.py data --sizes 6 8 12 16 24 32
    python graph_zoo.py run  --sizes 6 8 12 16 24 32 --widths 4 8 16 32 64 --seeds 0 1 2
    python graph_zoo.py plot
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from torch import nn

from homology_model.model import SimplexSetTransformer, n_params

TASKS = ["connected", "cycle"]
DATA = Path("data/gz")
RESULTS = Path("sweeps/graph_zoo.jsonl")


# --------------------------------------------------------------- graphs


def components(n, edges):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        parent[find(a)] = find(b)
    return [find(v) for v in range(n)]


def n_isolated(n, edges):
    deg = [0] * n
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    return sum(d == 0 for d in deg)


def random_tree(n, rng):
    order = list(range(n))
    rng.shuffle(order)
    return {tuple(sorted((order[i], order[rng.randrange(i)]))) for i in range(1, n)}


def is_bridge(n, edges, e):
    comp = components(n, edges - {e})
    return comp[e[0]] != comp[e[1]]


def move(n, edges, rng, remove_bridge: bool, add_within: bool, tries=200):
    """Delete an edge (a bridge, or a non-bridge) and add a new edge (inside one
    component, or across two), keeping the number of isolated vertices."""
    iso = n_isolated(n, edges)
    el = list(edges)
    for _ in range(tries):
        e = rng.choice(el)
        if is_bridge(n, edges, e) != remove_bridge:
            continue
        rest = edges - {e}
        comp = components(n, rest)
        a, b = rng.sample(range(n), 2)
        f = (min(a, b), max(a, b))
        if f in edges or (comp[a] == comp[b]) != add_within:
            continue
        new = rest | {f}
        if n_isolated(n, new) == iso:
            return new
    return None


def pair_connected(n, rng):
    while True:
        c = random_tree(n, rng)
        for _ in range(rng.randint(0, n // 2)):
            a, b = rng.sample(range(n), 2)
            c.add((min(a, b), max(a, b)))
        d = move(n, c, rng, remove_bridge=True, add_within=True)
        if d is None:
            continue
        c2 = move(n, d, rng, remove_bridge=False, add_within=False)
        if c2 is not None:
            return c2, d  # positive, negative


def pair_cycle(n, rng):
    while True:
        f = random_tree(n, rng)
        for e in rng.sample(sorted(f), rng.randint(0, n // 2 - 1)):
            f.discard(e)
        g = move(n, f, rng, remove_bridge=True, add_within=True)
        if g is None:
            continue
        f2 = move(n, g, rng, remove_bridge=False, add_within=False)
        if f2 is not None:
            return g, f2  # positive, negative


PAIRS = {"connected": pair_connected, "cycle": pair_cycle}


def relabel(n, edges, rng):
    p = list(range(n))
    rng.shuffle(p)
    return frozenset(tuple(sorted((p[a], p[b]))) for a, b in edges)


def _worker(args):
    task, n, count, seed = args
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        pos, neg = PAIRS[task](n, rng)
        out.append((relabel(n, pos, rng), 1))
        out.append((relabel(n, neg, rng), 0))
    return out


def check_labels(task, n, examples):
    for edges, y in examples[:2000]:
        comp = components(n, edges)
        c = len(set(comp))
        truth = (c == 1) if task == "connected" else (len(edges) > n - c)
        assert truth == bool(y), (task, n, edges, y)


def to_tensors(n, examples):
    """Tokens = maximal simplices: edges (2-hot) and isolated vertices (1-hot)."""
    toks = []
    for edges, _ in examples:
        used = {v for e in edges for v in e}
        toks.append([e for e in edges] + [(v,) for v in range(n) if v not in used])
    T = max(len(t) for t in toks)
    x = torch.zeros(len(examples), T, n, dtype=torch.int8)
    for i, t in enumerate(toks):
        for j, s in enumerate(t):
            x[i, j, list(s)] = 1
    lengths = torch.tensor([len(t) for t in toks])
    y = torch.tensor([y for _, y in examples])
    deg = torch.zeros(len(examples), n)
    for i, (edges, _) in enumerate(examples):
        for a, b in edges:
            deg[i, a] += 1
            deg[i, b] += 1
    feat = torch.cat([deg.sort(1, descending=True).values,
                      torch.tensor([[len(e), n - len({v for ed in e for v in ed})] for e, _ in examples],
                                   dtype=torch.float32)], 1)
    return {"x": x, "len": lengths, "y": y, "feat": feat}


def build(task, n, n_train_pairs, n_test_pairs, seed=0):
    t0 = time.time()
    chunk = 2000
    total = int(1.15 * n_train_pairs) + 8 * n_test_pairs
    jobs = [(task, n, min(chunk, total - i), seed * 7919 + n * 104729 + i) for i in range(0, total, chunk)]
    ex = []
    with ProcessPoolExecutor(12, mp_context=mp.get_context("fork")) as pool:
        for part in pool.map(_worker, jobs):
            ex.extend(part)
    check_labels(task, n, ex)
    # held-out slice of graph space: training never sees these labelled graphs
    held = lambda e: hash(e) % 8 == 0
    train = [p for i in range(0, len(ex), 2) for p in ex[i:i + 2]
             if not held(ex[i][0]) and not held(ex[i + 1][0])][:2 * n_train_pairs]
    # test: distinct held-out graphs, equal positives and negatives per (#edges, #isolated)
    from collections import defaultdict
    buckets = defaultdict(lambda: ([], []))
    for e, y in dict((e, y) for e, y in ex if held(e)).items():
        buckets[(len(e), n_isolated(n, e))][y].append((e, y))
    rng = random.Random(seed)
    test = []
    for neg, pos in buckets.values():
        m = min(len(neg), len(pos))
        test += rng.sample(pos, m) + rng.sample(neg, m)
    rng.shuffle(test)
    test = test[:2 * n_test_pairs]
    d = {"n": n, "task": task, "train": to_tensors(n, train), "test": to_tensors(n, test)}
    d["degree_mlp"] = degree_baseline(d)
    DATA.mkdir(parents=True, exist_ok=True)
    torch.save(d, DATA / f"{task}_n{n}.pt")
    print(f"{task:9s} n={n:2d}: train {len(train)}, unseen test {len(test)} "
          f"held-out graphs; degree-MLP test acc {d['degree_mlp']:.3f}  ({time.time() - t0:.0f}s)",
          flush=True)


def degree_baseline(d, epochs=30):
    torch.manual_seed(0)
    ftr, fte = d["train"]["feat"], d["test"]["feat"]
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    ytr = d["train"]["y"]
    model = nn.Sequential(nn.Linear(ftr.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                          nn.Linear(128, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 512):
            idx = perm[i:i + 512]
            loss = nn.functional.cross_entropy(model(ftr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return bal_acc(model(fte).argmax(1), d["test"]["y"])


def bal_acc(pred, y):
    return ((pred[y == 1] == 1).float().mean().item() + (pred[y == 0] == 0).float().mean().item()) / 2


# ---------------------------------------------------------------- train


def get_batch(part, idx):
    T = int(part["len"][idx].max())
    x = part["x"][idx, :T].float()
    pad = torch.arange(T)[None, :] >= part["len"][idx][:, None]
    return x, pad, part["y"][idx]


def batches(lengths, batch_size, gen):
    order = torch.argsort(lengths.float() + torch.rand(len(lengths), generator=gen))
    chunks = list(torch.split(order, batch_size))
    return [chunks[i] for i in torch.randperm(len(chunks), generator=gen)]


def evaluate(model, part, limit=None):
    n = len(part["y"]) if limit is None else min(limit, len(part["y"]))
    order = torch.argsort(part["len"][:n])
    pred = torch.empty(n, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for idx in torch.split(order, 2048):
            x, pad, _ = get_batch(part, idx)
            pred[idx] = model(x, pad).argmax(1)
    return bal_acc(pred, part["y"][:n])


def heads_for(d):
    return 4 if d % 4 == 0 and d >= 16 else (2 if d % 2 == 0 else 1)


def train_job(job):
    torch.set_num_threads(job["threads"])
    torch.manual_seed(job["seed"])
    d = torch.load(DATA / f"{job['task']}_n{job['n']}.pt", mmap=True, weights_only=False)
    tr, te = d["train"], d["test"]
    w = job["width"]
    model = SimplexSetTransformer(d["n"], 2, w, job["layers"], heads_for(w), 2 * w)
    gen = torch.Generator().manual_seed(job["seed"])
    n_batches = (len(tr["y"]) + job["batch_size"] - 1) // job["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=job["lr"], total_steps=job["epochs"] * n_batches)
    t0 = time.time()
    for epoch in range(job["epochs"]):
        model.train()
        for idx in batches(tr["len"], job["batch_size"], gen):
            x, pad, y = get_batch(tr, idx)
            loss = nn.functional.cross_entropy(model(x, pad), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if job.get("bench"):
            return {**job, "secs_per_epoch": time.time() - t0}
    return {**job, "params": n_params(model), "test": evaluate(model, te),
            "train": evaluate(model, tr, limit=20000), "degree_mlp": d["degree_mlp"],
            "n_test": len(te["y"]), "secs": round(time.time() - t0)}


# ----------------------------------------------------------------- plot


def plot(results=RESULTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(l) for l in Path(results).read_text().splitlines()]
    for layers in sorted({r["layers"] for r in rows}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
        for ax, task in zip(axes, TASKS):
            rs = [r for r in rows if r["task"] == task and r["layers"] == layers]
            if not rs:
                continue
            ns = sorted({r["n"] for r in rs})
            ws = sorted({r["width"] for r in rs}, reverse=True)
            grid = torch.full((len(ws) + 1, len(ns)), float("nan"))
            for i, w in enumerate(ws):
                for j, n in enumerate(ns):
                    v = [r["test"] for r in rs if r["width"] == w and r["n"] == n]
                    if v:
                        grid[i, j] = max(v)
            for j, n in enumerate(ns):
                grid[-1, j] = next(r["degree_mlp"] for r in rs if r["n"] == n)
            ax.imshow(grid, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto")
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    v = grid[i, j].item()
                    if v == v:
                        ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center", fontsize=8,
                                color="white" if abs(v - 0.5) > 0.3 else "black")
            ax.axhline(len(ws) - 0.5, color="black", lw=1.5)
            ax.set_xticks(range(len(ns)), ns)
            labels = []
            for w in ws:
                p = next((r["params"] for r in rs if r["width"] == w and r["n"] == ns[-1]), None)
                labels.append(f"{w}" + (f"\n({p} @ n={ns[-1]})" if p else ""))
            ax.set_yticks(range(len(ws) + 1), labels + ["degree-seq\nMLP"], fontsize=8)
            ax.set_xlabel("number of vertices n")
            ax.set_ylabel("hidden size (params)")
            ax.set_title({"connected": "Is the graph connected?", "cycle": "Does the graph have a cycle?"}[task])
        fig.suptitle(f"Set transformer, {layers} layer{'s' * (layers > 1)}: balanced accuracy on count-matched "
                     f"held-out pairs (best of seeds; 50% = chance / any count statistic)", fontsize=10)
        fig.tight_layout()
        out = f"sweeps/graph_zoo_L{layers}.png"
        fig.savefig(out, dpi=150)
        print("saved", out)


# ----------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "bench", "run", "plot"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12, 16, 24, 32])
    ap.add_argument("--train-pairs", type=int, default=100_000)
    ap.add_argument("--test-pairs", type=int, default=5_000)
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--layers", type=int, nargs="+", default=[2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    if args.cmd == "data":
        for task in args.tasks:
            for n in args.sizes:
                build(task, n, args.train_pairs, args.test_pairs)
        return
    if args.cmd == "plot":
        return plot()
    jobs = [{"task": t, "n": n, "width": w, "layers": L, "seed": s, "epochs": args.epochs, "lr": args.lr,
             "batch_size": args.batch_size, "threads": args.threads, "bench": args.cmd == "bench"}
            for t in args.tasks for n in args.sizes for w in args.widths for L in args.layers
            for s in args.seeds]
    jobs.sort(key=lambda j: -(j["width"] ** 2 + 8 * j["width"]) * j["layers"] * j["n"])
    RESULTS.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        for f in as_completed([ex.submit(train_job, j) for j in jobs]):
            r = f.result()
            if args.cmd == "bench":
                print(f"{r['task']:9s} n={r['n']:2d} w={r['width']:3d} L={r['layers']}: "
                      f"{r['secs_per_epoch']:.1f} s/epoch", flush=True)
                continue
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"[{(time.time() - t0) / 60:6.1f} min] {r['task']:9s} n={r['n']:2d} w={r['width']:3d} "
                  f"L={r['layers']} s={r['seed']} ({r['params']:6d} params): test {r['test']:.3f} "
                  f"train {r['train']:.3f}  [degree-MLP {r['degree_mlp']:.3f}]  ({r['secs']}s)", flush=True)
    if args.cmd == "run":
        plot()


if __name__ == "__main__":
    main()

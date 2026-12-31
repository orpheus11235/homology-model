"""Multi-degree homology sweep: predict which H~_k(K; Z/2), k = 0..5, are nonzero.

    python hd_sweep.py data  --n-vertices 12 --n-families 600000 --n-train 200000 --n-test 30000
    python hd_sweep.py bench --widths 16 32 64 --layers 2 4
    python hd_sweep.py run   --widths 8 16 32 --layers 1 2 3 4 --seeds 0 1 --epochs 40
    python hd_sweep.py plot

Metrics (on held-out complexes, disjoint from training):
  * per-degree balanced accuracy = mean of true-positive and true-negative rate
    for "H~_k != 0" (0.5 for any constant answer);
  * mean balanced accuracy over the six degrees (the headline number);
  * exact match = all six bits right.
Baselines: constant answer, and an MLP that only sees counts (#vertices,
f-vector, #maximal simplices per dimension, reduced Euler characteristic).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from torch import nn

from homology_model.hd_dataset import (N_DEG, balance_by_fvector, count_features, dedupe,
                                       generate_family_pool, positive_rates, rake_weights,
                                       to_tensors, weighted_sample)
from homology_model.model import SimplexSetTransformer, n_params

DATA = Path("data/hd.pt")
RESULTS = Path("sweeps/hd.jsonl")


# ----------------------------------------------------------------- metrics


def metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    pred = (logits > 0).float()
    per = []
    for k in range(N_DEG):
        pos, neg = y[:, k] == 1, y[:, k] == 0
        tpr = (pred[pos, k] == 1).float().mean().item() if pos.any() else float("nan")
        tnr = (pred[neg, k] == 0).float().mean().item() if neg.any() else float("nan")
        per.append((tpr + tnr) / 2)
    return {"per_degree_bal": per, "mean_bal": sum(per) / len(per),
            "exact": (pred == y).all(1).float().mean().item()}


# -------------------------------------------------------------------- data


def _key(ex):
    return tuple(ex["fv"]) + tuple(ex["maximal"])


def matched_sets(pool: list[dict], rng: random.Random, cap: int) -> list[list[dict]]:
    """For each degree k, the count-matched evaluation set E_k: complexes whose exact
    (f-vector, #maximal simplices per dimension) bucket contains both values of
    bit k, downsampled to equal numbers of each value within every bucket. Any
    function of the counts scores exactly 0.5 balanced accuracy on E_k."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for ex in pool:
        buckets[_key(ex)].append(ex)
    out = []
    for k in range(N_DEG):
        e = []
        for b in buckets.values():
            pos = [ex for ex in b if ex["bits"][k]]
            neg = [ex for ex in b if not ex["bits"][k]]
            m = min(len(pos), len(neg))
            if m:
                e += rng.sample(pos, m) + rng.sample(neg, m)
        rng.shuffle(e)
        out.append(e[:cap])
    return out


def build_data(args):
    t0 = time.time()
    rng = random.Random(args.seed)
    n = args.n_vertices

    def pool_for(n_fams, seed):
        p = dedupe(generate_family_pool(n, n_fams, seed=seed, max_tokens=args.max_tokens))
        print(f"  {len(p)} unique complexes from {n_fams} families ({time.time() - t0:.0f}s)")
        return p

    def balanced_sample(p, k):
        p = balance_by_fvector(p, rng)
        return weighted_sample(p, rake_weights(p, target=0.4, cap=args.weight_cap), k, rng)

    print("train pool:")
    train = balanced_sample(pool_for(args.n_families, args.seed), args.n_train)
    print("test pool (separate families):")
    tpool = pool_for(args.n_test_families, args.seed + 1)
    seen = {frozenset(ex["cx"]) for ex in train}
    tpool = [ex for ex in tpool if frozenset(ex["cx"]) not in seen]
    test = balanced_sample(tpool, args.n_test)
    matched = matched_sets(tpool, rng, args.matched_cap)
    print(f"train {len(train)}, test {len(test)}; positive rates train "
          f"{[round(r, 3) for r in positive_rates(train)]} test {[round(r, 3) for r in positive_rates(test)]}")
    print("count-matched set sizes E_0..E_5:", [len(e) for e in matched])

    d = {"n_vertices": n}
    parts = [("train", train), ("test", test)] + [(f"matched_{k}", e) for k, e in enumerate(matched)]
    for name, part in parts:
        if not part:
            continue
        x, lengths, y = to_tensors(part, n)
        d[name] = {"x": x, "len": lengths, "y": y, "feat": count_features(part),
                   "betti": torch.tensor([ex["betti"] for ex in part])}
    prof = Counter(tuple(ex["bits"]) for ex in test)
    d["most_common_profile_frac"] = prof.most_common(1)[0][1] / len(test)
    d["count_mlp"] = count_mlp_baseline(d)
    DATA.parent.mkdir(exist_ok=True)
    torch.save(d, DATA)
    c = d["count_mlp"]
    print(f"saved {DATA} ({DATA.stat().st_size / 1e6:.0f} MB) after {time.time() - t0:.0f}s")
    print(f"count-MLP baseline: full test mean balanced {c['mean_bal']:.3f}, exact {c['exact']:.3f}, "
          f"per degree {[round(v, 3) for v in c['per_degree_bal']]}")
    print(f"  on count-matched sets E_k (should be 0.5): {[round(v, 3) for v in c['matched_bal']]}")
    print(f"constant answer: mean balanced 0.500, exact <= {d['most_common_profile_frac']:.3f}")


def _cx_keys(part):
    """frozenset-of-maximal-simplices keys, rebuilt from the token tensor."""
    keys = set()
    for row, n in zip(part["x"], part["len"].tolist()):
        keys.add(frozenset(tuple(row[j].nonzero().flatten().tolist()) for j in range(n)))
    return keys


def build_matched_train(args):
    """Replace the training set by count-matched training sets M_0..M_5 (from a fresh
    train pool, disjoint from every test complex). Example i carries mask[i, k] = 1
    iff it is in M_k, and the loss on bit k is taken only where the mask is 1; so
    on every bit the training signal is one that the counts cannot fit."""
    t0 = time.time()
    rng = random.Random(args.seed + 7)
    old = torch.load(DATA, mmap=True, weights_only=False)
    n = old["n_vertices"]
    held = set()
    for name in ["test"] + [f"matched_{k}" for k in range(N_DEG)]:
        if name in old:
            held |= _cx_keys(old[name])
    print(f"{len(held)} held-out test complexes ({time.time() - t0:.0f}s)")
    pool = dedupe(generate_family_pool(n, args.n_families, seed=args.seed, max_tokens=args.max_tokens))
    pool = [ex for ex in pool if frozenset(tuple(sorted(s)) for s in ex["cx"]) not in held]
    print(f"train pool {len(pool)} complexes after removing test ({time.time() - t0:.0f}s)")
    ms = matched_sets(pool, rng, args.train_cap)
    print("matched train set sizes M_0..M_5:", [len(m) for m in ms])
    idx, rows = {}, []
    for k, m in enumerate(ms):
        for ex in m:
            key = id(ex)
            if key not in idx:
                idx[key] = len(rows)
                rows.append((ex, [0] * N_DEG))
            rows[idx[key]][1][k] = 1
    rng.shuffle(rows)
    exs = [r[0] for r in rows]
    x, lengths, y = to_tensors(exs, n)
    d = {k: v for k, v in old.items() if k != "train"}
    d["train"] = {"x": x, "len": lengths, "y": y, "feat": count_features(exs),
                  "betti": torch.tensor([ex["betti"] for ex in exs]),
                  "mask": torch.tensor([r[1] for r in rows], dtype=torch.float32)}
    torch.save(d, args.data)
    print(f"saved {args.data}: {len(exs)} training complexes, "
          f"{int(d['train']['mask'].sum())} (complex, degree) training targets ({time.time() - t0:.0f}s)")


def matched_eval(d, predict_fn) -> list[float]:
    """Balanced accuracy for degree k on E_k, for each k (nan if E_k is empty)."""
    out = []
    for k in range(N_DEG):
        part = d.get(f"matched_{k}")
        if part is None:
            out.append(float("nan"))
            continue
        logits, y = predict_fn(part)
        out.append(metrics(logits, y)["per_degree_bal"][k])
    return out


def count_mlp_baseline(d, epochs=60) -> dict:
    """An MLP on counting statistics only, trained like the real models."""
    torch.manual_seed(0)
    ftr, fte = d["train"]["feat"], d["test"]["feat"]
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    ytr = d["train"]["y"]
    model = nn.Sequential(nn.Linear(ftr.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                          nn.Linear(128, N_DEG))
    pos = ytr.mean(0).clamp(1e-3, 1 - 1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 512):
            idx = perm[i:i + 512]
            loss = loss_fn(model(ftr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        m = metrics(model(fte), d["test"]["y"])
        m["matched_bal"] = matched_eval(d, lambda part: (model((part["feat"] - mu) / sd), part["y"]))
        m["matched_mean"] = sum(m["matched_bal"]) / N_DEG
    return m


# ------------------------------------------------------------------- train


def batches(lengths: torch.Tensor, batch_size: int, gen: torch.Generator):
    """Index batches of similar length (less padding), in random order."""
    noise = torch.rand(len(lengths), generator=gen)
    order = torch.argsort(lengths.float() + noise)
    chunks = list(torch.split(order, batch_size))
    perm = torch.randperm(len(chunks), generator=gen)
    return [chunks[i] for i in perm]


def get_batch(part, idx):
    T = int(part["len"][idx].max())
    x = part["x"][idx, :T].float()
    pad = torch.arange(T)[None, :] >= part["len"][idx][:, None]
    return x, pad, part["y"][idx]


def predict(model, part, batch_size=1024, limit=None):
    n = len(part["y"]) if limit is None else min(limit, len(part["y"]))
    order = torch.argsort(part["len"][:n])
    out = torch.empty(n, N_DEG)
    model.eval()
    with torch.no_grad():
        for idx in torch.split(order, batch_size):
            x, pad, _ = get_batch(part, idx)
            out[idx] = model(x, pad)
    return out, part["y"][:n]


def heads_for(d):
    return 4 if d % 4 == 0 and d >= 8 else (2 if d % 2 == 0 else 1)


def train_job(job: dict) -> dict:
    torch.set_num_threads(job["threads"])
    torch.manual_seed(job["seed"])
    d = torch.load(job["data"], mmap=True, weights_only=False)
    tr, te = d["train"], d["test"]
    mask = tr.get("mask")
    model = SimplexSetTransformer(d["n_vertices"], N_DEG, job["width"], job["layers"],
                                  heads_for(job["width"]), 2 * job["width"])
    pos = tr["y"].mean(0).clamp(1e-3, 1 - 1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    if mask is not None:  # matched sets are already balanced within each count bucket
        bce = nn.BCEWithLogitsLoss(reduction="none")
        loss_fn = None
    gen = torch.Generator().manual_seed(job["seed"])
    n_batches = (len(tr["y"]) + job["batch_size"] - 1) // job["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=job["lr"], total_steps=job["epochs"] * n_batches)
    t0 = time.time()
    history = []
    for epoch in range(1, job["epochs"] + 1):
        model.train()
        for idx in batches(tr["len"], job["batch_size"], gen):
            x, pad, y = get_batch(tr, idx)
            if mask is None:
                loss = loss_fn(model(x, pad), y)
            else:
                m = mask[idx]
                loss = (bce(model(x, pad), y) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if job.get("bench"):
            return {"secs_per_epoch": time.time() - t0, **job, "params": n_params(model)}
        if epoch % 10 == 0 or epoch == job["epochs"]:
            history.append((epoch, sum(matched_eval(d, lambda part: predict(model, part, limit=4000))) / N_DEG))
    test = metrics(*predict(model, te))
    test["matched_bal"] = matched_eval(d, lambda part: predict(model, part))
    test["matched_mean"] = sum(test["matched_bal"]) / N_DEG
    train = metrics(*predict(model, tr, limit=30000))
    if mask is not None:  # training accuracy on each bit's own matched set
        lg, yy = predict(model, tr)
        train["matched_bal"] = []
        for k in range(N_DEG):
            sel = mask[:, k] == 1
            train["matched_bal"].append(metrics(lg[sel], yy[sel])["per_degree_bal"][k])
        train["matched_mean"] = sum(train["matched_bal"]) / N_DEG
    Path("runs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"runs/{job['tag']}_w{job['width']}_L{job['layers']}_s{job['seed']}.pt")
    return {**job, "params": n_params(model), "test": test, "train": train, "history": history,
            "secs": round(time.time() - t0)}


def run_jobs(jobs, workers):
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        futs = [ex.submit(train_job, j) for j in jobs]
        for f in as_completed(futs):
            yield f.result()


# -------------------------------------------------------------------- plot


def plot(data=DATA, results=RESULTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = torch.load(data, mmap=True, weights_only=False)
    results = Path(results)
    rows = [json.loads(l) for l in results.read_text().splitlines()]
    layers = sorted({r["layers"] for r in rows})
    colors = plt.cm.viridis([i / max(1, len(layers) - 1) * 0.85 for i in range(len(layers))])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    panels = [("matched_mean", axes[0], "count-matched sets E_k: mean balanced accuracy\n(any function of the counts scores 0.5)"),
              ("mean_bal", axes[1], "full test set: mean balanced accuracy")]
    for L, c in zip(layers, colors):
        rs = [r for r in rows if r["layers"] == L]
        ps = sorted({r["params"] for r in rs})
        for key, ax, _ in panels:
            vals = {p: [r["test"][key] for r in rs if r["params"] == p] for p in ps}
            for p in ps:
                ax.scatter([p] * len(vals[p]), vals[p], color=c, s=12, alpha=0.5)
            ax.plot(ps, [sum(vals[p]) / len(vals[p]) for p in ps], "-o", color=c,
                    label=f"{L} layer{'s' * (L > 1)} (mean of seeds)")
    cm = d["count_mlp"]
    axes[0].axhline(0.5, color="#d1242f", ls=":", label="counts-only MLP / constant (0.50)")
    axes[1].axhline(cm["mean_bal"], color="#d1242f", ls=":", label=f"counts-only MLP ({cm['mean_bal']:.2f})")
    axes[1].axhline(0.5, color="#57606a", ls="-.", label="constant answer (0.50)")
    for key, ax, title in panels:
        ax.set_xscale("log")
        ax.set_xlabel("parameters (log scale)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.45, 1.01)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Which H̃_k(K; Z/2), k=0..5, are nonzero?  (≤{d['n_vertices']} vertices, dim ≤ 5)  [{results.stem}]")
    fig.tight_layout()
    fig.savefig(f"sweeps/{results.stem}.png", dpi=150)

    # per-degree curves on E_k for each layer count
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 4), sharey=True, squeeze=False)
    for ax, L in zip(axes[0], layers):
        rs = [r for r in rows if r["layers"] == L]
        ps = sorted({r["params"] for r in rs})
        for k in range(N_DEG):
            ax.plot(ps, [sum(r["test"]["matched_bal"][k] for r in rs if r["params"] == p) /
                         sum(1 for r in rs if r["params"] == p) for p in ps],
                    "-o", ms=3, label=f"H̃_{k}", color=plt.cm.plasma(k / 6))
        ax.axhline(0.5, color="#d1242f", ls=":")
        ax.set_xscale("log")
        ax.set_ylim(0.45, 1.01)
        ax.set_xlabel("parameters")
        ax.set_title(f"{L} layer{'s' * (L > 1)}: degree k on E_k")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("balanced accuracy (mean of seeds)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"sweeps/{results.stem}_per_degree.png", dpi=150)
    print(f"saved sweeps/{results.stem}.png and sweeps/{results.stem}_per_degree.png")


# -------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "data-matched", "bench", "run", "plot"])
    ap.add_argument("--data", default=str(DATA), help="dataset file used by run/bench (data-matched writes it)")
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--train-cap", type=int, default=40000, help="max size of each matched train set M_k")
    ap.add_argument("--n-vertices", type=int, default=12)
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-test", type=int, default=30_000)
    ap.add_argument("--n-families", type=int, default=600_000, help="families for the train pool")
    ap.add_argument("--n-test-families", type=int, default=300_000, help="families for the test pool")
    ap.add_argument("--matched-cap", type=int, default=6000, help="max size of each E_k")
    ap.add_argument("--weight-cap", type=float, default=50.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", type=int, nargs="+", default=[16])
    ap.add_argument("--layers", type=int, nargs="+", default=[2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    args = ap.parse_args()

    if args.cmd == "data":
        return build_data(args)
    if args.cmd == "data-matched":
        return build_matched_train(args)
    if args.cmd == "plot":
        return plot(args.data, args.results)

    jobs = [{"width": w, "layers": L, "seed": s, "epochs": args.epochs, "lr": args.lr,
             "batch_size": args.batch_size, "threads": args.threads, "bench": args.cmd == "bench",
             "data": args.data, "tag": Path(args.results).stem}
            for L in args.layers for w in args.widths for s in args.seeds]
    # biggest first, so the slowest jobs don't straggle at the end
    jobs.sort(key=lambda j: -j["width"] ** 2 * j["layers"])
    results = Path(args.results)
    results.parent.mkdir(exist_ok=True)
    t0 = time.time()
    for r in run_jobs(jobs, args.workers):
        if args.cmd == "bench":
            print(f"width {r['width']:3d} layers {r['layers']} ({r['params']:7d} params): "
                  f"{r['secs_per_epoch']:.1f} s/epoch", flush=True)
            continue
        with results.open("a") as f:
            f.write(json.dumps(r) + "\n")
        t = r["test"]
        print(f"[{(time.time() - t0) / 60:6.1f} min] width {r['width']:3d} layers {r['layers']} seed {r['seed']} "
              f"({r['params']:7d} params): matched {t['matched_mean']:.3f} "
              f"{[round(v, 2) for v in t['matched_bal']]}  full-test bal {t['mean_bal']:.3f}  "
              f"exact {t['exact']:.3f}  train bal {r['train']['mean_bal']:.3f}  ({r['secs']}s)", flush=True)
    if args.cmd == "run":
        plot(args.data, args.results)


if __name__ == "__main__":
    main()

"""Sweep model size on a fixed dataset and record test accuracy.

Data is generated once (and cached in data/), then every (width, seed) pair is
trained on the same train set and scored on the same deduplicated test set.
Results are appended to sweeps/<stage>.jsonl, so later runs can add points
(e.g. while bisecting) without redoing earlier ones.

    python sweep.py --stage graph --widths 2 4 8 16 24 --seeds 0 1 2
    python sweep.py --stage graph --plot     # just redraw the plot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from homology_model.dataset import count_key, fvector_key, generate, lookup_baseline, to_tensors
from homology_model.generators import SAMPLERS
from homology_model.model import SimplexSetTransformer, n_params


def load_data(stage, n, n_train, n_test, seed, balance_key):
    path = Path("data") / f"{stage}_n{n}_{balance_key}_train{n_train}_test{n_test}_seed{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    t0 = time.time()
    train = generate(stage, n, n_train, seed=seed, balance_key=balance_key)
    test = generate(stage, n, n_test, seed=seed + 10_000, balance_key=balance_key)
    seen = {frozenset(cx) for cx, _, _ in train}
    test = [ex for ex in test if frozenset(ex[0]) not in seen]
    d = {"train": to_tensors(train, n), "test": to_tensors(test, n),
         "baselines": {"f-vector lookup": lookup_baseline(train, test, fvector_key),
                       "simplex-count lookup": lookup_baseline(train, test, count_key)}}
    print(f"generated data in {time.time() - t0:.0f}s")
    path.parent.mkdir(exist_ok=True)
    torch.save(d, path)
    return d


def balanced_accuracy(pred, y):
    return sum((pred[y == k] == k).float().mean().item() for k in y.unique()) / len(y.unique())


def heads_for(d):
    return 4 if d % 4 == 0 and d >= 8 else (2 if d % 2 == 0 else 1)


def train_one(data, n, n_classes, width, layers, seed, epochs, lr, batch_size):
    torch.manual_seed(seed)
    xtr, ptr, ytr = data["train"]
    xte, pte, yte = data["test"]
    model = SimplexSetTransformer(n, n_classes, width, layers, heads_for(width), 2 * width)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * ((len(ytr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), batch_size):
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(xtr[idx], ptr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        pred = model(xte, pte).argmax(-1)
        train_pred = model(xtr, ptr).argmax(-1)
    per_class = {int(k): (pred[yte == k] == k).float().mean().item() for k in yte.unique()}
    return model, {
        "params": n_params(model), "test_acc": (pred == yte).float().mean().item(),
        "balanced_acc": balanced_accuracy(pred, yte),
        "train_acc": (train_pred == ytr).float().mean().item(), "per_class_acc": per_class,
    }


def plot(results_path: Path, baselines: dict, n_classes: int, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in results_path.read_text().splitlines()]
    by_p: dict[int, list[float]] = {}
    for r in rows:
        pc = r["per_class_acc"]
        by_p.setdefault(r["params"], []).append(sum(pc.values()) / len(pc))  # balanced accuracy
    ps = sorted(by_p)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for p in ps:
        ax.scatter([p] * len(by_p[p]), by_p[p], color="#9aa5b1", s=18, zorder=2)
    ax.plot(ps, [max(by_p[p]) for p in ps], "-o", color="#1f6feb", label="best of seeds", zorder=3)
    ax.plot(ps, [sum(by_p[p]) / len(by_p[p]) for p in ps], "--", color="#1f6feb",
            alpha=0.6, label="mean of seeds", zorder=3)
    for (name, (_, bal)), c in zip(baselines.items(), ["#d1242f", "#bf8700"]):
        ax.axhline(bal, color=c, ls=":", label=f"{name} ({bal:.2f})")
    ax.axhline(1 / n_classes, color="#57606a", ls="-.", label=f"constant answer ({1 / n_classes:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("balanced test accuracy\n(mean of per-class accuracies)")
    ax.set_title(f"{rows[0]['stage']}, \u2264{rows[0]['n_vertices']} vertices: accuracy vs. model size "
                 f"({rows[0]['layers']} layers)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved plot to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(SAMPLERS), default="graph")
    ap.add_argument("--n-vertices", type=int, default=None)
    ap.add_argument("--widths", type=int, nargs="*", default=[])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=20000, help="before removing train duplicates")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--balance", choices=["fvector", "counts"], default="counts",
                    help="statistic to balance labels on (counts = f-vector + maximal-simplex counts)")
    ap.add_argument("--plot", action="store_true", help="only redraw the plot")
    args = ap.parse_args()

    n = args.n_vertices or (6 if args.stage == "graph" else 8)
    _, max_dim = SAMPLERS[args.stage]
    n_classes = max_dim + 2
    data = load_data(args.stage, n, args.n_train, args.n_test, seed=0, balance_key=args.balance)
    out_dir = Path("sweeps")
    out_dir.mkdir(exist_ok=True)
    results = out_dir / f"{args.stage}_n{n}_{args.balance}_L{args.layers}.jsonl"
    print(f"train {len(data['train'][2])}, unseen test {len(data['test'][2])} "
          f"(test class counts {torch.bincount(data['test'][2]).tolist()})")
    print(f"constant-answer balanced accuracy: {1 / n_classes:.3f}")
    for name, (acc, bal) in data["baselines"].items():
        print(f"{name}: accuracy {acc:.3f}, balanced {bal:.3f}")

    for w in ([] if args.plot else args.widths):
        for seed in args.seeds:
            t0 = time.time()
            model, r = train_one(data, n, n_classes, w, args.layers, seed,
                                 args.epochs, args.lr, args.batch_size)
            r |= {"stage": args.stage, "n_vertices": n, "width": w, "layers": args.layers,
                  "seed": seed, "epochs": args.epochs, "secs": round(time.time() - t0, 1)}
            with results.open("a") as f:
                f.write(json.dumps(r) + "\n")
            Path("runs").mkdir(exist_ok=True)
            torch.save(model.state_dict(), f"runs/sweep_{args.stage}_w{w}_L{args.layers}_s{seed}.pt")
            print(f"width {w:3d} ({r['params']:6d} params) seed {seed}: test {r['test_acc']:.3f}  "
                  f"balanced {r['balanced_acc']:.3f}  "
                  f"train {r['train_acc']:.3f}  ({r['secs']}s)", flush=True)

    if results.exists():
        plot(results, data["baselines"], n_classes, results.with_suffix(".png"))


if __name__ == "__main__":
    main()

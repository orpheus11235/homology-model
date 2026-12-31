"""Train a small transformer to predict the top degree of nonzero reduced Z/2-homology.

Examples:
    python train.py --stage graph
    python train.py --stage complex2 --n-vertices 8 --n-train 40000 --epochs 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from homology_model.complexes import class_names
from homology_model.dataset import fvector_baseline, generate, label_counts, to_tensors
from homology_model.generators import SAMPLERS
from homology_model.model import SimplexSetTransformer, n_params


def evaluate(model, x, pad, y, n_classes, batch_size=1024):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            preds.append(model(x[i:i + batch_size], pad[i:i + batch_size]).argmax(-1))
    pred = torch.cat(preds)
    conf = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        conf[t, p] += 1
    return (pred == y).float().mean().item(), conf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(SAMPLERS), default="graph")
    ap.add_argument("--n-vertices", type=int, default=None, help="default: 6 for graph, 8 for complex2")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--no-balance", action="store_true", help="skip f-vector rebalancing")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()

    n = args.n_vertices or (6 if args.stage == "graph" else 8)
    if args.stage == "complex2" and n < 7:
        ap.error("complex2 needs --n-vertices >= 7 (the torus needs 7 vertices)")
    torch.manual_seed(args.seed)
    _, max_dim = SAMPLERS[args.stage]
    names = class_names(max_dim)
    n_classes = len(names)

    t0 = time.time()
    balance = not args.no_balance
    train = generate(args.stage, n, args.n_train, seed=args.seed, balance=balance)
    test = generate(args.stage, n, args.n_test, seed=args.seed + 10_000, balance=balance)
    print(f"generated {len(train)} train / {len(test)} test complexes in {time.time() - t0:.1f}s")
    # Drop test complexes that also occur in training (as labeled complexes),
    # so test accuracy can't come from memorization.
    seen = {frozenset(cx) for cx, _, _ in train}
    n_before = len(test)
    test = [ex for ex in test if frozenset(ex[0]) not in seen]
    print(f"  removed {n_before - len(test)} test complexes also in train; {len(test)} remain")
    for split, data in [("train", train), ("test", test)]:
        c = label_counts(data)
        print(f"  {split} labels: " + ", ".join(f"{names[k]}={c[k]}" for k in range(n_classes)))
    print(f"f-vector-only baseline test accuracy: {fvector_baseline(train, test):.3f}")
    majority = label_counts(test).most_common(1)[0][1] / len(test)
    print(f"majority-class test accuracy:         {majority:.3f}")

    xtr, ptr, ytr = to_tensors(train, n)
    xte, pte, yte = to_tensors(test, n)

    model = SimplexSetTransformer(n, n_classes, args.d_model, args.n_layers, args.n_heads, 2 * args.d_model)
    print(f"model: {n_params(model)} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * ((len(ytr) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        total = 0.0
        for i in range(0, len(ytr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = loss_fn(model(xtr[idx], ptr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            acc, _ = evaluate(model, xte, pte, yte, n_classes)
            print(f"epoch {epoch:3d}  train loss {total / len(ytr):.4f}  test acc {acc:.3f}")

    acc, conf = evaluate(model, xte, pte, yte, n_classes)
    print("\nconfusion matrix (rows = true, columns = predicted):")
    w = max(len(s) for s in names)
    print(" " * (w + 2) + "  ".join(f"{s:>{w}}" for s in names))
    for k, row in enumerate(conf.tolist()):
        print(f"{names[k]:>{w}}  " + "  ".join(f"{v:>{w}}" for v in row))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.stage}_n{n}_d{args.d_model}_L{args.n_layers}_seed{args.seed}.pt"
    torch.save({"state_dict": model.state_dict(), "args": vars(args) | {"n_vertices": n},
                "test_acc": acc}, path)
    print(f"\nsaved model to {path}")


if __name__ == "__main__":
    main()

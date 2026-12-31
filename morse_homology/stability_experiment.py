"""Is the assembled network a stable solution?   Three copies of the trained G in the fixed wiring, plus noise, then retrained
on the three Betti numbers only, with the recipe of reuse_experiment.py (separate weights, no fact, no new start).

Noise: every weight tensor gets independent normal noise of size --noise times that tensor's own root mean square.

    python stability_experiment.py run --noise 0.3 --seed 0
    python stability_experiment.py table
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from morse_experiment import DATA, RUNS, evaluate, g_tests, load_g
from morse_model.morse_net import MorseNet
from reuse_experiment import KINDS, PARTS, Once, swaps

OUT, G = Path("sweeps/stability"), RUNS / "morse_g_d32_L2_s0.pt"


def flat(net):
    return {p: torch.cat([w.detach().flatten() for w in getattr(net, p).parameters()]) for p in PARTS}


def noisy(net, size):
    """A copy of the network with noise relative to the size of each weight tensor."""
    net = copy.deepcopy(net)
    with torch.no_grad():
        for w in net.parameters():
            w.add_(size * w.pow(2).mean().sqrt() * torch.randn_like(w))
    return net


def distances(orig, start, end):
    """Per part, relative to the size of the original weights: how far the noise and the training moved it,
    and which share of the noise is still there (1: all of it, 0: gone)."""
    res = {}
    for p in PARTS:
        o, noise, moved = orig[p], start[p] - orig[p], end[p] - orig[p]
        res[p] = {"noise": round((noise.norm() / o.norm()).item(), 4), "end": round((moved.norm() / o.norm()).item(), 4),
                  "noise_left": round((moved @ noise / (noise @ noise)).item(), 4) if noise.norm() > 0 else None}
    return res


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    name = f"noise{a.noise:g}_s{a.seed}{a.tag}"
    g = load_g(G)
    original = MorseNet(*[copy.deepcopy(g) for _ in PARTS])
    net = noisy(original, a.noise)
    orig, start = flat(original), flat(net)
    d = torch.load(DATA)
    (tris, y), (tt, ty) = d["train"], d["test"]
    graphs = tuple(x[:4000] for x in g_tests()["held_out"])
    before = evaluate(net, tt, ty, graphs)
    print(f"[{name}] before: {before}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4, eps=a.eps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    fast = MorseNet(Once(net.detect), net.min_g, net.max_g)
    t0, seen, history = time.time(), [], []
    for step in range(1, a.steps + 1):
        i = torch.randint(len(y), (a.batch,))
        out = fast(tris[i])
        loss = (F.cross_entropy(out["b0"], y[i, 0]) + F.cross_entropy(out["b2"], y[i, 2])
                + F.smooth_l1_loss(out["b1"], y[i, 1].float()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        seen.append(loss.item())
        if step % max(1, a.steps // 20) == 0:
            r = evaluate(net, tris[-500:], y[-500:], graphs)       # training surfaces: the test set is kept for the end
            history.append({"step": step, "loss": sum(seen[-50:]) / len(seen[-50:]),
                            **{k: r[k] for k in ("soft", "hard", "detector_recall")}, "distances": distances(orig, start, flat(net))})
            print(f"[{name}] {step} loss {history[-1]['loss']:.4f} soft {r['soft']} hard {r['hard']} "
                  f"recall {r['detector_recall']} {time.time() - t0:.0f}s", flush=True)
    log = {"noise": a.noise, "seed": a.seed, "steps": a.steps, "eps": a.eps, "before": before, **evaluate(net, tt, ty, graphs),
           "swap_hard": swaps(net, tt, ty), "distances": distances(orig, start, flat(net)), "history": history,
           "seconds": round(time.time() - t0)}
    log["solved"] = log["soft"] >= 0.99
    log["roles"] = log["hard"] >= 0.95 and min(log["detector_recall"].values()) >= 0.95      # the strict rule of sections 11 and 12
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), RUNS / f"stability_{name}.pt")
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    print("final", {k: v for k, v in log.items() if k != "history"}, flush=True)


def table(a):
    rs = [json.loads(p.read_text()) for p in OUT.glob(f"noise*_s?{a.tag}.json")]
    rs = [r for r in rs if r["steps"] == 8000]
    for n in sorted({r["noise"] for r in rs}):
        q = sorted((r for r in rs if r["noise"] == n), key=lambda r: r["seed"])
        print(f"\nnoise {n}: solved {sum(r['solved'] for r in q)}, roles {sum(r['roles'] for r in q)}, both {sum(r['solved'] and r['roles'] for r in q)} of {len(q)}")
        for r in q:
            print(f"  s{r['seed']} before {r['before']['soft']:.3f} after {r['soft']:.4f} yes/no {r['hard']:.4f} recall {[r['detector_recall'][k] for k in KINDS]} "
                  f"swap {list(r['swap_hard'].values())} random graphs {[r['copies_on_random_graphs'][p][2] for p in PARTS]} "
                  f"noise left {[r['distances'][p]['noise_left'] for p in PARTS]} moved {[r['distances'][p]['end'] for p in PARTS]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--eps", type=float, default=1e-8, help="Adam: gradients much smaller than this give small steps")
    p.add_argument("--tag", default="")
    sub.add_parser("table").add_argument("--tag", default="", help="_eps for the runs with --eps 1e-4")
    a = ap.parse_args()
    {"run": run, "table": table}[a.cmd](a)

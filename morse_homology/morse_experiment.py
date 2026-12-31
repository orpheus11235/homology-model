"""Build a homology network out of copies of one small graph module, then take it apart.

    python morse_experiment.py g --d 64 --layers 3        # 1. train G on random graphs
    python morse_experiment.py data                       # surfaces, labelled exactly
    python morse_experiment.py run --mode assembled       # 2. copies of G, no further training
    python morse_experiment.py run --mode finetune        # 3a. train the assembly end to end
    python morse_experiment.py run --mode regrow          # 3b. same, but the detector starts random
    python morse_experiment.py run --mode scratch         # 3c. same architecture, all weights random
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from morse_model.morse_data import (held_out, random_graphs, surface_examples, to_tensors)
from morse_model.morse_net import GraphRank, K, MorseNet, exact_ranks, predict
from homology_model.model import n_params

RUNS, DATA, RESULTS = Path("runs"), Path("data/morse.pt"), Path("sweeps/morse.jsonl")


def matched_pairs(per_n=1500):
    """Graph pairs with equal counts of nodes, edges and isolated nodes but different ranks.
    Any function of those counts scores exactly 50% at telling the two apart."""
    from graph_zoo import PAIRS
    rng, graphs = random.Random(99), []
    for n in (8, 9, 10):
        for task in ("connected", "cycle"):
            for _ in range(per_n // 2):
                graphs += [(n, g) for g in PAIRS[task](n, rng)]
    node, adj = torch.zeros(len(graphs), K), torch.zeros(len(graphs), K, K)
    for i, (n, es) in enumerate(graphs):
        node[i, :n] = 1
        p = rng.sample(range(n), n)
        for a, b in es:
            adj[i, p[a], p[b]] = adj[i, p[b], p[a]] = 1
    return node, adj


@torch.no_grad()
def g_accuracy(g, node, adj):
    """Fraction of graphs with (b0 right, b1 right, both right)."""
    b0, b1 = exact_ranks(node, adj)
    out = [g(n, a) for n, a in zip(node.split(4096), adj.split(4096))]
    ok0 = torch.cat([o[0].argmax(-1) for o in out]) == b0
    ok1 = torch.cat([o[1].argmax(-1) for o in out]) == b1
    return [round(x.float().mean().item(), 4) for x in (ok0, ok1, ok0 & ok1)]


def g_tests():
    node, adj = random_graphs(200_000, torch.Generator().manual_seed(10**6))
    h = held_out(node, adj)
    return {"held_out": (node[h], adj[h]), "matched": matched_pairs()}


def train_g(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    g = GraphRank(a.d, a.layers)
    tests = g_tests()
    opt = torch.optim.AdamW(g.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        node, adj = random_graphs(1024, gen)
        ok = ~held_out(node, adj)
        node, adj = node[ok], adj[ok]
        b0, b1 = exact_ranks(node, adj)
        l0, l1 = g(node, adj)
        loss = F.cross_entropy(l0, b0) + F.cross_entropy(l1, b1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % (a.steps // 8) == 0:
            acc = {k: g_accuracy(g, *v) for k, v in tests.items()}
            print(f"d{a.d} L{a.layers} step {step} loss {loss.item():.4f} [b0,b1,both] {acc} {time.time()-t0:.0f}s", flush=True)
    path = RUNS / f"morse_g_d{a.d}_L{a.layers}_s{a.seed}.pt"
    torch.save({"d": a.d, "layers": a.layers, "state": g.state_dict(), "acc": acc}, path)
    print("saved", path, n_params(g), "params")


def make_data(a):
    jobs = [(500, 1000 + i) for i in range((a.train + a.pool) // 500)]
    with mp.get_context("fork").Pool(6) as pool:
        ex = [e for part in pool.map(surface_examples, jobs, chunksize=1) for e in part]
    train, pool_ = ex[:a.train], ex[a.train:]
    seen = {tuple(e[0]) for e in train}
    # Count-matched test set: among surfaces with identical counts, equally many of each answer.
    groups = defaultdict(lambda: defaultdict(list))
    for e in pool_:
        if tuple(e[0]) not in seen:
            groups[e[2]][e[1]].append(e)
    test = []
    for by_answer in groups.values():
        if len(by_answer) > 1:
            m = min(map(len, by_answer.values()))
            test += [e for es in by_answer.values() for e in es[:m]]
    random.Random(0).shuffle(test)
    test = test[:a.test]
    # baseline: most common answer among training surfaces with the same counts
    # (#vertices, #edges, #triangles, #boundary edges)
    table, overall = defaultdict(Counter), Counter(e[1] for e in train)
    for e in train:
        table[e[2]][e[1]] += 1
    guess = lambda e: (table.get(e[2]) or overall).most_common(1)[0][0]
    base = sum(guess(e) == e[1] for e in test) / len(test)
    major = overall.most_common(1)[0][1] / len(train)
    print(f"{len(train)} train, {len(test)} test, {len(overall)} answers | majority {major:.3f}, counts lookup {base:.3f}")
    DATA.parent.mkdir(exist_ok=True)
    torch.save({"train": to_tensors(train), "test": to_tensors(test), "counts_baseline": base, "majority": major}, DATA)


def load_g(path):
    s = torch.load(path)
    g = GraphRank(s["d"], s["layers"])
    g.load_state_dict(s["state"])
    return g


@torch.no_grad()
def evaluate(net, tris, y, graphs):
    """End-to-end accuracy, and whether each copy still does the job it was built for."""
    rec = defaultdict(list)
    for t, yy in zip(tris.split(250), y.split(250)):
        for hard in (True, False):
            p = predict(net(t, hard=hard)) == yy
            rec["hard" if hard else "soft"].append(p.all(1))
            if not hard:
                rec["per_degree"].append(p)
        out = net(t)
        l0, l1 = out["detect"]
        b0, b1 = exact_ranks(*out["links"])
        kind = lambda b0, b1: torch.where(b1 > 0, 3, b0.clamp(max=2))   # min, regular, saddle, max
        rec["kind"].append(torch.stack([kind(l0.argmax(-1), l1.argmax(-1)), kind(b0, b1)], 1))
    kinds = torch.cat(rec["kind"])
    res = {k: round(torch.cat(rec[k]).float().mean().item(), 4) for k in ("hard", "soft")}
    res["soft_b0_b1_b2"] = [round(x, 4) for x in torch.cat(rec["per_degree"]).float().mean(0).tolist()]
    res["detector_recall"] = {n: round((kinds[kinds[:, 1] == i, 0] == i).float().mean().item(), 4)
                              for i, n in enumerate(["min", "regular", "saddle", "max"])}
    res["copies_on_random_graphs"] = {n: g_accuracy(getattr(net, n), *graphs)
                                      for n in ("detect", "min_g", "max_g")}
    return res


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    d = torch.load(DATA)
    g = load_g(a.g)
    if a.mode == "scratch":
        s = torch.load(a.g)
        parts = [GraphRank(s["d"], s["layers"]) for _ in range(3)]
    else:
        parts = [copy.deepcopy(g) for _ in range(3)]
        if a.mode == "regrow":
            parts[0] = GraphRank(g.embed.out_features, len(g.blocks))
    net = MorseNet(*parts)
    start = copy.deepcopy(net.state_dict())
    graphs = g_tests()["held_out"]
    graphs = tuple(x[:4000] for x in graphs)
    (tris, y), (tt, ty) = d["train"], d["test"]
    log = {"mode": a.mode, "seed": a.seed, "g": a.g, "steps": 0 if a.mode == "assembled" else a.steps,
           "params": n_params(net), "counts_baseline": d["counts_baseline"]}
    if a.mode != "assembled":
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
        t0, seen = time.time(), []
        for step in range(1, a.steps + 1):
            i = torch.randint(len(y), (a.batch,))
            out = net(tris[i])
            loss = (F.cross_entropy(out["b0"], y[i, 0]) + F.cross_entropy(out["b2"], y[i, 2])
                    + F.smooth_l1_loss(out["b1"], y[i, 1].float()))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            seen.append(loss.item())
            if step % (a.steps // 5) == 0:
                part = evaluate(net, tt[:500], ty[:500], graphs)
                print(f"[{a.mode} s{a.seed}] step {step} loss {sum(seen[-50:])/50:.4f} soft {part['soft']} hard {part['hard']} {time.time()-t0:.0f}s", flush=True)
        log["relative_weight_change"] = {
            n: round((sum(((v - start[k]) ** 2).sum() for k, v in net.state_dict().items() if k.startswith(n))
                      / sum((start[k] ** 2).sum() for k in start if k.startswith(n))).sqrt().item(), 3)
            for n in ("detect", "min_g", "max_g")}
        torch.save(net.state_dict(), RUNS / f"morse_{a.mode}_s{a.seed}{a.tag}.pt")
    log |= evaluate(net, tt, ty, graphs)
    print(json.dumps(log, indent=1))
    with RESULTS.open("a") as f:
        f.write(json.dumps(log) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("g")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-3)
    p = sub.add_parser("data")
    p.add_argument("--train", type=int, default=30000)
    p.add_argument("--pool", type=int, default=30000, help="surfaces to draw the matched test set from")
    p.add_argument("--test", type=int, default=3000)
    p = sub.add_parser("run")
    p.add_argument("--mode", choices=["assembled", "finetune", "regrow", "scratch"], required=True)
    p.add_argument("--g", default="runs/morse_g_d64_L3_s0.pt")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tag", default="", help="suffix for the saved weights")
    p.add_argument("--lr", type=float, default=1e-3)
    for p in sub.choices.values():
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    {"g": train_g, "data": make_data, "run": run}[a.cmd](a)

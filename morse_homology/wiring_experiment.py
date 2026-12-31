"""Can a network learn to connect copies of a frozen module?   (see morse_model/wiring.py)

    python wiring_experiment.py data                         # surfaces with boundary, as graphs
    python wiring_experiment.py all-wirings                  # try every wiring: which are correct?
    python wiring_experiment.py learn --method reinforce --seeds 0 1 2
"""
import argparse
import json
import multiprocessing as mp
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from morse_model.flag_data import examples, to_adj, triangles
from morse_model.wiring import (GRAPHS, QUESTIONS, SIGNS, SIZES, WALKS, correct, describe, prepare, readout, run)
from morse_experiment import RUNS, load_g

DATA = Path("data/wiring.pt")
G_PATH = RUNS / "morse_g_d64_L3_s0.pt"


def make_data():
    g = load_g(G_PATH)
    torch.set_num_threads(5)
    saved = {}
    with mp.get_context("fork").Pool(5) as pool:
        for name, lo, hi, count, seed in (("train", 14, 40, 6000, 1), ("test", 14, 40, 16000, 2), ("large", 41, 60, 16000, 3)):
            jobs = [(500, seed * 100_000 + i, lo, hi, True) for i in range(count // 500)]
            ex = [e for part, _ in pool.map(examples, jobs, chunksize=1) for e in part]
            keys = pool.map(count_key, ex, chunksize=200)
            if name != "train":              # count-matched, as in the earlier experiments
                half = len(ex) // 2
                table, groups = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
                for e, k in zip(ex[half:], keys[half:]):
                    table[k][e[2]] += 1
                for e, k in zip(ex[:half], keys[:half]):
                    groups[k][e[2]].append((e, k))
                pick = []
                for by in groups.values():
                    if len(by) > 1:
                        m = min(map(len, by.values()))
                        pick += [e for es in by.values() for e in es[:m]]
                random.Random(0).shuffle(pick)
                pick = pick[:1500]
                base = sum(bool(table[k]) and table[k].most_common(1)[0][0] == e[2] for e, k in pick) / len(pick)
                ex = [e for e, _ in pick]
                saved[name + "_counts_baseline"] = base
                print(f"{name}: {len(ex)} graphs, counts lookup {base:.3f}, b2 = b0 in {sum(e[2][0] == e[2][2] for e in ex) / len(ex):.2f}")
            saved[name] = prepare(g, to_adj(ex, hi), torch.tensor([e[2] for e in ex]))
    DATA.parent.mkdir(exist_ok=True)
    torch.save(saved, DATA)


def count_key(e):
    return e[1], len(e[0]), len(triangles(to_adj([e], e[1])[0].int().tolist()))


def subset(d, i):
    return {k: v[i] for k, v in d.items()}


@torch.no_grad()
def all_wirings(threads=5):
    """H_0 and H_2 each have 15 x 15 x 2 x 2 = 900 wirings (what the nodes are, what joins them, walk,
    minus rim); H_1 has 3 x 3^5 = 729 given the right H_0 and H_2. Screen on 300 graphs, confirm on test."""
    torch.set_num_threads(threads)
    g, data = load_g(G_PATH), torch.load(DATA)

    def score(d, gq, gc, walk):
        f = d["facts"].float()
        l = readout(g, f[:, :, gq // 5, gq % 5], f[:, :, gc // 5, gc % 5], d["reach"][:, walk].float()).argmax(-1)
        return {(k, m): (l - m * d["rim"] == d["y"][:, k]).float().mean().item() for k in (0, 2) for m in (0, 1)}

    small, test = subset(data["train"], slice(0, 300)), data["test"]
    name = lambda i: f"{GRAPHS[i // 5]} {QUESTIONS[i % 5]}"
    found, screened = {0: [], 2: []}, {0: [], 2: []}
    for gq in range(15):
        for gc in range(15):
            for walk in range(2):
                s = score(small, gq, gc, walk)
                full = score(test, gq, gc, walk) if max(s.values()) > 0.9 else s
                for (k, m), a in s.items():
                    screened[k].append(a)
                    if a > 0.9:
                        found[k].append((round(full[k, m], 4), f"nodes [{name(gq)}] joined by [{name(gc)}] walking {WALKS[walk]}{' minus rim' if m else ''}"))
    res = {}
    for k in (0, 2):
        good = sorted((x for x in found[k] if x[0] >= 0.99), reverse=True)
        res[f"H{k}"] = {"n_wirings": len(screened[k]), "n_correct": len(good), "correct": good,
                        "median_accuracy": sorted(screened[k])[len(screened[k]) // 2]}
    d, good = test, []
    for gi in range(3):
        for c in torch.cartesian_prod(*[torch.tensor(SIGNS)] * 5):
            p = c[0] * d["y"][:, 0] + c[1] * d["y"][:, 2] + c[2] * d["n"] + c[3] * d["sums"][:, gi, 0] + c[4] * d["sums"][:, gi, 1]
            a = (p == d["y"][:, 1]).float().mean().item()
            if a >= 0.99:
                good.append((round(a, 4), f"{GRAPHS[gi]} H0,H2,one,b0,b1 = {[int(x) for x in c]}"))
    res["H1"] = {"n_wirings": 729, "n_correct": len(good), "correct": good}
    Path("sweeps/wiring_all.json").write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(k, {a: b for a, b in r.items() if a != "correct"})
        for c in r["correct"][:40]:
            print("   ", c)


# which outputs a decision can influence, as columns of `correct` (H_0, H_1, H_2)
AFFECTS = {n: [0, 1, 2] if n.startswith("ch") else [0, 1] if n.startswith("H0") else [2, 1] if n.startswith("H2.") else [1] for n in SIZES}


def learn(method, seed, steps, batch, lr, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    g = load_g(G_PATH).requires_grad_(False)
    data = torch.load(DATA)
    train = data["train"]
    theta = {n: (0.01 * torch.randn(k)).requires_grad_() for n, k in SIZES.items()}
    opt = torch.optim.Adam(theta.values(), lr=lr)
    t0, curve = time.time(), []

    @torch.no_grad()
    def test(split):
        w = {n: F.one_hot(p.argmax(), len(p)).float().expand(500, -1) for n, p in theta.items()}
        ok = []
        for i in range(0, len(data[split]["y"]), 500):
            d = subset(data[split], slice(i, i + 500))
            m = len(d["y"])
            l, _, h1 = run(g, d, {k: v[:m] for k, v in w.items()})
            ok.append(correct(l, h1, d["y"]))
        ok = torch.cat(ok)
        return [round(x, 4) for x in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]

    for step in range(steps):
        frac = step / steps
        d = subset(train, torch.randint(len(train["y"]), (batch,)))
        y = d["y"]
        if method == "reinforce":            # every graph in the batch tries its own random wiring
            pick = {n: torch.multinomial(p.softmax(0).detach(), batch, replacement=True) for n, p in theta.items()}
            with torch.no_grad():
                l, _, h1 = run(g, d, {n: F.one_hot(i, SIZES[n]).float() for n, i in pick.items()})
                ok = correct(l, h1, y).float()
                adv = ok - ok.mean(0)
            loss = 0
            for n, p in theta.items():
                logp = p.log_softmax(0)
                loss = loss - (logp[pick[n]] * adv[:, AFFECTS[n]].sum(1)).mean()
                loss = loss + 0.03 * (1 - frac) * (logp.exp() * logp).sum()      # keep exploring early on
        else:
            tau = 2.0 * (0.2 / 2.0) ** frac
            if method == "gumbel":           # definite wiring forwards, soft gradient backwards
                w = {n: F.gumbel_softmax(p.expand(batch, -1), tau, hard=True) for n, p in theta.items()}
            else:                            # "soft": a blend of all wirings that sharpens over time
                w = {n: (p / tau).softmax(0).expand(batch, -1) for n, p in theta.items()}
            l, h1, _ = run(g, d, w)
            loss = F.cross_entropy(l[0], y[:, 0]) + F.cross_entropy(l[2], y[:, 2]) + F.smooth_l1_loss(h1, y[:, 1].float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(theta.values(), 1.0)
        opt.step()
        if (step + 1) % (steps // 8) == 0:
            curve.append([step + 1] + test("test"))
    choice = {n: p.argmax().item() for n, p in theta.items()}
    rec = {"method": method, "seed": seed, "steps": steps, "batch": batch, "lr": lr, "test_H0_H1_H2_all": test("test"),
           "large_H0_H1_H2_all": test("large"), "wiring": describe(choice), "choice": choice, "curve": curve,
           "seconds": round(time.time() - t0)}
    print(method, seed, "test", rec["test_H0_H1_H2_all"], "large", rec["large_H0_H1_H2_all"], f"{rec['seconds']}s")
    for line in rec["wiring"]:
        print("    ", line)
    print("     all-right over training:", [c[-1] for c in curve], flush=True)
    return rec


def learn_staged(seed, steps, wirings, per, lr, threads, staged=True, entropy=0.1):
    """Trial and error, judging each sampled wiring on `per` graphs (reward = fraction right, squared).
    staged: learn H_0 and H_2 first, fix them, then learn H_1. Otherwise all together."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    g = load_g(G_PATH).requires_grad_(False)
    data = torch.load(DATA)
    train = data["train"]
    theta = {n: (0.01 * torch.randn(k)).requires_grad_() for n, k in SIZES.items()}
    t0, first = time.time(), {}
    h1_names = [n for n in SIZES if n.startswith("H1")]
    one_hot = lambda pick: {n: F.one_hot(i.repeat_interleave(per), SIZES[n]).float() for n, i in pick.items()}
    fixed = lambda n, count: theta[n].argmax().expand(count)
    stages = [([n for n in SIZES if n not in h1_names], [0, 2], wirings), (h1_names, [1], 8 * wirings)] if staged \
        else [(list(SIZES), [0, 1, 2], wirings)]
    for names, outputs, count in stages:
        opt = torch.optim.Adam([theta[n] for n in names], lr=lr)
        if staged and outputs == [1]:        # H_0 and H_2 no longer change: compute them once
            preds = []
            with torch.no_grad():
                for i in range(0, len(train["y"]), 500):
                    d = subset(train, slice(i, i + 500))
                    l, _, _ = run(g, d, {n: F.one_hot(fixed(n, len(d["y"])), k).float() for n, k in SIZES.items()})
                    preds.append(torch.stack([l[0].argmax(-1), l[2].argmax(-1)], 1))
            preds = torch.cat(preds).float()
        for step in range(steps):
            i = torch.randint(len(train["y"]), (count * per,))
            d = subset(train, i)
            with torch.no_grad():
                pick = {n: torch.multinomial(theta[n].softmax(0), count, replacement=True) if n in names
                        else fixed(n, count) for n in SIZES}
                w = one_hot(pick)
                if staged and outputs == [1]:
                    c = {n: w[f"H1.{n}"] @ torch.tensor(SIGNS) for n in ("H0", "H2", "one", "b0", "b1")}
                    sums = torch.einsum("bgk,bg->bk", d["sums"], w["H1.graph"])
                    h1 = c["H0"] * preds[i, 0] + c["H2"] * preds[i, 1] + c["one"] * d["n"] + c["b0"] * sums[:, 0] + c["b1"] * sums[:, 1]
                    ok = torch.zeros(len(i), 3)
                    ok[:, 1] = h1.round() == d["y"][:, 1]
                else:
                    l, _, h1 = run(g, d, w)
                    ok = correct(l, h1, d["y"]).float()
                score = ok.view(count, per, 3).mean(1)
                for k in outputs:            # how many wirings were tried before a fully right one turned up
                    if k not in first and (score[:, k] == 1).any():
                        first[k] = step * count + int((score[:, k] == 1).int().argmax()) + 1
                adv = score ** 2
                adv = adv - adv.mean(0)
            loss = 0
            for n in names:
                logp = theta[n].log_softmax(0)
                use = [k for k in AFFECTS[n] if k in outputs]
                loss = loss - (logp[pick[n]] * adv[:, use].sum(1)).mean() + entropy * (1 - step / steps) * (logp.exp() * logp).sum() / len(names) * 3
            opt.zero_grad()
            loss.backward()
            opt.step()
    choice = {n: p.argmax().item() for n, p in theta.items()}

    @torch.no_grad()
    def test(split):
        ok = []
        for i in range(0, len(data[split]["y"]), 500):
            d = subset(data[split], slice(i, i + 500))
            l, _, h1 = run(g, d, {n: F.one_hot(torch.tensor(c), SIZES[n]).float().expand(len(d["y"]), -1) for n, c in choice.items()})
            ok.append(correct(l, h1, d["y"]))
        ok = torch.cat(ok)
        return [round(x, 4) for x in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]

    rec = {"method": "staged" if staged else "together", "seed": seed, "steps": steps, "wirings_per_step": wirings,
           "graphs_per_wiring": per, "lr": lr, "entropy": entropy, "test_H0_H1_H2_all": test("test"),
           "large_H0_H1_H2_all": test("large"), "wiring": describe(choice), "choice": choice,
           "first_perfect_after": {f"H{k}": v for k, v in first.items()}, "seconds": round(time.time() - t0)}
    print(rec["method"], seed, "test", rec["test_H0_H1_H2_all"], "large", rec["large_H0_H1_H2_all"],
          "first perfect sample", rec["first_perfect_after"], f"{rec['seconds']}s")
    for line in rec["wiring"]:
        print("    ", line, flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "all-wirings", "learn"])
    ap.add_argument("--method", choices=["staged", "together", "reinforce", "gumbel", "soft"], default="staged")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--wirings", type=int, default=48, help="wirings sampled per step (staged, together)")
    ap.add_argument("--entropy", type=float, default=0.1)
    ap.add_argument("--out", default="sweeps/wiring_learned.jsonl")
    a = ap.parse_args()
    if a.cmd == "data":
        make_data()
    elif a.cmd == "all-wirings":
        all_wirings(a.threads)
    else:
        for s in a.seeds:
            if a.method in ("staged", "together"):
                rec = learn_staged(s, a.steps, a.wirings, 8, a.lr, a.threads, a.method == "staged", a.entropy)
            else:
                rec = learn(a.method, s, a.steps, a.batch, a.lr, a.threads)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

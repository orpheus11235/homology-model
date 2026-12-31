"""Learned wiring with a menu too big to enumerate (morse_model/wiring_vague.py).

    python vague_experiment.py data
    python vague_experiment.py learn --seeds 0 1 2          # trial and error, in stages
    python vague_experiment.py random --seeds 0 1 2         # same number of wirings, no learning
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from morse_model.wiring_vague import AFFECTS, H1, SIZES, answers, describe, h1_answer, prepare
from morse_experiment import RUNS, load_g

DATA = Path("data/vague.pt")
G_PATH = RUNS / "morse_g_d64_L3_s0.pt"
PER = 8                      # graphs each sampled wiring is judged on


def make_data(threads, n_train=3000):
    torch.set_num_threads(threads)
    g, d, t0 = load_g(G_PATH), torch.load("data/plain.pt"), time.time()
    out = {}
    for k in ("train", "test", "large"):
        A, y = d[k]
        out[k] = prepare(g, A[:n_train], y[:n_train])
        print(k, len(out[k]["y"]), f"{time.time() - t0:.0f}s", flush=True)
    DATA.parent.mkdir(exist_ok=True)
    torch.save(out, DATA)


def take(d, i):
    return {k: v[i] for k, v in d.items()}


def evaluate(g, d, choice):
    ok = []
    for i in range(0, len(d["y"]), 500):
        e = take(d, slice(i, i + 500))
        c = {n: torch.full((len(e["y"]),), v) for n, v in choice.items()}
        h0, h2 = answers(g, e, c)
        ok.append(torch.stack([h0 == e["y"][:, 0], h1_answer(e, c, h0, h2).round() == e["y"][:, 1], h2 == e["y"][:, 2]], 1))
    ok = torch.cat(ok)
    return [round(x, 4) for x in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]


def search(seed, learn, steps, wirings, lr, entropy, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    g, data, t0 = load_g(G_PATH), torch.load(DATA), time.time()
    train, check = data["train"], take(data["train"], slice(0, 300))
    theta = {n: (0.01 * torch.randn(k)).requires_grad_() for n, k in SIZES.items()}
    decided, curve = {}, []
    for names, outputs in (([n for n in SIZES if n not in H1], (0, 2)), (H1, (1,))):
        opt = torch.optim.Adam([theta[n] for n in names], lr=lr)
        final = outputs == (1,)
        count = wirings * (8 if final else 1)            # the H_1 stage needs no calls to G
        best = (-1.0, None)
        if final:
            c = {n: torch.full((len(train["y"]),), decided.get(n, 0)) for n in SIZES}
            p = [answers(g, take(train, slice(i, i + 500)), {n: v[i:i + 500] for n, v in c.items()}) for i in range(0, len(train["y"]), 500)]
            p0, p2 = (torch.cat(v) for v in zip(*p))
        for step in range(steps):
            i = torch.randint(len(train["y"]), (count * PER,))
            d = take(train, i)
            pick = {n: torch.multinomial(theta[n].detach().softmax(0), count, replacement=True) for n in names}
            pick |= {n: torch.full((count,), v) for n, v in decided.items()}
            c = {n: v.repeat_interleave(PER) for n, v in pick.items()}
            if final:
                ok = (h1_answer(d, c, p0[i], p2[i]).round() == d["y"][:, 1])[:, None]
            else:
                h0, h2 = answers(g, d, c)
                ok = torch.stack([h0 == d["y"][:, 0], h2 == d["y"][:, 2]], 1)
            score = ok.float().view(count, PER, -1).mean(1)
            if not learn:                                # keep the best wiring seen, confirmed on 300 graphs
                j = score.sum(1).argmax().item()
                if score[j].sum() >= 0.75 * len(outputs):
                    trial = {n: v[j].item() for n, v in pick.items()}
                    s = evaluate(g, check, {n: trial.get(n, 0) for n in SIZES})
                    s = sum(s[k] for k in outputs)
                    if s > best[0]:
                        best = (s, trial)
                elif best[1] is None:
                    best = (-0.5, {n: v[j].item() for n, v in pick.items()})
                continue
            adv = score ** 2
            adv = adv - adv.mean(0)
            loss = 0
            for n in names:
                logp = theta[n].log_softmax(0)
                use = [q for q, k in enumerate(outputs) if k in AFFECTS[n]]
                loss = loss - (logp[pick[n]] * adv[:, use].sum(1)).mean()
                loss = loss + entropy * (1 - step / steps) * (logp.exp() * logp).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (step + 1) % (steps // 6) == 0:
                curve.append([step + 1] + [round(x, 3) for x in score.mean(0).tolist()])
        decided |= {n: theta[n].argmax().item() for n in names} if learn else {n: best[1][n] for n in names}
    rec = {"method": "learn" if learn else "random", "seed": seed, "steps": steps, "wirings": wirings, "lr": lr, "entropy": entropy,
           "test_H0_H1_H2_all": evaluate(g, data["test"], decided), "large_H0_H1_H2_all": evaluate(g, data["large"], decided),
           "wiring": describe(decided), "choice": decided, "curve": curve, "seconds": round(time.time() - t0)}
    print(rec["method"], seed, "test", rec["test_H0_H1_H2_all"], "large", rec["large_H0_H1_H2_all"], f"{rec['seconds']}s")
    print("\n".join("     " + w for w in rec["wiring"]), "\n     sampled accuracy:", curve, flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "learn", "random"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--wirings", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="sweeps/vague.jsonl")
    a = ap.parse_args()
    if a.cmd == "data":
        make_data(a.threads)
    else:
        for s in a.seeds:
            rec = search(s, a.cmd == "learn", a.steps, a.wirings, a.lr, a.entropy, a.threads)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

"""Closed surfaces given as plain graphs (all K3s filled), distance as the Morse function.

    python flag_experiment.py data     # training-size and larger test graphs
    python flag_experiment.py eval     # assembled network, no training on surfaces
"""
import json
import multiprocessing as mp
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from morse_model.flag_data import examples, to_adj
from morse_model.morse_net import ExactG, GraphMorseNet, predict
from morse_experiment import RUNS, load_g

DATA, RESULTS = Path("data/flag.pt"), Path("sweeps/flag.json")
SPLITS = {"14-40 vertices": (14, 40), "41-60 vertices": (41, 60)}


def counts(e):
    return (e[1], len(e[0]))


def make_data(per_split=16000, test=2000):
    saved = {}
    with mp.get_context("fork").Pool(5) as pool:
        for s, (name, (lo, hi)) in enumerate(SPLITS.items()):
            jobs = [(500, 10_000 * (s + 1) + i, lo, hi) for i in range(per_split // 500)]
            parts = pool.map(examples, jobs, chunksize=1)
            ex = [e for p, _ in parts for e in p]
            rejected = sum(r for _, r in parts)
            table = defaultdict(Counter)
            for e in ex[per_split // 2:]:
                table[counts(e)][e[2]] += 1
            # count-matched: among graphs with equal (#vertices, #edges), equally many of each answer
            groups = defaultdict(lambda: defaultdict(list))
            for e in {tuple(e[0]): e for e in ex[:per_split // 2]}.values():
                groups[counts(e)][e[2]].append(e)
            pick = []
            for g in groups.values():
                if len(g) > 1:
                    m = min(map(len, g.values()))
                    pick += [e for es in g.values() for e in es[:m]]
            random.Random(0).shuffle(pick)
            pick = pick[:test]
            guess = lambda e: table[counts(e)].most_common(1)[0][0] if table[counts(e)] else None
            base = sum(guess(e) == e[2] for e in pick) / len(pick)
            print(f"{name}: {len(pick)} matched test graphs, {len({e[2] for e in pick})} answers, "
                  f"counts lookup {base:.3f}, rejected as too big for G {rejected / (rejected + len(ex)):.1%}")
            saved[name] = {"A": to_adj(pick, hi).to(torch.int8), "y": torch.tensor([e[2] for e in pick]),
                           "counts_baseline": base, "rejected": rejected / (rejected + len(ex))}
    DATA.parent.mkdir(exist_ok=True)
    torch.save(saved, DATA)


@torch.no_grad()
def evaluate():
    torch.set_num_threads(5)
    data, results = torch.load(DATA), {}
    label_order = lambda A: torch.arange(A.shape[-1]).expand(A.shape[:2])
    nets = {"exact G": ExactG(), "G 23k": load_g(RUNS / "morse_g_d32_L2_s0.pt"), "G large": load_g(RUNS / "morse_g_d64_L3_s0.pt")}
    for split, d in data.items():
        A, y = d["A"].float(), d["y"]
        r = results[split] = {k: d[k] for k in ("counts_baseline", "rejected")} | {"n": len(y)}
        for name, g in nets.items():
            net = GraphMorseNet(g, g, g)
            for hard in (False, True):
                ok = torch.cat([(predict(net(a, hard=hard)) == b).all(1) for a, b in zip(A.split(100), y.split(100))])
                r[f"{name} {'rounded' if hard else 'soft'}"] = round(ok.float().mean().item(), 4)
        # how many critical points does each Morse function create? (exact)
        for name, order in (("distance", {}), ("random labels", {"order": label_order})):
            n = []
            for a in A[:500].split(100):
                (l0, l1) = GraphMorseNet(ExactG(), ExactG(), ExactG())(a, **order)["detect"]
                b0, b1 = l0.argmax(-1), l1.argmax(-1)
                n.append([(b0 == 0).sum().item(), (b0 - 1).clamp(min=0).sum().item(), (b1 > 0).sum().item()])
            r[f"mean min/saddle/max, {name}"] = [round(sum(c) / len(A[:500]), 1) for c in zip(*n)]
        print(split, json.dumps(r, indent=1))
    RESULTS.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"data": make_data, "eval": evaluate}[sys.argv[1]]()

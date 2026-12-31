"""The missing baseline: a plain transformer on the surfaces of RESULTS.md section 6.

One token per vertex: its own slot plus its adjacency row. Vertices get random slots out of 60 every
time a graph is seen, so there is no fixed labelling to memorize. No neighbourhood graphs, no
routing, no Morse function. Same attention blocks as the module G.

    python plain_transformer.py data
    python plain_transformer.py train --d 64 --layers 4                  # final answers only
    python plain_transformer.py train --d 64 --layers 4 --g-task         # also taught what G was taught
"""
import argparse
import json
import multiprocessing as mp
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_model.flag_data import examples, to_adj
from morse_model.morse_data import held_out, random_graphs
from morse_model.morse_net import N_B0, N_B1, Block, exact_ranks
from homology_model.model import n_params
from wiring_experiment import count_key

DATA, RUNS = Path("data/plain.pt"), Path("runs")
SLOTS = 60
SIZES = (5, 20, 5)            # classes for b_0, b_1, b_2


def matched(ex, keys):
    """The count-matched test set, built exactly as in wiring_experiment.make_data."""
    half = len(ex) // 2
    groups = defaultdict(lambda: defaultdict(list))
    for e, k in zip(ex[:half], keys[:half]):
        groups[k][e[2]].append(e)
    pick = []
    for by in groups.values():
        if len(by) > 1:
            m = min(map(len, by.values()))
            pick += [(e, None) for es in by.values() for e in es[:m]]
    random.Random(0).shuffle(pick)
    return [e for e, _ in pick[:1500]]


def make_data(n_train=60000):
    old, saved = torch.load("data/wiring.pt"), {}
    pack = lambda ex, n: (to_adj(ex, n).to(torch.uint8), torch.tensor([e[2] for e in ex]))
    with mp.get_context("fork").Pool(6) as pool:
        gen = lambda count, seed, lo, hi: [e for p, _ in pool.map(
            examples, [(500, seed * 100_000 + i, lo, hi, True) for i in range(count // 500)], chunksize=1) for e in p]
        for name, lo, hi, seed in (("test", 14, 40, 2), ("large", 41, 60, 3)):
            ex = gen(16000, seed, lo, hi)
            pick = matched(ex, pool.map(count_key, ex, chunksize=200))
            saved[name] = pack(pick, hi)
            assert torch.equal(saved[name][1], old[name]["y"]), "not the same test set"
        train, val = gen(n_train, 4, 14, 40), gen(3000, 5, 14, 40)
        table, overall = defaultdict(Counter), Counter(e[2] for e in train)
        for e, k in zip(train, pool.map(count_key, train, chunksize=500)):
            table[k][e[2]] += 1
        right = sum((table.get(k) or overall).most_common(1)[0][0] == e[2] for e, k in zip(val, pool.map(count_key, val, chunksize=200)))
        saved["val_counts_baseline"] = right / len(val)
        saved["train"], saved["val"] = pack(train, 40), pack(val, 40)
    DATA.parent.mkdir(exist_ok=True)
    torch.save(saved, DATA)
    print({k: tuple(v[0].shape) if isinstance(v, tuple) else v for k, v in saved.items()}, "largest b_1", saved["train"][1][:, 1].max().item())


class Plain(nn.Module):
    def __init__(self, d, layers, heads=4, strict=False):
        """strict: empty slots are fully invisible. Without it attention to them is only discouraged,
        and the runs in sweeps/plain/ learned to use them (see RESULTS.md)."""
        super().__init__()
        self.strict = strict
        self.embed = nn.Linear(2 * SLOTS, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, sum(SIZES)))
        self.g_head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, N_B0 + N_B1))

    def forward(self, A, node, g_task=False):
        B, n = node.shape
        slot = torch.rand(B, SLOTS).argsort(-1)[:, :n]
        row = torch.zeros(B, n, SLOTS).scatter_(2, slot[:, None].expand(B, n, n), A)
        x = self.embed(torch.cat([F.one_hot(slot, SLOTS).float(), row], -1) * node[..., None])
        bias = torch.log(node if self.strict else node.clamp_min(1e-6))[:, None, None]
        for b in self.blocks:
            x = b(x, bias)
        h = (self.norm(x) * node[..., None]).sum(1) / 16
        return self.g_head(h).split([N_B0, N_B1], -1) if g_task else self.head(h).split(SIZES, -1)


@torch.no_grad()
def score(net, A, y):
    ok = []
    for a, b in zip(A.split(250), y.split(250)):
        a = a.float()
        out = net(a, (a.sum(-1) > 0).float())
        ok.append(torch.stack([o.argmax(-1) == b[:, k] for k, o in enumerate(out)], 1))
    ok = torch.cat(ok)
    return [round(v, 4) for v in ok.float().mean(0).tolist() + [ok.all(1).float().mean().item()]]


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    data = torch.load(DATA)
    A, y = data["train"]
    net = Plain(a.d, a.layers)
    gen = torch.Generator().manual_seed(a.seed)
    name = f"plain_d{a.d}_L{a.layers}{'_gtask' if a.g_task else ''}_s{a.seed}"
    pre = a.steps // 3 if a.g_task else 0       # first G's task alone, then both together
    total = pre + a.steps
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    warm = lambda s, n: min(1.0, (s + 1) / (0.05 * n)) * (1 - s / n * 0.98)
    g_node, g_adj = random_graphs(40000, torch.Generator().manual_seed(77))
    h = held_out(g_node, g_adj)
    g_node, g_adj = g_node[h], g_adj[h]

    def g_accuracy():
        with torch.no_grad():
            o, t = net(g_adj, g_node, True), exact_ranks(g_node, g_adj)
        return round(((o[0].argmax(-1) == t[0]) & (o[1].argmax(-1) == t[1])).float().mean().item(), 4)

    t0, curve, seen = time.time(), [], []
    for step in range(total):
        rate = warm(step, pre) if step < pre else warm(step - pre, a.steps)
        for p in opt.param_groups:
            p["lr"] = a.lr * rate
        loss = 0
        if a.g_task:
            node, adj = random_graphs(512, gen)
            ok = ~held_out(node, adj)
            node, adj = node[ok], adj[ok]
            t, o = exact_ranks(node, adj), net(adj, node, True)
            loss = F.cross_entropy(o[0], t[0]) + F.cross_entropy(o[1], t[1])
        if step >= pre:
            i = torch.randint(len(y), (a.batch,))
            x = A[i].float()
            out = net(x, (x.sum(-1) > 0).float())
            main = sum(F.cross_entropy(o, y[i, k]) for k, o in enumerate(out))
            seen.append(main.item())
            loss = loss + main
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step + 1 == pre:
            print(f"[{name}] after G's task alone: {g_accuracy()} on held-out small graphs, {time.time() - t0:.0f}s", flush=True)
        if step >= pre and (step - pre + 1) % max(1, a.steps // 8) == 0:
            curve.append([step - pre + 1, round(sum(seen[-200:]) / len(seen[-200:]), 4)] + score(net, *data["val"]) + score(net, *data["test"]))
            print(f"[{name}] step {curve[-1][0]} loss {curve[-1][1]} val {curve[-1][5]} matched test {curve[-1][9]} {time.time() - t0:.0f}s", flush=True)
    rec = {"name": name, "d": a.d, "layers": a.layers, "g_task": a.g_task, "seed": a.seed, "params": n_params(net),
           "steps": a.steps, "batch": a.batch, "lr": a.lr, "columns": "H0,H1,H2,all", "train": score(net, A[:3000], y[:3000]),
           "val": score(net, *data["val"]), "val_counts_baseline": data["val_counts_baseline"], "test": score(net, *data["test"]),
           "large": score(net, *data["large"]), "g_task_accuracy": g_accuracy() if a.g_task else None,
           "curve_step_loss_val4_test4": curve, "seconds": round(time.time() - t0)}
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("curve")}), flush=True)
    if a.save:
        torch.save(net.state_dict(), RUNS / f"{name}.pt")
        Path("sweeps/plain").mkdir(exist_ok=True)
        Path(f"sweeps/plain/{name}.json").write_text(json.dumps(rec))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--g-task", action="store_true")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--no-save", dest="save", action="store_false")
    a = ap.parse_args()
    make_data() if a.cmd == "data" else train(a)

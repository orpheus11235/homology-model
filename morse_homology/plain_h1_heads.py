"""Are some heads really only for H_1, or is H_1 just easy to break?
    python plain_h1_heads.py CKPT TAG
"H_1 heads" = first-two-layer heads kept by both H_1 masks and by no H_0 or H_2 mask (chosen by the masks, which were
learned on training surfaces). Control: random 32-dimensional slices of the same layers' attention output."""
import json
import sys
from pathlib import Path

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, load, run, surfaces

torch.set_num_threads(3)
net = load(path)
A, y, closed = surfaces(1000)
m = {(k, s): torch.load(f"runs/long/mask_{tag}_H{k}_s{s}.pt") for k in range(3) for s in (0, 1)}
mean = m[0, 0]["means"][0]
used = {k: m[k, 0]["mask"][0] + m[k, 1]["mask"][0] for k in range(3)}
pick = lambda c: [(l, h) for l in (0, 1) for h in range(4) if c(l, h)]
only1 = pick(lambda l, h: used[1][l, h] == 2 and used[0][l, h] + used[2][l, h] == 0)
common = pick(lambda l, h: all(used[k][l, h] == 2 for k in range(3)))
eye, gen, res = torch.eye(D), torch.Generator().manual_seed(7), {}


def test(name, bases):
    def edit(kind, l, t, node):
        if kind == "att" and l in bases:
            t = t - (t - mean[l]) @ bases[l] @ bases[l].T
        return t
    ok = torch.stack([o.argmax(-1) == y[:, k] for k, o in enumerate(run(net, A, edit))], 1).float()
    r = [(100 * ok[c].mean(0)).tolist() for c in (closed, ~closed)]
    res[name] = r
    print(f"{name:26s} closed " + " ".join(f"{v:5.1f}" for v in r[0]) + "  bounded " + " ".join(f"{v:5.1f}" for v in r[1]), flush=True)


def heads(hs):
    return {l: torch.cat([eye[:, 32 * h:32 * h + 32] for a, h in hs if a == l], 1) for l in {a for a, _ in hs}}


print("H_1 heads", only1, " heads needed by all three", common)
test("intact", {})
test("all H_1 heads off", heads(only1))
for x in only1:
    test(f"H_1 head {x} off", heads([x]))
slices = [torch.linalg.qr(torch.randn(D, 32, generator=gen))[0] for _ in range(20)]
for i, q in enumerate(slices):
    test(f"random slice {i} layer {i % 2}", {i % 2: q})
for i in range(5):
    test(f"random slices {i} both layers", {0: slices[2 * i], 1: slices[2 * i + 1]})
Path(f"sweeps/h1_heads_{tag}.json").write_text(json.dumps(res))

"""Prediction 29: does a fresh copy have a second-layer head that matters mainly for H_1?
    python plain_replicate.py CKPT TAG
Switches off every head of the first two layers and 10 random slices of the second. No masks are needed. "H_1 head" is
defined as in the prediction: on surfaces with boundary H_1 loses at least 10 points, H_0 and H_2 under 3."""
import json
import sys
from pathlib import Path

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, load, run, surfaces
from plain_masks import averages
from plain_transformer import DATA, score

torch.set_num_threads(5)
net, data = load(path), torch.load(DATA)
A, y, closed = surfaces(1000)
torch.manual_seed(0)
mean = averages(net, data["train"][0][:1500])[0]
print("matched test", score(net, *data["test"]), "large", score(net, *data["large"]), flush=True)
eye, gen, res = torch.eye(D), torch.Generator().manual_seed(7), {}


def test(name, layer=None, basis=None):
    def edit(kind, l, t, node):
        return t - (t - mean[l]) @ basis @ basis.T if kind == "att" and l == layer else t
    ok = torch.stack([o.argmax(-1) == y[:, k] for k, o in enumerate(run(net, A, edit if basis is not None else None))], 1).float()
    res[name] = {"closed": (100 * ok[closed].mean(0)).tolist(), "bounded": (100 * ok[~closed].mean(0)).tolist()}
    lost = [a - b for a, b in zip(res["intact"]["bounded"], res[name]["bounded"])]
    hit = lost[1] >= 10 and lost[0] < 3 and lost[2] < 3
    print(f"{name:18s} closed " + " ".join(f"{v:5.1f}" for v in res[name]["closed"]) + "  bounded " + " ".join(f"{v:5.1f}" for v in res[name]["bounded"]), "  <- H_1 head" if hit else "", flush=True)


test("intact")
for l in (0, 1):
    for h in range(4):
        test(f"no head {l}.{h}", l, eye[:, 32 * h:32 * h + 32])
for i in range(10):
    test(f"random slice {i}", 1, torch.linalg.qr(torch.randn(D, 32, generator=gen))[0])
Path(f"sweeps/replicate_{tag}.json").write_text(json.dumps(res))

"""Is 1/(size of my piece) used for counting? Add "one more piece" of that signal and see whether H_0 rises by one.

    python plain_steer.py CKPT TAG

The signal's direction = how the vertex state changes with 1/size, fitted on training surfaces. Adding it with
total weight +1 (or -1), spread evenly over the vertices, should change H_0 by +1 (-1) if the network sums it.
Controls: a random direction, and the direction for "number of neighbours", both scaled to the same length. Doses 2 and 4 (last layer only) show whether the effect grows with the size of the push."""
import json
import sys
from pathlib import Path

import torch

path, tag = sys.argv[1:3]
sys.argv = sys.argv[:1]
from plain_inspect import D, facts, load, run, surfaces
from plain_transformer import DATA

torch.set_num_threads(1)
torch.manual_seed(0)
net, res = load(path), {}
T = torch.load(DATA)["train"][0][:2000]
same, _, there = facts(T)
inv, deg = 1 / (same & there[:, None]).sum(-1).clamp_min(1), T.float().sum(-1)
states = {}
run(net, T, watch=lambda l, x, node, start: states.setdefault(l, []).append(x.clone()))
A, y, closed = surfaces(1000)
base = [o.argmax(-1) for o in run(net, A)]
for l in (2, 4, 6):
    X = torch.cat(states[l])[there]
    X = X - X.mean(0)
    slope = lambda g: X.T @ (g[there] - g[there].mean()) / ((g[there] - g[there].mean()) ** 2).sum()
    v = slope(inv)
    ways = {"1/size": v, "neighbours": slope(deg), "random a": torch.randn(D), "random b": torch.randn(D)}
    for name, u in ways.items():
        u = u / u.norm() * v.norm()
        for dose in ((1, -1, 2, 4, -4) if l == 6 else (1, -1)):
            def watch(k, x, node, start):
                if k == l:
                    x += dose * u * (node / node.sum(1, keepdim=True))[..., None]
            out = [o.argmax(-1) for o in run(net, A, watch=watch)]
            ok = (y[:, 0] <= 3) if dose > 0 else (y[:, 0] >= 2)      # answers that can move that way
            d = [(a - b)[ok].float() for a, b in zip(out, base)]
            res[f"{l} {name} {dose:+d}"] = [t.mean().item() for t in d] + [(d[0] == (1 if dose > 0 else -1)).float().mean().item()]
            print(f"after {l} layers {name:10s} {dose:+d}: mean change H0 {d[0].mean():+.2f} H1 {d[1].mean():+.2f} H2 {d[2].mean():+.2f}   H0 moved by exactly {1 if dose > 0 else -1:+d}: {100 * (d[0] == (1 if dose > 0 else -1)).float().mean():.0f}%", flush=True)
Path(f"sweeps/steer_{tag}.json").write_text(json.dumps(res))

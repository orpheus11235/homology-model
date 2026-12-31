import copy

import torch

from morse_model.morse_net import GraphRank, MorseNet
from stability_experiment import distances, flat, noisy


def test_noise_and_distances():
    torch.manual_seed(0)
    g = GraphRank(32, 2)
    net = MorseNet(*[copy.deepcopy(g) for _ in range(3)])
    same, moved = noisy(net, 0), noisy(net, 0.3)
    o, s, m = flat(net), flat(same), flat(moved)
    assert all(torch.equal(o[p], s[p]) for p in o)                          # no noise: nothing changes
    assert not torch.equal(m["detect"] - o["detect"], m["min_g"] - o["min_g"])  # each copy gets its own noise
    d = distances(o, m, m)
    assert all(abs(v["noise"] - 0.3) < 0.03 and abs(v["noise_left"] - 1) < 1e-4 for v in d.values())
    assert all(abs(v["noise_left"]) < 1e-6 and v["end"] == 0 for v in distances(o, m, o).values())

import torch
from homology_model.complexes import reduced_betti_z2
from morse_model.morse_data import random_graphs, surface_examples, to_tensors
from morse_model.morse_net import ExactG, MorseNet, exact_ranks, predict


def test_exact_ranks_match_linear_algebra():
    node, adj = random_graphs(1500, torch.Generator().manual_seed(0))
    b0, b1 = exact_ranks(node, adj)
    for i in range(len(node)):
        vs = [(v,) for v in range(10) if node[i, v]]
        if not vs:
            assert b0[i] == b1[i] == 0
            continue
        es = [(a, b) for a, b in adj[i].nonzero().tolist() if a < b]
        betti = reduced_betti_z2(vs + es) + [0]
        assert (b0[i], b1[i]) == (betti[0] + 1, betti[1])


def test_wiring_is_exact_when_G_is_exact():
    tris, y = to_tensors(surface_examples((1500, 123)))
    net = MorseNet(ExactG(), ExactG(), ExactG())
    for hard in (True, False):
        assert (predict(net(tris, hard=hard)) == y).all()

import random
from morse_model.flag_data import BASE, barycentric, examples, grow, is_ring, shrink, to_adj, triangles
from homology_model.complexes import reduced_betti_z2
from morse_model.morse_net import ExactG, GraphMorseNet, predict
import torch

BETTI = {"sphere": [0, 0, 1], "torus": [0, 2, 1], "rp2": [0, 1, 1]}


def test_grown_graphs_are_closed_surfaces_of_the_right_type():
    rng = random.Random(0)
    for kind, tris in BASE.items():
        base = shrink(barycentric(tris), rng)
        for n in (len(base), 20, 35):
            g = grow(base, n, rng)
            assert all(is_ring(g, g[v]) for v in g)
            A = [[int(j in g[i]) for j in range(len(g))] for i in range(len(g))]
            assert reduced_betti_z2(triangles(A)) == BETTI[kind]


def test_graph_network_is_exact_when_G_is_exact():
    ex, _ = examples((150, 7, 14, 40))
    net = GraphMorseNet(ExactG(), ExactG(), ExactG())
    y = torch.tensor([e[2] for e in ex])
    assert (predict(net(to_adj(ex, 40))) == y).all()

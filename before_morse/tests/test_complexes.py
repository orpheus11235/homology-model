import random
from itertools import combinations

import pytest

from homology_model.complexes import reduced_betti_z2, top_homology_degree
from homology_model.generators import (RP2_6, TORUS_7, complex2_sample, cone, graph_sample,
                                       puncture, sample, sphere, surface, suspension, wedge)

CIRCLE = [(0, 1), (1, 2), (0, 2)]


@pytest.mark.parametrize("cx, betti", [
    ([(0,)], [0]),                                   # point
    ([(0,), (1,)], [1]),                             # S^0
    (CIRCLE, [0, 1]),                                # S^1
    ([(0, 1, 2)], [0, 0, 0]),                        # 2-simplex
    (list(combinations(range(4), 3)), [0, 0, 1]),    # S^2
    (TORUS_7, [0, 2, 1]),                            # torus
    (RP2_6, [0, 1, 1]),                              # RP^2 over Z/2
    (wedge(CIRCLE, CIRCLE), [0, 2]),                 # S^1 v S^1
    (cone(CIRCLE), [0, 0, 0]),                       # disk
    (suspension(CIRCLE), [0, 0, 1]),                 # S^2
])
def test_known_complexes(cx, betti):
    assert reduced_betti_z2(cx) == betti


def test_generated_surfaces_keep_their_homology():
    rng = random.Random(0)
    for _ in range(20):
        assert reduced_betti_z2(sphere(rng.randint(4, 9), rng)) == [0, 0, 1]
        assert reduced_betti_z2(surface("torus", rng.randint(7, 9), rng)) == [0, 2, 1]
        assert reduced_betti_z2(surface("rp2", rng.randint(6, 9), rng)) == [0, 1, 1]
        assert top_homology_degree(puncture(sphere(6, rng), rng)) is None      # disk
        assert top_homology_degree(puncture(surface("rp2", 6, rng), rng)) == 1  # Mobius band


def test_suspension_shifts_degree():
    rng = random.Random(1)
    for _ in range(50):
        g = graph_sample(6, rng)
        d = top_homology_degree(g)
        expected = None if d is None else d + 1
        assert top_homology_degree(suspension(g)) == expected


def test_samples_fit_vertex_budget():
    rng = random.Random(2)
    for stage, n in [("graph", 6), ("complex2", 8)]:
        for _ in range(200):
            cx = sample(stage, n, rng)
            assert all(0 <= v < n for s in cx for v in s)
            assert max(len(s) for s in cx) <= (2 if stage == "graph" else 3)


def test_complex2_sampler_runs():
    rng = random.Random(3)
    for _ in range(300):
        top_homology_degree(complex2_sample(8, rng))

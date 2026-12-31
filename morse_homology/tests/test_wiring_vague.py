import pytest
import torch
from morse_model.flag_data import examples, fits, to_adj
from morse_model.morse_net import ExactG, distance_order
from morse_model.wiring_vague import SIZES, answers, h1_answer, prepare


def fits_for(A, order):
    n = len(A)
    by_degree = (A.sum(1) * n + torch.arange(n)).argsort()
    return fits(A, [distance_order(A[None])[0], by_degree, torch.arange(n)][order])


@pytest.mark.parametrize("order", [0, 1, 2])          # distance, degree, label: all valid Morse functions
def test_the_vague_menu_contains_a_perfect_wiring_for_each_height(order):
    ex, _ = examples((60, 5, 14, 30, True))
    y = torch.tensor([e[2] for e in ex])
    d = prepare(ExactG(), to_adj(ex, 30), y)
    c = {n: 0 for n in SIZES}
    c |= {f"ch0.f{order}": 2, "ch0.c0": 1}                                    # minima: nothing below
    c |= {f"ch1.f{order}": 1, "ch1.c4": 1, "ch1.c5": 1}                       # saddles, seen from above
    c |= {f"ch2.f{order}": 1, "ch2.c0": 1}                                    # maxima: nothing above
    c |= {"H0.nodes": 0, "H0.connect": 1, "H0.walk": 2 * order, "H2.nodes": 2, "H2.connect": 1, "H2.walk": 2 * order + 1, "H2.minus": 1}
    c |= {"H1.graph": 0, "H1.H0": 1, "H1.H2": 1, "H1.one": 2, "H1.b0": 1, "H1.b1": 2}
    c = {n: torch.full((len(y),), v) for n, v in c.items()}
    h0, h2 = answers(ExactG(), d, c)
    # Degree and label heights can overflow G's 10 slots (a hub with 11 lower neighbours, 11 minima...).
    # Wherever everything fits, the answer must be exact.
    fine = torch.tensor([fits_for(to_adj([e], e[1])[0], order) for e in ex])
    assert fine.float().mean() > 0.5
    for got, want in ((h0, y[:, 0]), (h2, y[:, 2]), (h1_answer(d, c, h0, h2), y[:, 1])):
        assert (got == want)[fine].all()

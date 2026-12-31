import torch
from torch.nn import functional as F
from morse_model.flag_data import examples, to_adj
from morse_model.morse_net import ExactG
from morse_model.wiring import SIZES, correct, prepare, run

# channels: minima, saddles (seen from above), maxima
BEST = {"ch0.graph": 0, "ch0.question": 0, "ch1.graph": 1, "ch1.question": 2, "ch2.graph": 1, "ch2.question": 0,
        "H0.nodes": 0, "H0.connect": 1, "H0.walk": 0, "H0.minus": 0,
        "H2.nodes": 2, "H2.connect": 1, "H2.walk": 1, "H2.minus": 1,
        "H1.graph": 0, "H1.H0": 1, "H1.H2": 1, "H1.one": 2, "H1.b0": 1, "H1.b1": 2}


def one_hot(choice, n):
    return {k: F.one_hot(torch.tensor(c), SIZES[k]).float().expand(n, -1) for k, c in choice.items()}


def test_a_perfect_wiring_exists_for_surfaces_with_boundary():
    ex, _ = examples((100, 5, 14, 40, True))
    y = torch.tensor([e[2] for e in ex])
    assert (y[:, 0] != y[:, 2]).any()
    d = prepare(ExactG(), to_adj(ex, 40), y)
    logits, _, h1 = run(ExactG(), d, one_hot(BEST, len(y)))
    assert correct(logits, h1, y).all()

import torch

from morse_model.morse_data import surface_examples, to_tensors
from morse_model.morse_net import ExactG, MorseNet, predict
from reuse_experiment import GraphRankEmpty
from selfwire_experiment import DESIGN, SelfWire, answers, everywhere


def test_the_design_is_on_the_menu_and_right():
    tris, y = to_tensors(surface_examples((200, 11)))
    w = everywhere({**DESIGN, "m_detect": 0, "m_h0": 1, "m_h2": 2}, len(tris))
    assert (answers(SelfWire([ExactG()] * 3)(tris, w)) == y).all()


def test_same_as_morsenet_with_random_modules_and_mixed_wirings_do_not_interact():
    tris, _ = to_tensors(surface_examples((40, 12)))
    torch.manual_seed(0)
    gs = [GraphRankEmpty(16, 1) for _ in range(3)]
    net, w = SelfWire(gs), everywhere({**DESIGN, "m_detect": 0, "m_h0": 1, "m_h2": 2}, len(tris))
    a, b = net(tris, w), MorseNet(*gs)(tris)
    assert torch.allclose(a["h0"], b["b0"], atol=1e-4) and torch.allclose(a["h2"], b["b2"], atol=1e-4)
    assert torch.allclose(a["h1"], b["b1"], atol=1e-3)
    w2 = {k: v.clone() for k, v in w.items()}
    for k in w2:
        w2[k][20:] = 0
    assert torch.allclose(net(tris, w2)["h1"][:20], a["h1"][:20], atol=1e-3)


def test_training_gradients_equal_those_of_morsenet():
    """The case that went wrong once: one module in all three places, trained through probabilities."""
    tris, _ = to_tensors(surface_examples((60, 13)))
    torch.manual_seed(0)
    g, grads = GraphRankEmpty(16, 1), []
    w = everywhere({**DESIGN, "m_detect": 0, "m_h0": 0, "m_h2": 0}, len(tris))
    for out, names in ((SelfWire([g])(tris, w), ("h0", "h2", "h1")), (MorseNet(g, g, g)(tris), ("b0", "b2", "b1"))):
        g.zero_grad()
        sum(out[n].square().mean() for n in names).backward()
        grads.append([p.grad.clone() for p in g.parameters()])
    assert all((a - b).norm() <= 1e-3 * b.norm() + 1e-5 for a, b in zip(*grads))

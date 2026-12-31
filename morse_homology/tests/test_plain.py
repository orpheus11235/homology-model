"""The plain transformer with marked edges, and the rewritten forward passes used to inspect it."""
import torch

import plain_inspect
import plain_masks
from morse_model.flag_data import examples, to_adj
from plain_long import MarkedPlain, list_triangles
from plain_transformer import Plain


def surfaces():
    ex, _ = examples((40, 12345, 14, 30, True))
    return to_adj(ex, 40).float(), torch.tensor([e[2] for e in ex])


def close(a, b):
    return all(torch.allclose(x, y, atol=1e-4) for x, y in zip(a, b))


def test_marks_start_silent_and_padding_is_invisible():
    A, _ = surfaces()
    node = (A.sum(-1) > 0).float()
    old, new = Plain(128, 6, strict=True), MarkedPlain(128, 6)
    new.load_state_dict(old.state_dict(), strict=False)
    torch.manual_seed(0); a = old(A, node)
    torch.manual_seed(0); b = new(A, node)
    assert close(a, b)
    new.mark.weight.data.normal_(0, 0.05)
    wide = torch.zeros(len(A), 55, 55)
    wide[:, :40, :40] = A
    torch.manual_seed(0); a = new(A, node)
    torch.manual_seed(0); b = new(wide, (wide.sum(-1) > 0).float())
    assert close(a, b)


def test_inspection_code_runs_the_same_network():
    A, _ = surfaces()
    net = MarkedPlain(128, 6)
    net.mark.weight.data.normal_(0, 0.05)
    torch.manual_seed(0); a = net(A, (A.sum(-1) > 0).float())
    torch.manual_seed(0); b = plain_masks.forward(net, A)
    assert close(a, b)
    means = plain_masks.averages(net, A)
    on = [torch.ones(6, 4), torch.ones(6, 256)]
    torch.manual_seed(0); c = plain_masks.forward(net, A, on, means)
    assert close(a, c)
    gen = torch.Generator().manual_seed(0)
    slot = torch.rand(len(A), 60, generator=gen)
    torch.manual_seed(0)
    assert torch.equal(slot, torch.rand(len(A), 60))          # so the next line uses the same slots
    assert close(a, plain_inspect.run(net, A, seed=0))


def test_facts_give_the_betti_numbers():
    A, y = surfaces()
    same, edge, there = plain_inspect.facts(A)
    share = there / (same & there[:, None]).sum(-1).clamp_min(1)
    touches = (same & edge[:, None]).any(-1)
    tris, count = list_triangles(A, 140)
    chi = there.sum(1) - A.sum((1, 2)) / 2 + count
    b0, b2 = share.sum(1), (share * ~touches).sum(1)
    assert torch.allclose(b0, y[:, 0].float(), atol=1e-3) and torch.allclose(b2, y[:, 2].float(), atol=1e-3)
    assert torch.allclose(b0 + b2 - chi, y[:, 1].float(), atol=1e-3)

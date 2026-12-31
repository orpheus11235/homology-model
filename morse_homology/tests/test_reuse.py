import torch

from morse_model.morse_data import surface_examples, to_tensors
from reuse_experiment import GraphRankEmpty, Once, build, empty_fact, one_answer
from morse_model.morse_net import MorseNet


def test_shared_is_one_module():
    torch.manual_seed(0)
    sep, one = build("separate", "usual"), build("shared", "usual")
    assert one.detect is one.min_g is one.max_g
    n = lambda net: sum(p.numel() for p in net.parameters())
    assert n(sep) == 3 * n(one)


def test_rare_start_calls_few_vertices_critical():
    tris, _ = to_tensors(surface_examples((60, 5)))
    for weights in ("separate", "shared"):
        torch.manual_seed(0)
        share = {}
        for start in ("usual", "rare"):
            l0, l1 = build(weights, start)(tris)["detect"]
            share[start] = [(1 - l1.softmax(-1)[:, 0]).mean().item(), l0.softmax(-1)[:, 2:].sum(-1).mean().item()]
        assert min(share["usual"]) > 0.6 and max(share["rare"]) < 0.12


def test_answers_can_be_trained_from_the_rare_start():
    tris, y = to_tensors(surface_examples((32, 6)))
    torch.manual_seed(0)
    net = build("shared", "rare")
    out = net(tris)
    (out["b1"] - y[:, 1]).abs().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_running_once_per_distinct_link_changes_nothing():
    tris, y = to_tensors(surface_examples((64, 7)))
    torch.manual_seed(0)
    for weights in ("separate", "shared"):
        net, grads = build(weights, "rare"), []
        for n in (net, MorseNet(Once(net.detect), net.min_g, net.max_g)):
            net.zero_grad()
            out = n(tris)
            loss = out["b1"].square().mean() + out["b0"].square().mean() + out["b2"].square().mean()
            loss.backward()
            grads.append([loss.detach()] + [p.grad.clone() for p in net.parameters()])
        assert all((a - b).norm() <= 1e-3 * a.norm() + 1e-6 for a, b in zip(*grads))       # 32-bit rounding


def test_repaired_G_only_changes_graphs_without_nodes():
    from morse_model.morse_data import random_graphs
    from morse_model.morse_net import GraphRank, K
    torch.manual_seed(0)
    new, old = GraphRankEmpty(32, 2), GraphRank(32, 2)
    old.load_state_dict({k: v for k, v in new.state_dict().items() if k != "empty"})
    node, adj = random_graphs(300, torch.Generator().manual_seed(1))
    some = node.sum(-1) > 0
    assert torch.allclose(new(node, adj)[0][some], old(node, adj)[0][some])
    a, _ = new(torch.zeros(1, K), torch.zeros(1, K, K))
    b, _ = old(torch.zeros(1, K), torch.zeros(1, K, K))
    assert not torch.allclose(a, b)


def test_yesno_messages_match_hard_mode_and_still_teach():
    tris, y = to_tensors(surface_examples((64, 8)))
    torch.manual_seed(0)
    net = build("shared", "usual", empty=True)
    fast = MorseNet(Once(net.detect), net.min_g, net.max_g)
    fast.detect.yesno = True
    a, b = fast(tris), net(tris, hard=True)
    assert torch.allclose(a["b0"], b["b0"], atol=1e-3) and torch.allclose(a["chi"], b["chi"], atol=1e-3)
    a["b1"].square().mean().backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())
    z = torch.randn(5, 7, requires_grad=True)
    w = torch.randn(5, 7)
    g1, = torch.autograd.grad((one_answer(z).softmax(-1) * w).sum(), z)
    g2, = torch.autograd.grad((z.softmax(-1) * w).sum(), z)
    assert torch.allclose(g1, g2, atol=1e-4)


def test_the_fact_is_told_once_per_distinct_module():
    torch.manual_seed(0)
    net = build("separate", "rare", empty=True)
    empty_fact(net).backward()
    assert all(g.empty.grad.abs().sum() > 0 for g in (net.detect, net.min_g, net.max_g))
    one = build("shared", "rare", empty=True)
    l0, l1 = one.detect(torch.zeros(1, 10), torch.zeros(1, 10, 10))
    assert torch.allclose(empty_fact(one), -l0.log_softmax(-1)[0, 0] - l1.log_softmax(-1)[0, 0])

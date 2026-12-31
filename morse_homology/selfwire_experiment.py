"""Can a network find the wiring AND the parts?   Nothing is pre-trained; three blank modules are available.

Chosen by trial and error (REINFORCE), one wiring per group of surfaces, while the modules train by gradient descent:
    module   for each of the three places (detect, count for H_0, count for H_2): which of the blank modules
    H_0, H_2 for each: what the nodes are, what the connectors are, which way to walk, subtract 1 for a boundary or not
    H_1      a formula  s0*H_0 + s2*H_2 + sc*chi  with every sign in {-1, 0, 1}; all 27 are scored on every example
Options tried after the first runs (RESULTS.md, section 13):
    --reward joint   every choice is rewarded for all three answers, not only its own
    --teacher        while exploring, the H_1 formula is given the true H_0 and H_2 (labels), so only the Euler count has to be learned for it
    --own-count      a fourth place: which module supplies the numbers for the Euler count (otherwise the detector does)
A module costs `--cost` of reward per distinct module in use. After `--commit` of the steps the best choices are fixed.

    python selfwire_experiment.py menu                                    # how many wirings are right?
    python selfwire_experiment.py run --parts exact --seed 0              # wiring only (perfect parts)
    python selfwire_experiment.py run --parts blank --wiring fixed        # modules only
    python selfwire_experiment.py run --parts blank --wiring learned      # both
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from morse_experiment import DATA, RUNS
from morse_model.morse_net import N_B0, N_B1, ExactG, _pack, exact_ranks, unpack
from reuse_experiment import PIECES, GraphRankEmpty, Once, start_rare

OUT = Path("sweeps/selfwire")
SIGNAL, SIDE, YES = ("min", "saddle", "max"), ("down", "up"), ("no", "yes")
MENU = {"m_detect": 3, "m_h0": 3, "m_h2": 3,
        **{f"{h}_{k}": n for h in ("h0", "h2") for k, n in (("nodes", 3), ("joins", 3), ("side", 2), ("minus1", 2))},
        "formula": 27}
DESIGN = {"h0_nodes": 0, "h0_joins": 1, "h0_side": 0, "h0_minus1": 0, "h2_nodes": 2, "h2_joins": 1, "h2_side": 1, "h2_minus1": 1,
          "formula": 24}                                    # H_0 + H_2 - chi
KINDS = ("min", "regular", "saddle", "max")
SIGNS = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3))).float()    # H_1 = s0*H_0 + s2*H_2 + sc*chi
GROUP = 4                                                   # surfaces per sampled wiring


def kind(b0, b1):
    return torch.where(b1 > 0, 3, b0.clamp(max=2))


class SelfWire(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.bank = nn.ModuleList(modules)

    def use(self, which, node, adj, once=False):
        """Send every graph to the module chosen for it. once: run each distinct graph a single time, which is only
        correct for yes/no graphs (lower links), not for the counting graphs, whose entries are probabilities."""
        l0, l1 = torch.zeros(len(node), N_B0), torch.zeros(len(node), N_B1)
        for m in which.unique().tolist():
            i = (which == m).nonzero()[:, 0]
            a, b = (Once(self.bank[m]) if once else self.bank[m])(node[i], adj[i])
            l0, l1 = l0.index_copy(0, i, a.float()), l1.index_copy(0, i, b.float())
        return l0, l1

    def forward(self, tris, w, truth=None):
        """w: dict of choices, one integer per surface (B,). Same steps as MorseNet.sweep, with choices instead of fixed plumbing."""
        X = unpack(tris)
        B, N = X.shape[:2]
        O = N - 1
        nbr = X.amax(-1)
        below = torch.tril(torch.ones(N, N), -1)
        low, high = nbr * below, nbr * below.T
        real = nbr.amax(-1).bool()
        omega = real[:, O].float()
        real[:, O] = False
        node, adj = _pack(low[real], (X * below[:, :, None] * below[:, None, :])[real])
        l0, l1 = self.use(w["m_detect"][real.nonzero()[:, 0]], node, adj, once=True)
        p0, p1 = l0.softmax(-1), l1.softmax(-1)
        spread = lambda v: torch.zeros(B, N).masked_scatter(real, v)
        top = F.one_hot(torch.tensor(O), N) * omega[:, None]
        signals = torch.stack([spread(p0[:, 0]), spread(p0[:, 2:].sum(-1)), spread(1 - p1[:, 0]) + top], 1)
        if "m_chi" in w:
            c0, c1 = self.use(w["m_chi"][real.nonzero()[:, 0]], node, adj, once=True)
            p0, p1 = c0.softmax(-1), c1.softmax(-1)
        chi = spread(1 - p0 @ torch.arange(N_B0).float() + p1 @ torch.arange(N_B1).float()).sum(-1)
        ids = torch.arange(N).expand(B, N)
        down = torch.where(low.amax(-1) > 0, low.argmax(-1), ids)
        up = torch.where(high.amax(-1) > 0, N - 1 - high.flip(-1).argmax(-1), ids)
        for _ in range(5):
            down, up = down.gather(1, down), up.gather(1, up)
        sides, ends, each = torch.stack([low, high], 1), torch.stack([down, up], 1), torch.arange(B)
        out = {"detect": (l0, l1), "links": (node, adj), "chi": chi}
        for h in ("h0", "h2"):
            nodes, joins = signals[each, w[f"{h}_nodes"]], signals[each, w[f"{h}_joins"]]
            reach = (sides[each, w[f"{h}_side"]] @ F.one_hot(ends[each, w[f"{h}_side"]], N).float()).clamp(max=1)
            keep = torch.log1p(-joins.clamp(max=1 - 1e-6))
            graph = (1 - torch.exp(torch.einsum("bsi,bsj,bs->bij", reach, reach, keep))) * (1 - torch.eye(N))
            c, _ = self.use(w[f"m_{h}"], *_pack(nodes, graph))
            shifted = torch.cat([c[:, 1:], torch.full((B, 1), -30.0)], -1)
            out[h] = torch.where((omega * w[f"{h}_minus1"])[:, None] > 0, shifted, c)
        r = torch.arange(N_B0).float()
        n0, n2 = (out["h0"].softmax(-1) @ r, out["h2"].softmax(-1) @ r) if truth is None else (truth[:, 0].float(), truth[:, 2].float())
        out["all_h1"] = torch.stack([n0, n2, chi], 1) @ SIGNS.T      # every formula
        out["h1"] = out["all_h1"][each, w["formula"]]
        return out


def everywhere(choice, b):
    return {k: torch.full((b,), v) for k, v in choice.items()}


def answers(out):
    return torch.stack([out["h0"].argmax(-1), out["h1"].round().long(), out["h2"].argmax(-1)], -1)


@torch.no_grad()
def accuracy(net, choice, t, y):
    return torch.cat([answers(net(a, everywhere(choice, len(a)))) == b for a, b in zip(t.split(250), y.split(250))]).float()


def menu(a):
    """Try every choice for H_0, H_2 and H_1 with perfect parts."""
    t, y = (x[:400] for x in torch.load(DATA)["test"])
    net, one, res = SelfWire([ExactG()]), dict(m_detect=0, m_h0=0, m_h2=0), {}
    for h, col in (("h0", 0), ("h2", 2)):
        keys = [f"{h}_{k}" for k in ("nodes", "joins", "side", "minus1")]
        res[h] = {str(c): round(accuracy(net, {**one, **DESIGN, **dict(zip(keys, c))}, t, y)[:, col].mean().item(), 3)
                  for c in itertools.product(range(3), range(3), range(2), range(2))}
    res["h1"] = {str(c): round(accuracy(net, {**one, **DESIGN, "formula": c}, t, y)[:, 1].mean().item(), 3)
                 for c in range(27)}
    for k, v in res.items():
        print(k, f"right (99%+): {[c for c, x in v.items() if x >= .99]} of {len(v)}; best others {sorted((x for x in v.values() if x < .99), reverse=True)[:5]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "menu.json").write_text(json.dumps(res, indent=1))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    name = f"{a.parts}_{a.wiring}_cost{a.cost:g}_s{a.seed}{a.tag}"
    if a.parts == "exact":
        net = SelfWire([ExactG() for _ in range(3)])
    else:
        gs = [GraphRankEmpty(a.d, 2) for _ in range(3)]
        for g in gs:
            start_rare(g)
        net = SelfWire(gs)
    d = torch.load(DATA)
    (tris, y), (tt, ty) = torch.load(PIECES) if a.pieces else d["train"], d["test"]
    MENU = {**globals()["MENU"], **({"m_chi": 3} if a.own_count else {})}
    places = [k for k in MENU if k.startswith("m_")]
    policy = {k: nn.Parameter(torch.zeros(n)) for k, n in MENU.items()}
    popt = torch.optim.Adam(policy.values(), lr=a.policy_lr)
    if a.parts == "blank":
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    learned = [k for k in MENU if (k.startswith("m_") and a.parts == "blank") or (not k.startswith("m_") and a.wiring == "learned")]
    base = {**{k: 0 for k in MENU}, **DESIGN}
    best = lambda: {k: int(policy[k].argmax()) if k in learned else base[k] for k in MENU}
    t0, history, commit = time.time(), [], int(a.commit * a.steps)
    for step in range(1, a.steps + 1):
        i = torch.randint(len(y), (a.batch,))
        exploring = step <= commit
        if exploring:
            groups = a.batch // GROUP
            pick = {k: torch.multinomial(policy[k].detach().softmax(-1), groups, replacement=True) if k in learned
                    else torch.full((groups,), base[k]) for k in MENU}
            w = {k: v.repeat_interleave(GROUP) for k, v in pick.items()}
        else:
            w = everywhere(best(), a.batch)
        with torch.set_grad_enabled(a.parts == "blank"):
            out = net(tris[i], w, y[i] if a.teacher and exploring else None)
            loss = (F.cross_entropy(out["h0"], y[i, 0]) + F.cross_entropy(out["h2"], y[i, 2])
                    + F.smooth_l1_loss(out["h1"], y[i, 1].float()))
        if a.parts == "blank":
            node, adj, zero = torch.zeros(1, 10), torch.zeros(1, 10, 10), torch.zeros(1, dtype=torch.long)
            fact = sum(F.cross_entropy(l, zero) for g in net.bank for l in g(node, adj))
            opt.zero_grad()
            (loss + fact).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if exploring and learned:
            with torch.no_grad():
                right = {"h0": out["h0"].softmax(-1).gather(1, y[i, 0:1])[:, 0], "h2": out["h2"].softmax(-1).gather(1, y[i, 2:3])[:, 0],
                         "h1": torch.exp(-(out["h1"] - y[i, 1]).abs())}
                right = {k: v.view(-1, GROUP).mean(1) for k, v in right.items()}
                used = torch.stack([pick[k] for k in places], 1)
                distinct = torch.stack([(used == m).any(1) for m in range(3)], 1).sum(1).float()
                reward = {"m_detect": sum(right.values()) - a.cost * distinct, "m_h0": right["h0"] - a.cost * distinct,
                          "m_h2": right["h2"] - a.cost * distinct, "h0": right["h0"], "h2": right["h2"], "m_chi": right["h1"] - a.cost * distinct}
                if a.reward == "joint":
                    reward = {k: sum(right.values()) - (a.cost * distinct if k.startswith("m_") else 0) for k in reward}
            entropy = a.entropy * (1 - step / commit)
            ploss = 0
            for k in learned:
                if k == "formula":                  # all 27 can be scored on every example, so no sampling is needed
                    r = torch.exp(-(out["all_h1"].detach() - y[i, 1:2]).abs()).mean(0)
                    r = (r - r.mean()) / (r.std() + 1e-3)
                    logp = policy[k].log_softmax(-1)
                    ploss = ploss - (logp.exp() * r).sum() + entropy * (logp.exp() * logp).sum()
                    continue
                r = reward.get(k, reward.get(k[:2]))
                logp = policy[k].log_softmax(-1)
                ploss = ploss - ((r - r.mean()) / (r.std() + 1e-3) * logp[pick[k]]).mean() + entropy * (logp.exp() * logp).sum()
            popt.zero_grad()
            ploss.backward()
            popt.step()
        if step % max(1, a.steps // 20) == 0 or step == commit:
            c = best()
            acc = accuracy(net, c, tris[-300:], y[-300:])
            sure = min([policy[k].softmax(-1).max().item() for k in learned] or [1])
            history.append({"step": step, "acc": acc.mean(0).tolist(), "all": acc.bool().all(1).float().mean().item(), "choice": c, "least_sure": sure})
            print(f"[{name}] {step} loss {loss.item():.3f} H0,H1,H2 {[round(v, 2) for v in history[-1]['acc']]} all {history[-1]['all']:.3f} "
                  f"modules {[c[k] for k in places]} h0 {[c['h0_' + k] for k in ('nodes', 'joins', 'side', 'minus1')]} "
                  f"h2 {[c['h2_' + k] for k in ('nodes', 'joins', 'side', 'minus1')]} signs {[int(v) for v in SIGNS[c['formula']]]} "
                  f"sure {sure:.2f} {time.time() - t0:.0f}s", flush=True)
        if step == a.stop:
            break
    c = best()
    acc = accuracy(net, c, tt, ty)
    exact = accuracy(SelfWire([ExactG()] * 3), c, tt[:1000], ty[:1000])
    said, true = [], []
    with torch.no_grad():
        for t in tt.split(250):
            o = net(t, everywhere(c, len(t)))
            said.append(kind(o["detect"][0].argmax(-1), o["detect"][1].argmax(-1)))
            true.append(kind(*exact_ranks(*o["links"])))
    said, true = torch.cat(said), torch.cat(true)
    log = {**{k: getattr(a, k) for k in ("parts", "wiring", "cost", "seed", "steps", "d", "pieces", "commit", "policy_lr", "entropy", "reward", "teacher", "own_count", "stop")},
           "matched": round(acc.bool().all(1).float().mean().item(), 4), "H0_H1_H2": [round(v, 4) for v in acc.mean(0).tolist()],
           "choice": c, "distinct_modules": len({c[k] for k in places}),
           "wiring_with_perfect_parts": [round(v, 4) for v in exact.mean(0).tolist()],
           "recall": {k: round((said[true == j] == j).float().mean().item(), 4) for j, k in enumerate(KINDS)},
           "policy": {k: [round(v, 3) for v in policy[k].softmax(-1).tolist()] for k in learned}, "history": history, "seconds": round(time.time() - t0)}
    OUT.mkdir(parents=True, exist_ok=True)
    if a.parts == "blank":
        torch.save(net.state_dict(), RUNS / f"selfwire_{name}.pt")
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    print("final", {k: v for k, v in log.items() if k not in ("history", "policy")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("menu")
    p = sub.add_parser("run")
    p.add_argument("--parts", choices=["exact", "blank"], default="blank")
    p.add_argument("--wiring", choices=["fixed", "learned"], default="learned")
    p.add_argument("--cost", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--commit", type=float, default=0.5, help="fraction of the steps after which the choices are fixed")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--d", type=int, default=56)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--policy-lr", type=float, default=0.02)
    p.add_argument("--entropy", type=float, default=0.05)
    p.add_argument("--pieces", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--reward", choices=["own", "joint"], default="own")
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--own-count", action="store_true")
    p.add_argument("--stop", type=int, default=0, help="stop early (pilots)")
    p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"menu": menu, "run": run}[a.cmd](a)

"""Why do the best shared networks of reuse_experiment.py stop at 96.4%? Which surfaces do they get wrong, and what do the
detector's average answers (which feed the Euler characteristic) look like?     python reuse_ceiling.py"""
from collections import Counter

import torch

from morse_experiment import DATA, RUNS
from morse_model.morse_net import N_B0, N_B1, exact_ranks, predict
from reuse_experiment import build

torch.set_num_threads(2)
t, y = torch.load(DATA)["test"]
wrong = {}
with torch.no_grad():
    for name, w, d in (("shared_rare_empty_fact_s3", "shared", 32), ("shared_rare_empty_fact_d56_s0", "shared", 56),
                       ("shared_rare_empty_fact_d56_s3", "shared", 56), ("separate_rare_empty_fact_s4", "separate", 32),
                       *[(f"shared_rare_empty_fact_pieces_{tag}s{i}", "shared", d) for tag, d in (("d56_", 56), ("", 32)) for i in range(5)]):
        net = build(w, "rare", True, d=d)
        net.load_state_dict(torch.load(RUNS / f"reuse_{name}.pt"))
        ok, ans, err, many = [], {}, [], []
        for a, b in zip(t.split(250), y.split(250)):
            out = net(a)
            ok.append(predict(out) == b)
            err.append(out["b1"] - b[:, 1])
            (l0, l1), (node, adj) = out["detect"], out["links"]
            e = 1 - l0.softmax(-1) @ torch.arange(N_B0).float() + l1.softmax(-1) @ torch.arange(N_B1).float()
            b0, b1 = exact_ranks(node, adj)
            big = torch.zeros(len(a), dtype=torch.bool)            # surfaces with a lower link of 4 or more components
            real = torch.zeros(len(a), 31, dtype=torch.bool)
            for i in range(len(a)):
                v = a[i][a[i] >= 0].unique()
                real[i, v[v < 30]] = True
            big[real.nonzero()[:, 0][b0 >= 4]] = True
            many.append(big)
            for k in {(int(p), int(q)) for p, q in zip(b0, b1)}:
                m = (b0 == k[0]) & (b1 == k[1])
                s, n = ans.get(k, (0, 0))
                ans[k] = (s + e[m].sum().item(), n + int(m.sum()))
        ok, err = torch.cat(ok), torch.cat(err)
        bad = ~ok.all(1)
        wrong[name] = bad
        print(f"\n{name}: {int(bad.sum())} wrong. Their true answers: {Counter(map(tuple, y[bad].tolist())).most_common(5)}")
        print("  how common those answers are in the test set:", Counter(map(tuple, y.tolist())).most_common(20)[:20] if name.endswith("fact_s3") else "")
        many = torch.cat(many)
        print(f"  surfaces with a lower link of 4+ components: {int(many.sum())}; wrong among them {int((bad & many).sum())}, wrong among the rest {int((bad & ~many).sum())}")
        print("  mean H_1 error on them", round(err[bad].mean().item(), 2) if bad.any() else None)
        print("  mean Euler contribution by link (b0,b1): learned vs exact:",
              {k: (round(s / n, 2), 1 - k[0] + k[1], n) for k, (s, n) in sorted(ans.items())})
a, b, c = [wrong[k] for k in list(wrong)[:3]]
print("\nwrong in all three shared networks:", int((a & b & c).sum()), "of", int((a | b | c).sum()), "wrong in any")

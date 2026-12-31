"""Do the networks trained from scratch with one fact work on larger surfaces than they were trained on (14-24 vertices)?
Closed surfaces given as graphs, count-matched (section 5).     python reuse_larger.py"""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import torch
from morse_experiment import RUNS, load_g
from morse_model.morse_net import GraphMorseNet, predict
from reuse_experiment import build


@torch.no_grad()
def one(name):
    torch.set_num_threads(1)
    if name == "pretrained":
        parts = [load_g(RUNS / "morse_g_d32_L2_s0.pt")] * 3
    else:
        w = name.split("_")[0]
        net = build(w, "rare", True, d=56 if "_d56" in name else 32)
        net.load_state_dict(torch.load(RUNS / f"reuse_{name}.pt"))
        parts = [net.detect, net.min_g, net.max_g]
    net, r = GraphMorseNet(*parts), {}
    for split, d in torch.load("data/flag.pt").items():
        A, y = d["A"][:1000].float(), d["y"][:1000]
        ok = torch.cat([predict(net(a)) == b for a, b in zip(A.split(50), y.split(50))])
        r[split] = {"all": round(ok.all(1).float().mean().item(), 4), "each": [round(v, 3) for v in ok.float().mean(0).tolist()],
                    "counts": round(d["counts_baseline"], 3)}
    return name, r


if __name__ == "__main__":
    names = ["pretrained"] + [f"{w}_rare_empty_fact_s{s}" for w in ("separate", "shared") for s in range(5)] + ["separate_rare_empty_s4"]
    names += [f"separate_rare_empty_fact_s{s}" for s in range(5, 10)]
    names += [f"shared_rare_empty_fact_pieces_{d}s{s}" for d in ("d56_", "") for s in range(5)]
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as ex:
        res = dict(ex.map(one, names))
    for k, v in res.items():
        print(k, v)
    json.dump(res, open("sweeps/reuse_larger.json", "w"), indent=1)

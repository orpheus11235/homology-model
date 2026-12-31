"""The big worked example in figures/assembled_expanded.svg shows what the network really does."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "figures"), str(ROOT / "morse_homology")]
from make_figures import AROUND, torus_sweep
from morse_model.morse_net import ExactG, GraphRank, MorseNet, predict

WEIGHTS = ROOT / "morse_homology/runs/morse_g_d32_L2_s0.pt"


@pytest.mark.parametrize("which", ["exact", "trained"])
def test_torus_example(which):
    H, kind, _ = torus_sweep()
    X = torch.zeros(1, 37, 37, 37)                      # the last index is the unused cone point
    for (i, j), h in H.items():
        around = [H[(i + a) % 6, (j + b) % 6] for a, b in AROUND]
        for k in range(6):
            X[0, h, around[k], around[k - 1]] = X[0, h, around[k - 1], around[k]] = 1
    g = ExactG()
    if which == "trained":
        if not WEIGHTS.exists():
            pytest.skip("trained weights are not in git")
        g = GraphRank(32, 2)
        g.load_state_dict(torch.load(WEIGHTS)["state"])
    out = MorseNet(g, g, g).sweep(X, hard=True)
    ranks = list(zip(out["detect"][0].argmax(-1).tolist(), out["detect"][1].argmax(-1).tolist()))
    says = {"min": (0, 0), "ordinary": (1, 0), "saddle": (2, 0), "max": (1, 1)}
    assert ranks == [says[kind[v]] for v in sorted(H, key=H.get)]
    assert predict(out).tolist() == [[1, 2, 1]] and out["chi"].item() == 0

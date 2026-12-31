"""Why the first assembly scored 37%: put the trained G in one position at a time, exact answers
elsewhere, with the old and new ways of packing nodes into G's slots.
    python experiments/interface_bug.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
import morse_model.morse_net as M
from morse_experiment import load_g

torch.set_num_threads(4)
torch.set_grad_enabled(False)
t, y = [x[:600] for x in torch.load(ROOT / "data/morse.pt")["test"]]
g, E = load_g(ROOT / "runs/morse_g_d32_L2_s0.pt"), M.ExactG()


def old_pack(score, adj):
    """Keeps height order, so maxima end up in the last slots with gaps before them."""
    idx = score.topk(M.K, -1).indices.sort(-1).values
    n = adj.shape[-1]
    adj = adj.gather(-2, idx[..., None].expand(*idx.shape, n))
    return score.gather(-1, idx), adj.gather(-1, idx[..., None, :].expand(*idx.shape, M.K))


new_pack = M._pack
for title, pack in (("old packing", old_pack), ("fixed packing", new_pack)):
    M._pack = pack
    print(title)
    for name, parts in {"detect": (g, E, E), "min_g": (E, g, E), "max_g": (E, E, g), "all": (g, g, g)}.items():
        ok = (M.predict(M.MorseNet(*parts)(t, hard=True)) == y).all(1).float().mean().item()
        print(f"  trained G in {name:7s} {ok:.3f}")

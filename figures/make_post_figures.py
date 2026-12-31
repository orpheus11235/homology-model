"""The diagrams of README.md, in the post's notation (D is the 1D module):  python figures/make_post_figures.py"""
from make_figures import AQUA, BLUE, INK, LAQUA, LBLUE, LINE, LORANGE, ORANGE, PALE, SOFT, Fig, arrow


SHIFT = 164       # room for the first step, building the lower links


def D(f, x, y, title, sub, dash=""):
    f.box(x, y, 130, 66, "#ffffff" if dash else LORANGE, ORANGE, 8, 3, dash)
    f.text(x + 65, y + 30, title, 18, bold=True)
    f.text(x + 65, y + 50, sub, 13, SOFT)


def wiring(f, dy=0, parts=(("D", "1D subtask"),) * 3, dash=""):
    """Surface in, three uses of the 1D module joined by fixed steps, Betti numbers out. Height about 300."""
    grey = lambda x, y, w, h, ts: f.label(x, y + dy, w, h, ts)
    f.label(12, 118 + dy, 100, 64, ["surface", "with heights"], LBLUE, BLUE)
    arrow(f, 116, 150 + dy, 140, 150 + dy)
    grey(144, 117, 130, 66, ["build", "lower links"])
    arrow(f, 278, 150 + dy, 304, 150 + dy)
    f.add(f'<g transform="translate({SHIFT},0)">')       # everything after the lower links, moved right
    D(f, 144, 117 + dy, *parts[0], dash)
    arrow(f, 278, 150 + dy, 302, 150 + dy)
    grey(306, 110, 132, 80, ["label points", "min, saddle, max"])
    f.path(f"M372,{106 + dy} L372,{55 + dy} L462,{55 + dy}", SOFT, 2, arrow=True)
    f.path(f"M372,{194 + dy} L372,{245 + dy} L462,{245 + dy}", SOFT, 2, arrow=True)
    grey(466, 22, 138, 66, ["build graph", "minima + saddles"])
    grey(466, 212, 138, 66, ["build graph", "maxima + saddles"])
    for y, part in ((55, parts[1]), (245, parts[2])):
        arrow(f, 608, y + dy, 630, y + dy)
        D(f, 634, y - 33 + dy, *part, dash)
    # H_1 is computed in a column of its own, to the right
    arrow(f, 442, 150 + dy, 810, 150 + dy)
    f.text(540, 140 + dy, "Euler number χ", 13, SOFT)
    for y in (55, 245):
        arrow(f, 768, y + dy, 974, y + dy)
    arrow(f, 880, 55 + dy, 880, 116 + dy)
    arrow(f, 880, 245 + dy, 880, 184 + dy)
    f.label(814, 120 + dy, 132, 60, ["compute H_1", "H_0 + H_2 − χ"])
    arrow(f, 950, 150 + dy, 974, 150 + dy)
    for y, n in ((55, "H_0"), (150, "H_1"), (245, "H_2")):
        f.box(978, y - 18 + dy, 52, 36, LAQUA, AQUA)
        f.text(1004, y + 6 + dy, n, 15, bold=True)
    f.add("</g>")


def post_wiring():
    f = Fig(1206, 300, "The handwired setup: one module D for the 1D subtask, used three times inside fixed steps")
    wiring(f)
    f.save("post_wiring")


# (left, width) of the six layers: each holds one step of the handwired setup below, wholly
LAYERS = ((138, 142), (302, 142), (462, 148), (623, 152), (789, 161), (970, 148))


def transformer_layers(f, y):
    f.label(12, y + 90, 100, 64, ["surface", "graph"], LBLUE, BLUE)
    arrow(f, 116, y + 122, 134, y + 122)
    for i, (x, w) in enumerate(LAYERS):
        f.box(x, y + 20, w, 204, LBLUE, BLUE, 8, 2)
        f.text(x + w / 2, y + 127, f"layer {i + 1}", 16, bold=True)
        arrow(f, x + w + 2, y + 122, LAYERS[i + 1][0] - 3 if i < len(LAYERS) - 1 else 974 + SHIFT, y + 122)
    f.box(978 + SHIFT, y + 80, 52, 84, LAQUA, AQUA)
    for i, n in enumerate(("H_0", "H_1", "H_2")):
        f.text(1004 + SHIFT, y + 104 + 23 * i, n, 15, bold=True)


def post_transformer():
    f = Fig(1206, 220, "A transformer: a surface goes in, six layers, the Betti numbers come out")
    transformer_layers(f, -12)
    f.save("post_transformer")


def post_veneer():
    f = Fig(1206, 300, "The same six layers, see-through, each holding one step of the handwired setup")
    wiring(f)
    for x, w in LAYERS:
        f.add(f'<rect x="{x}" y="8" width="{w}" height="284" rx="8" fill="{BLUE}" fill-opacity="0.09" '
              f'stroke="{BLUE}" stroke-width="2" stroke-dasharray="8 5"/>')
    f.save("post_veneer")


def post_blank():
    f = Fig(1206, 340, "Experiment 2: the wiring is given and fixed; the three submodules are blank and trained from the final answers")
    wiring(f, 0, (("D ?", "to be trained"),) * 3, "7 5")
    f.text(603, 328, "Grey: fixed. Dashed: trained from the final H_0, H_1, H_2 (and told that an empty graph has nothing in it).", 14, SOFT)
    f.save("post_blank")


def post_choose():
    f = Fig(1206, 340, "Experiment 3: the wiring is fixed; each of the three spots chooses among three submodules X, Y, Z")
    wiring(f, 0, (("", ""),) * 3, "7 5")
    for n, (x, y) in enumerate(((144 + SHIFT, 117), (634 + SHIFT, 22), (634 + SHIFT, 212)), 1):
        f.text(x + 65, y + 18, f"spot {n}: which one?", 13, bold=True)
        for i, (name, fill, edge) in enumerate((("X", LBLUE, BLUE), ("Y", LAQUA, AQUA), ("Z", LORANGE, ORANGE))):
            f.box(x + 8 + 40 * i, y + 25, 34, 36, fill, edge, 5, 1.5)
            f.text(x + 25 + 40 * i, y + 41, name, 14, bold=True)
            f.text(x + 25 + 40 * i, y + 56, "1/3", 11, SOFT)
    f.text(603, 328, "Trained from the final answers: X, Y, Z themselves, and each spot\u2019s probabilities (at the start, 1/3 each).",
           14, SOFT)
    f.save("post_choose")


def post_probe():
    f = Fig(860, 280, "Probing: a submodule D is frozen and only a very small network added after it is trained")
    f.label(20, 90, 130, 70, ["any graph", "random"], LBLUE, BLUE)
    arrow(f, 154, 125, 226, 125)
    f.box(230, 70, 190, 110, PALE, SOFT, 8, 3)
    f.text(325, 108, "D", 26, bold=True)
    f.lines(325, 132, ["taken from the trained", "network, then FROZEN"], 13, INK)
    arrow(f, 424, 125, 496, 125)
    f.text(460, 113, "output", 13, SOFT)
    f.box(500, 85, 160, 80, LORANGE, ORANGE, 8, 3, "7 5")
    f.text(580, 118, "tiny network", 16, bold=True)
    f.text(580, 142, "TRAINED", 14, bold=True)
    arrow(f, 664, 125, 706, 125)
    f.label(710, 90, 130, 70, ["H_0, H_1", "of the graph"], LAQUA, AQUA)
    f.line(580, 250, 580, 172, ORANGE, 2.5, "6 4", arrow=True)
    f.text(590, 232, "training signal stops here: D never changes", 14, INK, "start")
    f.save("post_probe")


if __name__ == "__main__":
    for fn in (post_wiring, post_transformer, post_veneer, post_blank, post_choose, post_probe):
        fn()

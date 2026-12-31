"""Draws every diagram used in the documents, as SVG, with no extra packages:  python figures/make_figures.py
Charts read their numbers from morse_homology/sweeps/ or carry them here with their source."""
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEPS = HERE.parent / "morse_homology/sweeps"
INK, SOFT, LINE, PALE = "#191919", "#5c5c5c", "#c9c9c9", "#f3f3f1"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LBLUE, LORANGE, LAQUA = "#dcebfb", "#fde6da", "#d5f4ed"


class Fig:
    def __init__(self, w, h, alt):
        self.w, self.h, self.alt, self.s = w, h, alt, []

    def add(self, t):
        self.s.append(t)

    def text(self, x, y, t, size=15, color=INK, anchor="middle", bold=False, italic=False):
        t = str(t).replace("&", "&amp;").replace("<", "&lt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}"'
                 f'{" font-weight=\"600\"" if bold else ""}{" font-style=\"italic\"" if italic else ""}>{t}</text>')

    def lines(self, x, y, ts, size=14, color=SOFT, anchor="middle", gap=None):
        for i, t in enumerate(ts):
            self.text(x, y + i * (gap or size * 1.35), t, size, color, anchor)

    def box(self, x, y, w, h, fill=PALE, stroke=LINE, r=8, width=1.5, dash=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{f" stroke-dasharray=\"{dash}\"" if dash else ""}/>')

    def label(self, x, y, w, h, ts, fill=PALE, stroke=LINE, size=15, sub=13):
        """Box with a bold first line and smaller lines under it."""
        self.box(x, y, w, h, fill, stroke)
        total = size + (len(ts) - 1) * sub * 1.35
        y0 = y + h / 2 - total / 2 + size * 0.85
        self.text(x + w / 2, y0, ts[0], size, bold=True)
        self.lines(x + w / 2, y0 + sub * 1.4, ts[1:], sub)

    def line(self, x1, y1, x2, y2, color=INK, width=2, dash="", arrow=False):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"'
                 f'{f" stroke-dasharray=\"{dash}\"" if dash else ""}{" marker-end=\"url(#a)\"" if arrow else ""}/>')

    def path(self, d, color=INK, width=2, fill="none", dash="", arrow=False):
        self.add(f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="{fill}" stroke-linejoin="round" stroke-linecap="round"'
                 f'{f" stroke-dasharray=\"{dash}\"" if dash else ""}{" marker-end=\"url(#a)\"" if arrow else ""}/>')

    def dot(self, x, y, r=6, fill=INK, stroke="#ffffff", width=2):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def ellipse(self, x, y, rx, ry, fill="none", stroke=INK, width=2):
        self.add(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def save(self, name):
        (HERE / f"{name}.svg").write_text(subscripts(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" '
            f'font-family="Liberation Sans, Arial, Helvetica, sans-serif"><title>{self.alt}</title><defs><marker id="a" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.8 L9,5 L0,9.2 z" fill="{SOFT}"/></marker></defs>'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>' + "\n".join(self.s) + "</svg>\n"))


def subscripts(svg):
    """H_0 -> H₀: the figures are read as pictures, so no raw formula code."""
    return re.sub(r"(?<![\w.])([A-Za-zχ])_([0-2])(?!\w)", lambda m: m[1] + "₀₁₂"[int(m[2])], svg)


def arrow(f, x1, y1, x2, y2):
    f.line(x1, y1, x2, y2, SOFT, 2, arrow=True)


# ---------------------------------------------------------------- machine learning from scratch

def training():
    f = Fig(860, 300, "Training: a map with adjustable numbers is nudged until its answers are right")
    f.label(20, 70, 150, 90, ["surface", "a list of numbers"], LBLUE, BLUE)
    f.label(270, 50, 220, 130, ["the network", "a fixed formula with", "900,000 adjustable", "numbers (parameters)"])
    f.label(590, 70, 250, 90, ["guess", "H_0: 2, H_1: 3, H_2: 1"], LBLUE, BLUE)
    arrow(f, 174, 115, 264, 115)
    arrow(f, 494, 115, 584, 115)
    f.label(590, 215, 250, 60, ["true answer", "H_0: 2, H_1: 2, H_2: 1"], LAQUA, AQUA)
    f.line(715, 164, 715, 211, SOFT, 2)
    f.text(727, 193, "compare", 14, SOFT, "start")
    f.path("M590,245 L380,245 L380,187", SOFT, 2, arrow=True)
    f.text(485, 236, "wrong: nudge every number", 14, SOFT)
    f.lines(190, 236, ["one nudge = one training step", "(done thousands of times)"], 14)
    f.save("training")


def transformer():
    f = Fig(860, 430, "A transformer: one vector per vertex, updated layer by layer, then added up")
    xs = [70, 130, 190, 250, 310]
    names = "abcde"
    f.text(190, 28, "one token per vertex", 15, bold=True)
    for x, n in zip(xs, names):
        f.box(x - 17, 44, 34, 46, LBLUE, BLUE, 5)
        f.text(x, 73, n, 16)
        arrow(f, x, 94, x, 118)
        arrow(f, x, 176, x, 206)
        arrow(f, x, 258, x, 296)
    f.box(40, 122, 300, 52, LORANGE, ORANGE)
    f.text(190, 154, "attention: the tokens look at each other", 14)
    f.box(40, 208, 300, 48, "#ffffff", "#ffffff")
    for x in xs:
        f.box(x - 22, 210, 44, 46, PALE, LINE, 5)
        f.text(x, 238, "think", 12, SOFT)
    f.path("M352,122 L362,122 L362,256 L352,256", SOFT, 1.5)
    f.lines(374, 184, ["one layer;", "repeated 6 times"], 14, SOFT, "start")
    for x in xs:
        f.line(x, 298, 190, 330, SOFT, 1.5)
    f.dot(190, 340, 13, "#ffffff", INK)
    f.text(190, 346, "+", 18)
    arrow(f, 190, 355, 190, 378)
    f.label(70, 382, 240, 38, ["H_0, H_1, H_2"], LAQUA, AQUA)
    notes = [(62, "Token", ["A vector of 128 numbers. It starts as the", "vertex's row of the adjacency matrix."]),
             (142, "Attention", ["The only step where information moves", "between vertices."]),
             (222, "Neurons (“think”)", ["The same map applied to each token", "on its own."]),
             (322, "Sum", ["The vectors are added, so the order of", "the vertices cannot matter."])]
    for y, h, t in notes:
        f.text(530, y, h, 15, anchor="start", bold=True)
        f.lines(530, y + 20, t, 14, SOFT, "start")
    f.save("transformer")


def attention():
    f = Fig(860, 380, "One attention head: a vertex collects a weighted average from the others")
    f.text(215, 28, "one head, seen from vertex v", 15, bold=True)
    c = (90, 200)
    others = [(330, 75, "a", .55), (355, 160, "b", .30), (355, 245, "c", .10), (330, 330, "d", .05)]
    for x, y, n, w in others:
        f.line(x - 20, y + (c[1] - y) * 20 / 265, c[0] + 26, c[1] + (y - c[1]) * .1, ORANGE, 1.5 + 16 * w)
    for x, y, n, w in others:
        f.dot(x, y, 19, LBLUE, BLUE)
        f.text(x, y + 6, n, 16)
        t = .56
        mx, my = c[0] + (x - c[0]) * t, c[1] + (y - c[1]) * t
        f.box(mx - 23, my - 12, 46, 23, "#ffffff", LINE, 5, 1)
        f.text(mx, my + 5, f"{w:.0%}", 13)
    f.dot(*c, 23, LAQUA, AQUA)
    f.text(c[0], c[1] + 6, "v", 17)
    f.text(630, 28, "a layer has 4 heads side by side", 15, bold=True)
    for i, t in enumerate(["head 1", "head 2", "head 3", "head 4"]):
        y = 58 + i * 52
        f.label(480, y, 90, 38, [t], LORANGE, ORANGE, 14)
        f.line(574, y + 19, 640, 155, SOFT, 1.5)
    f.dot(652, 155, 13, "#ffffff", INK)
    f.text(652, 161, "+", 18)
    arrow(f, 667, 155, 706, 155)
    f.label(710, 125, 130, 60, ["new vector", "for v"], LAQUA, AQUA)
    f.lines(480, 296, ["Each head has its own way of choosing the percentages", "and its own part of the message to pass on. So different", "heads can do different jobs, or they may not."], 14, SOFT, "start")
    f.save("attention_head")


def switching_off():
    f = Fig(860, 274, "Testing what a part does by switching it off")
    for k, (x, title) in enumerate(((30, "normal"), (450, "one head switched off"))):
        f.text(x + 190, 26, title, 15, bold=True)
        for h in range(4):
            off = k == 1 and h == 2
            y = 46 + h * 44
            f.box(x, y, 130, 34, "#ffffff" if off else LORANGE, SOFT if off else ORANGE, 6, 1.5, "5 4" if off else "")
            f.text(x + 65, y + 22, "its average" if off else f"head {h + 1}", 14, SOFT if off else INK)
            f.line(x + 134, y + 17, x + 180, 129, SOFT, 1.5)
        arrow(f, x + 182, 129, x + 212, 129)
        for j, (n, good) in enumerate((("H_0", 1), ("H_1", k == 0), ("H_2", 1))):
            y = 68 + j * 44
            f.box(x + 218, y, 150, 34, LAQUA if good else LORANGE, AQUA if good else ORANGE, 6)
            f.text(x + 293, y + 22, f"{n}  " + ("✓ still right" if good and k else "✓ right" if good else "✗ breaks"), 14)
    f.text(430, 240, "If only H_1 breaks, that head has a job of its own. If everything breaks, it is shared.", 14, SOFT)
    f.text(430, 262, "A sketch of the method, not a result. The other heads keep working; each is tested in the same way, on its own.", 14, SOFT)
    f.save("switching_off")


def same_counts():
    f = Fig(860, 270, "A hexagon and two triangles have equal counts but different homology")
    ring = lambda cx, cy, r, n, a: [(cx + r * math.cos(a + 2 * math.pi * i / n), cy + r * math.sin(a + 2 * math.pi * i / n)) for i in range(n)]
    for shapes, x, title, ans in (([ring(150, 110, 68, 6, 0)], 150, "hexagon", "H_0: 1, H_1: 1"),
                                  ([ring(355, 115, 48, 3, -math.pi / 2), ring(470, 115, 48, 3, -math.pi / 2)], 412, "two triangles", "H_0: 2, H_1: 2")):
        for p in shapes:
            f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in p) + " Z", BLUE, 3)
            for q in p:
                f.dot(*q, 7)
        f.text(x, 28, title, 15, bold=True)
        f.text(x, 208, "6 vertices, 6 edges", 14, SOFT)
        f.text(x, 234, ans, 15, bold=True)
    f.lines(585, 82, ["The counts are the same, so a network", "that only counts must give both the", "same answer, and gets one wrong.", "", "Test sets built from such look-alikes", "are called “count-matched” here."], 14, SOFT, "start")
    f.save("same_counts")


# ---------------------------------------------------------------- Morse theory

def link_picture(f, cx, cy, low, r=44):
    """Vertex v with six neighbours; `low` = which are lower. Lower link drawn in blue."""
    p = [(cx + r * math.cos(math.pi / 2 + math.pi / 3 * i), cy + r * math.sin(math.pi / 2 + math.pi / 3 * i)) for i in range(6)]
    for i in range(6):
        f.line(*p[i], cx, cy, LINE, 1.5)
        both = low[i] and low[(i + 1) % 6]
        f.line(*p[i], *p[(i + 1) % 6], BLUE if both else LINE, 5 if both else 1.5)
    for i in range(6):
        f.dot(*p[i], 8, BLUE if low[i] else "#ffffff", BLUE if low[i] else SOFT, 2)
    f.dot(cx, cy, 8, INK)


def critical_points():
    f = Fig(860, 470, "The four kinds of vertex, told apart by the lower link")
    cx, cy = 150, 220
    f.ellipse(cx, cy, 92, 165, PALE, INK, 2.5)
    f.ellipse(cx, cy, 34, 82, "#ffffff", INK, 2.5)
    for y, n, dy in ((55, "maximum", 0), (138, "saddle", 0), (302, "saddle", 0), (385, "minimum", 0)):
        f.dot(cx, y, 8, ORANGE)
        f.line(cx + 12, y, 262, y, LINE, 1.5, "4 4")
        f.text(268, y + 5, n, 14, INK, "start")
    f.line(30, 385, 30, 60, SOFT, 2, arrow=True)
    f.text(30, 45, "height", 14, SOFT)
    f.text(cx, 425, "a torus standing on end", 14, SOFT)
    f.text(605, 28, "zoom in on one vertex v and its neighbours", 15, bold=True)
    items = [("minimum", [0] * 6, ["no lower neighbours", "a new piece starts"]),
             ("ordinary", [1, 1, 0, 0, 0, 1], ["one arc of them", "nothing happens"]),
             ("saddle", [1, 1, 0, 1, 1, 0], ["two separate arcs", "two parts meet here"]),
             ("maximum", [1] * 6, ["a full circle", "a surface closes up"])]
    for i, (n, low, t) in enumerate(items):
        x, y = 470 + (i % 2) * 260, 105 + (i // 2) * 190
        link_picture(f, x, y, low)
        f.text(x, y + 72, n, 15, bold=True)
        f.lines(x, y + 91, t, 13)
    f.dot(400, 440, 8, BLUE, BLUE)
    f.text(414, 445, "lower neighbour", 14, SOFT, "start")
    f.dot(545, 440, 8, "#ffffff", SOFT)
    f.text(559, 445, "higher neighbour", 14, SOFT, "start")
    f.line(690, 440, 722, 440, BLUE, 5)
    f.text(730, 445, "the lower link", 14, SOFT, "start")
    f.save("critical_points")


def level_sets():
    f = Fig(860, 330, "A torus and two spheres can have the same numbers of circles at every height")
    ys = (85, 155, 225)
    for y in ys:
        f.line(60, y, 640, y, ORANGE, 2, "6 5")
    for y, n in zip(ys, (1, 2, 1)):
        f.text(28, y + 5, n, 17, bold=True)
        f.text(672, y + 5, n, 17, bold=True)
    f.text(28, 48, "circles", 13, SOFT)
    f.text(672, 48, "circles", 13, SOFT)
    f.ellipse(200, 155, 100, 115, "none", INK, 2.5)
    f.ellipse(200, 155, 38, 45, "none", INK, 2.5)
    f.ellipse(425, 184, 62, 72, "none", INK, 2.5)
    f.ellipse(555, 126, 62, 72, "none", INK, 2.5)
    f.text(200, 296, "torus", 15, bold=True)
    f.text(200, 317, "H_0: 1, H_1: 2, H_2: 1", 14, SOFT)
    f.text(490, 296, "two spheres", 15, bold=True)
    f.text(490, 317, "H_0: 2, H_1: 0, H_2: 2", 14, SOFT)
    f.lines(705, 118, ["Slice each shape at", "three heights. Both", "give 1, 2, 1 circles,", "so counting circles", "cannot be enough."], 14, SOFT, "start")
    f.save("level_sets")


def minima_graph():
    f = Fig(860, 300, "Counting pieces from minima and saddles")
    f.text(210, 28, "a surface with 2 pieces", 15, bold=True)
    f.path("M60,110 C50,40 330,40 320,110 C322,200 292,232 262,232 C222,232 232,160 190,160 C148,160 158,232 118,232 C88,232 58,200 60,110 Z", INK, 2.5, PALE)
    f.ellipse(400, 150, 42, 78, PALE, INK, 2.5)
    for x, y, n, c in ((118, 232, "p", BLUE), (262, 232, "q", BLUE), (400, 228, "r", BLUE), (190, 160, "s", ORANGE)):
        f.dot(x, y, 8, c)
        f.text(x, y + (26 if c == BLUE else -14), n, 15, bold=True)
    f.path("M180,164 C150,176 146,205 126,222", ORANGE, 2.5, arrow=True)
    f.path("M200,164 C230,176 234,205 254,222", ORANGE, 2.5, arrow=True)
    f.text(220, 288, "from the saddle s, walk downhill both ways", 14, SOFT)
    arrow(f, 470, 150, 530, 150)
    f.text(690, 28, "the graph that G sees", 15, bold=True)
    f.line(580, 150, 690, 150, ORANGE, 4)
    f.text(635, 138, "s", 15, bold=True)
    for x, n in ((580, "p"), (690, "q"), (800, "r")):
        f.dot(x, 150, 11, BLUE)
        f.text(x, 182, n, 15, bold=True)
    f.lines(690, 226, ["minima = vertices, saddles = edges", "2 connected components, so H_0 = 2"], 14)
    f.save("minima_graph")


def pipeline():
    f = Fig(860, 466, "The assembled network: three copies of one module G joined by fixed steps")
    G = lambda x, y, sub: f.label(x, y, 130, 74, ["G", *sub], LORANGE, ORANGE, 20)
    f.label(15, 170, 125, 80, ["surface", "with heights"], LBLUE, BLUE)
    arrow(f, 144, 210, 172, 210)
    G(176, 173, ["on every", "lower link"])
    arrow(f, 310, 210, 336, 210)
    f.label(340, 165, 125, 90, ["critical points", "minima, saddles,", "maxima"])
    f.path("M402,161 L402,95 L488,95", SOFT, 2, arrow=True)
    f.path("M402,259 L402,325 L488,325", SOFT, 2, arrow=True)
    f.text(395, 80, "walk down", 14, SOFT)
    f.text(395, 350, "walk up", 14, SOFT)
    f.label(492, 60, 125, 70, ["graph", "minima + saddles"])
    f.label(492, 290, 125, 70, ["graph", "maxima + saddles"])
    arrow(f, 621, 95, 642, 95)
    arrow(f, 621, 325, 642, 325)
    G(646, 58, ["count pieces"])
    G(646, 288, ["count pieces"])
    arrow(f, 780, 95, 796, 95)
    arrow(f, 780, 325, 796, 325)
    for y, n in ((77, "H_0"), (307, "H_2"), (192, "H_1")):
        f.box(799, y, 50, 36, LAQUA, AQUA)
        f.text(824, y + 24, n, 15, bold=True)
    f.line(824, 115, 824, 186, SOFT, 2, arrow=True)
    f.line(824, 305, 824, 234, SOFT, 2, arrow=True)
    f.text(785, 215, "H_1 = H_0 + H_2 − χ", 15, anchor="end")
    arrow(f, 469, 210, 626, 210)
    f.text(547, 200, "χ", 15, bold=True)
    f.text(547, 230, "minima − saddles", 13, SOFT)
    f.text(547, 246, "+ maxima", 13, SOFT)
    f.box(150, 398, 18, 18, LORANGE, ORANGE, 4)
    f.text(176, 412, "learned: the same trained part, used three times", 14, SOFT, "start")
    f.box(520, 398, 18, 18, PALE, LINE, 4)
    f.text(546, 412, "fixed: worked out by hand", 14, SOFT, "start")
    f.text(430, 446, "The arrows carry probabilities, not decisions. Only the final answers are rounded.", 14, INK)
    f.save("assembled_network")


# Heights of the 36 vertices of a torus (6x6 grid, opposite sides glued). Chosen by a random search: 2 minima, 4 saddles, 2 maxima, no two of them neighbours.
TORUS = [[29, 19, 7, 8, 15, 27], [32, 16, 17, 28, 34, 35], [2, 0, 6, 13, 14, 12], [10, 18, 26, 24, 23, 20], [22, 31, 33, 30, 25, 21], [9, 11, 5, 3, 1, 4]]
AROUND = ((1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1))          # neighbours, in cyclic order: every link is a hexagon


def torus_sweep():
    """kind of every vertex, and the walks from the saddles, all from TORUS."""
    H = {(i, j): TORUS[i][j] for i in range(6) for j in range(6)}
    near = lambda v: [((v[0] + a) % 6, (v[1] + b) % 6) for a, b in AROUND]
    kind, walks = {}, {1: {}, -1: {}}
    for v in H:
        low = [H[u] < H[v] for u in near(v)]
        changes = sum(low[k] != low[k - 1] for k in range(6))
        kind[v] = {0: "max" if low[0] else "min", 2: "ordinary", 4: "saddle"}[changes]
        for sg in (1, -1) if changes == 4 else ():
            on, ns = [sg * H[u] < sg * H[v] for u in near(v)], near(v)
            for k in range(6):
                if on[k] and not on[k - 1]:                             # one walk from each piece of the lower (upper) link
                    piece, m = [], k
                    while on[m % 6]:
                        piece.append(ns[m % 6])
                        m += 1
                    path = [v, min(piece, key=lambda u: sg * H[u])]
                    while sg * H[w := min(near(path[-1]), key=lambda u: sg * H[u])] < sg * H[path[-1]]:
                        path.append(w)
                    walks[sg].setdefault(v, []).append(path)
    return H, kind, walks


def blank_parts():
    f = Fig(860, 600, "Experiment C: the wiring is fixed, the three parts are blank and learned from the final answers")
    f.text(430, 28, "Experiment C: we fix the wiring, training must find the three parts", 16, bold=True)
    def G(x, y, n, hope):
        f.box(x, y, 136, 84, LORANGE, ORANGE, 8, 3)
        f.text(x + 68, y + 32, f"part {n}: ?", 18, bold=True)
        f.lines(x + 68, y + 52, ["we hope it will", hope], 13)
    grey = lambda x, y, w, h, ts: f.label(x, y, w, h, ts)
    f.label(12, 193, 112, 74, ["surface", "with heights"], LBLUE, BLUE)
    arrow(f, 128, 230, 150, 230)
    G(154, 188, 1, "find critical points")
    arrow(f, 294, 230, 316, 230)
    grey(320, 184, 136, 92, ["read as", "minimum, saddle,", "maximum"])
    f.path("M388,180 L388,110 L478,110", SOFT, 2, arrow=True)
    f.path("M388,280 L388,350 L478,350", SOFT, 2, arrow=True)
    f.text(380, 98, "walk down", 14, SOFT)
    f.text(380, 374, "walk up", 14, SOFT)
    grey(482, 75, 122, 70, ["build graph", "minima + saddles"])
    grey(482, 315, 122, 70, ["build graph", "maxima + saddles"])
    arrow(f, 608, 110, 630, 110)
    arrow(f, 608, 350, 630, 350)
    G(634, 68, 2, "count pieces")
    G(634, 308, 3, "count pieces")
    arrow(f, 774, 110, 792, 110)
    arrow(f, 774, 350, 792, 350)
    arrow(f, 460, 230, 590, 230)
    f.text(525, 221, "χ", 15, bold=True)
    f.text(778, 235, "H_1 = H_0 + H_2 − χ", 15, anchor="end")
    for y, n in ((92, "H_0"), (212, "H_1"), (332, "H_2")):
        f.box(796, y, 52, 36, LAQUA, AQUA)
        f.text(822, y + 24, n, 15, bold=True)
    f.line(822, 130, 822, 206, SOFT, 2, arrow=True)
    f.line(822, 330, 822, 254, SOFT, 2, arrow=True)
    f.line(20, 414, 840, 414, LINE, 1.5)
    for x, fill, line, head, ts in (
            (20, LORANGE, ORANGE, "Not fixed: learned", ["Everything inside the three parts:", "3 × 23,088 = 69,264 numbers, starting", "random. The three are separate", "and may become different."]),
            (300, PALE, LINE, "Fixed: written by us", ["Every grey box and every arrow: which", "graphs are cut out, how an answer is read,", "the walks, the formula for H_1.", "Training cannot change any of it."]),
            (590, LAQUA, AQUA, "What training is told", ["Only the right H_0, H_1 and H_2 of", "each surface, and one fact: the empty", "graph has 0 pieces and 0 loops.", "Nobody checks parts 1, 2, 3 directly."])):
        f.box(x, 434, 20, 20, fill, line, 4, 2)
        f.text(x + 28, 450, head, 15, INK, "start", True)
        f.lines(x, 476, ts, 13, SOFT, "start")
    f.lines(430, 556, ["\"We hope\" is the point: nothing forces a part to do the job we named it for. In 5 of 10 runs, part 1 does not,", "and the final answers are still right. (All arrows carry probabilities. A helpful start was also given.)"], 14, INK)
    f.save("blank_parts")


def choose_parts():
    f = Fig(860, 900, "Experiment D: a fixed wiring with three empty places; the network chooses which of three blank parts goes in each")
    f.text(430, 28, "Experiment D: the network chooses which part goes in which place", 16, bold=True)
    look = {"X": (LBLUE, BLUE), "Y": (LORANGE, ORANGE), "Z": (LAQUA, AQUA)}

    # the parts, waiting
    f.text(110, 70, "Three blank parts", 15, bold=True)
    for i, n in enumerate("XYZ"):
        f.box(50, 86 + i * 54, 120, 42, *look[n], 8, 2)
        f.text(110, 113 + i * 54, n, 18, bold=True)
    f.lines(20, 272, ["All start random and all", "have the same shape as G:", "a graph goes in, counts of", "pieces and loops come out."], 13, INK, "start")
    f.text(20, 376, "The choice", 15, INK, "start", True)
    f.lines(20, 398, ["Put one part in each of the", "places 1, 2 and 3. The same", "part may be used again:", "3 x 3 x 3 = 27 ways."], 13, INK, "start")
    f.box(20, 496, 26, 18, PALE, LINE, 4, 1.5)
    f.text(54, 510, "fixed step, ours", 13, INK, "start")
    f.box(20, 522, 26, 18, "#ffffff", INK, 4, 2, "5 4")
    f.text(54, 536, "empty place", 13, INK, "start")
    f.line(236, 56, 236, 580, LINE, 1.5)

    # the wiring
    L, R, M = 395, 705, 550
    def fixed(x, y, w, *t):
        f.box(x - w / 2, y, w, 16 + 18 * len(t), PALE, LINE, 6, 1.5)
        f.lines(x, y + 21, list(t), 13, INK)
    def place(x, y, n, job, note):
        f.box(x - 125, y, 250, 58, "#ffffff", INK, 8, 2, "6 4")
        f.box(x - 114, y + 11, 36, 36, "#ffffff", SOFT, 6, 1.5, "3 3")
        f.text(x - 96, y + 36, "?", 19, SOFT, bold=True)
        f.text(x - 66, y + 25, f"Place {n}: {job}", 14, INK, "start", True)
        f.text(x - 66, y + 44, note, 13, SOFT, "start")
    f.text(M, 68, "surface", 15, bold=True)
    arrow(f, M, 76, M, 92)
    fixed(M, 94, 300, "cut out the lower link of every vertex")
    arrow(f, M, 128, M, 150)
    place(M, 152, 1, "critical points", "used once per vertex")
    arrow(f, M, 210, M, 232)
    fixed(M, 234, 400, "from each saddle, walk down to minima and up to maxima;", "build two graphs, and add up the Euler number χ")
    arrow(f, L, 286, L, 326)
    arrow(f, R, 286, R, 326)
    f.text(L - 10, 311, "graph of minima", 13, SOFT, "end")
    f.text(R + 10, 311, "graph of maxima", 13, SOFT, "start")
    place(L, 328, 2, "count pieces", "used once")
    place(R, 328, 3, "count pieces", "used once")
    arrow(f, R, 386, R, 408)
    fixed(R, 410, 230, "minus 1 if there is a boundary")
    arrow(f, L, 386, L, 466)
    arrow(f, R, 444, R, 466)
    f.text(L, 486, "H_0", 17, bold=True)
    f.text(R, 486, "H_2", 17, bold=True)
    arrow(f, L, 494, L, 522)
    arrow(f, R, 494, R, 522)
    arrow(f, M, 286, M, 522)
    f.text(M + 10, 460, "χ", 16, SOFT, "start", True)
    fixed(M, 524, 440, "H_1 = H_0 + H_2 − χ")

    # what was chosen
    f.line(20, 596, 840, 596, LINE, 1.5)
    f.text(20, 626, "What 60 networks chose", 16, INK, "start", True)
    f.text(20, 648, "With no price, 17 of 20 let the two counting jobs share a part. Only two patterns ever occurred; which letter gets which job is arbitrary.", 13, INK, "start")
    for x0, kind, t in ((20, "XXX", ["one part in", "all three places"]), (430, "XYY", ["one part finds critical points,", "another counts in both places"])):
        c = look["X" if kind == "XXX" else "Y"]
        f.box(x0, 662, 22, 44, *c, 4, 1.5)
        for i, n in enumerate(kind):
            f.text(x0 + 56 + i * 46, 674, f"{i + 1}", 12, SOFT)
            f.box(x0 + 38 + i * 46, 679, 36, 27, *look[n], 5, 1.5)
            f.text(x0 + 56 + i * 46, 698, n, 14, bold=True)
        f.lines(x0 + 184, 682, t, 13, INK, "start")
    for row, (cost, head) in enumerate((("0", "no price"), ("0.05", "small price (0.05)"), ("0.2", "larger price (0.2)"))):
        runs = [json.loads((SWEEPS / f"selfwire/blank_fixed_cost{cost}_s{s}_pricefull.json").read_text()) for s in range(5, 25)]
        runs.sort(key=lambda r: (r["distinct_modules"], r["matched"] < .99))
        for r in runs:                                   # the two kinds named above are the only ones
            c = r["choice"]
            assert c["m_h0"] == c["m_h2"] and r["distinct_modules"] == 1 + (c["m_detect"] != c["m_h0"])
        y, one = 728 + row * 42, sum(r["distinct_modules"] == 1 for r in runs)
        f.text(20, y + 20, head, 14, INK, "start", True)
        for i, r in enumerate(runs):
            f.box(180 + i * 25, y, 22, 28, *look["X" if r["distinct_modules"] == 1 else "Y"], 4, 1.5)
            f.text(191 + i * 25, y + 19, "✓" if r["matched"] >= .99 else "✗", 14, bold=True)
        f.text(692, y + 19, f"{one} one part, {20 - one} two parts" if one < 20 else "all 20 one part", 14, INK, "start")
    f.text(20, 874, "Each square is one network.  ✓: solved, at least 99% right after full training.  Price: a penalty for each different part in use.", 13, INK, "start")
    f.save("choose_parts")


def stability():
    f = Fig(860, 470, "Every run of the stability experiment: noise is added to the working network, which is then retrained in one of three ways")
    f.text(430, 28, "Is our design stable? Disturb the working network, then retrain on the final answers", 16, bold=True)
    cols = (("", "usual training", "learning rate 0.001"), ("_eps", "gentler optimizer", "same rate, small steps when little is left to learn"), ("_slow", "slow training", "learning rate 0.0001"))
    X = (290, 480, 670)
    for x, (_, a, b) in zip(X, cols):
        f.text(x + 72, 68, a, 14, bold=True)
    f.text(20, 60, "size of", 14, INK, "start", True)
    f.text(20, 78, "the noise", 14, INK, "start", True)
    f.text(120, 60, "right before", 14, INK, "start", True)
    f.text(120, 78, "retraining", 14, INK, "start", True)
    for i, n in enumerate(("0", "0.1", "0.3", "0.6", "1")):
        y = 96 + i * 52
        f.text(20, y + 24, n if n != "0" else "none", 15, INK, "start", True)
        before = [json.loads((SWEEPS / f"stability/noise{n}_s{s}.json").read_text())["before"]["soft"] * 100 for s in range(5)]
        lo, hi = (f"{v:.0f}" for v in (min(before), max(before)))
        f.text(120, y + 24, f"{lo}%" if lo == hi else f"{lo} to {hi}%", 14, INK, "start")
        for x, (tag, _, _) in zip(X, cols):
            if n == "1" and tag == "_slow":
                f.text(x + 72, y + 24, "not run", 13, SOFT)
                continue
            rs = [json.loads((SWEEPS / f"stability/noise{n}_s{s}{tag}.json").read_text()) for s in range(5)]
            for j, r in enumerate(sorted(rs, key=lambda r: (not (r["solved"] and r["roles"]), not r["solved"]))):
                fill, line, t = (LAQUA, AQUA, "✓") if r["solved"] and r["roles"] else (LORANGE, ORANGE, "~") if r["solved"] else ("#ffffff", LINE, "✗")
                f.box(x + j * 29, y, 26, 36, fill, line, 4, 1.8)
                f.text(x + 13 + j * 29, y + 24, t, 16, bold=True)
    for y, fill, line, t, d in ((372, LAQUA, AQUA, "✓", "stable: at least 99% right, and every part has its old job back"), (398, LORANGE, ORANGE, "~", "at least 99% right, but the parts are not fully back in their jobs"), (424, "#ffffff", LINE, "✗", "less than 99% right")):
        f.box(20, y, 22, 20, fill, line, 4, 1.8)
        f.text(31, y + 15, t, 13, bold=True)
        f.text(52, y + 15, d, 13, INK, "start")
    f.text(20, 462, "Each square is one network. Noise is relative to the typical size of the weights.", 13, SOFT, "start")
    f.save("stability")


def expanded():
    """Every use of G on a torus. The answers shown were checked against MorseNet with exact and with trained G (tests/test_expanded_figure.py)."""
    H, kind, walks = torus_sweep()
    f = Fig(860, 1220, "All uses of G on a torus with 36 vertices: 36 lower links, then the graph of minima and the graph of maxima")
    C, SAD = 50, "#5b3fa8"
    fill = {"min": BLUE, "saddle": SAD, "max": "#00805f"}
    arrows = lambda x1, y, x2: arrow(f, x1, y, x2, y)
    G = lambda x, y, w=62, h=40: f.label(x, y, w, h, ["G"], LORANGE, ORANGE, 19)

    def torus(x0, y0, sg=0):
        P = lambda i, j: (x0 + j * C, y0 + i * C)
        for i in range(7):
            for j in range(7):
                for a, b in ((1, 0), (0, 1), (1, 1)):
                    if i + a < 7 and j + b < 7:
                        f.line(*P(i, j), *P(i + a, j + b), "#dddddd", 1.3)
        c = BLUE if sg == 1 else "#00805f"
        for ps in walks[sg].values() if sg else ():
            for p in ps:
                for (i, j), (k, l) in zip(p, p[1:]):
                    a, b = (k - i + 1) % 6 - 1, (l - j + 1) % 6 - 1
                    for ii in {i, i + 6 if i == 0 else i}:              # a walk that leaves on one side is drawn where it fits
                        for jj in {j, j + 6 if j == 0 else j}:
                            if 0 <= ii + a <= 6 and 0 <= jj + b <= 6:
                                (x1, y1), (x2, y2) = P(ii, jj), P(ii + a, jj + b)
                                d = math.hypot(x2 - x1, y2 - y1)
                                ux, uy = (x2 - x1) / d, (y2 - y1) / d
                                tx, ty = x2 - 14 * ux, y2 - 14 * uy       # tip of the arrow, at the edge of the circle
                                bx, by = tx - 10 * ux, ty - 10 * uy
                                f.line(x1, y1, bx, by, c, 3)
                                f.path(f"M{tx:.1f},{ty:.1f} L{bx - 5.5 * uy:.1f},{by + 5.5 * ux:.1f} L{bx + 5.5 * uy:.1f},{by - 5.5 * ux:.1f} Z", c, 1, c)
        for i in range(7):
            for j in range(7):
                v = (i % 6, j % 6)
                k, edge = kind[v], i == 6 or j == 6
                show = k in fill and not (sg == 1 and k == "max") and not (sg == -1 and k == "min")
                x, y = P(i, j)
                f.add(f'<circle cx="{x}" cy="{y}" r="13" fill="{fill[k] if show else "#ffffff"}" stroke="{fill[k] if show else LINE}" stroke-width="1.5"'
                      f'{" stroke-dasharray=\"3 3\"" if edge else ""}{" fill-opacity=\"0.45\"" if edge and show else ""}/>')
                f.text(x, y + 5, H[v], 13, "#ffffff" if show else SOFT, bold=show)

    f.text(20, 28, "Step 1. Ask G about the lower link of every vertex: 36 uses", 16, INK, "start", True)
    f.lines(20, 52, ["A torus: opposite sides are glued, and dashed circles repeat the first row and column. Numbers are heights. Four uses are shown."], 13, SOFT, "start")
    torus(40, 92)
    for x, k, n in ((30, "min", "minimum"), (134, "saddle", "saddle"), (226, "max", "maximum")):
        f.dot(x + 8, 424, 8, fill[k])
        f.text(x + 22, 429, n, 13, SOFT, "start")
    for x, t in ((437, "we give it: lower link"), (598, "it answers"), (708, "we read"), (806, "adds to χ")):
        f.text(x, 84, t, 13, SOFT)
    at = {h: v for v, h in H.items()}
    rows = ((0, ["0 pieces", "0 loops"], "minimum", "2 × (+1)"), (23, ["1 piece", "0 loops"], "ordinary", "28 × 0"),
            (17, ["2 pieces", "0 loops"], "saddle", "4 × (−1)"), (33, ["1 piece", "1 loop"], "maximum", "2 × (+1)"))
    for r, (h, said, name, add) in enumerate(rows):
        y, v = 96 + r * 82, at[h]
        f.box(382, y, 110, 74, "#ffffff")
        pts = [(437 + 38 * b * .95, y + 37 + 25 * a, H[(v[0] + a) % 6, (v[1] + b) % 6]) for a, b in AROUND]
        low = [p[2] < h for p in pts]
        for k in range(6):
            if low[k] and low[k - 1]:
                f.line(*pts[k][:2], *pts[k - 1][:2], INK, 1.8)
        for (px, py, n), on in zip(pts, low):
            if on:
                f.dot(px, py, 10.5, PALE, SOFT, 1.4)
                f.text(px, py + 4, n, 11.5)
        if name != "minimum":
            f.text(437, y + 42, h, 14, "#9a9a9a", bold=True)
        if name == "minimum":
            f.lines(437, y + 34, ["nothing", f"below {h}"], 13, SOFT)
        arrows(494, y + 37, 508)
        G(510, y + 17, 44)
        arrows(556, y + 37, 570)
        f.lines(600, y + 33, said, 13, INK)
        k = {"minimum": "min", "maximum": "max"}.get(name, name)
        f.box(664, y + 21, 88, 32, fill.get(k, PALE), fill.get(k, LINE), 6)
        f.text(708, y + 42, name, 14, "#ffffff" if k in fill else INK, bold=k in fill)
        f.text(806, y + 42, add, 14)
    f.text(806, 434, "χ = 0", 15, bold=True)

    f.line(20, 452, 840, 452, LINE, 1.5)
    f.text(20, 480, "Step 2. From each saddle, walk; build two new graphs; ask G again: 2 uses", 16, INK, "start", True)
    ends = lambda sg: {H[v]: [H[p[-1]] for p in ps] for v, ps in walks[sg].items()}
    for x0, sg, way, target, name, tops in ((20, 1, "down", "minima", "H_0", (0, 1)), (440, -1, "up", "maxima", "H_2", (35, 33))):
        e = ends(sg)
        both, same = sorted(h for h, q in e.items() if q[0] != q[1]), sorted(h for h, q in e.items() if q[0] == q[1])
        assert len(both) == len(same) == 2 and {q for h in both for q in e[h]} == set(tops)
        f.text(x0, 508, f"walking {way}, always to the {'lowest' if sg == 1 else 'highest'} neighbour", 14, INK, "start", True)
        torus(x0 + 30, 540, sg)
        f.lines(x0, 878, [f"Saddles {both[0]} and {both[1]} each lead to both {target}: join them.", f"Saddles {same[0]} and {same[1]} lead to the same one twice: nothing new."], 13, SOFT, "start")
        f.box(x0, 914, 140, 78, "#ffffff")
        c = fill["min" if sg == 1 else "max"]
        f.line(x0 + 34, 953, x0 + 106, 953, INK, 2)
        for x, h in zip((x0 + 34, x0 + 106), tops):
            f.dot(x, 953, 15, c)
            f.text(x, 958, h, 14, "#ffffff", bold=True)
        arrows(x0 + 143, 953, x0 + 160)
        G(x0 + 163, 933)
        arrows(x0 + 228, 953, x0 + 245)
        f.text(x0 + 278, 958, "1 piece", 14)
        arrows(x0 + 310, 953, x0 + 327)
        f.box(x0 + 331, 935, 68, 36, LAQUA, AQUA)
        f.text(x0 + 365, 959, f"{name} = 1", 14, bold=True)
    f.line(20, 1018, 840, 1018, LINE, 1.5)
    f.text(20, 1046, "Step 3. Arithmetic, no G", 16, INK, "start", True)
    f.text(350, 1088, "H_1 = H_0 + H_2 − χ = 1 + 1 − 0", 16)
    arrows(484, 1083, 512)
    f.box(516, 1065, 76, 36, LAQUA, AQUA)
    f.text(554, 1089, "H_1 = 2", 14, bold=True)
    f.lines(430, 1138, ["G does the same thing all 38 times: it takes a graph and says how many pieces and loops it has.", "Which graph it gets, and what its answer means, is decided by the fixed steps around it.", "Shown here: its most likely answers. What is really passed on is probabilities, here very close to 0 or 1."], 14, INK)
    f.save("assembled_expanded")


def wiring():
    f = Fig(860, 320, "Learning the wiring by trial and error")
    f.text(130, 28, "the menu", 15, bold=True)
    rows = [("neighbours shown to G", ["lower", "upper", "all"], 0), ("question asked", ["empty?", "split?", "loop?"], 1), ("way to walk", ["down", "up", ""], 0)]
    for i, (n, opts, k) in enumerate(rows):
        y = 60 + i * 78
        f.text(20, y, n, 14, SOFT, "start")
        for j, o in enumerate(o for o in opts if o):
            f.box(20 + j * 80, y + 10, 72, 32, LORANGE if j == k else "#ffffff", ORANGE if j == k else LINE, 6, 2 if j == k else 1.5)
            f.text(56 + j * 80, y + 31, o, 14)
    arrow(f, 268, 150, 318, 150)
    f.label(322, 105, 170, 90, ["build a network", "from these choices", "and frozen copies of G"])
    arrow(f, 496, 150, 546, 150)
    f.label(550, 105, 130, 90, ["test it", "on 8 surfaces"], LBLUE, BLUE)
    arrow(f, 684, 150, 724, 150)
    f.label(728, 105, 115, 90, ["score", "share right"], LAQUA, AQUA)
    f.path("M785,199 L785,280 L140,280 L140,266", SOFT, 2, arrow=True)
    f.text(500, 271, "good score: make these choices more likely next time", 14, SOFT)
    f.text(500, 303, "Only the choices are learned. The inside of G never changes.", 14, SOFT)
    f.save("learned_wiring")


def boundary():
    f = Fig(860, 330, "Boundary edges lie in one triangle, inner edges in two")
    P = {"a": (60, 230), "b": (150, 90), "c": (210, 230), "d": (300, 90), "e": (360, 230)}
    for t in ("abc", "bcd", "cde"):
        f.path("M" + " L".join(f"{P[q][0]},{P[q][1]}" for q in t) + " Z", LINE, 1, LBLUE)
    for e, c in (("ab", ORANGE), ("bd", ORANGE), ("de", ORANGE), ("ac", ORANGE), ("ce", ORANGE), ("bc", BLUE), ("cd", BLUE)):
        f.line(*P[e[0]], *P[e[1]], c, 5)
        mx, my = (P[e[0]][0] + P[e[1]][0]) / 2, (P[e[0]][1] + P[e[1]][1]) / 2
        f.dot(mx, my, 12, "#ffffff", c)
        f.text(mx, my + 5, 1 if c == ORANGE else 2, 14, bold=True)
    for n, (x, y) in P.items():
        f.dot(x, y, 8)
        f.text(x, y + (28 if y > 150 else -16), n, 15, bold=True)
    f.text(210, 28, "number = triangles containing that edge", 15, bold=True)
    f.line(60, 295, 90, 295, ORANGE, 5)
    f.text(98, 300, "boundary edge", 14, SOFT, "start")
    f.line(220, 295, 250, 295, BLUE, 5)
    f.text(258, 300, "inner edge", 14, SOFT, "start")
    f.text(640, 28, "what the network is told about vertex c", 15, bold=True)
    for y, title, row, note in ((62, "before", ("1", "1", "0", "1", "1"), "“a, b, d and e are neighbours”"), (188, "after: marked edges", ("1", "2", "0", "2", "1"), "“…and the edges to a and e are boundary”")):
        f.text(460, y, title, 14, bold=True, anchor="start")
        for i, (n, v) in enumerate(zip("abcde", row)):
            x = 460 + i * 52
            f.text(x + 23, y + 24, n, 13, SOFT)
            hot = y > 100 and n in "ae"
            f.box(x, y + 31, 46, 34, LORANGE if hot else "#ffffff", ORANGE if hot else LINE, 5)
            f.text(x + 23, y + 54, v, 16)
        f.text(460, y + 88, note, 14, SOFT, "start")
    f.save("boundary_marks")


def one_over_size():
    f = Fig(860, 290, "Each vertex carries one over the size of its piece, and the sum counts the pieces")
    A = [(70, 80), (170, 60), (205, 150), (105, 175)]
    B = [(300, 65), (385, 75), (415, 150), (345, 200), (275, 145)]
    for P, t in ((A, "1/4"), (B, "1/5")):
        n = len(P)
        for i in range(n):
            f.line(*P[i], *P[(i + 1) % n], SOFT, 2)
        f.line(*P[0], *P[2], SOFT, 2)
        if n == 5:
            f.line(*P[2], *P[4], SOFT, 2)
        for p in P:
            f.dot(*p, 21, LBLUE, BLUE)
            f.text(p[0], p[1] + 5, t, 14)
    f.text(138, 250, "4 × 1/4 = 1", 16, bold=True)
    f.text(345, 250, "5 × 1/5 = 1", 16, bold=True)
    arrow(f, 455, 130, 510, 130)
    f.label(515, 95, 130, 70, ["add up", "all vertices"])
    arrow(f, 649, 130, 700, 130)
    f.label(705, 95, 135, 70, ["2 pieces", "H_0 = 2"], LAQUA, AQUA)
    f.lines(515, 205, ["A vertex only has to know how big its own", "piece is. No vertex needs to see the whole", "surface to get the total right."], 14, SOFT, "start")
    f.save("one_over_size")


def structures():
    f = Fig(860, 350, "Three kinds of inside: our design, a tangle, and what we found")
    cols = [(145, "what we designed"), (430, "no structure"), (715, "what we found")]
    for x, t in cols:
        f.text(x, 28, t, 15, bold=True)
        for dx, n in ((-85, "H_0"), (0, "H_1"), (85, "H_2")):
            f.box(x + dx - 28, 238, 56, 34, LAQUA, AQUA, 6)
            f.text(x + dx, 260, n, 14, bold=True)
    x = 145
    f.label(x - 45, 60, 90, 46, ["G"], LORANGE, ORANGE, 18)
    for dx in (-85, 85):
        f.label(x + dx - 38, 150, 76, 46, ["G"], LORANGE, ORANGE, 18)
        f.line(x + dx * .3, 109, x + dx * .85, 144, SOFT, 2, arrow=True)
        f.line(x + dx, 199, x + dx, 232, SOFT, 2, arrow=True)
        f.line(x + dx * .62, 255, x + dx * .37, 255, SOFT, 2, arrow=True)
    x = 430
    pts = [(x + dx, y) for y in (75, 125, 175) for dx in (-80, -27, 27, 80)]
    for i, p in enumerate(pts):
        for q in pts[(i // 4 + 1) * 4:(i // 4 + 2) * 4]:
            f.line(*p, *q, LINE, 1.2)
        if i >= 8:
            for dx in (-85, 0, 85):
                f.line(*p, x + dx, 236, LINE, 1.2)
    for p in pts:
        f.dot(*p, 8, PALE, SOFT)
    x = 715
    f.label(x - 90, 60, 180, 50, ["shared heads", "in the first layers"], LORANGE, ORANGE, 15)
    f.box(x - 48, 152, 96, 46, LBLUE, BLUE, 8, 1.5, "5 4")
    f.text(x, 180, "H_1 head", 15, bold=True)
    for dx in (-85, 85):
        f.line(x + dx * .8, 113, x + dx, 232, SOFT, 2, arrow=True)
    f.line(x, 113, x, 148, SOFT, 2, arrow=True)
    f.line(x, 201, x, 232, SOFT, 2, arrow=True)
    for x, t in ((145, ["one part, used three times,", "each use with a clear job"]), (430, ["every part matters a bit", "for every answer"]), (715, ["a common core; in 3 of 4", "copies, one H_1 part"])):
        f.lines(x, 302, t, 14)
    f.save("three_structures")


# ---------------------------------------------------------------- the original project

def encoding():
    f = Fig(860, 290, "A simplicial complex becomes a list of 0/1 rows")
    P = {"0": (60, 190), "1": (130, 70), "2": (200, 190), "3": (290, 130)}
    f.path("M60,190 L130,70 L200,190 Z", BLUE, 3, LBLUE)
    f.line(*P["2"], *P["3"], ORANGE, 4)
    for n, (x, y) in P.items():
        f.dot(x, y, 8)
        f.text(x + (0 if n != "3" else 6), y + (28 if n in "02" else -15), n, 15, bold=True)
    f.text(165, 28, "a complex", 15, bold=True)
    f.text(165, 262, "one filled triangle and one edge", 14, SOFT)
    arrow(f, 325, 135, 375, 135)
    f.text(530, 28, "one row (token) per maximal simplex", 15, bold=True)
    for i, n in enumerate("0123"):
        f.text(500 + i * 44, 72, n, 13, SOFT)
    f.text(425, 72, "vertex", 13, SOFT)
    for y, name, row, c, l in ((84, "{0,1,2}", "1110", BLUE, LBLUE), (140, "{2,3}", "0011", ORANGE, LORANGE)):
        f.text(425, y + 26, name, 15)
        for i, v in enumerate(row):
            f.box(480 + i * 44, y, 40, 40, l if v == "1" else "#ffffff", c if v == "1" else LINE, 5)
            f.text(500 + i * 44, y + 26, v, 16)
    f.text(530, 212, "smaller faces are implied", 14, SOFT)
    arrow(f, 668, 135, 706, 135)
    f.label(710, 95, 135, 80, ["transformer", "then an answer"])
    f.text(777, 212, "“acyclic”", 15, bold=True)
    f.save("complex_to_rows")


def reach():
    f = Fig(860, 285, "Each layer can at best double how far a vertex sees")
    f.text(430, 28, "how far the left-most vertex can see along a path", 15, bold=True)
    for r, (n, k) in enumerate((("start", 1), ("after 1 layer", 2), ("after 2 layers", 4), ("after 3 layers", 8))):
        y = 72 + r * 50
        f.text(150, y + 5, n, 14, SOFT, "end")
        for i in range(11):
            if i < 10:
                f.line(190 + i * 60, y, 250 + i * 60, y, BLUE if i < k else LINE, 5 if i < k else 2)
        for i in range(11):
            f.dot(190 + i * 60, y, 9, BLUE if i <= k else "#ffffff", BLUE if i <= k else SOFT)
        f.text(815, y + 5, f"{k} step{'s' if k > 1 else ''}", 14, INK, "start")
    f.w = 890
    f.text(445, 268, "To tell whether the two ends are connected, the network needs enough layers to see that far.", 14, SOFT)
    f.save("layers_double_reach")


# ---------------------------------------------------------------- charts

def scoreboard():
    rows = [("counting only (lookup table)", 43.5, 34.0), ("learned wiring, small menu", 85.1, 78.6), ("learned wiring, vague menu", 67.2, 51.8),
            ("best possible wiring of G", 100.0, 99.7), None,
            ("transformer, short training", 58.5, 10.0), ("transformer, long training", 75.1, 39.1), ("transformer, marked edges, copy 1", 98.2, 64.3),
            ("transformer, marked edges, copy 2", 97.8, 62.3)]
    f = Fig(860, 430, "Accuracy of every approach at the training size and on larger surfaces")
    X = lambda v: 300 + v * 5.2
    for v in range(0, 101, 25):
        f.line(X(v), 66, X(v), 376, "#e6e6e6", 1)
        f.text(X(v), 396, f"{v}%", 13, SOFT)
    f.dot(312, 28, 8, BLUE)
    f.text(326, 33, "surfaces of the usual size (14–40 vertices)", 14, SOFT, "start")
    f.dot(612, 28, 8, ORANGE)
    f.text(626, 33, "larger ones (41–60)", 14, SOFT, "start")
    for i, r in enumerate(rows):
        y = 84 + i * 34
        if not r:
            f.line(20, y, 820, y, LINE, 1)
            continue
        n, a, b = r
        f.text(286, y + 5, n, 14, INK, "end")
        f.line(X(b), y, X(a), y, LINE, 3)
        f.dot(X(b), y, 8, ORANGE)
        f.dot(X(a), y, 8, BLUE)
        if a - b > 3:
            f.text(X(b) - 13, y + 5, f"{b:g}" if b != 10 else "9–11", 13, SOFT, "end")
            f.text(X(a) + 13, y + 5, f"{a:g}", 13, SOFT, "start")
        else:
            f.text(X(b) - 15, y + 5, f"{a:g} and {b:g}", 13, SOFT, "end")
    f.text(560, 420, "share of surfaces with H_0, H_1 and H_2 all right", 14, SOFT)
    f.save("scoreboard")


def assembled_chart():
    rows = [("assembled from copies of G", 99.97), ("detector relearned", 62.7), ("from scratch, seed 0", 52.5), ("from scratch, seed 1", 49.9)]
    f = Fig(860, 250, "The assembled network against the same network trained as a whole")
    X = lambda v: 270 + v * 5
    for i, (n, v) in enumerate(rows):
        y = 40 + i * 38
        f.text(256, y + 15, n, 14, INK, "end")
        x1 = X(v)
        f.add(f'<path d="M{X(0)},{y} L{x1 - 4:.1f},{y} Q{x1:.1f},{y} {x1:.1f},{y + 4} L{x1:.1f},{y + 16} Q{x1:.1f},{y + 20} {x1 - 4:.1f},{y + 20} L{X(0)},{y + 20} Z" fill="{BLUE}"/>')
        f.text(x1 + 8, y + 15, f"{v:g}%", 14, SOFT, "start")
    f.line(X(46.1), 28, X(46.1), 192, INK, 2, "5 4")
    f.text(X(46.1), 20, "counting only: 46.1%", 13, SOFT)
    f.line(X(0), 28, X(0), 192, LINE, 1.5)
    f.lines(520, 218, ["All three Betti numbers right on count-matched surfaces. The assembled network was never", "trained on a surface; the other three had 8,000 training steps on them."], 13)
    f.save("assembled_vs_scratch")


def curves():
    def read(n):
        return [(j["step"], 100 * j["val"][3]) for j in map(json.loads, (SWEEPS / f"{n}_log.jsonl").read_text().splitlines())]
    L, M1, M2 = read("plain_long_d128_L6"), read("plain_marked_fresh_s1"), read("plain_marked_fresh_s2")
    f = Fig(860, 400, "Accuracy during training, with and without marked boundary edges")
    X = lambda s: 80 + (math.log10(s) - 3) / (math.log10(250000) - 3) * 640
    Y = lambda v: 330 - (v - 40) / 60 * 280
    for v in range(40, 101, 20):
        f.line(80, Y(v), 720, Y(v), "#e6e6e6", 1)
        f.text(70, Y(v) + 5, f"{v}%", 13, SOFT, "end")
    for s, n in ((1000, "1,000"), (10000, "10,000"), (100000, "100,000"), (250000, "250,000")):
        f.text(X(s), 352, n, 13, SOFT)
    for d, c in ((L, ORANGE), (M1, BLUE), (M2, AQUA)):
        f.path("M" + " L".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in d), c, 2.5)
        f.dot(X(d[-1][0]), Y(d[-1][1]), 5, c)
    f.text(X(10000) + 14, Y(98.5) + 5, "marked edges, two copies from scratch", 14, INK, "start")
    f.text(728, Y(L[-1][1]) + 5, "neighbour lists", 14, INK, "start")
    f.text(728, Y(L[-1][1]) + 23, "only", 14, INK, "start")
    f.text(400, 378, "training steps (logarithmic scale)", 14, SOFT)
    f.text(80, 28, "all three answers right, on surfaces not used for training", 14, SOFT, "start")
    f.save("training_curves")


def head_maps():
    f = Fig(860, 520, "How much each answer suffers when one attention head is switched off, in four copies")
    def shade(v):
        t = max(0, min(1, v / 40))
        a, b = (0xf6, 0xf6, 0xf4), (0x12, 0x4f, 0x9c)
        return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(a, b))
    f.text(430, 26, "points lost when that one head is switched off", 15, bold=True)
    for k in range(3):
        f.text(160 + k * 235 + 84, 58, f"H_{k}", 15, bold=True)
    special = {0: 3, 1: 0, 2: 3}                     # second-layer head that is mainly for H_1; copy 4 has none
    for c, name in enumerate(("heads_fresh1", "heads_fresh2", "replicate_fresh3", "replicate_fresh4")):
        d = json.loads((SWEEPS / f"{name}.json").read_text())
        y0 = 72 + c * 96
        f.text(20, y0 + 34, f"copy {c + 1}", 16, INK, "start", True)
        for k in range(3):
            x0 = 160 + k * 235
            for l in range(2):
                f.text(x0 - 8, y0 + 19 + l * 30, f"layer {l + 1}" if k == 0 else l + 1, 13, SOFT, "end")
                for h in range(4):
                    loss = d["intact"]["bounded"][k] - d[f"no head {l}.{h}"]["bounded"][k]
                    x, y = x0 + h * 43, y0 + l * 30
                    f.box(x, y, 41, 28, shade(loss), shade(loss), 3, 0)
                    f.text(x + 20.5, y + 19, f"{max(0, round(loss))}", 13, "#ffffff" if loss > 18 else INK)
                    if l == 1 and special.get(c) == h:
                        f.box(x - 1, y - 1, 43, 30, "none", ORANGE, 4, 3)
    f.box(160, 472, 26, 18, "none", ORANGE, 4, 3)
    f.text(196, 486, "a second-layer head mainly for H_1; copy 4 has none", 14, SOFT, "start")
    f.save("head_maps")


def reuse_grid():
    runs = [json.loads(p.read_text()) for p in sorted((SWEEPS / "reuse").glob("*.json"))]
    f = Fig(860, 480, "Which kinds of vertex the detector learned to recognize, for each way of training from scratch")
    def shade(v):
        a, b = (0xf6, 0xf6, 0xf4), (0x12, 0x4f, 0x9c)
        return "#" + "".join(f"{round(p + (q - p) * v / 100):02x}" for p, q in zip(a, b))
    kinds = (("min", "minimum"), ("regular", "ordinary"), ("saddle", "saddle"), ("max", "maximum"))
    f.text(490, 28, "vertices of each kind labelled correctly (%), average of 5 runs", 15, bold=True)
    for i, (_, n) in enumerate(kinds):
        f.text(325 + i * 110, 58, n, 14)
    y = 74
    for empty in (False, True):
        f.text(20, y + 18, "G repaired for empty graphs" if empty else "original G", 14, INK, "start", True)
        y += 26
        for start in ("usual", "rare"):
            for w in ("separate", "shared"):
                rs = [r for r in runs if (r["weights"], r["start"], r.get("empty", False)) == (w, start, empty)]
                f.text(258, y + 21, f"{w} weights, {'new' if start == 'rare' else 'usual'} start", 14, INK, "end")
                for i, (k, _) in enumerate(kinds):
                    v = 100 * sum(r["detector_recall"][k] for r in rs) / len(rs)
                    f.box(272 + i * 110, y, 106, 32, shade(v), shade(v), 3, 0)
                    f.text(325 + i * 110, y + 21, f"{v:.0f}", 14, "#ffffff" if v > 45 else INK)
                y += 34
        y += 4
    f.box(269, 68, 112, 338, "none", ORANGE, 6, 3)
    f.lines(430, 432, ["No version ever labels a minimum correctly. One shared module with the new start and the", "repaired G gets nearly everything else right. (With the usual start, separate modules call every", "vertex a maximum, so their 100 means nothing.)"], 14)
    f.save("reuse_grid")


def one_fact_runs():
    runs = [json.loads(p.read_text()) for p in sorted((SWEEPS / "reuse").glob("*.json"))]
    pick = lambda w, start, d, *flags: [100 * r["soft"] for r in runs if (r["weights"], r["start"], r.get("d", 32)) == (w, start, d)
                                        and {k for k in ("empty", "fact", "yesno", "pieces") if r.get(k)} == set(flags)]
    rows = [("three separate modules", None), ("no fact", pick("separate", "rare", 32, "empty")),
            ("one fact", pick("separate", "rare", 32, "empty", "fact")),
            ("one fact, but the usual start", pick("separate", "usual", 32, "empty", "fact")),
            ("one module used three times", None), ("no fact", pick("shared", "rare", 32, "empty")),
            ("one fact", pick("shared", "rare", 32, "empty", "fact")), ("one fact, wider", pick("shared", "rare", 56, "empty", "fact")),
            ("one fact, wider, more pieces", pick("shared", "rare", 56, "empty", "fact", "pieces"))]
    f = Fig(860, 440, "Test accuracy of every run trained from scratch, by what it was given")
    X = lambda v: 290 + (v - 40) * 7.6
    for v in range(40, 101, 20):
        f.line(X(v), 52, X(v), 372, "#e6e6e6", 1)
        f.text(X(v), 392, f"{v}%", 13, SOFT)
    f.line(X(46.1), 52, X(46.1), 372, INK, 2, "5 4")
    f.text(X(46.1), 42, "counting only", 13, SOFT)
    f.text(20, 24, "all three Betti numbers right on the matched test; one dot per run", 14, SOFT, "start")
    f.text(842, 42, "99% or more", 13, SOFT, "end")
    y = 70
    for n, vs in rows:
        if vs is None:
            f.text(20, y + 5, n, 15, INK, "start", True)
        else:
            f.text(270, y + 5, n, 14, INK, "end")
            f.line(X(40), y, X(100), y, "#e6e6e6", 1)
            for i, v in enumerate(sorted(vs)):
                near = sum(abs(v - u) < 1.2 for u in sorted(vs)[:i])            # spread dots that would overlap
                f.dot(X(v), y + (0, -7, 7, -11, 11, -4, 4, -9, 9, 0)[near % 10], 6, BLUE if v >= 99 else ORANGE, "#ffffff", 1.5)
            f.text(842, y + 5, f"{sum(v >= 99 for v in vs)} of {len(vs)}", 14, INK, "end")
        y += 36
    f.lines(430, 416, ["Blue: at least 99%. Every row uses the new start unless it says otherwise; nothing is pre-trained."], 13)
    f.save("one_fact_runs")


def softmax_answer():
    """Real output of the trained module G (runs/morse_g_d32_L2_s0.pt) on two triangles, first five of its eleven scores for b_0."""
    raw, prob = [-61.2, 13.4, 27.6, 17.2, -3.7], ["0", "0.0000007", "0.99997", "0.00003", "0"]
    f = Fig(860, 300, "Raw scores become probabilities, and the largest one is the answer")
    f.text(20, 26, "G is shown two triangles and asked: how many components?", 15, INK, "start", True)
    for i in range(5):
        x = 190 + i * 125
        f.text(x, 66, f"{i} component{'' if i == 1 else 's'}", 14)
        f.box(x - 48, 80, 96, 40, PALE)
        f.text(x, 106, f"{raw[i]:g}", 16)
        arrow(f, x, 124, x, 176)
        f.box(x - 48, 180, 96, 40, BLUE if i == 2 else PALE, BLUE if i == 2 else LINE)
        f.text(x, 206, prob[i], 15, "#ffffff" if i == 2 else INK)
    f.text(130, 105, "raw scores", 14, SOFT, "end")
    f.text(130, 205, "probabilities", 14, SOFT, "end")
    f.text(748, 156, "softmax", 14, SOFT, "start")
    f.text(800, 106, "...", 18, SOFT)
    f.text(800, 206, "...", 18, SOFT)
    f.lines(430, 256, ["Softmax makes every score positive and makes them add up to 1.", "Real numbers from the trained module; it has 11 possible answers, 0 to 10."], 14)
    f.save("softmax_answer")


def slopes():
    f = Fig(860, 330, "A yes/no answer has no slope to follow; a probability does")
    for k, (x0, title, c) in enumerate(((60, "passing on yes or no", ORANGE), (490, "passing on a probability", BLUE))):
        f.text(x0 + 155, 28, title, 15, bold=True)
        f.line(x0, 230, x0 + 310, 230, SOFT, 1.5)
        f.line(x0, 230, x0, 60, SOFT, 1.5)
        f.text(x0 - 10, 85, "1", 13, SOFT, "end")
        f.text(x0 - 10, 234, "0", 13, SOFT, "end")
        f.text(x0 + 155, 252, "a parameter inside the module", 13, SOFT)
        Y = lambda v: 230 - 150 * v
        if k == 0:
            f.line(x0, Y(0), x0 + 155, Y(0), c, 3.5)
            f.line(x0 + 155, Y(1), x0 + 310, Y(1), c, 3.5)
            f.line(x0 + 155, Y(0), x0 + 155, Y(1), c, 1.5, "4 4")
            f.dot(x0 + 90, Y(0), 7)
            f.lines(x0 + 90, Y(0) - 42, ["flat here: no hint", "which way to move"], 13)
        else:
            pts = [(x0 + i * 3.1, Y(1 / (1 + math.exp(-(i - 50) / 9)))) for i in range(101)]
            f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), c, 3.5)
            a, b = pts[36]
            f.dot(a, b, 7)
            f.line(a - 4, b - 14, a + 34, b - 48, SOFT, 2, arrow=True)
            f.lines(a - 48, b - 62, ["slope: move right", "to get more"], 13)
    f.lines(430, 290, ["Gradient descent only sees slopes. So while training, modules hand each other probabilities;", "a clear yes or no is taken only at the end."], 14)
    f.save("slopes")


def sharing():
    f = Fig(860, 400, "Three separate modules against one module used in three places")
    for k, (x0, title) in enumerate(((0, "separate: three sets of parameters"), (430, "shared: one set, used three times"))):
        f.text(x0 + 215, 28, title, 15, bold=True)
        cols = ((BLUE, LBLUE, "G1"), (ORANGE, LORANGE, "G2"), (AQUA, LAQUA, "G3")) if k == 0 else ((BLUE, LBLUE, "G"),) * 3
        (c, l, n) = cols[0]
        f.label(x0 + 125, 60, 180, 58, [n, "finds critical points"], l, c)
        for (c, l, n), x, t in zip(cols[1:], (x0 + 20, x0 + 230), ("counts for H_0", "counts for H_2")):
            f.label(x, 180, 180, 58, [n, t], l, c)
            arrow(f, x0 + 215 + (-30 if x == x0 + 20 else 30), 122, x + 90, 176)
        f.lines(x0 + 215, 274, ["a mistake in one place", "changes only that module"] if k == 0 else ["a mistake in any place", "changes the module everywhere"], 14)
    f.line(430, 50, 430, 310, LINE, 1.5)
    f.lines(430, 348, ["In operad terms: the same tree both times. On the left each vertex of the tree carries its own operation;", "on the right all three carry the same one."], 14)
    f.save("sharing")


def shortcut():
    f = Fig(860, 440, "Two correct ways to H_2; the one the network found spoils H_1")
    for x0, title, c, l, rows in (
            (0, "the wiring we designed", BLUE, LBLUE, (["finds critical points", "exact numbers at every vertex"], ["pieces of the graph of maxima", "joined at saddles, walking up"], ["H_1 = H_0 + H_2 - Euler count", "works: the count is exact"])),
            (430, "the wiring all five runs found", ORANGE, LORANGE, (["finds minima, and little else", "blurred numbers elsewhere"], ["pieces of the graph of minima", "joined almost anywhere, walking down"], ["H_1 = H_0, a guess", "the count is wrong, so it is not used"]))):
        f.text(x0 + 215, 28, title, 15, bold=True)
        for i, (r, t) in enumerate(zip(rows, ("detector", "H_2", "H_1"))):
            y = 50 + i * 98
            f.text(x0 + 72, y + 37, t, 14, SOFT, "end")
            f.label(x0 + 84, y, 320, 62, r, l, c)
            if i < 2:
                arrow(f, x0 + 244, y + 66, x0 + 244, y + 94)
    f.line(430, 50, 430, 316, LINE, 1.5)
    f.text(215, 340, "H_2 right, H_1 right", 15, INK, bold=True)
    f.text(645, 340, "H_2 right (99.9%), H_1 mostly wrong (37%)", 15, INK, bold=True)
    f.lines(430, 380, ["Both compute H_2 correctly (after closing the boundary with a cone and subtracting 1).", "The second tolerates a blurred detector. That is fine for H_2, but H_1 then has nothing to work with."], 14)
    f.save("shortcut")


def fixed_or_computed():
    f = Fig(860, 470, "An ordinary layer uses the same weights for every input; attention computes new weights for each input")
    for x0, title, c, l, rows in ((0, "ordinary layer: weights are fixed", BLUE, LBLUE, ((.8, .1, .1), (.8, .1, .1))),
                                  (430, "attention: weights are computed", ORANGE, LORANGE, ((.79, .11, .11), (.11, .11, .79)))):
        f.text(x0 + 215, 28, title, 15, bold=True)
        for k, ws in enumerate(rows):
            y0, star = 60 + k * 170, (0, 2)[k]
            f.text(x0 + 24, y0 + 8, f"graph {'AB'[k]}", 14, INK, "start", True)
            for i, w in enumerate(ws):
                y = y0 + 34 + i * 42
                f.line(x0 + 164, y, x0 + 316, y0 + 76, c, 1.5 + 11 * w)
                f.box(x0 + 24, y - 15, 140, 30, LAQUA if i == star else PALE, AQUA if i == star else LINE, 6)
                f.text(x0 + 94, y + 5, f"{i + 1}: {'my neighbour' if i == star else 'someone else'}", 13)
                mx, my = x0 + 164 + 152 * .42, y + (y0 + 76 - y) * .42
                f.box(mx - 20, my - 10, 40, 20, "#ffffff", LINE, 4, 1)
                f.text(mx, my + 5, f"{w:.2f}", 12)
            f.dot(x0 + 330, y0 + 76, 17, l, c)
            f.text(x0 + 330, y0 + 81, "+", 17)
            ok = max(range(3), key=lambda i: ws[i]) == star
            f.lines(x0 + 352, y0 + 71, ["hears the", "neighbour"] if ok else ["misses the", "neighbour"], 13, INK, "start")
    f.line(430, 50, 430, 390, LINE, 1.5)
    f.lines(430, 420, ["Left: training chose the three weights, and they never change. Right: training chose a rule, and the rule", "gives new weights for each graph. Both are weighted sums, and both are trained by backpropagation."], 14)
    f.save("fixed_or_computed")


def given_learned():
    f = Fig(860, 440, "For each experiment: were the parts and the wiring given or learned, and how many runs solved the task")
    f.text(395, 30, "the parts (G)", 14, bold=True)
    f.text(555, 30, "the wiring", 14, bold=True)
    f.text(735, 30, "result", 14, bold=True)
    rows = [("A", "assembled by hand", "given", "given", "99.97% right"),
            ("B", "ordinary transformer", "none", "none", "98% right, 4 of 4 runs"),
            ("C", "parts from the answers alone", "learned", "given", "solved by 1 of 5 runs"),
            ("", "the same, told one fact", "learned", "given", "solved by 10 of 10 runs"),
            ("D", "may choose to reuse one part", "learned", "partly", "solved by 5 of 5 runs"),
            ("E", "parts and wiring together", "learned", "learned", "solved by 0 of 5 runs")]
    look = {"given": (PALE, LINE, "given"), "learned": (LORANGE, ORANGE, "learned"), "partly": (LORANGE, ORANGE, "which part goes where"), "none": ("#ffffff", LINE, "not built in")}
    for i, (k, n, a, b, r) in enumerate(rows):
        y = 48 + i * 56
        if k:
            f.text(20, y + 27, k, 17, INK, "start", True)
        f.text(48, y + 27, n, 14, INK, "start")
        for x, c in ((320, a), (475, b)):
            fill, line, t = look[c]
            f.box(x, y, 150 if x == 320 else 160, 42, fill, line, 6, dash="4 4" if c == "none" else "")
            f.text(x + (75 if x == 320 else 80), y + 26, t, 13)
        f.text(655, y + 27, r, 14, INK, "start", bold=k in "AE" and k != "")
    f.lines(430, 408, ["Orange: found by training. Grey: supplied by us. \"Solved\" means at least 99% on the count-matched test.", "C, D and E also get a sensible start; D and E get the one fact. B has a different input and test set."], 13)
    f.save("given_learned")


def right_wrong_roles():
    runs = [json.loads((SWEEPS / f"reuse/separate_rare_empty_fact_s{s}.json").read_text()) for s in range(10)]
    runs.sort(key=lambda r: -r["detector_recall"]["saddle"])
    f = Fig(860, 470, "Ten networks answer correctly; half of them mislabel many saddles")
    X = lambda v: 210 + v * 5.6
    f.text(20, 26, "Ten runs of experiment C, all trained on the final answers only", 15, INK, "start", True)
    for x, c, t in ((28, BLUE, "final answers right"), (210, ORANGE, "saddles that the detector calls saddles")):
        f.dot(x, 50, 7, c)
        f.text(x + 13, 55, t, 13, SOFT, "start")
    for v in range(0, 101, 25):
        f.line(X(v), 74, X(v), 408, "#e6e6e6", 1)
        f.text(X(v), 426, f"{v}%", 13, SOFT)
    for i, r in enumerate(runs):
        y, a, s = 90 + i * 34, 100 * r["soft"], 100 * r["detector_recall"]["saddle"]
        f.text(190, y + 5, f"run {r['seed']}", 14, INK, "end")
        f.line(X(s), y, X(a), y, LINE, 3)
        f.dot(X(s), y, 8, ORANGE)
        f.dot(X(a), y - (0 if a - s > 3 else 0), 8 if a - s > 3 else 5, BLUE)
        if a - s > 3:
            f.text(X(s) - 14, y + 5, f"{s:.0f}%", 13, SOFT, "end")
    f.lines(430, 450, ["Every run gets at least 99.9% of the answers right. Five of them miss 31% to 51% of the saddles."], 14, INK)
    f.save("right_wrong_roles")


def push_matrix():
    R = [json.loads((SWEEPS / f"shares_use_fresh{i}.json").read_text()) for i in (1, 2, 3, 4)]
    N = ("H_0", "H_1", "H_2")
    def cell(key, j):
        v = [100 * r[k]["up"][j] for r in R for k in r if k.startswith(key)]
        return sum(v) / len(v)
    rows = [(f"its share of {n}", [cell(f"push {n} +2 after 6, own", j) for j in range(3)]) for n in N]
    rows.append(("a random direction", [cell(f"push {N[j]} +2 after 6, random", j) for j in range(3)]))
    f = Fig(860, 340, "Pushing each share mostly moves its own answer")
    f.text(530, 28, "how often this answer goes up", 15, bold=True)
    f.text(250, 58, "we push every vertex along", 14, SOFT, "end")
    shade = lambda v: "#" + "".join(f"{round(p + (q - p) * v / 100):02x}" for p, q in zip((0xf6, 0xf6, 0xf4), (0x12, 0x4f, 0x9c)))
    for j, n in enumerate(N):
        f.text(360 + j * 170, 58, n, 15, bold=True)
    for i, (n, vs) in enumerate(rows):
        y = 72 + i * 52 + (10 if i == 3 else 0)
        f.text(250, y + 29, n, 14, INK, "end")
        for j, v in enumerate(vs):
            f.box(278 + j * 170, y, 164, 46, shade(v), shade(v), 4, 0)
            f.text(360 + j * 170, y + 29, f"{v:.0f}%", 15, "#ffffff" if v > 45 else INK)
    f.lines(430, 314, ["Average of four transformers, 1,000 surfaces each. The H_1 row is not conclusive: see the text."], 13)
    f.save("push_matrix")


def inside_g():
    """Every number shown comes from the trained G (figures/g_example.py)."""
    d = json.loads((HERE / "g_example.json").read_text())
    f = Fig(860, 1150, "The module G: what it does, and the steps inside it for one small graph")
    f.text(20, 30, "What G does: it takes a small graph and counts its pieces and its loops", 16, INK, "start", True)
    tri = {0: (-34, 14), 1: (-18, -16), 2: (-2, 14), 3: (26, -14), 4: (26, 14)}
    shows = [("empty", {}, ()), ("points", {0: (-16, 0), 1: (16, 0)}, ()), ("path", {0: (-28, 10), 1: (0, -10), 2: (28, 10)}, ((0, 1), (1, 2))),
             ("ring", {0: (-17, -17), 1: (17, -17), 2: (17, 17), 3: (-17, 17)}, ((0, 1), (1, 2), (2, 3), (3, 0))), ("main", tri, ((0, 1), (1, 2), (0, 2), (3, 4)))]
    for i, (k, at, es) in enumerate(shows):
        x = 98 + i * 166
        f.box(x - 70, 48, 140, 70, "#ffffff")
        for a, b in es:
            f.line(x + at[a][0], 83 + at[a][1], x + at[b][0], 83 + at[b][1], INK, 2)
        for q in at.values():
            f.dot(x + q[0], 83 + q[1], 7, BLUE)
        if not at:
            f.text(x, 88, "the empty graph", 13, SOFT, italic=True)
        arrow(f, x, 121, x, 133)
        f.label(x - 34, 136, 68, 34, ["G"], LORANGE, ORANGE, 17)
        arrow(f, x, 173, x, 185)
        a, b = d["says"][k]
        f.text(x, 204, f"{a} piece{'' if a == 1 else 's'}, {b} loop{'' if b == 1 else 's'}", 14, bold=True)
    f.line(20, 226, 840, 226, LINE, 1.5)
    f.text(20, 254, "How it does it: the last graph, step by step", 16, INK, "start", True)

    def strip(rows, y, w, x0=390, h=17, names=True):
        top = max(abs(v) for q in rows for v in q)
        for i, q in enumerate(rows):
            if names:
                f.text(x0 - 10, y + i * h + 13, f"vertex {i}", 12, SOFT, "end")
            for j, v in enumerate(q):
                t = min(1, abs(v) / top) ** .7
                c = "#" + "".join(f"{round(p + (z - p) * t):02x}" for p, z in zip((0xf3, 0xf3, 0xf1), (0x25, 0x7d, 0xe0) if v > 0 else (0xf4, 0x72, 0x30)))
                f.add(f'<rect x="{x0 + j * w:.1f}" y="{y + i * h:.1f}" width="{w - 1}" height="{h - 2}" fill="{c}"/>')

    def step(y, n, head, lines):
        f.dot(34, y + 12, 14, INK)
        f.text(34, y + 17, n, 14, "#ffffff", bold=True)
        f.text(58, y + 17, head, 15, INK, "start", True)
        f.lines(58, y + 38, lines, 13, SOFT, "start")

    # 1 input
    y = 276
    step(y, 1, "Each vertex says who it is", ["\"I am number 1; my neighbours", "are 0 and 2.\" Ten yes/no numbers", "for its own place, ten for its", "neighbours."])
    f.text(390, y + 8, "my place (0-9)", 12, SOFT, "start")
    f.text(610, y + 8, "my neighbours (0-9)", 12, SOFT, "start")
    strip([q[:10] for q in d["input"]], y + 16, 21)
    strip([q[10:] for q in d["input"]], y + 16, 21, 610, names=False)
    # 2-4 states
    for k, (head, lines) in enumerate((("One vector for each vertex", ["The 20 numbers are turned into 32", "by one matrix, the same for all", "vertices."]),
                                       ("Layer 1", ["Attention: the vertices tell each", "other what they know. Neurons: each", "vertex works on what it heard.", "See how 0, 1, 2 become alike."]),
                                       ("Layer 2", ["The same design with its own", "parameters. Now news can come from", "neighbours of neighbours."]))):
        y = 396 + k * 122
        arrow(f, 598, y - 18, 598, y - 3)
        step(y, k + 2, head, lines)
        strip(d["states"][k], y + 4, 13)
    # 5 sum
    y = 762
    arrow(f, 598, y - 18, 598, y - 3)
    step(y, 5, "Add up the vertices", ["Five vectors become one, which", "stands for the whole graph."])
    strip(d["sum"], y + 6, 13, h=22, names=False)
    f.text(380, y + 21, "sum", 12, SOFT, "end")
    # 6 answer
    y = 846
    arrow(f, 598, y - 42, 598, y - 3)
    step(y, 6, "Read off two answers", ["A small ordinary network turns the", "sum into a probability for every", "possible answer."])
    for x0, name, ps in ((390, "how many pieces?", d["pieces"]), (610, "how many loops?", d["loops"])):
        f.text(x0, y + 14, name, 13, INK, "start", True)
        for i, v in enumerate(ps[:5]):
            x = x0 + i * 40
            f.box(x, y + 100 - 66 * v, 30, max(66 * v, 1.5), BLUE if v > .5 else LINE, "none", 2, 0)
            f.text(x + 15, y + 118, i, 13, INK, bold=v > .5)
        f.text(x0 + 206, y + 118, "...", 13, SOFT)
        f.text(x0, y + 140, f"{ps.index(max(ps))}, with probability over 99.9%", 13, SOFT, "start")
    f.line(20, 1008, 840, 1008, LINE, 1.5)
    f.lines(20, 1034, ["Colours: blue is positive, orange is negative, grey is near 0. All values are from the trained G.", "Size: at most 10 vertices, 23,056 parameters. The answers can be 0 to 10 pieces and 0 to 36 loops.",
                       "Training: random small graphs with exact answers. G never saw a surface and knows nothing about Morse theory.",
                       "Right on 99.6% of new graphs. We can see every number inside, but we do not know what the 32 mean.",
                       "One pattern: after layer 1, vertices of the same piece tend to have similar vectors."], 14, INK, "start", 22)
    f.save("inside_g")


if __name__ == "__main__":
    for fn in (training, transformer, attention, switching_off, same_counts, critical_points, level_sets, minima_graph, pipeline, expanded, wiring,
               boundary, one_over_size, structures, encoding, reach, scoreboard, assembled_chart, curves, head_maps, reuse_grid, one_fact_runs, softmax_answer, slopes, sharing, shortcut, fixed_or_computed, given_learned, right_wrong_roles, push_matrix, inside_g, blank_parts, choose_parts, stability):
        fn()
    # Copies next to the documents that use them: VS Code's preview does not load images from outside the open folder.
    for folder in ("before_morse", "morse_homology"):
        out = HERE.parent / folder / "figures"
        out.mkdir(exist_ok=True)
        for doc in (HERE.parent / folder).glob("*.md"):
            for n in re.findall(r"\]\(figures/([\w]+\.svg)\)", doc.read_text()):
                (out / n).write_text((HERE / n).read_text())
    print("drawn:", ", ".join(sorted(p.stem for p in HERE.glob("*.svg"))))

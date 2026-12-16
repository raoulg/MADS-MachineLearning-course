"""Draws the picture of a learning goal into its card on the goals page.

The page pages/leerdoelen/les<N>.html holds each goal as a card with the anchor
#g<N>-<k>: its code, its title, one inline SVG and the goal text. Title and text are
written in the page itself. This script draws the SVG, so every picture follows the same
visual grammar, and puts it into the card of its goal; the rest of the page stays as it is.

    uv run scripts/goal_pictures.py 4.7 4.8      # these goals
    uv run scripts/goal_pictures.py --lesson 4   # every goal of lesson 4

The visual grammar: an axis is a row of cells; petrol is the data (a tensor and its axes),
vermilion is the operation acting on it. PICTURES holds the drawing of each goal, in a
400 x 230 viewBox. A new goal gets its card in the page first, then its drawing here.
"""

import argparse
import html
import itertools
import re
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P, V, INK, MUT, RULE, SOFT, BG = (
    "#1d5a73",
    "#c43a14",
    "#111111",
    "#5a544d",
    "#cfc7bb",
    "#ebe6de",
    "#f4f1ec",
)
PT, VT = "#c9dde4", "#f3cdbf"


def cell(
    x: float, y: float, s: float = 22, fill: str = BG, stroke: str = P, sw: float = 1.5
) -> str:
    return f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def row(
    x: float,
    y: float,
    n: int,
    s: float = 22,
    fills: dict[int, str] | None = None,
    stroke: str = P,
    gap: float = 0,
) -> str:
    fills = fills or {}
    return "".join(
        cell(x + i * (s + gap), y, s, fills.get(i, BG), stroke) for i in range(n)
    )


def t(x: float, y: float, s: str, cls: str = "l", anchor: str = "start") -> str:
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{html.escape(s)}</text>'


def arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    c: str = "g",
    sw: float = 1.5,
    dash: str = "",
) -> str:
    col = {"g": MUT, "v": V, "p": P}[c]
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}" marker-end="url(#a{c})"{d}/>'


def path(
    d: str, c: str = "g", sw: float = 1.5, end: bool = True, fill: str = "none"
) -> str:
    col = {"g": MUT, "v": V, "p": P}[c]
    m = f' marker-end="url(#a{c})"' if end else ""
    return f'<path d="{d}" fill="{fill}" stroke="{col}" stroke-width="{sw}"{m}/>'


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    c: str = "g",
    fill: str = BG,
    cls: str = "l",
) -> str:
    col = {"g": RULE, "v": V, "p": P}[c]
    sw = 1 if c == "g" else 2
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{col}" stroke-width="{sw}"/>'
        + t(x + w / 2, y + h / 2 + 4.5, label, cls, "middle")
    )


PICTURES: dict[str, str] = {}

# 2.1 skip
PICTURES["2.1"] = (
    t(20, 118, "(B, D)", "m")
    + arrow(72, 114, 128, 114)
    + box(132, 92, 110, 44, "blok", "p")
    + arrow(244, 114, 292, 114)
    + f'<circle cx="308" cy="114" r="14" fill="{BG}" stroke="{V}" stroke-width="2"/>'
    + t(308, 119.5, "+", "big v", "middle")
    + arrow(324, 114, 352, 114)
    + t(356, 118, "(B, D)", "m")
    + path("M 100 114 C 100 40, 308 40, 308 96", "v", 2.5)
    + t(204, 48, "skip", "l v", "middle")
    + t(204, 178, "optellen: de shape blijft gelijk", "c", "middle")
)

# 2.2 kernel
s = 22
x0 = 24
y0 = 62
g = row(x0, y0, 9, s, {2: VT, 3: VT, 4: VT})
g += f'<rect x="{x0 + 2 * s - 3}" y="{y0 - 3}" width="{3 * s + 6}" height="{s + 6}" fill="none" stroke="{V}" stroke-width="2.5"/>'
g += f'<rect x="{x0 + 5 * s - 3}" y="{y0 - 3}" width="{3 * s + 6}" height="{s + 6}" fill="none" stroke="{V}" stroke-width="1.2" stroke-dasharray="4 3"/>'
g += row(x0 + s, y0 + 78, 7, s, {2: V})
for i in (2, 3, 4):
    g += f'<line x1="{x0 + i * s + s / 2}" y1="{y0 + s + 3}" x2="{x0 + 3 * s + s / 2}" y2="{y0 + 78}" stroke="{V}" stroke-width="1.5"/>'
g += (
    t(x0, y0 - 14, "reeks  (B, L, C)", "m")
    + t(x0 + 5 * s + 18, y0 + 50, "zelfde", "l v")
    + t(x0 + 5 * s + 18, y0 + 66, "gewichten", "l v")
)
gx = 268
gy = 50
for r in range(5):
    g += row(gx, gy + r * s, 5, s, {c: VT for c in (1, 2, 3)} if r in (1, 2, 3) else {})
g += f'<rect x="{gx + s - 3}" y="{gy + s - 3}" width="{3 * s + 6}" height="{3 * s + 6}" fill="none" stroke="{V}" stroke-width="2.5"/>'
g += t(gx, gy - 12, "beeld  (B, C, H, W)", "m") + t(
    200, 208, "lokaal scannen: één operatie, twee ranks", "c", "middle"
)
PICTURES["2.2"] = g

# 2.3 downsampling
s = 20
x0 = 150
g = t(20, 44, "invoer", "m") + row(x0, 30, 8, s)
rows = [
    ("stride 2", "geleerd", 4, "v"),
    ("pooling", "vaste regel", 4, "p"),
    ("global pooling", "as is weg", 1, "p"),
]
for i, (a, b, n, c) in enumerate(rows):
    y = 84 + i * 48
    col = V if c == "v" else P
    g += t(20, y + 10, a, "l v" if c == "v" else "l p") + t(20, y + 24, b, "c")
    w = 2 * s if n == 4 else 8 * s
    for k in range(n):
        g += f'<rect x="{x0 + k * w}" y="{y}" width="{w}" height="{s}" fill="{VT if c == "v" else PT}" stroke="{col}" stroke-width="1.5"/>'
    g += t(x0 + 8 * s + 14, y + 14, f"{n} posities" if n > 1 else "1 vector", "m")
g += arrow(x0 + 4 * s, 54, x0 + 4 * s, 78)
PICTURES["2.3"] = g

# 2.4 receptive field
s = 22
x0 = 100
g = (
    row(x0, 150, 9, s, {i: VT for i in range(2, 7)})
    + row(x0 + s, 95, 7, s, {i: VT for i in range(2, 5)})
    + row(x0 + 2 * s, 40, 5, s, {2: V})
)
g += f'<path d="M {x0 + 2 * s} 150 L {x0 + 3 * s} {95 + s} M {x0 + 7 * s} 150 L {x0 + 6 * s} {95 + s} M {x0 + 3 * s} 95 L {x0 + 4 * s} {40 + s} M {x0 + 6 * s} 95 L {x0 + 5 * s} {40 + s}" stroke="{V}" stroke-width="1.5" fill="none"/>'
g += t(20, 55, "laag 2", "m") + t(20, 110, "laag 1", "m") + t(20, 165, "invoer", "m")
g += (
    t(330, 55, "ziet 5", "l v")
    + t(330, 110, "ziet 3", "l v")
    + t(200, 205, "dieper = groter receptive field", "c", "middle")
)
PICTURES["2.4"] = g

# 2.5 state
g = ""
for i in range(5):
    x = 40 + i * 70
    g += (
        cell(x + 9, 30, 22)
        + t(x + 20, 22, f"x{i + 1}", "m", "middle")
        + arrow(x + 20, 54, x + 20, 88)
    )
    op = 0.25 + 0.15 * i
    g += (
        f'<rect x="{x}" y="92" width="40" height="40" fill="{VT}" stroke="{V}" stroke-width="2"/>'
        + t(x + 20, 117, f"h{i + 1}", "m", "middle")
    )
    if i < 4:
        g += arrow(x + 42, 112, x + 66, 112, "v", 2.5)
    g += f'<rect x="{x}" y="150" width="40" height="8" fill="{P}" opacity="{1.0 - 0.2 * i:.2f}"/>'
g += t(20, 180, "wat er nog over is van x1", "c") + t(
    200, 208, "context loopt mee, stap voor stap", "c", "middle"
)
PICTURES["2.5"] = g

# 2.6 gate
g = ""
for i, (gv, lab) in enumerate([(0.0, "0  dicht"), (0.5, "0.5"), (1.0, "1  open")]):
    y = 50 + i * 52
    g += f'<line x1="40" y1="{y}" x2="170" y2="{y}" stroke="{P}" stroke-width="10"/>'
    g += (
        f'<circle cx="190" cy="{y}" r="16" fill="{BG}" stroke="{V}" stroke-width="2"/>'
        + t(190, y + 6, "×", "big v", "middle")
    )
    if gv > 0:
        g += f'<line x1="210" y1="{y}" x2="330" y2="{y}" stroke="{P}" stroke-width="{10 * gv}"/>'
    else:
        g += f'<line x1="210" y1="{y}" x2="330" y2="{y}" stroke="{RULE}" stroke-width="1" stroke-dasharray="3 4"/>'
    g += t(342, y + 4, lab, "m v")
g += (
    t(40, 24, "waarde", "m")
    + t(190, 24, "gate", "l v", "middle")
    + t(200, 208, "een geleerde vermenigvuldiger tussen 0 en 1", "c", "middle")
)
PICTURES["2.6"] = g

# 2.7 inductive bias
g = ""
cols = [
    (20, "kernel", "lokaliteit"),
    (150, "state", "volgorde"),
    (280, "basis", "periodiciteit"),
]
for x, a, b in cols:
    g += (
        f'<rect x="{x}" y="30" width="110" height="130" fill="{BG}" stroke="{RULE}"/>'
        + t(x + 55, 52, a, "l v", "middle")
        + t(x + 55, 148, b, "l p", "middle")
    )
g += (
    row(35, 85, 4, 20, {1: VT, 2: VT})
    + f'<rect x="52" y="82" width="46" height="26" fill="none" stroke="{V}" stroke-width="2"/>'
)
g += row(165, 85, 4, 20) + arrow(165, 120, 245, 120, "v", 2)
g += f'<path d="M 292 96 q 11 -30 22 0 t 22 0 t 22 0 t 22 0" fill="none" stroke="{V}" stroke-width="2"/>'
g += t(200, 190, "elke bouwsteen is een weddenschap over de data", "c", "middle") + t(
    200, 208, "hij wint alleen als de data zo in elkaar zit", "c", "middle"
)
PICTURES["2.7"] = g

# 2.8 1D vs 2D
s = 20
x0 = 80
fills = {5: V, 4: VT, 6: VT, 1: PT, 9: PT}
g = t(20, 44, "1D", "l p") + "".join(
    cell(x0 + i * s, 30, s, fills.get(i, BG))
    + t(x0 + i * s + s / 2, 44, str(i + 1), "n", "middle")
    for i in range(12)
)
gx = 150
gy = 96
g += t(20, gy + 34, "2D", "l p")
for i in range(12):
    r, c = divmod(i, 4)
    g += cell(gx + c * 25, gy + r * 25, 25, fills.get(i, BG)) + t(
        gx + c * 25 + 12.5, gy + r * 25 + 17, str(i + 1), "n", "middle"
    )
g += (
    t(270, gy + 22, "buren naast", "c")
    + f'<rect x="352" y="{gy + 12}" width="12" height="12" fill="{VT}" stroke="{P}"/>'
)
g += (
    t(270, gy + 46, "buren boven/onder", "c")
    + f'<rect x="382" y="{gy + 36}" width="12" height="12" fill="{PT}" stroke="{P}"/>'
)
g += t(200, 208, "zelfde data, andere buren voor de kernel", "c", "middle")
PICTURES["2.8"] = g

# 2.9 encoder or train it yourself
g = (
    t(20, 34, "met encoder", "l p")
    + box(20, 46, 60, 40, "data", "g")
    + arrow(82, 66, 106, 66)
    + box(110, 36, 170, 60, "encoder, bevroren", "p", PT)
    + arrow(282, 66, 306, 66)
    + box(310, 50, 70, 32, "head", "v")
)
g += t(
    200,
    112,
    "weeg af: hoeveel data · afstand tot pretraining · baseline",
    "c",
    "middle",
)
g += (
    t(20, 136, "zelf trainen", "l v")
    + box(20, 146, 60, 40, "data", "g")
    + arrow(82, 166, 106, 166)
    + box(110, 150, 270, 32, "het hele model", "v")
)
g += (
    f'<rect x="300" y="200" width="12" height="12" fill="{BG}" stroke="{V}" stroke-width="2"/>'
    + t(318, 211, "train jij", "c")
)
g += (
    f'<rect x="20" y="200" width="12" height="12" fill="{PT}" stroke="{P}" stroke-width="2"/>'
    + t(38, 211, "iemand anders trainde dit", "c")
)
PICTURES["2.9"] = g

# 2.10 design script -> atlas
code = [
    "def narrow(series) -> ...",
    "def wide(series) -> ...",
    "def join(narrow, wide) -> ...",
    "def summarise(joined) -> ...",
]
g = (
    f'<rect x="14" y="26" width="372" height="78" fill="{SOFT}" stroke="{RULE}"/>'
    + "".join(t(24, 44 + i * 17, c, "m") for i, c in enumerate(code))
)
g += arrow(200, 108, 200, 124, "g")
g += (
    box(14, 134, 62, 26, "narrow", "p")
    + box(14, 176, 62, 26, "wide", "p")
    + box(150, 155, 50, 26, "join", "p")
    + box(278, 155, 86, 26, "summarise", "p")
)
g += (
    path("M 78 147 L 148 164", "g")
    + path("M 78 189 L 148 172", "g")
    + arrow(202, 168, 278, 168)
)
g += (
    t(112, 142, "(B,L,C)", "n v", "middle")
    + t(112, 198, "(B,L,C)", "n v", "middle")
    + t(240, 160, "(B,L,2C)", "n v", "middle")
    + arrow(368, 168, 392, 168)
    + t(392, 150, "(B,2C)", "n v", "end")
)
g += t(200, 226, "één getypeerde stap per blok; atlas tekent de flow", "c", "middle")
PICTURES["2.10"] = g

# 2.11 design and defend
nodes = [
    (200, 40, "verwachting", "v"),
    (330, 110, "ontwerp", "g"),
    (200, 180, "meting", "g"),
    (70, 110, "uitleg", "v"),
]
g = ""
for x, y, lab, c in nodes:
    g += box(x - 52, y - 16, 104, 32, lab, c, VT if c == "v" else BG)
g += (
    path("M 254 46 Q 320 56 330 92", "g")
    + path("M 330 128 Q 320 168 254 178", "g")
    + path("M 146 178 Q 80 168 70 128", "g")
    + path("M 70 92 Q 80 52 146 44", "g")
)
g += (
    f'<rect x="20" y="206" width="12" height="12" fill="{VT}" stroke="{V}" stroke-width="2"/>'
    + t(38, 217, "van jou, zonder agent", "c")
)
g += f'<rect x="220" y="206" width="12" height="12" fill="{BG}" stroke="{RULE}"/>' + t(
    238, 217, "samen met de agent", "c"
)
PICTURES["2.11"] = g

# 2.12 class
g = ""
ys = [44, 78, 112, 146]
for i, y in enumerate(ys):
    g += (
        f'<circle cx="34" cy="{y}" r="11" fill="{BG}" stroke="{P}" stroke-width="1.5"/>'
        + arrow(48, y, 128, 92 + (y - 96) * 0.25)
    )
g += box(132, 70, 90, 52, "runs-repo", "p", PT) + arrow(224, 96, 262, 96)
g += (
    f'<rect x="266" y="54" width="114" height="84" fill="{BG}" stroke="{P}" stroke-width="2"/>'
    + t(323, 72, "overzicht", "l p", "middle")
)
for i, h in enumerate([22, 34, 16, 42, 28]):
    g += f'<rect x="{280 + i * 18}" y="{128 - h}" width="12" height="{h}" fill="{V if i == 3 else PT}" stroke="{P}"/>'
g += path("M 323 140 C 323 200, 110 200, 50 164", "v", 2.5) + t(
    200, 172, "bouw voort, noem je bron", "l v", "middle"
)
g += t(20, 22, "13 studenten", "c") + t(
    200, 222, "publiceren → bekijken → voortbouwen", "c", "middle"
)
PICTURES["2.12"] = g

# 2.13 parallel routes, merged with or without a gate
PICTURES["2.13"] = (
    """<text x="18" y="118" class="m" text-anchor="start">x</text><path d="M34 114 H56 V66 H92" fill="none" stroke="#1d5a73" stroke-width="3" marker-end="url(#ag)"/><rect x="96" y="48" width="104" height="36" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><text x="148" y="71" class="l" text-anchor="middle">blok</text><line x1="200" y1="66" x2="246" y2="66" stroke="#1d5a73" stroke-width="3"/><path d="M56 114 V162 H246" fill="none" stroke="#1d5a73" stroke-width="3" stroke-dasharray="6 4"/><circle cx="254" cy="66" r="7" fill="#c43a14"/><text x="254" y="52" class="m v" text-anchor="middle">Γ</text><circle cx="254" cy="162" r="7" fill="#c43a14"/><text x="254" y="184" class="m v" text-anchor="middle">1 − Γ</text><line x1="261" y1="70" x2="306" y2="104" stroke="#1d5a73" stroke-width="3" marker-end="url(#ag)"/><line x1="261" y1="158" x2="306" y2="124" stroke="#1d5a73" stroke-width="3" marker-end="url(#ag)"/><circle cx="318" cy="114" r="13" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="318" y="119" class="l" text-anchor="middle">+</text><line x1="331" y1="114" x2="372" y2="114" stroke="#1d5a73" stroke-width="3" marker-end="url(#ag)"/><text x="380" y="118" class="m" text-anchor="start">y</text><text x="200" y="216" class="c" text-anchor="middle">skip: Γ vast op 1 · highway, GRU: Γ geleerd</text>"""
)


def dot(x: float, y: float, r: float = 5, fill: str = PT, stroke: str = P) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'


def line(d: str, col: str = P, sw: float = 2, dash: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"{extra}/>'


# 1.1 tensor shapes
def grid(x: float, y: float, rows: int, cols: int, s: float) -> str:
    return "".join(row(x, y + r * s, cols, s) for r in range(rows))


def cube(x: float, y: float, depth: int, s: float) -> str:
    return "".join(
        grid(x + (depth - 1 - d) * 6, y + d * 6, 3, 4, s) for d in range(depth)
    )


g = (
    row(18, 84, 4, 14)
    + t(46, 150, "1D  vector", "l p", "middle")
    + t(46, 168, "(D)", "m", "middle")
)
g += (
    grid(108, 70, 3, 4, 14)
    + t(136, 150, "2D  matrix", "l p", "middle")
    + t(136, 168, "(H, W)", "m", "middle")
)
g += (
    cube(196, 62, 3, 14)
    + t(230, 150, "3D  tensor", "l p", "middle")
    + t(230, 168, "(C, H, W)", "m", "middle")
)
g += (
    cube(296, 66, 3, 9)
    + cube(346, 66, 3, 9)
    + t(340, 150, "4D  batched tensor", "l p", "middle")
    + t(344, 168, "(B, C, H, W)", "m", "middle")
)
g += t(200, 200, "een as van lengte 1 kost niets:", "c", "middle") + t(
    200, 218, "(H, W) = (1, H, W)", "m v", "middle"
)
PICTURES["1.1"] = g

# 1.2 shape and meaning
PICTURES["1.2"] = (
    """<rect x="30" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="56" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="82" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="108" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="30" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="56" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="82" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="108" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="30" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="56" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="82" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="108" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><text x="30" y="46" class="m" text-anchor="start">(3, 1, 4)</text><text x="82" y="162" class="l v" text-anchor="middle">3 items, elk 1 vector</text><rect x="230" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="256" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="282" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="308" y="60" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="230" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="256" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="282" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="308" y="86" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="230" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="256" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="282" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="308" y="112" width="26" height="26" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><text x="230" y="46" class="m" text-anchor="start">(1, 3, 4)</text><text x="282" y="162" class="l v" text-anchor="middle">1 item</text><rect x="26" y="57" width="112" height="24" rx="3" fill="none" stroke="#c43a14" stroke-width="2"/><rect x="26" y="83" width="112" height="24" rx="3" fill="none" stroke="#c43a14" stroke-width="2"/><rect x="26" y="109" width="112" height="24" rx="3" fill="none" stroke="#c43a14" stroke-width="2"/><rect x="225" y="55" width="114" height="88" rx="3" fill="none" stroke="#c43a14" stroke-width="2"/><text x="200" y="205" class="c" text-anchor="middle">zelfde getallen, andere betekenis van de assen</text>"""
)

# 1.3 the encoder has ordered the space
PICTURES["1.3"] = (
    """<circle cx="70" cy="70" r="5" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><circle cx="95" cy="55" r="5" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><circle cx="100" cy="90" r="5" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><circle cx="125" cy="72" r="5" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><circle cx="82" cy="100" r="5" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><rect x="265" y="125" width="10" height="10" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="295" y="110" width="10" height="10" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="300" y="145" width="10" height="10" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="325" y="130" width="10" height="10" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><rect x="280" y="153" width="10" height="10" fill="#f4f1ec" stroke="#1d5a73" stroke-width="1.5"/><circle cx="150" cy="100" r="7" fill="#f3cdbf" stroke="#c43a14" stroke-width="1.5"/><text x="150" y="126" class="l v" text-anchor="middle">nieuw</text><text x="96" y="34" class="m" text-anchor="middle">klasse A</text><text x="304" y="96" class="m" text-anchor="middle">klasse B</text><text x="200" y="205" class="c" text-anchor="middle">de dichtste buur geeft het label, zonder training</text>"""
)

# 1.4 embed once, train many heads
PICTURES["1.4"] = (
    """<rect x="20" y="60" width="120" height="70" fill="#c9dde4" stroke="#1d5a73" stroke-width="2"/><text x="80.0" y="99.5" class="l" text-anchor="middle">encoder</text><text x="80" y="150" class="l p" text-anchor="middle">1× veel FLOPs</text><line x1="142" y1="95" x2="176" y2="95" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><rect x="180" y="72" width="70" height="46" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="215.0" y="99.5" class="l" text-anchor="middle">cache</text><line x1="252" y1="95" x2="286" y2="95" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><rect x="292" y="64" width="62" height="30" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><rect x="300" y="72" width="62" height="30" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><rect x="308" y="80" width="62" height="30" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><rect x="316" y="88" width="62" height="30" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><rect x="324" y="96" width="62" height="30" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><text x="355" y="118" class="l" text-anchor="middle">head</text><text x="325" y="150" class="l v" text-anchor="middle">100× weinig FLOPs</text><text x="200" y="205" class="c" text-anchor="middle">een search vermenigvuldigt alleen de head</text>"""
)

# 1.5 the encoder moves the score, the head barely
PICTURES["1.5"] = (
    """<text x="20" y="72" class="l p" text-anchor="start">andere encoder</text><rect x="150" y="56" width="170" height="24" fill="#c9dde4" stroke="#1d5a73" stroke-width="1.5"/><text x="20" y="122" class="l v" text-anchor="start">andere head</text><rect x="150" y="106" width="16" height="24" fill="#f3cdbf" stroke="#c43a14" stroke-width="1.5"/><text x="200" y="162" class="c" text-anchor="middle">verschil in impact</text><text x="200" y="205" class="c" text-anchor="middle">besteed je tijd waar de score beweegt</text>"""
)

# 1.6 linear collapse and the nonlinearity
PICTURES["1.6"] = (
    """<text x="20" y="38" class="l p">zonder nonlineariteit</text><text x="20" y="84" class="big">f₁ ∘ f₂ ∘ f₃ = f₄</text><path d="M 210 84 L 300 50" fill="none" stroke="#1d5a73" stroke-width="2"/><text x="20" y="128" class="l v">met nonlineariteit</text><text x="20" y="168" class="big">f₁ ∘ σ ∘ f₂</text><path d="M 210 176 L 232 152 L 254 169 L 276 140 L 298 158" fill="none" stroke="#c43a14" stroke-width="2"/><text x="145" y="200" class="l p">f</text><text x="168" y="200" class="c">lineair</text><text x="145" y="220" class="l v">σ</text><text x="168" y="220" class="c">nonlineair</text>"""
)

# 1.7 one training step
PICTURES["1.7"] = (
    """<rect x="16" y="16" width="86" height="32" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="59" y="36.5" class="l" text-anchor="middle">data</text><line x1="104" y1="30" x2="136" y2="30" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><rect x="140" y="20" width="120" height="32" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="200.0" y="40.5" class="l" text-anchor="middle">batch</text><rect x="270" y="88" width="120" height="32" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="330.0" y="108.5" class="l" text-anchor="middle">predict</text><rect x="140" y="156" width="120" height="32" fill="#f4f1ec" stroke="#1d5a73" stroke-width="2"/><text x="200.0" y="176.5" class="l" text-anchor="middle">loss</text><rect x="16" y="88" width="120" height="32" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/><text x="76.0" y="108.5" class="l" text-anchor="middle">gradient descent</text><path d="M 262 42 Q 322 52 330 86" fill="none" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><path d="M 330 122 Q 322 162 262 170" fill="none" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><path d="M 138 170 Q 84 160 76 122" fill="none" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/><path d="M 76 86 Q 84 50 138 46" fill="none" stroke="#c43a14" stroke-width="2.5" marker-end="url(#av)"/><text x="204" y="100" class="c" text-anchor="middle">gradient: richting</text><text x="204" y="118" class="c" text-anchor="middle">optimizer: hoe ver</text><text x="200" y="216" class="c" text-anchor="middle">elke stap haalt een nieuwe batch op</text>"""
)

# 1.8 loss and metric
PICTURES["1.8"] = """
  <rect x="20" y="40" width="80" height="36" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/>
  <text x="60" y="62.5" font-size="14" font-weight="500" text-anchor="middle">loss</text>
  <line x1="102" y1="58" x2="150" y2="58" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <path d="M 160 44 C 190 100, 220 20, 250 70" fill="none" stroke="#c43a14" stroke-width="2"/>
  <line x1="262" y1="58" x2="296" y2="58" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <text x="302" y="62" font-size="14" font-weight="500">optimizer</text>
  <text x="160" y="96" font-size="14" fill="#5a544d">glad: differentieerbaar</text>
  <rect x="20" y="132" width="80" height="36" fill="#c9dde4" stroke="#1d5a73" stroke-width="2"/>
  <text x="60" y="154.5" font-size="14" font-weight="500" text-anchor="middle">metric</text>
  <line x1="102" y1="150" x2="146" y2="150" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <defs><clipPath id="metric-map-clip"><rect x="151" y="112" width="135" height="76"/></clipPath></defs>
  <rect x="151" y="112" width="135" height="76" fill="#edf0ea" stroke="#cfc7bb"/>
  <g clip-path="url(#metric-map-clip)">
    <g transform="translate(146 91) scale(.36 .48)" fill="none" stroke="#aabbb5" stroke-width="2.2">
            <path d="M 13 108 C 24 66 75 40 122 50 C 163 57 176 84 201 83 C 225 82 235 53 286 48 C 337 42 375 66 389 105 C 405 149 367 187 324 194 C 272 202 242 179 200 178 C 157 177 136 201 88 192 C 39 183 0 151 13 108 Z"/>
            <path d="M 39 110 C 48 79 84 63 121 69 C 155 75 168 105 198 105 C 228 104 240 70 285 68 C 323 64 352 82 363 108 C 375 140 345 169 313 174 C 271 181 243 155 201 156 C 157 157 139 180 97 173 C 59 167 29 144 39 110 Z"/>
            <path d="M 64 111 C 73 87 101 79 127 86 C 153 93 168 118 156 142 C 145 166 113 168 89 154 C 69 144 56 130 64 111 Z"/>
            <path d="M 86 112 C 94 97 111 94 127 99 C 143 105 149 122 140 138 C 132 151 111 153 97 143 C 83 134 80 125 86 112 Z"/>
            <path d="M 253 103 C 263 82 289 79 313 85 C 341 92 350 112 339 137 C 329 159 297 164 273 152 C 249 140 242 122 253 103 Z"/>
            <path d="M 274 105 C 283 92 301 92 316 98 C 333 105 337 119 327 135 C 318 149 298 150 284 141 C 269 132 266 117 274 105 Z"/>
          </g>
  </g>
  <path d="M 182 167 L 252 135" fill="none" stroke="#edf0ea" stroke-width="5"/>
  <path d="M 182 167 L 252 135" fill="none" stroke="#1d5a73" stroke-width="2" stroke-dasharray="4 3"/>
  <circle cx="182" cy="167" r="4.5" fill="#1d5a73" stroke="#edf0ea" stroke-width="1.5"/>
  <circle cx="252" cy="135" r="4.5" fill="#edf0ea" stroke="#1d5a73" stroke-width="2"/>
  <text x="170" y="183" font-size="11" fill="#1d5a73">echt</text>
  <text x="252" y="124" font-size="11" fill="#1d5a73" text-anchor="middle">voorspeld</text>
  <line x1="291" y1="150" x2="309" y2="150" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <text x="316" y="154" font-size="14" font-weight="500">jij</text>
  <text x="200" y="216" font-size="14" fill="#5a544d" text-anchor="middle">human readable: MAPE 4%</text>
"""

# 1.9 overfitting
g = line("M 50 30 L 50 160 L 370 160", MUT, 1) + t(210, 180, "epochs", "c", "middle")
g += line("M 60 50 C 120 120, 220 145, 360 152", P) + t(364, 146, "train", "l p", "end")
g += line("M 60 56 C 120 120, 190 120, 220 112 S 320 78, 360 60", V) + t(
    364, 52, "valid", "l v", "end"
)
g += line("M 205 30 L 205 160", MUT, 1, "4 4") + t(
    205, 24, "vanaf hier overfit", "c", "middle"
)
g += t(200, 212, "regularisatie helpt alleen als de head het plafond is", "c", "middle")
PICTURES["1.9"] = g


# 1.10 when a difference is a result
def interval(x: float, y: float, half: float, col: str, fill: str) -> str:
    return line(
        f"M {x} {y - half} L {x} {y + half} M {x - 6} {y - half} L {x + 6} {y - half} M {x - 6} {y + half} L {x + 6} {y + half}",
        col,
    ) + dot(x, y, 5, fill, col)


g = (
    t(100, 34, "geen resultaat", "l", "middle")
    + interval(70, 100, 34, P, PT)
    + interval(130, 88, 34, V, VT)
)
g += (
    t(300, 34, "resultaat", "l v", "middle")
    + interval(270, 124, 16, P, PT)
    + interval(330, 66, 16, V, VT)
)
for x in (70, 270):
    g += t(x, 168, "baseline", "m", "middle") + t(x + 60, 168, "model", "m", "middle")
g += line("M 200 24 L 200 172", RULE, 1)
g += t(
    200, 205, "de marge moet groter zijn dan de spreiding tussen runs", "c", "middle"
)
PICTURES["1.10"] = g

# 1.11 kinds of learning problems
g = ""
kinds = [
    (20, 24, "classificatie"),
    (210, 24, "regressie"),
    (20, 118, "reinforcement"),
    (210, 118, "unsupervised"),
]
for x, y, lab in kinds:
    g += (
        f'<rect x="{x}" y="{y}" width="170" height="82" fill="{BG}" stroke="{RULE}"/>'
        + t(x + 85, y + 72, lab, "l p", "middle")
    )
g += (
    dot(60, 48)
    + dot(80, 60)
    + dot(130, 44, 5, VT, V)
    + dot(150, 58, 5, VT, V)
    + line("M 105 32 L 105 74", MUT, 1, "4 3")
)
g += "".join(
    dot(x, y, 4) for x, y in ((240, 66), (270, 54), (300, 50), (330, 38))
) + line("M 232 70 L 350 34", V)
g += box(34, 130, 48, 22, "actie", "g", BG, "c") + box(
    108, 130, 66, 22, "beloning", "g", BG, "c"
)
g += path("M 84 141 L 106 141", "v") + path("M 140 154 Q 100 172 60 154", "v")
g += "".join(
    dot(x, y, 4)
    for x, y in ((250, 142), (262, 152), (246, 156), (320, 140), (334, 150), (322, 158))
)
g += t(200, 222, "wat je data je geeft, bepaalt het soort probleem", "c", "middle")
PICTURES["1.11"] = g

# 1.12 an architecture as a chain of shapes
PICTURES["1.12"] = """
  <text x="20" y="25" class="m">losse functies</text>
  <text x="300" y="25" class="m" text-anchor="middle">compositie</text>
  <path d="M 218 18 L 218 200" fill="none" stroke="#cfc7bb"/>
  <text x="20" y="72" font-family="JetBrains Mono,monospace" font-size="13" fill="#1d5a73">f₁: ℝ<tspan baseline-shift="super" font-size="9">B×S×D</tspan> → ℝ<tspan baseline-shift="super" font-size="9">B×D</tspan></text>
  <text x="20" y="128" font-family="JetBrains Mono,monospace" font-size="13" fill="#1d5a73">f₂: ℝ<tspan baseline-shift="super" font-size="9">B×D</tspan> → ℝ<tspan baseline-shift="super" font-size="9">B×D</tspan></text>
  <text x="20" y="184" font-family="JetBrains Mono,monospace" font-size="13" fill="#1d5a73">f₃: ℝ<tspan baseline-shift="super" font-size="9">B×D</tspan> → ℝ<tspan baseline-shift="super" font-size="9">B×2</tspan></text>
  <text x="330" y="48" class="m v">(B, S, D)</text>
  <line x1="300" y1="45" x2="300" y2="51" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <rect x="240" y="55" width="120" height="27" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/>
  <text x="300" y="73" class="l" text-anchor="middle">f₁: aggregate</text>
  <line x1="300" y1="84" x2="300" y2="96" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <text x="330" y="97" class="m v">(B, D)</text>
  <rect x="240" y="110" width="120" height="27" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/>
  <text x="300" y="128" class="l" text-anchor="middle">f₂: transform</text>
  <line x1="300" y1="139" x2="300" y2="151" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <text x="330" y="152" class="m v">(B, D)</text>
  <rect x="240" y="165" width="120" height="27" fill="#f3cdbf" stroke="#c43a14" stroke-width="2"/>
  <text x="300" y="183" class="l" text-anchor="middle">f₃: classify</text>
  <line x1="300" y1="194" x2="300" y2="204" stroke="#5a544d" stroke-width="1.5" marker-end="url(#ag)"/>
  <text x="330" y="208" class="m v">(B, 2)</text>
  <text x="20" y="219" class="l v">f₃ ∘ f₂ ∘ f₁</text>
"""

# 1.13 the baseline comes first
g = line("M 30 110 L 370 110", MUT, 1) + t(30, 130, "score", "c")
g += line("M 90 96 L 90 124", P, 3) + t(90, 84, "1-NN baseline", "l p", "middle")
g += (
    f'<rect x="168" y="100" width="44" height="20" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
    + t(190, 84, "lineaire head", "l p", "middle")
)
g += t(190, 140, "± tussen runs", "m", "middle")
g += f'<rect x="236" y="94" width="120" height="32" fill="none" stroke="{V}" stroke-width="2" stroke-dasharray="5 4"/>'
g += t(296, 84, "je search", "l v", "middle") + t(296, 146, "pas daarna", "m", "middle")
g += t(200, 205, "zonder vergelijkingspunt zegt een score niets", "c", "middle")
PICTURES["1.13"] = g

# 1.14 draw the search space: every axis with its options, one trial picks one of each
g = ""
for k, (lab, opts, pick) in enumerate(
    (
        ("encoder", ("resnet", "dino-s", "dino-b"), 1),
        ("lagen", ("0", "1", "2"), 1),
        ("breedte", ("128", "512"), 1),
    )
):
    y = 40 + k * 34
    g += t(20, y + 15, lab, "l")
    for i, o in enumerate(opts):
        x = 120 + i * 78
        on = i == pick
        g += (
            f'<rect x="{x}" y="{y}" width="70" height="22" fill="{VT if on else BG}" '
            f'stroke="{V if on else RULE}" stroke-width="{2 if on else 1}"/>'
        )
        g += t(x + 35, y + 15, o, "c v" if on else "c", "middle")
for k, (lab, lo, hi, at) in enumerate(
    (("noise σ", "0", "0.4", 0.3), ("lr", "1e-4", "3e-3", 0.65))
):
    y = 142 + k * 34
    g += t(20, y + 15, lab, "l")
    g += f'<rect x="120" y="{y}" width="226" height="22" fill="{BG}" stroke="{RULE}"/>'
    g += t(126, y + 15, lo, "c") + t(340, y + 15, hi, "c", "end")
    g += (
        f'<rect x="{120 + 226 * at - 2}" y="{y - 3}" width="4" height="28" fill="{V}"/>'
    )
g += t(
    200,
    222,
    "teken de assen vóór de search; een trial kiest er één van elk",
    "c",
    "middle",
)
PICTURES["1.14"] = g

PICTURES["1.15"] = PICTURES["2.12"]


# 3.1 a model with a gate beside a smaller baseline, then beside a control with as many weights
def l3_bar(y: float, k: int, gate: bool, lab: str) -> str:
    w = k * 1.25
    out = t(20, y + 15, lab, "m")
    out += f'<rect x="100" y="{y}" width="{w}" height="20" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
    if gate:
        out += f'<rect x="{100 + w - 30}" y="{y}" width="30" height="20" fill="{VT}" stroke="{V}" stroke-width="1.5"/>'
        out += t(100 + w - 15, y + 14, "gate", "n v", "middle")
    return out + t(100 + w + 8, y + 15, f"{k}k parameters", "n")


g = t(20, 30, "zonder control", "l")
g += l3_bar(40, 120, True, "met gate") + l3_bar(66, 75, False, "baseline")
g += t(380, 100, "gate, of 45k parameters meer?", "c v", "end")
g += line("M 20 112 L 380 112", RULE, 1)
g += t(20, 134, "met control", "l p")
g += l3_bar(144, 120, True, "met gate") + l3_bar(170, 120, False, "control")
g += t(380, 204, "verschil: alleen de gate", "c v", "end")
PICTURES["3.1"] = g


# 3.2 three scaling laws: straight lines on log-log axes, the slope read as "10x more gives"
def l3_law(px: float, lab: str, unit: str, gain: str, curves: bool) -> str:
    out = line(f"M {px} 34 L {px} 140 L {px + 108} 140", MUT, 1)
    if curves:
        for k in range(5):
            x0 = px + 4 + k * 16
            y0 = 50 + k * 14
            out += line(
                f"M {x0} 44 C {x0 + 6} {y0 + 4}, {x0 + 20} {y0 + 12}, {x0 + 60} {y0 + 18}",
                RULE,
                1,
            )
    out += line(f"M {px + 6} 56 L {px + 92} 120", V, 2.5)
    out += line(f"M {px + 92} 120 L {px + 106} 130", V, 1.5, "3 3")
    out += t(px + 54, 156, lab, "l", "middle") + t(px + 54, 172, unit, "n", "middle")
    return out + t(px + 54, 192, gain, "c v", "middle")


g = t(18, 28, "test loss (log)", "n")
g += l3_law(30, "compute", "PF-days", "10× → loss ×0.89", True)
g += l3_law(160, "dataset size", "tokens", "10× → loss ×0.80", False)
g += l3_law(290, "parameters", "non-embedding", "10× → loss ×0.84", False)
PICTURES["3.2"] = g

# 3.3 data needed against weights on log axes: 8x the weights asks about 5x the data
g = line("M 60 26 L 60 170 L 370 170", MUT, 1)
g += t(66, 34, "data (log)", "n") + t(370, 188, "parameters (log)", "n", "end")
g += path("M 70 165 L 250 32 L 360 32 L 360 170 L 70 170 Z", "g", 0, False, PT)
g += line("M 70 165 L 250 32", P, 2.5) + t(140, 70, "genoeg data", "c p", "end")
g += t(355, 146, "te weinig data:", "c", "end")
g += t(355, 162, "risico op overfitting", "c", "end")
g += dot(110, 135, 6, BG, P) + dot(210, 61, 6, VT, V)
g += arrow(116, 135, 204, 135, "v", 2) + t(172, 152, "8× parameters", "n v", "middle")
g += arrow(210, 135, 210, 69, "v", 2) + t(218, 104, "~5× data", "n v")
g += t(200, 212, "groter model: meer data, maar minder dan evenredig", "c", "middle")
PICTURES["3.3"] = g


# 3.4 a highway and a mixture of experts: the gate weighs routes that are added again
def l3_mul(x: float, y: float, lab: str, r: float = 15) -> str:
    return (
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="{BG}" stroke="{V}" stroke-width="2"/>'
        + t(x, y + 4, lab, "n v", "middle")
    )


def l3_plus(x: float, y: float) -> str:
    return (
        f'<circle cx="{x}" cy="{y}" r="11" fill="{BG}" stroke="{P}" stroke-width="2"/>'
        + t(x, y + 6, "+", "l p", "middle")
    )


g = t(20, 26, "highway", "l v") + t(20, 68, "(B, D)", "n")
g += path("M 68 64 L 84 64 L 84 44 L 116 44") + path("M 84 64 L 84 90 L 196 90")
g += box(120, 32, 56, 24, "blok", "p") + arrow(178, 44, 196, 44)
g += l3_mul(212, 44, "×g") + l3_mul(212, 90, "×1−g") + t(140, 84, "skip", "n")
g += path("M 227 44 L 262 44 L 262 52") + path("M 227 90 L 262 90 L 262 76")
g += l3_plus(262, 64) + arrow(273, 64, 318, 64) + t(322, 68, "(B, D)", "n")
g += line("M 20 108 L 380 108", RULE, 1)
g += t(20, 126, "MoE", "l v") + t(20, 158, "(B, D)", "n")
g += line("M 68 154 L 84 154", MUT, 1.5)
for y, k in ((126, "1"), (154, "2"), (182, "3")):
    g += path(f"M 84 154 L 84 {y} L 116 {y}") if y != 154 else arrow(84, 154, 116, 154)
    g += box(120, y - 10, 56, 20, f"expert {k}", "p", BG, "n") + arrow(178, y, 194, y)
    g += l3_mul(208, y, f"×g{k}", 12)
g += f'<rect x="192" y="110" width="32" height="88" rx="6" fill="none" stroke="{V}" stroke-width="1.5" stroke-dasharray="3 3"/>'
g += path("M 220 126 L 262 126 L 262 141") + arrow(220, 154, 249, 154)
g += path("M 220 182 L 262 182 L 262 167")
g += path("M 84 182 L 84 212 L 116 212") + box(120, 203, 56, 18, "router", "v", VT, "n")
g += path("M 178 212 L 208 212 L 208 200", "v", 1.5) + t(214, 214, "(B, 3)", "n v")
g += t(276, 214, "g1 + g2 + g3 = 1", "n v")
g += l3_plus(262, 154) + arrow(273, 154, 318, 154) + t(322, 158, "(B, D)", "n")
PICTURES["3.4"] = g

# 3.5 four experts with weights, one used per input, and the load per expert
g = t(37, 80, "input", "m", "middle") + cell(26, 89, 22, VT, V)
for i in range(4):
    ey = 40 + i * 32
    used = i == 1
    g += f'<rect x="100" y="{ey}" width="70" height="24" fill="{VT if used else PT}" stroke="{V if used else P}" stroke-width="{2 if used else 1.5}"/>'
    if used:
        g += arrow(50, 100, 98, ey + 12, "v", 2)
    else:
        g += line(f"M 50 100 L 98 {ey + 12}", RULE, 1, "3 3")
g += t(100, 182, "getraind: 4 experts", "l p", "middle")
g += t(100, 200, "gebruikt: 1 per input", "l v", "middle")
g += line("M 196 30 L 196 200", RULE, 1)
g += t(298, 36, "inputs per expert", "c", "middle")
for x0, hs, lab, cls in (
    (214, (96, 6, 4, 4), "router collapse", "c v"),
    (306, (26, 24, 27, 25), "load balancing", "c"),
):
    g += line(f"M {x0 - 4} 150 L {x0 + 70} 150", MUT, 1)
    for i, h in enumerate(hs):
        hot = cls == "c v" and i == 0
        g += f'<rect x="{x0 + i * 18}" y="{150 - h}" width="12" height="{h}" fill="{VT if hot else PT}" stroke="{V if hot else P}" stroke-width="1.5"/>'
    for k, word in enumerate(lab.split()):
        g += t(x0 + 33, 168 + k * 16, word, cls, "middle")
PICTURES["3.5"] = g

# 3.6 where grid, random, TPE and a population put their trials
L3_RANDOM = [
    (14, 62),
    (30, 20),
    (48, 70),
    (70, 44),
    (22, 40),
    (60, 12),
    (38, 50),
    (74, 70),
    (56, 30),
    (10, 14),
    (66, 58),
    (30, 74),
]
L3_EARLY = [(14, 60), (30, 18), (46, 70), (70, 52), (22, 40), (40, 46)]
L3_LATE = [(56, 22), (64, 26), (60, 16), (52, 30), (68, 20), (62, 32), (58, 26)]
L3_KEPT = [(52, 28), (66, 18), (60, 40), (34, 52)]
g = ""
for k, (name, sub) in enumerate(
    (
        ("grid", "weet niets"),
        ("random", "trekt"),
        ("TPE", "leert"),
        ("populatie", "houdt vast"),
    )
):
    x0, y0 = 18 + k * 94, 40
    g += f'<rect x="{x0}" y="{y0}" width="84" height="84" fill="{BG}" stroke="{RULE}"/>'
    g += f'<circle cx="{x0 + 60}" cy="{y0 + 24}" r="14" fill="{VT}"/>'
    if k == 0:
        g += "".join(
            dot(x0 + 12 + c * 20, y0 + 12 + r * 20, 3)
            for r in range(4)
            for c in range(4)
        )
    elif k == 1:
        g += "".join(dot(x0 + a, y0 + b, 3) for a, b in L3_RANDOM)
    elif k == 2:
        g += "".join(dot(x0 + a, y0 + b, 3, BG, RULE) for a, b in L3_EARLY)
        g += "".join(dot(x0 + a, y0 + b, 3, VT, V) for a, b in L3_LATE)
    else:
        for a, b in L3_KEPT:
            g += dot(x0 + a + 7, y0 + b + 6, 2.5, VT, V) + dot(
                x0 + a - 6, y0 + b + 7, 2.5, VT, V
            )
            g += dot(x0 + a, y0 + b, 4, P, P)
    g += t(x0 + 42, 144, name, "l", "middle") + t(
        x0 + 42, 162, sub, "c v" if k else "c", "middle"
    )
g += arrow(30, 182, 370, 182)
g += t(200, 205, "elke stap onthoudt meer van eerdere trials", "c", "middle")
PICTURES["3.6"] = g

# 3.7 a race over epochs: trials stop at rungs, and combinations per axis against a budget
g = t(110, 32, "afvalrace", "l v", "middle")
for x in (80, 120, 160):
    g += line(f"M {x} 37 L {x} 146", V, 1, "3 3")
for i, end in enumerate((196, 120, 160, 80, 80, 120, 80, 80)):
    y = 40 + i * 14
    g += line(f"M 36 {y} L {end} {y}", P, 2)
    if end < 196:
        g += line(f"M {end} {y - 5} L {end} {y + 5}", V, 2.5)
g += t(116, 160, "epochs", "c", "middle")
g += t(110, 178, "de zwakste trials vallen af", "c", "middle")
g += t(290, 32, "combinaties", "c", "middle")
g += line("M 232 146 L 380 146", MUT, 1)
for x, n, lab in ((240, 5, "1 as"), (290, 25, "2 assen"), (340, 125, "3 assen")):
    h = n * 0.88
    big = n > 40
    g += f'<rect x="{x}" y="{146 - h:.1f}" width="30" height="{h:.1f}" fill="{VT if big else PT}" stroke="{V if big else P}" stroke-width="1.5"/>'
    g += t(x + 15, 162, str(n), "n", "middle") + t(x + 15, 178, lab, "c", "middle")
g += line("M 232 111 L 382 111", MUT, 1.5, "5 4") + t(232, 105, "budget", "c")
g += t(200, 205, "veel trials kort, alleen de besten lang", "c", "middle")
PICTURES["3.7"] = g


# 3.8 the learning rate per epoch within one training, and the steps it makes in a valley
def l3_smooth(u: float) -> float:
    return 3 * u * u - 2 * u * u * u


g = line("M 50 26 L 50 100 L 220 100", MUT, 1) + t(42, 66, "lr", "c", "end")
g += t(135, 118, "epochs", "c", "middle")
g += line("M 52 40 L 218 40", MUT, 1.5, "5 4") + t(218, 34, "constant", "n", "end")
pts = [(52 + 166 * i / 30, 40 + 56 * l3_smooth(i / 30)) for i in range(31)]
g += line("M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts), V, 2.5)
g += t(96, 82, "cosine", "n v")


def l3_valley(u: float) -> tuple[float, float]:
    a, b = 1 - u, u
    return (
        a**3 * 240 + 3 * a * a * b * 270 + 3 * a * b * b * 350 + b**3 * 380,
        a**3 * 40 + 3 * a * a * b * 150 + 3 * a * b * b * 150 + b**3 * 40,
    )


g += line("M 240 40 C 270 150, 350 150, 380 40", MUT, 1.5)
g += t(310, 144, "loss", "c", "middle")
hops = [l3_valley(u) for u in (0.06, 0.92, 0.2, 0.76, 0.34, 0.62, 0.47)]
for (x1, y1), (x2, y2) in itertools.pairwise(hops):
    lift = 0.45 * abs(x2 - x1)
    g += path(
        f"M {x1:.1f} {y1:.1f} Q {(x1 + x2) / 2:.1f} {min(y1, y2) - lift:.1f} {x2:.1f} {y2:.1f}",
        "v",
        1.5,
    )
g += t(200, 205, "binnen één training; een afvalrace stopt hele trials", "c", "middle")
PICTURES["3.8"] = g

# 3.9 trials by FLOPs per image and score, the Pareto front, and the region one front point beats
g = line("M 50 30 L 50 170 L 370 170", MUT, 1) + t(46, 22, "score", "c")
g += f'<rect x="170" y="70" width="200" height="100" fill="{PT}" fill-opacity="0.6" stroke="{P}" stroke-width="1.5" stroke-dasharray="5 4"/>'
for x, y in (
    (110, 150),
    (150, 128),
    (230, 88),
    (290, 80),
    (320, 120),
    (270, 132),
    (210, 108),
    (180, 150),
    (350, 100),
):
    g += dot(x, y, 6)
front = ((80, 140), (120, 96), (170, 70), (250, 52), (340, 44))
g += line("M " + " L ".join(f"{x} {y}" for x, y in front), V, 2)
g += "".join(dot(x, y, 6, VT, V) for x, y in front)
g += t(270, 163, "duurder én slechter", "n", "middle")
g += t(150, 62, "Pareto front", "l v", "end") + t(
    330, 30, "hoogste score", "c", "middle"
)
g += t(210, 188, "FLOPs per image", "c", "middle")
g += t(200, 210, "elk punt op het front is een afweging", "c", "middle")
PICTURES["3.9"] = g

# 3.10 loss against weights with run-to-run spread: the smaller model is nearly as good
g = line("M 50 30 L 50 160 L 370 160", MUT, 1) + t(56, 38, "loss", "c")
g += t(370, 178, "parameters (log)", "c", "end")
pts310 = ((90, 70), (150, 96), (210, 112), (270, 118), (330, 120))
g += line("M " + " L ".join(f"{x} {y}" for x, y in pts310), P, 1, "4 3")
g += f'<rect x="210" y="111" width="120" height="10" fill="{VT}" fill-opacity="0.6"/>'
g += line("M 210 121 L 336 121", V, 1, "3 3") + line("M 204 111 L 330 111", V, 1, "3 3")
for i, (x, y) in enumerate(pts310):
    col, fill = (V, VT) if i == 2 else (P, PT)
    g += interval(x, y, 9, col, fill)
g += t(210, 146, "4× sneller", "n v", "middle") + t(
    330, 146, "laagste loss", "n", "middle"
)
g += t(200, 200, "binnen de spreiding even goed: kies het kleine model", "c", "middle")
PICTURES["3.10"] = g

# 3.11 loss against weights for an architecture and its control: two effects apart
g = line("M 50 30 L 50 160 L 370 160", MUT, 1) + t(56, 38, "loss", "c")
g += t(370, 178, "parameters (log)", "c", "end")
g += line("M 70 70 L 350 130", P, 2) + t(66, 62, "control", "c p")
g += line("M 70 92 L 350 152", V, 2) + t(66, 126, "met gate", "c v")
for x in (100, 170, 240, 310):
    g += dot(x, 70 + (x - 70) * 60 / 280, 4, PT, P) + dot(
        x, 92 + (x - 70) * 60 / 280, 4, VT, V
    )
g += arrow(210, 102, 210, 118, "v", 2) + t(200, 142, "architectuur", "n v", "middle")
g += arrow(240, 98, 310, 113, "p", 2) + t(250, 90, "schaal", "n p")
g += t(
    200, 205, "zoek over parameters, vergelijk bij gelijke parameters", "c", "middle"
)
PICTURES["3.11"] = g

# 3.12 a study of one's own and its control of equal compute, published to the runs-repo,
# read and built on by the class
g = t(20, 36, "beeldmix", "c")
g += box(20, 46, 100, 30, "jouw ontwerp", "v", VT) + t(128, 65, "7k", "n")
g += box(20, 90, 100, 30, "control", "p") + t(128, 109, "7k", "n")
g += line("M 156 61 L 162 61 L 162 105 L 156 105", MUT, 1.5) + arrow(162, 83, 184, 83)
for x in (200, 228, 256):
    g += f'<circle cx="{x}" cy="28" r="7" fill="{BG}" stroke="{P}" stroke-width="1.5"/>'
    g += arrow(x, 36, x, 60)
g += box(188, 62, 80, 42, "runs-repo", "p", PT) + arrow(270, 83, 290, 83)
g += f'<rect x="294" y="44" width="88" height="78" fill="{BG}" stroke="{P}" stroke-width="2"/>'
g += t(338, 62, "overzicht", "l p", "middle")
for i, h in enumerate((22, 34, 16, 40, 28)):
    g += f'<rect x="{304 + i * 16}" y="{116 - h}" width="10" height="{h}" fill="{V if i == 3 else PT}" stroke="{P}"/>'
g += path("M 338 124 L 338 160 L 70 160 L 70 124", "v", 2.5)
g += t(204, 182, "bouw voort, noem je bron", "l v", "middle")
g += t(200, 212, "wat leverde het op, bij evenveel FLOPs?", "c", "middle")
PICTURES["3.12"] = g

# 3.13 one budget of FLOPs as a square, spent three ways: a run is parameters wide and data
# high, so small runs and one wide run, small runs and one tall run, or small runs only
g = t(200, 26, "hardware × tijd = FLOPs = runs × parameters × data", "l", "middle")
S, YB = 72, 150
TILE = S / 4


def l3_run(x: float, y: float, w: float, h: float, warm: bool = False) -> str:
    fill, col = (VT, V) if warm else (PT, P)
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{col}" stroke-width="1.5"/>'


def l3_small(x: float, i: int, j: int) -> str:
    return l3_run(x + i * TILE + 1.5, YB - S + j * TILE + 1.5, TILE - 3, TILE - 3)


def l3_square(x: float) -> str:
    return f'<rect x="{x - 3}" y="{YB - S - 3}" width="{S + 6}" height="{S + 6}" fill="none" stroke="{RULE}" stroke-width="1"/>'


g += l3_square(40) + "".join(l3_small(40, i, 0) for i in range(4))
g += l3_run(41.5, YB - S + TILE + 1.5, S - 3, S - TILE - 3)
g += t(37, YB - S - 8, "parameters →", "n")
g += l3_square(164) + "".join(l3_small(164, 0, j) for j in range(4))
g += l3_run(164 + TILE + 1.5, YB - S + 1.5, S - TILE - 3, S - 3, warm=True)
g += l3_square(288) + "".join(l3_small(288, i, j) for i in range(4) for j in range(4))
for xc, lines in (
    (76, ("HPO + één grote run", "meer parameters,", "minder data")),
    (200, ("HPO + één grote run", "minder parameters,", "meer data")),
    (324, ("alleen HPO", "16 kleine runs")),
):
    for k, s in enumerate(lines):
        size, fill = (12, INK) if k == 0 else (11, MUT)
        g += f'<text x="{xc}" y="{168 + k * 14}" font-size="{size}" fill="{fill}" text-anchor="middle">{s}</text>'
g += t(200, 222, "hetzelfde budget, anders besteed", "c", "middle")
PICTURES["3.13"] = g

# 4.2 attention: one output position as a weighted sum of all input positions
s = 22
x0 = 60
l4_w = [0.5, 0.3, 0.4, 1.2, 0.3, 0.3, 0.5, 3.2, 0.4]
g = row(x0, 50, 9, s, {7: VT}) + row(x0, 150, 9, s, {3: V})
for i, w in enumerate(l4_w):
    g += f'<line x1="{x0 + i * s + s / 2}" y1="{50 + s + 3}" x2="{x0 + 3 * s + s / 2}" y2="148" stroke="{V}" stroke-width="{0.6 + w:.1f}"/>'
g += (
    t(x0, 40, "(B, L, D)", "m")
    + t(272, 58, "ver weg,", "c")
    + t(272, 74, "toch relevant", "c")
    + t(272, 166, "(B, L, D)", "m")
    + t(200, 212, "gewicht naar relevantie, niet naar afstand", "c", "middle")
)
PICTURES["4.2"] = g

# 4.3 kernel, state and attention on the same axis; attention needs positions
s = 22
x0 = 120
g = row(x0, 34, 8, s, {3: VT, 4: VT, 5: VT})
g += f'<rect x="{x0 + 3 * s - 3}" y="31" width="{3 * s + 6}" height="{s + 6}" fill="none" stroke="{V}" stroke-width="2.5"/>'
g += row(x0, 94, 8, s, {4: VT}) + arrow(x0 + 11, 84, x0 + 4 * s + 11, 84, "v", 2.5)
g += "".join(
    f'<circle cx="{x0 + i * s + 11}" cy="84" r="3" fill="{V}"/>' for i in range(4)
)
g += row(x0, 160, 8, s, {4: VT}) + "".join(
    t(x0 + i * s + 11, 175, str(i + 1), "n", "middle") for i in range(8)
)
for i in range(8):
    if i != 4:
        a, b = x0 + 4 * s + 11, x0 + i * s + 11
        g += line(
            f"M {a} 160 Q {(a + b) / 2} {160 - 10 - 7 * abs(i - 4)} {b} 160", V, 1.5
        )
for y, name, sub in (
    (34, "kernel", "alleen buren"),
    (94, "state", "stap voor stap"),
    (160, "attention", "alles tegelijk"),
):
    g += t(14, y + 9, name, "l v") + t(14, y + 25, sub, "c")
g += t(304, 168, "+ positional", "c") + t(304, 184, "encoding", "c")
g += t(
    200, 212, "zonder positional encoding kent attention geen volgorde", "c", "middle"
)
PICTURES["4.3"] = g

# 4.4 one step across any distance, and an L x L matrix of attention weights as the price
g = t(94, 34, "winst", "l", "middle") + t(298, 34, "kosten", "l", "middle")
g += row(24, 110, 7, 20) + path("M 34 108 Q 94 40 154 108", "v", 2.5)
g += t(94, 66, "1 stap", "l v", "middle") + t(
    94, 152, "alle posities tegelijk", "c", "middle"
)
g += line("M 196 30 L 196 180", RULE, 1)
for gx, gy, n in ((222, 90, 4), (290, 50, 8)):
    g += "".join(
        cell(gx + c * 10, gy + r * 10, 10, VT, V, 1) for r in range(n) for c in range(n)
    )
g += t(242, 150, "L = 4", "m", "middle") + t(330, 150, "L = 8", "m", "middle")
g += t(242, 168, "16", "m v", "middle") + t(330, 168, "64", "m v", "middle")
g += t(200, 212, "dubbele lengte, vier keer zoveel rekenwerk", "c", "middle")
PICTURES["4.4"] = g

# 4.5 one row of attention weights over five tokens and three padding positions at zero
s = 26
L4_CELL = 26  # side of a cell in the attention-weight rows
x0 = 110
l4_tokens = row(x0, 46, 5, s, {i: PT for i in range(5)}) + t(14, 63, "tokens", "m")
l4_heads = [
    [0.2, 0.6, 1.0, 0.3, 0.1],
    [0.9, 0.1, 0.2, 0.1, 0.6],
    [0.1, 0.3, 0.2, 1.0, 0.5],
]


def l4_weights(y: float, ws: list[float]) -> str:
    out = ""
    for i, w in enumerate(ws):
        x = x0 + i * L4_CELL
        h = 22 * w
        out += cell(x, y, L4_CELL, BG, RULE, 1)
        out += f'<rect x="{x + 4}" y="{y + 24 - h:.1f}" width="{L4_CELL - 8}" height="{h:.1f}" fill="{VT}" stroke="{V}" stroke-width="1.5"/>'
    return out


def l4_mask(x: float, y: float, kept: Callable[[int, int], bool]) -> str:
    """A 5 x 5 matrix of attention weights: row i looks at column j where kept(i, j)."""
    out = ""
    for r in range(5):
        for c in range(5):
            cx, cy = x + c * 22, y + r * 22
            if kept(r, c):
                out += cell(cx, cy, 22, VT, V, 1.5)
            else:
                out += cell(cx, cy, 22, SOFT, RULE, 1) + t(
                    cx + 11, cy + 15, "0", "n", "middle"
                )
    return out


g = t(40, 38, "padding mask", "l v") + t(240, 38, "causal mask", "l v")
g += l4_mask(40, 48, lambda r, c: c < 3) + l4_mask(240, 48, lambda r, c: c <= r)
g += "".join(
    t(40 + c * 22 + 11, 172, lab, "n", "middle")
    for c, lab in enumerate(["1", "2", "3", "pad", "pad"])
)
g += "".join(t(240 + c * 22 + 11, 172, str(c + 1), "n", "middle") for c in range(5))
g += t(95, 192, "encoder: leest alles", "c", "middle")
g += t(295, 192, "decoder: alleen wat ervoor kwam", "c", "middle")
g += t(200, 216, "gemaskeerde posities krijgen gewicht nul", "c", "middle")
PICTURES["4.5"] = g

# 4.6 three heads weigh the same five tokens differently
g = l4_tokens
for k, ws in enumerate(l4_heads):
    y = 88 + k * 32
    g += t(14, y + 17, f"head {k + 1}", "m") + l4_weights(y, ws)
g += t(260, 105, "elke head", "c") + t(260, 123, "eigen parameters", "c")
g += t(200, 210, "dezelfde tokens, drie keer anders gewogen", "c", "middle")
PICTURES["4.6"] = g

# 4.1 the same sentence as letter, subword and word tokens in a context window of 4 tokens
l4_text = "de rechter verwierp het"
l4_cw = 7.5
x0 = 100
g = t(x0, 38, "context window: 4 tokens", "l v")
for y, name, toks in (
    (54, "letters", list(l4_text)),
    (100, "subword", ["de", " recht", "er", " ver", "wierp", " het"]),
    (146, "woorden", ["de", " rechter", " verwierp", " het"]),
):
    pos = 0
    for k, tok in enumerate(toks):
        inside = k < 4
        g += f'<rect x="{x0 + pos * l4_cw}" y="{y}" width="{len(tok) * l4_cw}" height="22" fill="{VT if inside else BG}" stroke="{V if inside else RULE}" stroke-width="{1.5 if inside else 1}"/>'
        pos += len(tok)
    g += t(14, y + 15.5, name, "l") + t(x0, y + 15.5, l4_text, "m")
    g += t(286, y + 15.5, f"{len(toks)} tokens", "m")
g += t(200, 205, "hoeveel tekst past, hangt af van de tokenizer", "c", "middle")
PICTURES["4.1"] = g

# 4.7 retrieve with vectors and the cosine, then rerank the top with both texts in one window
g = t(14, 30, "1 · retrieve", "l")
for y, name in ((40, "chunks"), (70, "vraag")):
    g += box(14, y, 84, 22, name, "g", BG, "c") + arrow(100, y + 11, 114, y + 11)
    g += box(118, y, 66, 22, "encoder", "p", PT, "c") + arrow(186, y + 11, 200, y + 11)
g += "".join(
    f'<rect x="{204 + i * 12}" y="{36 + k * 6}" width="12" height="6" fill="{PT}" stroke="{P}" stroke-width="1"/>'
    for k in range(5)
    for i in range(4)
)
g += row(204, 74, 4, 12, {i: PT for i in range(4)})
g += arrow(256, 51, 280, 60, "v") + arrow(256, 81, 280, 72, "v")
g += box(284, 52, 44, 26, "cos", "v", VT, "c") + arrow(330, 65, 346, 65)
g += t(350, 69, "top-k", "c")
g += t(14, 114, "de cache: (39.056, 1024), één pass per chunk, één keer", "c")
g += line("M 14 126 L 386 126", RULE, 1)
g += t(14, 148, "2 · rerank", "l v")
g += box(14, 158, 150, 22, "vraag | tekst uit de top", "g", BG, "c")
g += arrow(166, 169, 184, 169)
g += box(188, 158, 76, 22, "reranker", "p", PT, "c") + arrow(266, 169, 284, 169)
g += box(288, 158, 76, 22, "volgorde", "v", VT, "c")
g += t(14, 200, "attention over beide teksten, één pass per paar", "c")
g += t(200, 222, "alleen de top krijgt de dure pass", "c", "middle")
PICTURES["4.7"] = g

# 4.8 a long document cut into overlapping chunks becomes a (chunks, dim) matrix
l4_starts = [14, 85, 156, 227, 298]
g = t(14, 34, "document, 2400 tokens", "m")
g += f'<rect x="14" y="44" width="372" height="14" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
g += "".join(
    f'<rect x="{x}" y="68" width="17" height="28" fill="{VT}"/>' for x in l4_starts[1:]
)
g += "".join(
    f'<rect x="{x}" y="{68 if k % 2 == 0 else 84}" width="88" height="12" fill="none" stroke="{V}" stroke-width="2"/>'
    for k, x in enumerate(l4_starts)
)
g += t(93.5, 114, "overlap", "c", "middle") + t(
    386, 114, "chunk = context window", "c", "end"
)
g += t(14, 155, "(5, 512)", "m") + arrow(80, 150, 108, 150)
g += box(112, 136, 92, 28, "encoder", "p", PT) + arrow(206, 150, 234, 150)
g += grid(240, 128, 5, 8, 9) + t(320, 155, "(5, dim)", "m")
g += t(
    200, 205, "meer overlap: meer tokens; kleinere chunks: meer vectoren", "c", "middle"
)
PICTURES["4.8"] = g

# 4.9 padding rows at zero pull a plain mean towards the origin; a masked mean does not
g = t(24, 40, "kort document", "c")
for r in range(5):
    y = 50 + r * 16
    if r < 2:
        g += row(24, y, 6, 14, {i: PT for i in range(6)}) + t(
            14, y + 11, str(r + 1), "n"
        )
    else:
        g += "".join(cell(24 + i * 14, y, 14, SOFT, RULE, 1) for i in range(6))
        g += t(114, y + 11, "pad", "n")
g += line("M 190 178 L 380 178", RULE, 1) + line("M 210 30 L 210 190", RULE, 1)
g += line("M 210 178 L 320 85", MUT, 1, "4 3")
g += dot(210, 178, 4, SOFT, MUT) + t(216, 194, "pad = 0", "n")
g += dot(290, 60) + t(299, 57, "1", "n") + dot(350, 110) + t(359, 107, "2", "n")
g += dot(254, 140.8, 6, BG, V) + t(264, 146, "gewoon gemiddelde", "c")
g += dot(320, 85, 6, VT, V) + t(330, 92, "masked", "l v")
g += t(200, 212, "padding trekt het gemiddelde naar de oorsprong", "c", "middle")
PICTURES["4.9"] = g


# 4.10 the pipeline from document to one vector, with the shape after every step
g = ""
l4_steps = [
    ("document", "g", "(T,)"),
    ("chunk", "v", "(chunks, L)"),
    ("embed via cache", "v", "(chunks, D)"),
    ("pad", "v", "(B, C, D) + mask"),
    ("masked mean", "v", "(B, D)"),
]
for k, (name, c, shape) in enumerate(l4_steps):
    y = 22 + 38 * k
    g += box(24, y, 140, 22, name, c, VT if c == "v" else BG)
    g += arrow(168, y + 11, 196, y + 11) + t(202, y + 15.5, shape, "m")
    if k < 4:
        g += arrow(94, y + 23, 94, y + 37)
g += t(200, 214, "de shape na elke stap", "c", "middle")
PICTURES["4.10"] = g

# 4.11 the same model three times: with both streams, and without each one
g = t(130, 40, "embedding", "c", "middle") + t(190, 40, "feature", "c", "middle")
g += t(310, 40, "score", "l", "middle")
g += line("M 240 166 L 380 166", RULE, 1)
for k, (name, on, sc) in enumerate(
    (
        ("fusie", (True, True), 352),
        ("− feature", (True, False), 320),
        ("− embedding", (False, True), 260),
    )
):
    y = 70 + 40 * k
    g += t(14, y + 5, name, "l")
    for j, o in enumerate(on):
        x = 119 + 60 * j
        g += (
            cell(x, y - 11, 22, PT, P)
            if o
            else f'<rect x="{x}" y="{y - 11}" width="22" height="22" fill="{BG}" stroke="{V}" stroke-width="2" stroke-dasharray="3 3"/>'
        )
    g += line(
        f"M {sc - 9} {y} L {sc + 9} {y} M {sc - 9} {y - 5} L {sc - 9} {y + 5} M {sc + 9} {y - 5} L {sc + 9} {y + 5}",
        P,
    ) + dot(sc, y, 5, VT if k == 0 else PT, V if k == 0 else P)
g += t(310, 182, "spreiding tussen runs", "c", "middle")
g += t(200, 208, "hetzelfde model, steeds zonder één stroom", "c", "middle")
PICTURES["4.11"] = g

# 4.12 the class design puts attention over chunks; below it, few examples for most classes
g = t(14, 32, "ontwerp", "c")
g += box(14, 42, 72, 28, "uitspraak", "g", BG, "c") + arrow(88, 56, 106, 56)
g += row(110, 45, 4, 22, {i: PT for i in range(4)}) + arrow(200, 56, 220, 56)
g += box(224, 42, 80, 28, "attention", "v", VT) + arrow(306, 56, 326, 56)
g += box(330, 42, 56, 28, "head", "p")
g += t(264, 88, "over chunks", "c", "middle")
g += t(14, 112, "voorbeelden per klasse", "c")
for i, h in enumerate((62, 50, 38, 24, 16, 11, 8, 6, 5, 4, 3, 3, 2)):
    g += f'<rect x="{14 + i * 22}" y="{186 - h}" width="16" height="{h}" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
g += line("M 14 186 L 300 186", MUT, 1)
g += t(386, 150, "13 klassen,", "c", "end") + t(386, 168, "de meeste klein", "c", "end")
g += t(200, 212, "lange documenten, weinig voorbeelden per klasse", "c", "middle")
PICTURES["4.12"] = g


def l5_square(x: float, y: float, fill: str = PT, stroke: str = P, r: float = 6) -> str:
    return f'<rect x="{x - r}" y="{y - r}" width="{2 * r}" height="{2 * r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'


def l5_panel(x: float, y: float, w: float, h: float) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{BG}" stroke="{RULE}"/>'
    )


# 5.1 hidden cells of the input become the target of the prediction
g = t(24, 40, "invoer, deels verborgen", "c") + row(24, 50, 8, 22, {5: SOFT, 6: SOFT})
g += t(145, 66, "?", "m", "middle") + t(167, 66, "?", "m", "middle")
g += arrow(204, 61, 232, 61) + box(236, 44, 84, 34, "encoder", "p", PT)
g += arrow(322, 61, 338, 61) + row(342, 50, 2, 22, {0: PT, 1: PT})
g += t(386, 40, "voorspeld", "c", "end")
g += row(24, 140, 8, 22, {5: VT, 6: VT}) + t(24, 182, "dezelfde data, compleet", "c")
g += path("M 156 140 C 156 105, 364 120, 364 76", "v", 2.5)
g += t(276, 134, "het doel", "l v")
g += t(200, 210, "geen labels nodig: het doel komt uit de data", "c", "middle")
PICTURES["5.1"] = g

# 5.2 a funnel from input to a narrow latent and back, the loss closing on the input
g = "".join(cell(80, 40 + i * 16, 16, PT) for i in range(8))
g += f'<polygon points="100,40 190,88 190,120 100,168" fill="{BG}" stroke="{P}" stroke-width="2"/>'
g += "".join(cell(198, 88 + i * 16, 16, VT, V) for i in range(2))
g += f'<polygon points="222,88 312,40 312,168 222,120" fill="{BG}" stroke="{P}" stroke-width="2"/>'
g += "".join(cell(316, 40 + i * 16, 16, PT) for i in range(8))
g += t(145, 108, "encoder", "l p", "middle") + t(267, 108, "decoder", "l p", "middle")
g += t(88, 32, "invoer", "c", "middle") + t(324, 32, "uitvoer", "c", "middle")
g += t(206, 80, "latent", "c", "middle")
g += path("M 324 172 C 324 202, 88 202, 88 174", "v", 2.5)
g += t(206, 188, "loss", "l v", "middle")
g += t(200, 216, "de loss vergelijkt de uitvoer met de invoer", "c", "middle")
PICTURES["5.2"] = g


def raw(x: float, y: float, s: str, cls: str = "l", anchor: str = "start") -> str:
    """Text whose content is markup: a tspan for a subscript or a superscript."""
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{s}</text>'


def subscript(k: str) -> str:
    return f'<tspan font-size="10" dy="4">{k}</tspan><tspan dy="-4">\u200b</tspan>'


RD = 'ℝ<tspan font-size="11" dy="-7">d</tspan><tspan dy="7">\u200b</tspan>'


def node(
    cx: float, cy: float, label: str, c: str = "p", w: float = 76, cls: str = "big"
) -> str:
    col = {"p": P, "v": V}[c]
    return (
        f'<rect x="{cx - w / 2}" y="{cy - 17}" width="{w}" height="34" fill="{BG}" stroke="{col}" stroke-width="2"/>'
        + raw(cx, cy + (5.5 if cls == "big" else 4.5), label, cls, "middle")
    )


# 5.3 the commuting square of lesson 1 with x twice: two views, one encoder, one vector space
def l5_square_of_views(corner: str) -> str:
    out = node(70, 52, "x") + node(300, 52, f"φ{subscript('1')}(x)")
    out += node(70, 152, f"φ{subscript('2')}(x)") + corner
    out += arrow(112, 52, 258, 52) + raw(185, 42, f"φ{subscript('1')}", "big", "middle")
    out += arrow(70, 72, 70, 130) + raw(50, 106, f"φ{subscript('2')}", "big", "middle")
    out += arrow(300, 72, 300, 130) + t(312, 106, "g", "big")
    out += arrow(112, 152, 258, 152) + t(185, 142, "g", "big", "middle")
    return out


g = l5_square_of_views(node(300, 152, RD, "v"))
g += t(185, 76, "augmentatie", "c", "middle") + t(185, 172, "encoder", "c", "middle")
g += t(185, 108, "loss: komen beide routes", "c v", "middle")
g += t(185, 124, "op dezelfde vector uit?", "c v", "middle")
g += t(200, 212, "de vector van de ene view is het doel voor de andere", "c", "middle")
PICTURES["5.3"] = g

# 5.4 one dataset, one augmentation that removes a property, and the space the encoder then learns
l5_items = (
    (22, 30, False, True),
    (52, 22, True, False),
    (84, 34, False, False),
    (30, 60, True, True),
    (62, 56, False, True),
    (90, 66, True, False),
    (24, 88, True, False),
    (64, 88, False, False),
)
l5_grouped = (
    (22, 44),
    (72, 44),
    (42, 32),
    (92, 34),
    (28, 70),
    (78, 68),
    (98, 58),
    (48, 58),
)
g = ""
for x0, head in (
    (14, "data: x"),
    (144, "\u03c6(x): eigenschap weg"),
    (274, "vectoren: g(x)"),
):
    g += l5_panel(x0, 44, 112, 104) + raw(x0 + 56, 34, head, "l", "middle")
g += arrow(128, 96, 142, 96, "v", 2) + arrow(258, 96, 272, 96)
g += raw(135, 86, "\u03c6", "l v", "middle") + t(265, 86, "g", "l", "middle")
for (x, y, sq, dark), (gx, gy) in zip(l5_items, l5_grouped, strict=True):
    fill = P if dark else BG
    for x0, px, py, fl, st in (
        (14, x, y, fill, P),
        (144, x, y, SOFT, MUT),
        (274, gx, gy, fill, P),
    ):
        g += (
            l5_square(x0 + px, 44 + py, fl, st)
            if sq
            else dot(x0 + px, 44 + py, 6, fl, st)
        )
g += t(330, 166, "gegroepeerd op", "l v", "middle")
g += t(330, 182, "wat overblijft", "l v", "middle")
g += raw(140, 180, "g(\u03c6(x)) \u2248 g(x)", "big", "middle")
g += t(200, 216, "wat \u03c6 weghaalt, staat niet meer in de vector", "c", "middle")
PICTURES["5.4"] = g

# 5.5 the same square with a one-point space in the corner: every route agrees, nothing is learned
ONE = ""
g = l5_square_of_views(node(300, 152, ONE, "v"))
g += line(
    "M 291 147 L 297 142 L 297 162 M 303 142 L 303 162 M 297 142 L 303 142 M 291 162 L 309 162",
    INK,
    1.8,
)
g += t(346, 148, "één", "c v") + t(346, 164, "punt", "c v")
g += t(185, 108, "g geeft elk item dezelfde vector:", "c v", "middle")
g += t(185, 124, "beide routes zijn altijd gelijk", "c v", "middle")
g += t(200, 212, "loss laag, spreiding nul, niets geleerd", "c", "middle")
PICTURES["5.5"] = g

# 5.6 JEPA as the same square: mask instead of augmentation, a predictor, a target encoder
g = node(60, 52, "x", "p", 56) + node(186, 52, "zichtbaar", "p", 92, "l")
g += node(330, 52, RD, "p", 64) + node(60, 152, "verborgen", "p", 92, "l")
g += node(330, 152, RD, "v", 64)
g += arrow(90, 52, 138, 52) + t(114, 42, "mask", "c", "middle")
g += arrow(234, 52, 296, 52) + t(265, 42, "g", "big", "middle")
g += arrow(60, 72, 60, 130)
g += arrow(330, 72, 330, 130) + t(342, 106, "h", "big")
g += arrow(108, 152, 296, 152) + t(202, 142, "ḡ", "big", "middle")
PICTURES["5.6"] = g

# 5.7 one patch grid: globally pooled it keeps what, with the patch axis it also keeps where
g = t(68, 56, "patch tokens", "c", "middle")
g += "".join(row(24, 64 + r * 22, 4, 22, {3: P} if r == 0 else {}) for r in range(4))
g += arrow(116, 74, 142, 58) + box(146, 40, 112, 28, "global pooling", "v", VT)
g += arrow(260, 54, 270, 54) + row(274, 43, 4, 22, {i: PT for i in range(4)})
g += t(318, 34, "(B, D)", "n", "middle") + t(386, 88, "weet wat, niet waar", "c", "end")
g += arrow(116, 140, 266, 140) + t(190, 132, "patch-as blijft", "c", "middle")
g += "".join(row(274, 114 + r * 13, 4, 13, {3: P} if r == 0 else {}) for r in range(4))
g += t(300, 108, "(B, P, D)", "n", "middle") + t(386, 184, "weet ook waar", "c", "end")
g += t(200, 212, "global pooling middelt de plaats weg", "c", "middle")
PICTURES["5.7"] = g


# 5.8 two pretrained models, each as it was trained and as you use it: under the
# supervised one your head replaces the head of 1000 classes, under the unsupervised
# one your head is added where there was none; encoder and last layer stay as they are
def l5_stack(y: float, label: str, head: str = "", mine: bool = False) -> str:
    out = t(18, y + 17, label, "c")
    out += box(92, y, 84, 26, "encoder", "p", PT) + box(
        180, y, 96, 26, "laatste laag", "p", PT
    )
    if head:
        out += box(280, y, 104, 26, head, "v" if mine else "g", VT if mine else BG)
    return out


g = t(18, 22, "supervised (ResNet): je vervangt de head", "l")
g += l5_stack(32, "getraind", "1000 classes") + l5_stack(
    64, "bij jou", "jouw head", True
)
g += t(18, 124, "unsupervised (DINOv2): je voegt een head toe", "l")
g += l5_stack(134, "getraind") + l5_stack(166, "bij jou", "jouw head", True)
g += t(200, 218, "encoder en laatste laag train je niet", "c", "middle")
PICTURES["5.8"] = g

# 5.9 one dataset through three encoders into the same probe, three scores out
g = box(16, 95, 52, 34, "data", "g")
for y, lab, w in (
    (50, "autoencoder", 40),
    (112, "contrastief", 52),
    (174, "supervised", 64),
):
    g += path(f"M 70 112 L 92 {y}") + box(96, y - 15, 110, 30, lab, "p", PT)
    g += arrow(208, y, 228, y) + arrow(298, y, 314, y)
    g += f'<rect x="318" y="{y - 7}" width="{w}" height="14" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
g += box(232, 35, 64, 154, "", "v", VT)
g += t(264, 108, "linear", "l", "middle") + t(264, 126, "probe", "l", "middle")
g += t(200, 214, "drie encoders, één linear probe, drie scores", "c", "middle")
PICTURES["5.9"] = g

# 5.10 a table of trials: the lowest loss is the collapsed one, the probe picks another
g = f'<rect x="18" y="84" width="284" height="20" fill="{VT}"/>'
g += f'<rect x="256" y="110" width="44" height="20" fill="none" stroke="{P}" stroke-width="2"/>'
g += t(24, 44, "trial", "m") + t(115, 44, "loss", "m", "middle")
g += t(203, 44, "spreiding", "m v", "middle") + t(278, 44, "probe", "m", "middle")
g += line("M 18 54 L 302 54", RULE, 1)
for i, (lo, sp, pr) in enumerate(
    (
        ("0.82", "0.61", "71 %"),
        ("0.05", "0.00", "12 %"),
        ("0.64", "0.48", "84 %"),
        ("0.71", "0.55", "78 %"),
    )
):
    y = 72 + i * 26
    g += t(24, y, f"trial {i + 1}", "m") + t(115, y, lo, "m", "middle")
    g += t(203, y, sp, "m v" if i == 1 else "m", "middle") + t(
        278, y, pr, "m", "middle"
    )
g += t(312, 98, "collapse", "c v") + t(312, 124, "gekozen", "l p")
g += t(200, 200, "de laagste loss is hier de collapse: kies op de probe", "c", "middle")
PICTURES["5.10"] = g


# 5.11 the encoder as twelve blocks and a head: frozen, only the head trains; finetuning,
# the last three blocks train too, with a smaller learning rate than the head
def l5_blocks(y: float, trained: int) -> str:
    out = ""
    for i in range(12):
        hot = i >= 12 - trained
        out += cell(80 + i * 17, y, 14, VT if hot else PT, V if hot else P)
    return out + box(296, y - 6, 56, 26, "head", "v", VT)


g = t(80, 30, "encoder, 12 blokken", "c")
g += t(18, 62, "frozen", "l") + l5_blocks(48, 0)
g += t(352, 84, "alleen de head traint", "c", "end")
g += t(18, 138, "finetunen", "l") + l5_blocks(124, 3)
g += line("M 233 146 L 233 152 L 281 152 L 281 146", V, 1.5)
g += line("M 296 146 L 296 152 L 352 152 L 352 146", V, 1.5)
g += t(281, 170, "kleine", "c", "end") + t(281, 186, "learning rate", "c", "end")
g += t(296, 170, "grotere", "c") + t(296, 186, "learning rate", "c")
g += t(
    200, 216, "de frozen blokken trainen niet; de laatste trainen mee", "c", "middle"
)
PICTURES["5.11"] = g


def l6_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = BG,
    stroke: str = P,
    sw: float = 1.5,
) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def l6_bell(cx: float, base: float, sigma: float, h: float, span: float = 3) -> str:
    pts = []
    for i in range(41):
        z = -span + 2 * span * i / 40
        pts.append(f"{cx + z * sigma:.1f} {base - h * 2.718281828 ** (-z * z / 2):.1f}")
    return "M " + " L ".join(pts)


# 6.1 split in time with train-only statistics, a window inside each split, seasonal naive
s = 18
g = (
    row(30, 42, 14, s, {i: PT for i in range(5)})
    + t(75, 34, "train", "l p", "middle")
    + t(156, 34, "valid", "c", "middle")
    + t(237, 34, "test", "c", "middle")
)
g += line("M 30 66 L 30 70 L 120 70 L 120 66", V, 1.5) + t(
    75, 86, "μ, σ uit train", "c v", "middle"
)
g += row(30, 104, 14, s, {0: PT, 1: PT, 2: PT, 3: PT, 4: VT, 8: VT, 13: VT})
for x0 in (30 + 2 * s, 30 + 6 * s, 30 + 11 * s):
    g += f'<rect x="{x0 - 2}" y="102" width="{3 * s + 4}" height="{s + 4}" fill="none" stroke="{V}" stroke-width="2"/>'
g += line("M 120 36 L 120 128 M 192 36 L 192 128", V, 2.5)
g += t(296, 56, "1 split", "l") + t(296, 72, "in de tijd", "c")
g += t(296, 118, "2 window", "l") + t(296, 134, "per split", "c")
g += line("M 30 176 q 15 -28 30 0 t 30 0 t 30 0 t 30 0 t 30 0 t 30 0", P)
g += line("M 210 176 q 15 -28 30 0 t 30 0", V, 2, "5 3")
g += path("M 166 156 Q 210 136 252 156", "v")
g += t(296, 180, "3 baseline", "l")
g += t(150, 206, "seasonal naive: herhaal de vorige dag", "c", "middle")
PICTURES["6.1"] = g

# 6.2 point forecast against a fan that crosses a threshold
hist = "q 10 -20 20 0 t 20 0 t 20 0 t 20 0"
g = t(105, 34, "puntvoorspelling", "l", "middle") + t(
    295, 34, "verdeling", "l v", "middle"
)
for x0 in (30, 220):
    g += line(f"M {x0} 70 L {x0 + 150} 70", MUT, 1, "4 3") + t(x0, 62, "grens", "n")
    g += line(f"M {x0} 120 {hist}", P)
g += line("M 110 120 L 180 112", V, 2.5)
g += f'<path d="M 300 120 L 370 50 L 370 158 Z" fill="{VT}" stroke="none"/>'
g += f'<path d="M 350 70 L 370 50 L 370 70 Z" fill="{V}" stroke="none"/>'
g += line("M 300 120 L 370 110", V, 2.5)
g += line("M 200 26 L 200 182", RULE, 1)
g += t(105, 182, "zegt niets over de grens", "c", "middle") + t(
    295, 182, "kans boven de grens: 8 %", "c v", "middle"
)
g += t(200, 210, "een vraag over een grens vraagt om een verdeling", "c", "middle")
PICTURES["6.2"] = g

# 6.3 stacked uncertainty against data: the epistemic layer shrinks, the aleatoric floor stays
g = line("M 50 30 L 50 160 L 370 160", MUT, 1) + t(56, 28, "onzekerheid", "c")
g += f'<path d="M 60 110 L 360 110 L 360 160 L 60 160 Z" fill="{PT}" stroke="none"/>'
g += f'<path d="M 60 40 C 140 90, 220 106, 360 110 L 60 110 Z" fill="{VT}" stroke="none"/>'
g += line("M 60 40 C 140 90, 220 106, 360 110", V, 2) + line("M 60 110 L 360 110", P, 2)
g += t(66, 100, "epistemisch", "l v")
g += t(210, 140, "aleatorisch: de wereld varieert", "l p", "middle")
g += t(210, 178, "meer data →", "c", "middle")
g += t(
    200, 208, "meer data verkleint alleen de epistemische onzekerheid", "c", "middle"
)
PICTURES["6.3"] = g

# 6.4 two forecasts with the same middle: equal MAE, different CRPS
g = line("M 130 34 L 130 170", RULE, 1, "4 3") + t(130, 28, "midden", "n", "middle")
for base, sig, h, lab, crps in (
    (80, 10, 44, "scherp", "0.30"),
    (160, 30, 14, "breed", "0.42"),
):
    g += f'<path d="{l6_bell(130, base, sig, h)} Z" fill="{PT}" stroke="{P}" stroke-width="1.5"/>'
    g += line(f"M 30 {base} L 230 {base}", MUT, 1)
    g += line(f"M 140 {base - 7} L 140 {base + 7}", INK, 2) + t(
        144, base + 18, "waarheid", "n"
    )
    g += t(30, base - 22, lab, "c")
    g += t(262, base - 18, "MAE  0.5", "m") + t(262, base, f"CRPS {crps}", "m v")
g += t(200, 208, "zelfde midden, zelfde MAE; de CRPS verschilt", "c", "middle")
PICTURES["6.4"] = g

# 6.5 a Gaussian head forces a bell on skewed data, a quantile head reads the quantiles
bars = [6, 22, 34, 30, 22, 15, 10, 7, 4, 2]
g = t(20, 46, "Gaussian head", "l v") + t(20, 66, "(B, 2)  μ, σ", "m")
g += t(20, 84, "loss: NLL", "m") + t(20, 102, "neemt een klokvorm aan", "c")
g += t(20, 140, "quantile head", "l v") + t(20, 160, "(B, 3)  q10 q50 q90", "m")
g += t(20, 178, "loss: pinball", "m") + t(20, 196, "neemt geen vorm aan", "c")
g += line("M 20 118 L 380 118", RULE, 1)
for base in (104, 196):
    g += "".join(
        l6_rect(210 + i * 16, base - b * 1.6, 16, b * 1.6, PT, P, 1)
        for i, b in enumerate(bars)
    )
g += line(l6_bell(271, 104, 32, 48, 2.6), V, 2.5)
for x, q in ((233, "q10"), (266, "q50"), (319, "q90")):
    g += line(f"M {x} 196 L {x} 140", V, 2.5) + t(x, 134, q, "n v", "middle")
PICTURES["6.5"] = g

# 6.6 asked against reached coverage at every level, and one level as an example
g = line("M 44 36 L 44 166 L 174 166", MUT, 1) + line(
    "M 44 166 L 174 36", MUT, 1, "4 3"
)
g += t(44, 30, "gehaald", "c") + t(174, 30, "ideaal", "n", "end")
g += line("M 44 166 Q 120 150 161 88", V, 2)
for a, b in ((0.3, 0.115), (0.5, 0.2), (0.7, 0.33), (0.9, 0.6)):
    x, y = 44 + a * 130, 166 - b * 130
    g += line(f"M {x} 166 L {x} {y}", RULE, 1, "3 3") + dot(x, y, 4, VT, V)
    g += t(x, 180, f"{round(a * 100)}", "n", "middle")
g += line("M 44 88 L 161 88", RULE, 1, "3 3") + t(40, 92, "60", "n", "end")
g += t(109, 196, "gevraagd (%)", "c", "middle")
g += line("M 205 26 L 205 182", RULE, 1)
g += t(300, 40, "voorbeeld: 90 %", "l", "middle")
cs = [96, 104, 92, 100, 108, 98, 94, 102, 100, 96]
for i, c in enumerate(cs):
    x = 233 + i * 15
    g += line(
        f"M {x} {c - 10} L {x} {c + 10} M {x - 4} {c - 10} L {x + 4} {c - 10} M {x - 4} {c + 10} L {x + 4} {c + 10}",
        P,
        1.5,
    )
    if i in (1, 4, 6, 8):
        g += dot(x, c + (18 if i % 4 == 0 else -18), 4, VT, V)
    else:
        g += dot(x, c + (4 if i % 2 else -4), 3, PT, P)
g += t(300, 150, "10 intervallen van 90 %", "c", "middle")
g += t(300, 168, "6 bevatten de waarheid", "c v", "middle")
g += t(
    200, 218, "onder de diagonaal: het model belooft meer dan het haalt", "c", "middle"
)
PICTURES["6.6"] = g

# 6.7 split conformal: a quantile of held-out scores sets a threshold, the set size varies
scores = [
    0.02,
    0.05,
    0.08,
    0.1,
    0.13,
    0.16,
    0.19,
    0.23,
    0.27,
    0.31,
    0.37,
    0.44,
    0.52,
    0.6,
    0.68,
    0.76,
    0.83,
    0.88,
    0.95,
    0.98,
]
g = t(20, 64, "kalibratieset", "l p") + t(20, 82, "apart gehouden", "c")
g += line("M 140 80 L 360 80", MUT, 1)
g += "".join(dot(140 + sc * 220, 58 if i % 2 else 68, 4) for i, sc in enumerate(scores))
g += line("M 342 44 L 342 84", V, 2.5) + t(342, 38, "q̂", "l v", "middle")
g += t(334, 38, "bv. 90 % eronder", "c v", "end")
g += t(250, 96, "score: 1 − p(juiste klasse)", "n", "middle")
g += t(140, 118, "set = klassen met score onder q̂", "n")
for y, lab, members, size in (
    (124, "duidelijk", (3,), "1 klasse"),
    (152, "twijfelachtig", (1, 2, 3, 5, 7), "5 klassen"),
):
    g += t(20, y + 12, lab, "l") + row(140, y, 10, 16, {k: VT for k in members})
    g += t(310, y + 12, size, "m v")
g += t(
    200, 200, "haalt de gekozen dekking, zolang test lijkt op kalibratie", "c", "middle"
)
PICTURES["6.7"] = g

# 6.8 expected cost against threshold: the minimum lies far from 0.5
g = line("M 50 30 L 50 150 L 350 150", MUT, 1) + t(54, 28, "verwachte kosten", "c")
g += t(370, 28, "gemist = 5 × vals alarm", "n", "end")
g += line("M 56 108 C 70 128, 86 136, 101 136 C 146 136, 250 80, 344 46", P, 2)
g += line("M 200 105 L 200 150", MUT, 1, "4 3") + dot(200, 105, 5, BG, MUT)
g += line("M 101 136 L 101 150", V, 1.5) + dot(101, 136, 5, VT, V)
g += t(200, 164, "0.5", "n", "middle") + t(200, 182, "standaard", "c", "middle")
g += t(101, 164, "0.17", "n v", "middle") + t(101, 182, "beste", "l v", "middle")
g += t(350, 164, "drempel →", "c", "end")
g += t(200, 210, "lager dan 0.5: meer recall, minder precision", "c", "middle")
PICTURES["6.8"] = g

# 6.9 two thresholds make three outcomes: no, refer, yes
ps = [0.05, 0.12, 0.2, 0.3, 0.45, 0.5, 0.58, 0.8, 0.9, 0.95]
g = t(30, 60, "0", "n", "middle") + t(370, 60, "1", "n", "middle")
g += t(200, 60, "p(positief)", "n", "middle")
g += (
    l6_rect(30, 90, 120, 20, PT, P)
    + l6_rect(150, 90, 100, 20, VT, V)
    + l6_rect(250, 90, 120, 20, PT, P)
)
g += line("M 150 84 L 150 116 M 250 84 L 250 116", V, 2.5)
g += "".join(
    dot(30 + 340 * p, 78, 4, VT if 0.36 < p < 0.64 else PT, V if 0.36 < p < 0.64 else P)
    for p in ps
)
g += (
    arrow(90, 114, 82, 136) + arrow(200, 114, 200, 136, "v") + arrow(310, 114, 318, 136)
)
g += box(42, 140, 80, 32, "nee", "p") + box(140, 140, 120, 32, "doorverwijzen", "v", VT)
g += box(278, 140, 80, 32, "ja", "p")
g += t(200, 206, "tussen de twee drempels: doorverwijzen", "c", "middle")
PICTURES["6.9"] = g

# 6.10 a search over trunk and head, every trial scored in CRPS, the naive model as a line
g = t(100, 44, "de search kiest", "c", "middle")
g += box(20, 60, 70, 30, "trunk", "p", PT) + arrow(92, 75, 108, 75)
g += box(110, 60, 70, 30, "head", "v", VT)
g += t(55, 110, "soort, grootte", "n", "middle")
g += t(145, 110, "Gauss of", "n v", "middle") + t(145, 126, "quantile", "n v", "middle")
g += arrow(190, 75, 216, 75)
g += t(300, 44, "CRPS per trial", "c", "middle")
for i, w in enumerate((96, 78, 66, 52, 40)):
    best = i == 4
    g += l6_rect(232, 58 + i * 22, w, 14, VT if best else PT, V if best else P)
g += t(224, 157, "laagste", "n v", "end")
g += line("M 316 52 L 316 176", MUT, 1, "4 3") + t(316, 192, "naïef", "n", "middle")
PICTURES["6.10"] = g

# 6.11 calibrate on a set held apart, measure coverage on test, before and after on one plot
s = 18
g = row(30, 44, 14, s, {i: PT for i in range(5)})
g += line("M 120 38 L 120 68 M 192 38 L 192 68", MUT, 1.5)
g += path("M 160 40 Q 196 14 233 40", "v")
g += t(75, 80, "train", "c p", "middle") + t(156, 80, "valid", "c p", "middle")
g += t(237, 80, "test", "c p", "middle")
g += t(150, 98, "kalibreren", "c v", "middle") + t(212, 98, "dekking meten", "c v")
g += line("M 60 116 L 60 200 L 200 200", MUT, 1) + line(
    "M 60 200 L 200 116", MUT, 1, "4 3"
)
g += t(60, 110, "gehaald", "n") + t(130, 214, "gevraagd", "n", "middle")
for n, before, after in (
    (0.6, 0.55, 0.6),
    (0.7, 0.63, 0.71),
    (0.8, 0.71, 0.79),
    (0.9, 0.8, 0.9),
):
    x = 60 + (n - 0.5) / 0.5 * 140
    g += dot(x, 200 - (before - 0.5) / 0.5 * 84, 4)
    g += dot(x, 200 - (after - 0.5) / 0.5 * 84, 4, VT, V)
g += dot(228, 140, 4) + t(240, 145, "voor kalibreren", "c")
g += dot(228, 164, 4, VT, V) + t(240, 169, "na kalibreren", "c v")
g += t(222, 196, "diagonaal: dekking gehaald", "n")
PICTURES["6.11"] = g

# 6.12 a cost matrix with refer as third action sets two thresholds on p
cols = ("alarm", "verwijs", "niets")
costs = (("ziek", ("0", "2", "10")), ("gezond", ("5", "2", "0")))
g = "".join(t(106 + j * 52, 36, c, "c", "middle") for j, c in enumerate(cols))
for i, (lab, vals) in enumerate(costs):
    y = 44 + i * 28
    g += t(20, y + 19, lab, "l")
    for j, v in enumerate(vals):
        bad = (i, j) in ((0, 2), (1, 0))
        g += l6_rect(
            80 + j * 52,
            y,
            52,
            28,
            VT if bad else BG,
            V if bad else RULE,
            1.5 if bad else 1,
        )
        g += t(106 + j * 52, y + 19, v, "m v" if bad else "m", "middle")
g += t(246, 63, "gemiste patiënt: 10", "c v") + t(246, 91, "vals alarm: 5", "c v")
g += arrow(158, 104, 158, 124)
g += (
    l6_rect(40, 134, 64, 18, PT, P)
    + l6_rect(104, 134, 128, 18, VT, V)
    + l6_rect(232, 134, 128, 18, PT, P)
)
g += line("M 104 128 L 104 158 M 232 128 L 232 158", V, 2.5)
g += t(40, 128, "0", "n", "middle") + t(360, 128, "1", "n", "middle")
g += t(104, 122, "0.2", "n v", "middle") + t(232, 122, "0.6", "n v", "middle")
g += t(300, 128, "p(ziek)", "n", "middle")
g += t(72, 172, "niets", "c", "middle") + t(168, 172, "verwijs", "c v", "middle")
g += t(296, 172, "alarm", "c", "middle")
g += t(200, 204, "de drempels volgen uit de kosten", "c", "middle")
PICTURES["6.12"] = g


def l7_rect(
    x: float, y: float, w: float, h: float, fill: str, stroke: str, sw: float = 1.5
) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


# 7.1 instruction and examples feed a frozen generalist; training is crossed out
g = (
    box(20, 64, 100, 28, "instructie", "v", VT)
    + box(20, 104, 100, 28, "voorbeelden", "v", VT)
    + path("M 122 78 L 156 96", "v")
    + path("M 122 118 L 156 104", "v")
    + box(160, 72, 120, 56, "generalist", "p", PT)
    + t(220, 146, "parameters bevroren", "m", "middle")
    + arrow(282, 100, 312, 100)
    + t(318, 104, "antwoord", "l")
)
g += (
    t(220, 34, "training", "c", "middle")
    + arrow(220, 40, 220, 68, "g", 1.5, "4 3")
    + line("M 212 46 L 228 62 M 228 46 L 212 62", MUT, 2.5)
)
g += t(200, 205, "je verandert wat je meegeeft, niet de parameters", "c", "middle")
PICTURES["7.1"] = g

# 7.2 head and generalist as two points on a score-by-cost plane
g = line("M 60 30 L 60 170 L 376 170", MUT, 1) + t(20, 40, "score", "c")
g += t(376, 160, "kosten", "c", "end")
g += line("M 60 110 L 90 110 M 95 115 L 95 170", RULE, 1, "4 3") + line(
    "M 60 70 L 315 70 M 320 75 L 320 170", RULE, 1, "4 3"
)
g += dot(95, 110, 6) + t(95, 96, "head", "l p", "middle")
g += dot(320, 70, 6, VT, V) + t(320, 56, "generalist", "l v", "middle")
g += t(95, 188, "bijna gratis", "m", "middle") + t(
    320, 188, "duur per item", "m", "middle"
)
g += t(200, 212, "twee assen: score en kosten per item", "c", "middle")
PICTURES["7.2"] = g

# 7.3 three outputs and what each is compared with: the label, a count of unreadable ones, own labels
g = ""
rows73 = [
    (30, "uitvoer", "m", "tegen het label", "accuracy"),
    (90, "?#!%", "m", "telt als fout", "% onleesbaar"),
    (150, "judge", "m", "tegen jouw labels", "judge-accuracy"),
]
for y, left, cls, mid, right in rows73:
    g += (
        box(14, y, 80, 28, left, "p", PT, cls)
        + arrow(96, y + 14, 118, y + 14)
        + box(122, y, 140, 28, mid, "v", VT)
        + arrow(264, y + 14, 286, y + 14)
        + t(292, y + 19, right, "c")
    )
PICTURES["7.3"] = g

# 7.4 recall per class against a threshold sends each class to head or generalist
g = ""
classes74 = [
    ("strafrecht", 0.92),
    ("economie", 0.86),
    ("burgerrechten", 0.78),
    ("vakbonden", 0.58),
    ("privacy", 0.40),
    ("belasting", 0.24),
]
thr = 110 + 0.7 * 170
for i, (name, rec) in enumerate(classes74):
    y = 28 + i * 26
    ok = rec >= 0.7
    g += (
        t(14, y + 14, name, "c")
        + l7_rect(110, y, rec * 170, 18, PT if ok else VT, P if ok else V)
        + t(292, y + 14, "head" if ok else "generalist", "l p" if ok else "l v")
    )
g += line(f"M {thr} 22 L {thr} 182", V, 2, "5 4")
g += t(110, 196, "recall", "c") + t(thr, 196, "drempel", "m v", "middle")
g += t(200, 216, "klassen onder de drempel zijn voor de generalist", "c", "middle")
PICTURES["7.4"] = g

# 7.5 cascade: head, router with a threshold knob, easy cases stay, hard ones go on
g = (
    box(14, 86, 54, 28, "item", "g")
    + arrow(70, 100, 94, 100)
    + box(98, 84, 64, 32, "head", "p", PT)
    + t(130, 136, "goedkoop", "m", "middle")
    + arrow(164, 100, 188, 100)
    + box(192, 82, 76, 36, "router", "v", VT)
)
g += (
    path("M 268 92 L 300 60")
    + box(302, 40, 82, 30, "antwoord", "g")
    + t(343, 32, "makkelijk", "c", "middle")
)
g += (
    path("M 268 108 L 300 140")
    + box(302, 130, 82, 30, "generalist", "p", PT)
    + t(343, 178, "moeilijk", "c", "middle")
)
g += (
    line("M 230 120 L 230 144", MUT, 1, "3 3")
    + line("M 200 150 L 260 150", MUT, 2)
    + f'<circle cx="242" cy="150" r="6" fill="{VT}" stroke="{V}" stroke-width="2"/>'
    + t(230, 174, "drempel", "l v", "middle")
)
g += t(200, 210, "de drempel bepaalt hoeveel naar de generalist gaat", "c", "middle")
PICTURES["7.5"] = g

# 7.6 nearest labelled neighbours in the cache go to the generalist or straight to recall@k
g = t(20, 34, "cache uit les 1", "l p")
for x, y in ((50, 62), (78, 52), (82, 86), (108, 68), (60, 92)):
    g += dot(x, y)
for x, y in ((40, 150), (65, 140), (70, 172), (95, 158), (50, 178)):
    g += f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="{BG}" stroke="{P}" stroke-width="1.5"/>'
for x, y in ((82, 86), (108, 68), (60, 92)):
    g += (
        line(f"M 100 98 L {x} {y}", V, 1.5)
        + f'<circle cx="{x}" cy="{y}" r="9" fill="none" stroke="{V}" stroke-width="2"/>'
    )
g += dot(100, 98, 7, VT, V) + t(100, 124, "nieuw", "l v", "middle")
g += (
    arrow(128, 92, 232, 69, "v", 2)
    + t(178, 66, "retrieval", "l v", "middle")
    + box(236, 50, 120, 36, "generalist", "p", PT)
    + t(296, 104, "duur per aanroep", "m", "middle")
)
g += (
    arrow(128, 110, 232, 150)
    + box(236, 134, 120, 36, "recall@k", "v", VT)
    + t(296, 188, "zonder aanroep", "m", "middle")
)
g += t(200, 212, "retrieval meet je zonder de generalist aan te roepen", "c", "middle")
PICTURES["7.6"] = g

# 7.7 score against cost: the router curve above random forwarding, at the budget
g = line("M 50 26 L 50 176 L 376 176", MUT, 1) + t(56, 34, "score", "c")
g += t(376, 194, "kosten", "c", "end")
g += line("M 60 140 L 360 60", MUT, 1.5, "5 4") + t(
    228, 112, "willekeurig doorsturen", "c"
)
g += line("M 60 140 C 120 70, 200 62, 360 60", V, 2.5) + t(
    205, 52, "router", "l v", "middle"
)
g += dot(60, 140, 5, BG, P) + t(62, 160, "alleen head", "m")
g += dot(360, 60, 5, BG, P) + t(376, 40, "alleen generalist", "m", "end")
g += line("M 150 176 L 150 116", RULE, 1, "4 3") + line("M 150 116 L 150 84", V, 3)
g += dot(150, 81, 5, VT, V) + t(150, 194, "budget → drempel", "m v", "middle")
g += t(200, 214, "het verschil: welke documenten de router doorstuurt", "c", "middle")
PICTURES["7.7"] = g

# 7.8 score per number of retrieved neighbours, k = 0 being zero-shot
g = line("M 50 30 L 50 170 L 376 170", MUT, 1) + t(56, 34, "score", "c")
pts79 = [(0, 80, 130), (1, 140, 104), (3, 200, 88), (5, 260, 82), (10, 320, 80)]
for k, x, y in pts79:
    col, fill = (P, PT) if k == 0 else (V, VT)
    g += interval(x, y, 10, col, fill) + t(x, 188, str(k), "m", "middle")
g += t(80, 112, "zero-shot", "l p", "middle")
g += line("M 90 130 L 370 130", RULE, 1, "4 3") + arrow(360, 128, 360, 84, "v", 2)
g += t(354, 112, "winst", "l v", "end")
g += t(200, 210, "aantal meegegeven buren (k)", "c", "middle")
PICTURES["7.8"] = g

# 7.9 published class runs of three kinds flow into one run that names its sources
g = l7_rect(14, 22, 372, 70, BG, RULE, 1) + t(24, 40, "klas-runs op SCOTUS", "c")
for x, lab in ((24, "head"), (150, "generalist"), (276, "retrieval")):
    g += box(x, 50, 100, 32, lab, "p", PT)
g += (
    path("M 74 84 L 150 132", "v", 2)
    + path("M 200 84 L 200 132", "v", 2)
    + path("M 326 84 L 250 132", "v", 2)
)
g += box(110, 136, 180, 32, "jouw cascade", "v", VT) + t(
    200, 186, "builds_on: 3 bronnen", "m", "middle"
)
g += t(200, 212, "één ontwerp uit drie soorten runs van de klas", "c", "middle")
PICTURES["7.9"] = g


def page_of(code: str) -> Path:
    return ROOT / f"pages/leerdoelen/les{code.split('.')[0]}.html"


def place(code: str) -> None:
    """Replaces the SVG in the card of `code` with its drawing."""
    if code not in PICTURES:
        raise SystemExit(f"no drawing for {code}: add it to PICTURES")
    page = page_of(code)
    text = page.read_text(encoding="utf-8")
    card = re.compile(
        rf'(<article class="goal" id="g{code.replace(".", "-")}">.*?'
        r'<svg viewBox="0 0 400 230"[^>]*>).*?(</svg>)',
        re.DOTALL,
    )
    new, n = card.subn(
        lambda m: m.group(1) + PICTURES[code] + m.group(2), text, count=1
    )
    if n == 0:
        raise SystemExit(f"{page.name} has no card for {code}: add its card first")
    page.write_text(new, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw the picture of a learning goal into its card."
    )
    parser.add_argument("goals", nargs="*", help="goal codes, such as 4.7")
    parser.add_argument("--lesson", type=int, help="every goal of this lesson")
    args = parser.parse_args()
    codes = list(args.goals)
    if args.lesson is not None:
        codes += [c for c in PICTURES if c.split(".")[0] == str(args.lesson)]
    if not codes:
        parser.error("name a goal or a lesson")
    for code in codes:
        place(code)
        print(f"{page_of(code).relative_to(ROOT)}#g{code.replace('.', '-')}")


if __name__ == "__main__":
    main()

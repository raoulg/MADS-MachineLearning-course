"""Builds pages/presentaties/les4.html.

The frame (styles, navigation) is the one of the lesson 2 and 3 decks. Numbers on the
slides are the ones notebooks 4.1 to 4.3 measured or stored.
"""

import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
PRES = ROOT / "pages"
DECKS = PRES / "presentaties"
RESULTS = ROOT / "notebooks" / "4_language" / "results"

P, PT, V, VT, MUT, INK, RULE, BG = (
    "#1d5a73",
    "#c9dde4",
    "#c43a14",
    "#f3cdbf",
    "#5a544d",
    "#111111",
    "#cfc7bb",
    "#f4f1ec",
)
GREY, GREYT, PAD = "#8a837a", "#e4ded5", "#ebe6de"
SANS = "Outfit,Arial,sans-serif"
MONO = "'JetBrains Mono',monospace"
OK = ["#E69F00", "#0072B2", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]  # Okabe-Ito


# ---------------------------------------------------------------- svg helpers
def txt(x, y, s, size=28, fill=MUT, anchor="start", weight=400, mono=False):
    fam = MONO if mono else SANS
    return (
        f'<text x="{x:.0f}" y="{y:.0f}" font-family="{fam}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
    )


def line(x1, y1, x2, y2, c=MUT, w=2.5, dash="", marker="", op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#m{marker})"' if marker else ""
    o = f' stroke-opacity="{op:.2f}"' if op < 1 else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" '
        f'stroke-width="{w}"{d}{m}{o}/>'
    )


def rect(x, y, w, h, fill, stroke="none", sw=2.5, rx=0, dash="", op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{op:.2f}"' if op < 1 else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def circ(x, y, r, fill, stroke="none", sw=3):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def poly(pts, c, w=4, dash="", fill="none", op=1.0, marker=""):
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' opacity="{op}"' if op < 1 else ""
    m = f' marker-end="url(#m{marker})"' if marker else ""
    return f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"{da}{o}{m}/>'


def arc(x1, x2, y, h, c, w=3, op=1.0, marker=""):
    """A bow from (x1, y) to (x2, y), its top h above the line (below when h < 0)."""
    mx = (x1 + x2) / 2
    o = f' stroke-opacity="{op:.2f}"' if op < 1 else ""
    m = f' marker-end="url(#m{marker})"' if marker else ""
    return f'<path d="M {x1:.1f} {y:.1f} Q {mx:.1f} {y - 2 * h:.1f} {x2:.1f} {y:.1f}" fill="none" stroke="{c}" stroke-width="{w}"{o}{m}/>'


def build(s):
    return f"<g data-build-in>{s}</g>"


def fo(x, y, w, h, html, size=34, color=INK, align="center"):
    """HTML inside an SVG, so KaTeX can typeset a formula there."""
    return (
        f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}">'
        f'<div xmlns="http://www.w3.org/1999/xhtml" style="font-family:{SANS}; font-size:{size}px; '
        f'color:{color}; text-align:{align}; line-height:1.2">{html}</div></foreignObject>'
    )


def vec(x, y, col, op=1.0, n=5, cw=34, ch=46, dash=False):
    """A vector as a row of cells, centred on y."""
    d = ' stroke-dasharray="6 5"' if dash else ""
    return "".join(
        f'<rect x="{x + i * cw:.0f}" y="{y - ch / 2:.0f}" width="{cw - 4}" height="{ch}" '
        f'fill="{col}" fill-opacity="{op:.2f}" stroke="{GREY if dash else col}" stroke-width="2"{d}/>'
        for i in range(n)
    )


def opbox(x, y, label, w=150, h=60, size=26):
    return rect(x, y - h / 2, w, h, BG, V, 3) + txt(
        x + w / 2, y + size * 0.36, label, size, V, "middle", 600
    )


def tok(x, y, s, w, fill=PT, stroke=P, color=INK, size=26, h=52, mono=False):
    """A token as a labelled box, its top-left at (x, y)."""
    return rect(x, y, w, h, fill, stroke, 2) + txt(
        x + w / 2, y + h / 2 + size * 0.36, s, size, color, "middle", mono=mono
    )


def mixc(a, b, t):
    pa = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    pb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(
        f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb, strict=True)
    )


MARKERS = "".join(
    f'<marker id="m{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
    f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>'
    for k, c in (("ink", INK), ("v", V), ("p", P), ("g", MUT), ("ok", OK[2]))
)

# ---------------------------------------------------------------- slide frames
PART = {
    1: ("01 — why attention", "notebook 4.2"),
    2: ("02 — from text to tokens", "notebook 4.1"),
    3: ("03 — attention", "notebook 4.2"),
    4: ("04 — long documents", "notebook 4.3"),
    5: ("05 — retrieve and rerank", "notebook 4.4"),
    6: ("06 — two streams", "notebook 4.5"),
    7: ("06 — your design", "exercise 4.6"),
}
DATA = json.loads((HERE / "lesson4_data.json").read_text(encoding="utf-8"))


def kick(part, goals):
    name, nb = PART[part]
    links = "".join(
        f'<a href="../leerdoelen/les{les}.html#g{les}-{num}">{g}</a>'
        for g in goals
        for les, num in [g.split(".")]
    )
    goal = f"<p>goal {links}</p>" if goals else ""
    return f'<div class="kick"><p>■ {name}</p>{goal}<p>{nb}</p></div>'


def slide(sid, part, goals, title, picture, sentence="", credit="", h=560):
    c = f'\n    <p class="credit">{credit}</p>' if credit else ""
    s = (
        f'\n    <p class="s" style="max-width:1600px">{sentence}</p>'
        if sentence
        else ""
    )
    if picture.startswith(("<svg", "<div", "<img")):
        pic = picture
    else:
        label = re.sub(r"<[^>]+>", "", title)
        pic = (
            f'<svg viewBox="0 0 1720 {h}" style="width:1720px; height:{h}px; flex-shrink:0" '
            f'role="img" aria-label="{label}">{picture}</svg>'
        )
    return f'''<section id="{sid}" class="paper std">
  <img class="strip" src="../img/lesson1/band_strip_paper.png" alt="pttrn logo in a Rule 30 strip">
  {kick(part, goals)}
  <div class="body" style="gap:20px">
    <h2 class="t">{title}</h2>
    {pic}{s}{c}
  </div>
  <p class="pn n"></p>
</section>

'''


def divider(sid, part, crumb, claim, cards):
    _, nb = PART[part]
    cs = "".join(
        f'<div class="card"><p class="ck">{i} · {k}</p><p class="s">{s}</p></div>'
        for i, (k, s) in enumerate(cards, 1)
    )
    label = f"part 0{part}"
    return f'''<section id="{sid}" class="ink std" data-crumb="{crumb}">
  <img class="strip" src="../img/lesson1/band_strip_ink.png" alt="pttrn logo in a Rule 30 strip">
  <div class="kick"><p>▲ {label}</p><p>{nb}</p></div>
  <div style="display:flex; flex-direction:column; gap:64px; justify-content:center; flex:1">
    <h2 class="claim">{claim}</h2>
    <div class="cards" style="grid-template-columns:repeat({len(cards)},1fr)">{cs}</div>
  </div>
  <p class="pn n"></p>
</section>

'''


# ---------------------------------------------------------------- part 2
def space(x, y, sym, ex, name, sub, w=230, h=140, edge=P):
    """A space of the chain: a box with its symbol and an example, its name under it."""
    g = rect(x, y, w, h, "#ffffff", edge, 2.5)
    g += fo(x, y + 12, w, 64, sym, 44)
    for i, s in enumerate(ex):
        g += txt(
            x + w / 2,
            y + 96 + 28 * i + (14 if len(ex) == 1 else 0),
            s,
            21,
            P,
            "middle",
            mono=True,
        )
    g += txt(x + w / 2, y + h + 34, name, 25, INK, "middle", 500)
    if sub:
        g += txt(x + w / 2, y + h + 62, sub, 22, MUT, "middle")
    return g


def chain():
    """Text to the next token as functions, in the form of lesson 1's slide 39: the model's
    path from X and the tokenizer's path from y end in the same token id."""
    X, R, W, H = (150, 590, 1030, 1470), (0, 262, 524), 230, 140
    cy = R[0] + H / 2
    vx = X[3] + W / 2

    def harrow(x1, x2, y, f, d1, d2, back=False):
        mx = (x1 + x2) / 2
        a, b = (x2 - 14, x1 + 14) if back else (x1 + 12, x2 - 14)
        return (
            line(a, y, b, y, MUT, 3, marker="g")
            + fo(mx - 100, y - 70, 200, 56, f, 42)
            + txt(mx, y + 38, d1, 22, MUT, "middle")
            + (txt(mx, y + 64, d2, 22, MUT, "middle") if d2 else "")
        )

    def varrow(y1, y2, f, d1, d2):
        my = (y1 + y2) / 2
        return (
            line(vx, y1, vx, y2 - 14, MUT, 3, marker="g")
            + fo(vx + 16, my - 30, 100, 56, f, 42, align="left")
            + txt(vx - 22, my - 4, d1, 22, MUT, "end")
            + txt(vx - 22, my + 22, d2, 22, MUT, "end")
        )

    g0 = space(
        X[0],
        R[0],
        r"\(\Sigma^*\)",
        ["“We granted", "certiorari”"],
        "X: the start of a text",
        "strings over the alphabet Σ",
    )
    g1 = harrow(X[0] + W, X[1], cy, r"\(f\)", "tokenizer:", "cut into tokens") + space(
        X[1],
        R[0],
        r"\(V^L\)",
        ["we granted ce", "##rti ##ora ##ri"],
        "L tokens of the vocabulary V",
        "L ≤ 512, the context window",
    )
    g2 = harrow(X[1] + W, X[2], cy, r"\(g\)", "look up each", "token’s number") + space(
        X[2],
        R[0],
        r"\(\mathbb{N}^L\)",
        ["2057 4379 8292", "28228 6525 3089"],
        "token ids",
        "a row number, no meaning",
    )
    g3 = harrow(
        X[2] + W, X[3], cy, r"\(h_0\)", "embedding table:", "take that row"
    ) + space(
        X[3],
        R[0],
        r"\(\mathbb{R}^{L\times d}\)",
        ["(6, 1024)"],
        "one vector per token",
        "",
    )
    g4 = varrow(
        R[0] + H + 50, R[1], r"\(h_1\)", "the model:", "attention blocks"
    ) + space(
        X[3],
        R[1],
        r"\(\mathbb{R}^d\)",
        ["(1024,)"],
        "one vector",
        "",
    )
    g5 = varrow(
        R[1] + H + 50, R[2], r"\(h_2\)", "head: the token", "with top score"
    ) + space(
        X[3],
        R[2],
        r"\(\mathbb{N}\)",
        ["2138"],
        "a token id",
        "",
        edge=V,
    )
    rx = X[0] + W / 2
    g6 = (
        line(rx, R[0] + H + 76, rx, R[2] - 14, V, 3, marker="v")
        + fo(
            rx + 16,
            (R[0] + H + 76 + R[2]) / 2 - 30,
            120,
            56,
            rf'<span style="color:{V}">\(\mathrm{{id}}_y\)</span>',
            42,
            align="left",
        )
        + space(X[0], R[2], r"\(\Sigma^*\)", ["“because”"], "y: the next token", "")
    )
    g7 = harrow(
        X[0] + W, X[3], R[2] + H / 2, r"\(g \circ f\)", "the same tokenizer", ""
    ) + fo(
        420,
        330,
        1000,
        70,
        rf"\(g \circ f \circ {{\color{{{V}}}\mathrm{{id}}_y}} \; = \; h_2 \circ h_1 \circ h_0 \circ g \circ f\)",
        42,
    )
    pic = g0 + "".join(build(s) for s in (g1, g2, g3, g4, g5, g6, g7))
    return slide(
        "chain",
        2,
        [],
        'Predicting tokens: <span class="v">a diagram</span>',
        pic,
        "The data are pairs (X, y): the start of a text, and the token that follows it.",
        h=700,
    )


# ---------------------------------------------------------------- taken from the first attempt
def attention_art(n=9, w=600, top=0, bot=300, hot=6, col="#f2643c", cell="#86b9c9"):
    """Every position of a row feeding one position of the row below."""
    cw = w / n
    g = ""
    weights = [0.15, 0.3, 0.1, 0.9, 0.2, 0.1, 0.5, 0.15, 0.6][:n]
    for i in range(n):
        g += line(
            i * cw + cw / 2,
            top + 46,
            hot * cw + cw / 2,
            bot - 4,
            col,
            1.5 + 9 * weights[i],
            op=0.85,
        )
    for i in range(n):
        g += rect(i * cw + 4, top, cw - 8, 46, cell)
        g += rect(i * cw + 4, bot, cw - 8, 46, col if i == hot else "#3a342e")
    return g


def cover():
    art = attention_art()
    return f"""<section id="cover" class="ink" style="display:flex; flex-direction:column; padding:236px 100px 56px">
  <img src="../img/lesson1/band_title_ink.png" alt="pttrn logo in a Rule 30 band" style="position:absolute; left:0; top:0; width:1920px; height:201px; object-fit:contain">
  <svg viewBox="-10 -10 620 370" style="position:absolute; top:300px; right:110px; width:620px; height:370px" aria-hidden="true">{art}</svg>
  <div class="kick"><p style="color:#b8b0a5">MADS-ML</p><p style="color:#b8b0a5">Machine Learning</p></div>
  <div style="flex:1"></div>
  <div style="display:flex; flex-direction:column; gap:32px">
    <div style="width:280px; height:2px; background:#f2643c"></div>
    <h1 style="font-family:Outfit, Arial, sans-serif; font-size:132px; font-weight:500; line-height:0.98; letter-spacing:-4px; color:#f4f1ec">Language<br>and attention</h1>
    <p style="max-width:1000px; font-family:Outfit, Arial, sans-serif; font-size:40px; line-height:1.3; color:#b8b0a5">Attention, tokens and long documents</p>
  </div>
  <div class="foot" style="border-top-color:#2b2621"><p style="color:#b8b0a5">Lesson 4</p><p style="color:#b8b0a5">Hogeschool Utrecht</p></div>
</section>

"""


def glyph(kind):
    cell, red, dark, grey = "#86b9c9", "#f2643c", "#3a342e", "#b8b0a5"
    if kind == 1:
        g = attention_art(n=7, w=250, top=4, bot=84, hot=4)
    elif kind == 2:
        g = ""
        for i, (s, w) in enumerate(
            (("court", 74), ("s", 26), ("ce", 40), ("##rti", 74))
        ):
            x = sum(ww + 8 for _, ww in list(zip(range(i), (74, 26, 40, 74))))
            g += rect(x, 40, w, 46, cell) + txt(
                x + w / 2, 70, s, 20, "#111", "middle", mono=True
            )
    elif kind == 3:
        g = ""
        rnd = random.Random(3)
        for r in range(5):
            row = [rnd.random() ** 2 for _ in range(5)]
            t = sum(row)
            for c in range(5):
                g += rect(
                    60 + c * 26, 2 + r * 26, 24, 24, red, op=0.15 + 0.85 * row[c] / t
                )
    elif kind == 4:
        g = rect(0, 20, 70, 36, cell) + rect(0, 74, 70, 36, cell)
        g += rect(110, 46, 50, 40, dark, red, 2) + line(72, 38, 108, 60, grey, 2)
        g += line(72, 92, 108, 72, grey, 2) + circ(214, 66, 18, red)
    elif kind == 6:
        g = ""
        for i in range(6):
            g += rect(i * 30, 20, 26, 30, cell, op=0.4 + 0.1 * i)
            g += rect(i * 30, 80, 26, 30, red if i in (0, 2, 3) else grey)
        g += line(186, 35, 214, 60, grey, 2) + line(186, 95, 214, 70, grey, 2)
        g += circ(234, 65, 18, red)
    else:
        g = ""
        for i in range(6):
            g += rect(i * 40, 20 + (i % 2) * 6, 52, 30, cell, op=0.85)
        for i in range(6):
            g += rect(14 + i * 40, 82, 26, 26, red if i < 4 else grey)
    return f'<svg viewBox="-5 -5 270 140" style="width:100%; max-width:270px; height:auto" aria-hidden="true">{g}</svg>'


def agenda():
    parts = [
        (1, "Why attention", "a bet on geometry"),
        (2, "From text to tokens", "what fits in a window"),
        (3, "Attention", "the formula, masks, heads, cost"),
        (4, "Long documents", "chunks, padding, one vector"),
        (5, "Retrieve and rerank", "search with vectors, then order the top"),
        (6, "Two streams", "a designed feature, and your design"),
    ]
    cells = "".join(
        f'<div class="top{" first" if n == 1 else ""}" style="gap:18px"><p class="ck2">0{n}</p>'
        f'<div style="background:#141210; padding:14px 20px">{glyph({4: 5, 5: 4}.get(n, n))}</div>'
        f'<p class="s" style="font-size:32px; font-weight:500">{name}</p><p class="m" style="font-size:24px">{q}</p></div>'
        for n, name, q in parts
    )
    return f"""<section id="map" class="paper std" data-crumb="agenda">
  <img class="strip" src="../img/lesson1/band_strip_paper.png" alt="pttrn logo in a Rule 30 strip">
  <div class="kick"><p>Agenda</p><p>six parts</p><p><a href="../leerdoelen/les4.html">all goals</a></p></div>
  <div class="body" style="gap:60px">
    <h2 class="t">The six parts of <span class="v">lesson 4</span></h2>
    <div style="display:grid; grid-template-columns:repeat(6,1fr); gap:24px">{cells}</div>
  </div>
  <p class="pn n"></p>
</section>

"""


def row_cells(x0, y, n, cw, ch, hot=(), fill=PT, stroke=P, hotfill=V):
    g = ""
    for i in range(n):
        f = hotfill if i in hot else fill
        st = V if i in hot else stroke
        g += rect(x0 + i * cw + 3, y, cw - 6, ch, f, st, 2)
    return g


def text_to_vectors():
    toks = ["[CLS]", "we", "granted", "ce", "##rti", "##ora", "##ri", "[SEP]"]
    ids = [101, 2057, 4379, 8292, 28228, 6525, 3089, 102]
    ws = [110, 80, 140, 70, 100, 100, 80, 110]
    gap = 14
    x0 = 220
    xs = [x0 + sum(ws[:i]) + gap * i for i in range(len(ws))]
    g = txt(0, 50, "text", 26, MUT, mono=True)
    g += txt(x0, 50, "“We granted certiorari”", 34, INK, weight=500)
    t = txt(0, 136, "tokens", 26, MUT, mono=True)
    for x, s, w in zip(xs, toks, ws, strict=True):
        special = s.startswith("[")
        t += tok(
            x,
            100,
            s,
            w,
            GREYT if special else PT,
            GREY if special else P,
            size=24,
            mono=True,
        )
    i = txt(0, 236, "token ids", 26, MUT, mono=True)
    for x, n, w in zip(xs, ids, ws, strict=True):
        i += txt(x + w / 2, 236, f"{n}", 26, V, "middle", mono=True)
        i += line(x + w / 2, 160, x + w / 2, 206, MUT, 2, marker="g")
    # the embedding table and the rows it gives
    tx, ty = 1380, 40
    tab = rect(tx, ty, 160, 470, BG, MUT, 2)
    for r in range(0, 470, 12):
        tab += line(tx, ty + r, tx + 160, ty + r, RULE, 1)
    rows = sorted(ids)
    for n in rows:
        yy = ty + 470 * n / 30522
        tab += rect(tx, yy - 3, 160, 7, V)
    tab += txt(tx + 80, ty + 506, "embedding table", 24, INK, "middle", 500)
    tab += txt(tx + 80, ty + 538, "(30522, 1024)", 22, MUT, "middle", mono=True)
    out = ""
    for k in range(8):
        out += rect(220 + k * 0, 300 + k * 26, 900, 20, P, op=0.9)
    out += txt(1140, 400, "(8, 1024)", 30, P, weight=600, mono=True)
    out += txt(1140, 440, "(L, D)", 26, MUT, mono=True)
    out += line(1370, 300, 1135, 330, MUT, 2, marker="g")
    g += build(t) + build(i) + build(tab + out)
    return slide(
        "text-to-vectors",
        2,
        ["4.1"],
        'From text to vectors: tokens, token ids, <span class="v">embedding table</span>',
        g,
        "The id of every token picks one row of the embedding table, so a text of L tokens becomes a tensor (L, D).",
        h=590,
    )


def subword():
    rows = [
        (
            "letters",
            72,
            "only the alphabet:",
            "a, b, c, …, 1, 2, 3, …, !, @, $, …",
            "a fixed vocabulary",
        ),
        (
            "subwords",
            15,
            "the alphabet, subwords and full words:",
            "a, b, …, 1, 2, …, !, @, …, ##ing, ##ism, court, guitar",
            "a fixed vocabulary: bge has 30,522 tokens",
        ),
        (
            "words",
            11,
            "only full words:",
            "court, guitar, …",
            "never complete: 5,034 → 15,101 → 40,355 words in 10, 100, 1,000 opinions",
        ),
    ]
    g = txt(200, 36, "tokens in one sentence", 26, INK, weight=600)
    g += txt(860, 36, "vocabulary", 26, INK, weight=600)
    unit = 7
    for k, (name, n, voc, ex, note) in enumerate(rows):
        y = 80 + k * 150
        hot = name == "subwords"
        r = txt(0, y + 42, name, 32, V if hot else INK, weight=600)
        for i in range(n):
            r += rect(200 + i * unit, y, unit - 2, 60, V if hot else P, op=0.9)
        r += txt(200 + n * unit + 16, y + 42, str(n), 30, INK, weight=600, mono=True)
        r += txt(860, y + 14, voc, 24, INK)
        r += txt(860, y + 50, ex, 24, V if hot else P, mono=True)
        r += txt(860, y + 84, note, 21, MUT)
        g += r
    return slide(
        "subword",
        2,
        ["4.1"],
        'Letters, <span class="v">subwords</span>, words',
        g,
        "Letters: a small vocabulary, a long text. Words: a short text, a vocabulary that is never complete. "
        "Subwords spell any word from a fixed vocabulary.",
        "One sentence of an opinion: 72 letters, 15 subword tokens of bge, 11 words (notebook 4.1.2).",
        h=520,
    )


def context_window():
    rows = json.loads((RESULTS / "token_lengths.json").read_text(encoding="utf-8"))
    L = sorted(r["tokens"] for r in rows)
    lo, hi = math.log10(100), math.log10(200000)
    x0, w, by, bh = 80, 1560, 460, 330
    X = lambda v: x0 + w * (math.log10(v) - lo) / (hi - lo)
    nb = 60
    edges = [10 ** (lo + (hi - lo) * i / nb) for i in range(nb + 1)]
    counts = [0] * nb
    for v in L:
        k = min(nb - 1, max(0, int(nb * (math.log10(v) - lo) / (hi - lo))))
        counts[k] += 1
    top = max(counts)
    g = line(x0, by, x0 + w, by, MUT, 2)
    for e0, e1, c in zip(edges[:-1], edges[1:], counts, strict=True):
        if c:
            hgt = bh * c / top
            g += rect(
                X(e0) + 1,
                by - hgt,
                X(e1) - X(e0) - 2,
                hgt,
                P if e1 > 512 else V,
                op=0.9,
            )
    for v, s in ((100, "100"), (1000, "1,000"), (10000, "10,000"), (100000, "100,000")):
        g += line(X(v), by, X(v), by + 10, MUT, 2) + txt(
            X(v), by + 40, s, 22, MUT, "middle", mono=True
        )
    g += txt(x0 + w, by + 76, "tokens per opinion (log scale)", 22, MUT, "end")
    fit = sum(v <= 512 for v in L) / len(L)
    med = int((L[len(L) // 2 - 1] + L[len(L) // 2]) / 2)
    g += line(X(512), by - bh - 90, X(512), by, V, 4)
    g += txt(X(512) - 14, by - bh - 64, "window: 512", 26, V, "end", 600, mono=True)
    g += txt(X(512) - 14, by - bh - 30, f"{fit:.0%} fit", 26, V, "end", 600)
    g += build(
        line(X(med), by - bh - 90, X(med), by, INK, 3, dash="8 6")
        + txt(
            X(med) + 14,
            by - bh - 64,
            f"median: {med:,} tokens",
            26,
            INK,
            weight=600,
            mono=True,
        )
        + txt(
            X(med) + 14,
            by - bh - 30,
            f"about {med / 512:.0f} windows",
            26,
            INK,
            weight=500,
        )
    )
    return slide(
        "context-window",
        2,
        ["4.1"],
        f'The SCOTUS opinions are typically about <span class="v">{round(med, -3):,.0f} tokens</span> long',
        g,
        f"Our attention layer has a limited context window. "
        f"With 512 tokens, only {fit:.0%} of the {len(L):,} opinions fit.",
        "bge learned 512 position vectors, so its window is 512 tokens; all opinions counted with its tokenizer (notebook 4.1.4).",
        h=540,
    )


def tokenizer_decides():
    rows = [
        ("bge", "English", 386),
        ("bge", "Dutch", 242),
        ("multilingual", "English", 333),
        ("multilingual", "Dutch", 326),
    ]
    x0, unit = 520, 2.6
    g = txt(
        x0,
        30,
        "words of the same paragraph that fit in 510 tokens: 512 minus [CLS] and [SEP]",
        26,
        INK,
        weight=600,
    )
    for k, (tk, lang, n) in enumerate(rows):
        y = 70 + k * 104 + (30 if k >= 2 else 0)
        col = OK[1] if lang == "English" else OK[0]
        r = ""
        if k % 2 == 0:
            r += txt(0, y + 64, tk, 32, INK, weight=600)
        r += txt(x0 - 20, y + 44, lang, 26, MUT, "end")
        r += rect(x0, y + 8, n * unit, 56, col)
        r += txt(x0 + n * unit + 18, y + 48, f"{n}", 30, INK, weight=600, mono=True)
        g += r if k < 2 else build(r)
    g += txt(
        0,
        520,
        "bge: 30,522 tokens from English text · multilingual: 250,002 tokens from many languages",
        22,
        MUT,
    )
    return slide(
        "tokenizer-decides",
        2,
        ["4.1"],
        'Words that fit in 510 tokens, per <span class="v">tokenizer</span> and language',
        g,
        "A window holds a number of tokens, not of words. bge cuts Dutch words into pieces of its English vocabulary.",
        h=540,
    )


def no_order():
    def sentence(x, y, words, court_col):
        g = ""
        xx = x
        for wd in words:
            w = 30 + 17 * len(wd)
            hot = wd == "court"
            g += tok(
                xx,
                y,
                wd,
                w,
                court_col if hot else PT,
                V if hot else P,
                BG if hot else INK,
                size=26,
            )
            xx += w + 10
        return g

    g = txt(0, 40, "attention alone", 30, INK, weight=600)
    g += sentence(0, 70, ["the", "court", "denied", "the", "appeal"], V)
    g += sentence(0, 150, ["the", "appeal", "denied", "the", "court"], V)
    g += txt(0, 260, "“court” in the two sentences:", 26, MUT)
    g += txt(0, 300, "cosine 1.000, the same vector", 28, V, weight=600, mono=True)
    x = 900
    b = txt(x, 40, "with a positional encoding", 30, INK, weight=600)
    b += sentence(x, 70, ["the", "court", "denied", "the", "appeal"], V)
    b += sentence(x, 150, ["the", "appeal", "denied", "the", "court"], V)
    for k in range(5):
        b += txt(x + 10 + k * 128, 232, f"+p{k}", 22, OK[2], mono=True)
    b += txt(x, 300, "cosine 0.866, two vectors", 28, OK[2], weight=600, mono=True)
    g += build(b)
    return slide(
        "no-order",
        3,
        ["4.3"],
        'Attention without and with <span class="v">positional encoding</span>',
        g,
        "Nothing in the formula uses where a position stands: shuffle the words and the output is only shuffled. A positional encoding adds a vector per position, so the same word at another place enters as another vector.",
        "One untrained attention layer; the position vectors are random here (notebook 4.2.3). A trained encoder learns them.",
        h=340,
    )


def timestamp():
    g = txt(0, 36, "a timestamp: six cycles", 28, INK, weight=600)
    g += txt(0, 92, "2/12/26 15:26:30", 44, INK, weight=600, mono=True)
    fields = [
        ("second", 30, 60, "60 s"),
        ("minute", 26, 60, "1 hour"),
        ("hour", 15, 24, "1 day"),
        ("day", 2, 31, "1 month"),
        ("month", 12, 12, "1 year"),
        ("year", 26, 100, "100 years"),
    ]
    ww = 300
    for k, (name, v, per, turn) in enumerate(fields):
        y = 150 + k * 66
        g += txt(0, y + 30, name, 24, INK, weight=600)
        g += txt(110, y + 30, f"{v} of {per}", 22, MUT, mono=True)
        pts = [
            (260 + ww * t / 60, y + 22 - 18 * math.sin(2 * math.pi * t / 60))
            for t in range(61)
        ]
        g += poly(pts, P, 3)
        ph = v / per
        g += circ(260 + ww * ph, y + 22 - 18 * math.sin(2 * math.pi * ph), 7, V)
        g += txt(260 + ww + 20, y + 30, f"one turn: {turn}", 20, MUT)
    x0, w = 900, 760
    b = txt(
        x0, 36, "a positional encoding: sines of six frequencies", 28, INK, weight=600
    )
    b += fo(
        x0,
        58,
        w,
        50,
        r"\(p_{\mathrm{pos},\,i} = \sin\!\left(\mathrm{pos} \,/\, 10000^{2i/d}\right)\)",
        28,
        align="left",
    )
    X = lambda pos: x0 + 70 + (w - 90) * pos / 47
    for i in range(6):
        y = 150 + i * 66
        om = 1 / 10000 ** (2 * i / 16)
        b += txt(x0, y + 30, f"i = {i}", 22, MUT, mono=True)
        b += poly(
            [(X(t / 4), y + 22 - 18 * math.sin(om * t / 4)) for t in range(189)],
            OK[2],
            3,
        )
        b += circ(X(45), y + 22 - 18 * math.sin(om * 45), 7, V)
    b += line(X(45), 136, X(45), 560, V, 2, dash="5 5")
    b += txt(X(45), 588, "position 45: six values", 22, V, "middle", 600)
    b += txt(X(0), 588, "0", 20, MUT, "middle", mono=True)
    g += build(b)
    return slide(
        "timestamp",
        3,
        ["4.3"],
        'A positional encoding is a <span class="v">timestamp</span>',
        g,
        "A timestamp tells moments apart with six cycles of different lengths, from seconds to centuries. "
        "A positional encoding does the same for positions, with sines of different frequencies: "
        "the fast ones tell neighbours apart, the slow ones far positions.",
        "The sine encoding of the first transformer, d = 16 here (Vaswani et al. 2017). "
        "bge learns its 512 position vectors instead (notebook 4.1.4).",
        h=610,
    )


def cost():
    Ls = [(512, "1 MB"), (1024, "4 MB"), (2048, "16 MB"), (4096, "64 MB")]
    side = lambda L: 440 * L / 4096
    g = ""
    x = 50
    by = 500
    for k, (L, mb) in enumerate(Ls):
        s = side(L)
        sq = rect(x, by - s, s, s, V, op=0.85)
        sq += txt(x + s / 2, by + 36, f"L = {L:,}", 24, INK, "middle", 600, mono=True)
        sq += txt(x + s / 2, by - s - 14, mb, 24, V, "middle", 600, mono=True)
        g += sq if k == 0 else build(sq)
        x += s + 60
    px = 1250
    p = txt(px, 150, "O(L²)", 72, V, weight=600, mono=True)
    p += txt(px, 220, "memory: (L, L) weights", 26, INK)
    p += txt(px, 258, "compute: a score per pair", 26, INK)
    p += txt(px, 330, "double L:", 26, INK, weight=600)
    p += txt(px, 368, "4 × the memory and the work", 26, INK)
    g += build(p)
    return slide(
        "cost",
        3,
        ["4.4"],
        'Attention costs <span class="v">O(L²)</span>',
        g,
        "The matrix of weights is (L, L): double the length and it holds four times as many numbers, "
        "at four times the work. A window of 4,096 needs 64 times what a window of 512 needs.",
        "The weights of one attention layer for one sequence, 4 bytes each (notebook 4.2.4).",
        h=560,
    )


def everywhere():
    rows = [
        ("text", "tokens", "bge: 24 layers", "lesson 4"),
        ("image", "256 patches of 14 × 14 pixels", "dinov2", "lessons 1 and 3"),
        (
            "long document",
            "chunks of 512 tokens",
            "attention over chunks",
            "notebook 4.3",
        ),
    ]
    g = ""
    for k, (what, pos, model, where) in enumerate(rows):
        y = 40 + k * 160
        r = txt(0, y + 46, what, 32, INK, weight=600) + txt(0, y + 82, where, 22, MUT)
        if k == 0:
            for i, t in enumerate(["the", "court", "denied", "the", "appeal"]):
                r += tok(330 + i * 112, y + 14, t, 104, size=24)
        elif k == 1:
            for i in range(4):
                for j in range(4):
                    r += rect(
                        330 + j * 22,
                        y + 10 + i * 22,
                        20,
                        20,
                        mixc(P, OK[2], (i + j) / 6),
                        op=0.8,
                    )
            r += line(430, y + 54, 520, y + 54, MUT, 2, marker="g")
            for i in range(8):
                r += rect(540 + i * 50, y + 30, 44, 48, PT, P, 2)
        else:
            for i in range(9):
                r += rect(330 + i * 66, y + 22 + (i % 2) * 8, 80, 36, PT, P, 2, op=0.9)
        r += txt(330, y + 120, pos, 22, P, mono=True)
        r += line(960, y + 54, 1090, y + 54, MUT, 2.5, marker="g")
        r += opbox(1100, y + 54, "attention", 220, 70, 28)
        r += txt(1340, y + 62, model, 26, INK, weight=500)
        g += r if k == 0 else build(r)
    return slide(
        "everywhere",
        3,
        ["4.4"],
        'Attention over tokens, image <span class="v">patches</span> and chunks',
        g,
        "Whatever you can line up as a row of vectors, the same block can mix in one step: the tokens of a text, the patches of an image, the chunks of a document.",
        h=520,
    )


def chunks():
    g = txt(0, 34, "opinion 1: 23,329 tokens", 28, INK, weight=600)
    full = 1680
    g += rect(0, 56, full, 40, PT, P, 2)
    unit = full / 23329
    step = 459  # a chunk adds 512 - 2 - 51 new tokens
    for k in range(51):
        x = k * step * unit
        g += line(x, 52, x, 100, P, 1)
    g += txt(full, 128, "51 chunks of 512 tokens", 24, P, "end", 600)
    # zoom on the first four chunks, overlap visible
    zw = 330
    zy = 190
    b = txt(0, zy - 20, "neighbouring chunks share 51 tokens", 24, MUT)
    for k in range(4):
        x = k * (zw - zw * 51 / 512)
        yy = zy + (k % 2) * 56
        b += rect(x, yy, zw, 44, PT, P, 2, op=0.95)
        b += (
            rect(x + zw - zw * 51 / 512, yy, zw * 51 / 512, 44, OK[0], op=0.7)
            if k < 3
            else ""
        )
        b += txt(x + 14, yy + 30, f"chunk {k}", 22, INK, mono=True)
    b += txt(4 * (zw - zw * 51 / 512) + 40, zy + 70, "…", 40, MUT)
    g += build(b)
    # each chunk into bge, one vector each, stacked
    cy = 380
    c = ""
    for k in range(4):
        x = k * 230
        c += rect(x, cy, 180, 40, PT, P, 2) + txt(
            x + 90, cy + 28, f"chunk {k}", 20, INK, "middle", mono=True
        )
        c += line(x + 90, cy + 44, x + 90, cy + 82, MUT, 2, marker="g")
        c += opbox(x + 30, cy + 110, "bge", 120, 50, 24)
    c += line(940, cy + 110, 1040, cy + 110, MUT, 2.5, marker="g")
    for k in range(6):
        c += rect(1060, cy + 20 + k * 30, 340, 24, P, op=0.9)
    c += txt(1420, cy + 90, "(C, D) = (51, 1024)", 24, P, weight=600, mono=True)
    c += txt(1420, cy + 128, "C chunks of D numbers", 24, MUT)
    c += txt(1420, cy + 166, "a batch: (B, C, D)", 24, MUT, mono=True)
    g += build(c)
    return slide(
        "chunks",
        4,
        ["4.8"],
        'A document longer than the window becomes <span class="v">chunks</span>',
        g,
        "bge reads every chunk of at most 512 tokens into one vector, so a long document becomes a matrix (C, D): "
        "C chunks, D = 1,024 numbers each. A batch of B documents is (B, C, D).",
        h=580,
    )


def chunk_cost():
    rows = [
        ("chunks of 512, 51 shared", "the cache", 168118, 84.3, 1.0, "95%"),
        ("chunks of 256, 25 shared", "smaller chunks", 333944, 84.6, 0.5, "98%"),
        ("chunks of 512, 128 shared", "more overlap", 199749, 100.7, 1.2, "95%"),
        ("chunks of 8,192, 819 shared", "a longer window", 13926, 80.8, 13.3, "47%"),
    ]
    cols = [
        ("vectors to store", 0, 340000, "{:,}"),
        ("tokens bge reads", 1, 110, "{}M"),
        ("attention weights", 2, 14, "{}×"),
    ]
    x0 = 360
    cwid = 370
    g = ""
    for j, (name, _, _, _) in enumerate(cols):
        g += txt(x0 + j * cwid, 30, name, 26, INK, weight=600)
    g += txt(x0 + 3 * cwid + 60, 30, "need > 1 chunk", 22, MUT, "middle")
    for k, (setting, what, n, tokens, att, over) in enumerate(rows):
        y = 70 + k * 110
        r = txt(0, y + 30, what, 28, INK if k else MUT, weight=600) + txt(
            0, y + 64, setting, 22, MUT, mono=True
        )
        vals = (n, tokens, att)
        for j, (name, idx, top, fmt) in enumerate(cols):
            v = vals[idx]
            w = 260 * v / top
            col = (
                V
                if (k == 1 and j == 0) or (k == 2 and j == 1) or (k == 3 and j == 2)
                else P
            )
            r += rect(
                x0 + j * cwid, y + 8, max(3, w), 44, col, op=0.9 if col == V else 0.55
            )
            r += txt(
                x0 + j * cwid + max(3, w) + 10,
                y + 40,
                fmt.format(v),
                20,
                INK,
                mono=True,
            )
        r += txt(
            x0 + 3 * cwid + 60,
            y + 40,
            over,
            24,
            V if k == 3 else INK,
            "middle",
            600,
            mono=True,
        )
        g += r if k == 0 else build(r)
    return slide(
        "chunk-cost",
        4,
        ["4.8", "4.4"],
        'Vectors, tokens and attention weights per <span class="v">chunk setting</span>',
        g,
        "Smaller chunks give twice the vectors to store and aggregate; more overlap makes bge read more tokens. A window of 8,192 still leaves 47% of the opinions in chunks, at 13 times the attention weights.",
        "All 7,800 opinions, counted from their lengths (notebook 4.3.2). Only the cache is embedded: "
        "huggingface.co/datasets/pttrn-io/scotus-512-51-bge-large-en-v1.5",
        h=520,
    )


def one_vector():
    stages = [
        ("document", "text", None),
        ("chunk", "512 tokens, 51 shared", None),
        ("bge, once", "cache (chunks, 1024)", None),
        ("pad + mask", "(B, C, 1024)", ["number of chunks", "used"]),
        ("aggregate", "(B, 1024)", ["kind: mean, masked", "mean, attention"]),
    ]
    g = ""
    w, gap = 280, 80
    for k, (name, shape, hp) in enumerate(stages):
        x = k * (w + gap)
        if k == 0:
            g += rect(x, 60, w, 80, PT, P, 2.5) + txt(
                x + w / 2, 110, name, 28, INK, "middle", 600
            )
        else:
            g += opbox(x, 100, name, w, 80, 28)
            g += line(x - gap + 4, 100, x - 6, 100, MUT, 2.5, marker="g")
        g += txt(x + w / 2, 180, shape, 22, MUT, "middle", mono=True)
        if hp:
            a = line(x + w / 2, 200, x + w / 2, 250, OK[2], 2, dash="5 4")
            a += rect(x, 262, w, 130, BG, OK[2], 2.5, dash="8 6")
            a += txt(x + w / 2, 300, "hyperparameter", 22, OK[2], "middle", mono=True)
            for i, wd in enumerate(hp):
                a += txt(x + w / 2, 336 + i * 30, wd, 24, INK, "middle")
            g += build(a)
    return slide(
        "one-vector",
        4,
        ["4.10"],
        'From a long document to <span class="v">one vector</span>',
        g,
        "bge embeds every chunk once, into a cache. The kind of aggregation and the number of chunks you use are hyperparameters.",
        h=420,
    )


# ---------------------------------------------------------------- new slides


def red(s):
    return s.replace("RED", V)


def bets():
    def card(head, bet, svg, means, pays, fails, built=False):
        b = " data-build-in" if built else ""
        return (
            f'<div class="box" style="gap:14px"{b}><p class="ck2">{head} <span class="v">{bet}</span></p>'
            f'<svg viewBox="0 0 400 100" style="width:400px; height:100px; flex-shrink:0" aria-hidden="true">{svg}</svg>'
            f'<p class="s" style="font-weight:500">{means}</p>'
            f'<p class="s"><span class="pe">pays:</span> {pays}</p>'
            f'<p class="s"><span class="v">fails:</span> {fails}</p></div>'
        )

    k = "".join(rect(i * 44, 40, 44, 44, PT, P, 2) for i in range(9))
    k += rect(132, 40, 132, 44, VT, V, 4, op=0.7)
    s = ""
    for i in range(6):
        s += rect(i * 66, 40, 44, 44, P, P, 2)
        if i < 5:
            s += line(46 + i * 66, 62, 64 + i * 66, 62, V, 3, marker="v")
    hot, wts = 7, [0.9, 0.15, 0.1, 0.2, 0.1, 0.15, 0.3, 0.1, 0.2]
    a = ""
    for i in range(9):
        if i != hot:
            a += arc(
                i * 44 + 22,
                hot * 44 + 22,
                40,
                6 + 4.2 * abs(i - hot),
                V,
                1 + 6 * wts[i],
                op=0.85,
            )
    a += "".join(
        rect(i * 44, 40, 44, 44, V if i == hot else PT, V if i == hot else P, 2)
        for i in range(9)
    )
    cards = (
        card(
            "kernel",
            "bets on locality",
            k,
            "a pattern means the same wherever it occurs",
            "the shape of a beat, a texture",
            "what matters lies far apart",
        )
        + card(
            "state",
            "bets on order",
            s,
            "what came before changes what this means",
            "a rhythm across beats, a sentence",
            "long series: it forgets",
        )
        + card(
            "attention",
            "bets on content",
            a,
            "a position takes its meaning from the whole context: from what is there, not from how far away",
            "what matters may lie near or far",
            "few examples: it must learn what a kernel is given",
            built=True,
        )
    )
    pic = f'<div class="g3" style="gap:40px">{cards}</div>'
    return slide(
        "bets",
        1,
        ["2.7", "4.3"],
        'Lesson 2: every block is a <span class="v">bet</span> on geometry',
        pic,
        "A kernel bets that what matters lies close together, a state that it comes in order. "
        "Attention bets that it can learn which parts of the context shape the meaning of which "
        "other parts, near or far.",
    )


def far_apart():
    n, cw, x0 = 48, 30, 190
    cx = lambda i: x0 + i * cw + cw / 2
    g = ""
    # three sequences where what matters lies far apart
    rnd = random.Random(4)
    pts = [(i * 11, 92 - 26 * rnd.random() + 13) for i in range(48)]
    pts[2] = (22, 70)
    pts[45] = (495, 70)
    e = txt(0, 26, "a machine sensor", 24, INK, weight=600) + poly(pts, P, 2.5)
    e += circ(22, 70, 8, V) + circ(495, 70, 8, V) + arc(22, 495, 54, 14, V, 2.5, op=0.8)
    xs, ws = (
        620,
        ["the", "judge", "who", "heard", "the", "case", "for", "weeks", "ruled"],
    )
    xx = xs
    for w_ in ws:
        wd = 14 + 10 * len(w_)
        hot = w_ in ("judge", "ruled")
        e += tok(
            xx,
            70,
            w_,
            wd,
            V if hot else PT,
            V if hot else P,
            BG if hot else INK,
            size=18,
            h=36,
        )
        if w_ == "judge":
            j = xx + wd / 2
        if w_ == "ruled":
            r = xx + wd / 2
        xx += wd + 8
    e += txt(xs, 26, "a sentence", 24, INK, weight=600) + arc(
        j, r, 66, 14, V, 2.5, op=0.8
    )
    hx = 1200
    beat = [
        (0, 0),
        (14, 0),
        (18, -6),
        (22, 0),
        (30, 0),
        (33, 6),
        (37, -40),
        (41, 12),
        (45, 0),
        (58, 0),
        (64, -8),
        (72, 0),
        (86, 0),
    ]
    peaks = []
    hp = []
    for b in range(6):
        hp += [(hx + b * 86 + px, 98 + py) for px, py in beat]
        peaks.append(hx + b * 86 + 37)
    e += txt(hx, 26, "a heartbeat", 24, INK, weight=600) + poly(hp, P, 2.5)
    e += (
        circ(peaks[0], 58, 8, V)
        + circ(peaks[-1], 58, 8, V)
        + arc(peaks[0], peaks[-1], 44, 10, V, 2.5, op=0.8)
    )
    g += e
    rows = (("kernel", 220), ("state", 370), ("attention", 500))
    subs = ("Conv1D", "GRU", "")
    for k, (name, y) in enumerate(rows):
        r = txt(0, y + 30, name, 30, INK, weight=600) + txt(0, y + 60, subs[k], 22, MUT)
        r += row_cells(x0, y, n, cw, 40, hot=(2, 45))
        if k == 0:
            r += rect(x0 + 43 * cw, y - 6, 5 * cw, 52, "none", P, 4)
            r += txt(cx(45), y + 76, "field: 5", 22, P, "middle", 600)
            r += line(cx(2), y - 24, cx(45), y - 24, MUT, 2, dash="6 5")
            r += line(cx(2), y - 32, cx(2), y - 16, MUT, 2) + line(
                cx(45), y - 32, cx(45), y - 16, MUT, 2
            )
            r += txt(
                (cx(2) + cx(45)) / 2,
                y - 36,
                "t = 2 to t = 45: 44 positions",
                24,
                MUT,
                "middle",
            )
        elif k == 1:
            for i in range(2, 45):
                r += arc(cx(i) + 4, cx(i + 1) - 4, y - 3, 6, V, 2)
            r += txt(
                (cx(2) + cx(45)) / 2,
                y - 22,
                "43 steps: the gradient vanishes",
                24,
                V,
                "middle",
                600,
            )
        else:
            r += arc(cx(45), cx(2), y + 44, -36, V, 4, marker="v")
            r += txt((cx(2) + cx(45)) / 2, y + 112, "1 step", 24, V, "middle", 600)
        g += build(r)
    return slide(
        "far-apart",
        1,
        ["4.3"],
        'What matters could be <span class="v">anywhere</span>',
        g,
        "Suppose what happens at t = 45 takes its meaning from what happened at t = 2. "
        "A kernel only sees its receptive field (goal 2.4); a state has to carry t = 2 through 43 "
        "steps and its gradient vanishes on the way (goal 2.5, lesson 2 slide 14). "
        "Attention can learn that the early peak, the word <i>judge</i> or the earlier beats "
        "explain what happens now.",
        h=640,
    )


def far_apart_curves():
    ks, at, maj = DATA["kernels"], DATA["attention"], DATA["majority"]
    fl, kw = DATA["flops"], DATA["kernel_width"]
    hit = next(i for i, a in enumerate(at) if a >= 0.9)
    x0, w, y0, hg = 150, 1200, 500, 430
    X = lambda e: x0 + w * (e - 1) / 29
    Y = lambda a: y0 - hg * (a - 0.4) / 0.6
    g = line(x0, y0, x0 + w, y0, MUT, 2) + line(x0, y0, x0, y0 - hg, MUT, 2)
    for a in (0.4, 0.6, 0.8, 1.0):
        g += line(x0 - 10, Y(a), x0, Y(a), MUT, 2) + txt(
            x0 - 18, Y(a) + 8, f"{a:.1f}", 22, MUT, "end", mono=True
        )
    for e in (1, 10, 20, 30):
        g += line(X(e), y0, X(e), y0 + 10, MUT, 2) + txt(
            X(e), y0 + 40, str(e), 22, MUT, "middle", mono=True
        )
    g += txt(x0 + w, y0 + 76, "epoch", 22, MUT, "end")
    g += txt(x0 - 120, Y(1.0) - 34, "validation accuracy", 22, MUT)
    g += line(x0, Y(maj), x0 + w, Y(maj), MUT, 2.5, dash="3 7")
    g += txt(x0 + w + 20, Y(maj) - 6, "always “equal”: 0.56", 24, MUT)
    g += poly([(X(i + 1), Y(a)) for i, a in enumerate(ks)], P, 5)
    g += txt(x0 + w + 20, Y(ks[-1]) + 34, "two kernels of 3", 28, P, weight=600)
    g += txt(
        x0 + w + 20,
        Y(ks[-1]) + 66,
        f"{kw} channels · {fl['kernels'] / 1e3:.0f}k FLOPs per row",
        22,
        P,
    )
    g += build(
        poly([(X(i + 1), Y(a)) for i, a in enumerate(at)], V, 5)
        + circ(X(hit + 1), Y(at[hit]), 9, V)
        + txt(X(hit + 1) + 22, Y(at[hit]) + 30, f"0.9 at epoch {hit + 1}", 24, V)
        + txt(x0 + w + 20, Y(at[-1]) + 10, "one attention block", 28, V, weight=600)
        + txt(
            x0 + w + 20,
            Y(at[-1]) + 42,
            f"{fl['attention'] / 1e3:.0f}k FLOPs per row",
            22,
            V,
        )
    )
    return slide(
        "far-apart-curves",
        1,
        ["4.3"],
        '<span class="v">Showcase</span>: let’s test how this works',
        g,
        "We created a dataset of 4,000 examples of this pattern, where t = 2 decides what "
        "happens at t = 45. Two kernel layers of size 3 (a field of 5), widened to the same "
        "FLOPs per row, do not learn it in 30 epochs. "
        f"One attention block passes 0.9 after {hit + 1} epochs and reaches {at[-1]:.3f}.",
        "One seed, 1,000 validation rows; FLOPs of one forward pass per row, as in lesson 3 "
        "(notebook 4.2.1).",
        h=590,
    )


WORDS = ["the", "court", "denied", "her", "appeal"]
WTS = [
    [0.40, 0.30, 0.10, 0.10, 0.10],
    [0.15, 0.35, 0.30, 0.05, 0.15],
    [0.05, 0.35, 0.10, 0.05, 0.45],
    [0.10, 0.10, 0.10, 0.40, 0.30],
    [0.05, 0.20, 0.40, 0.10, 0.25],
]
F_QKV = red(
    r"\(\mathrm{out} = \mathrm{softmax}\!\left(\frac{{\color{RED}Q}\,{\color{RED}K}^{\top}}{\sqrt{d}}\right){\color{RED}V}\)"
)
F_SCORES = red(
    r"\(\mathrm{out} = {\color{RED}\mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d}}\right)}\,V\)"
)
F_SUM = red(
    r"\(\mathrm{out} = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d}}\right){\color{RED}V}\)"
)


def matrix(x, y, rows, cols, cw, ch, col, op=0.9):
    return "".join(
        rect(x + c * cw + 2, y + r * ch + 2, cw - 4, ch - 4, col, op=op)
        for r in range(rows)
        for c in range(cols)
    )


def formula_qkv():
    g = fo(0, 0, 1720, 90, F_QKV, 46)
    g += txt(0, 150, "X", 30, INK, weight=600, mono=True)
    g += txt(40, 150, "(L, D)", 24, MUT, mono=True)
    for i, w_ in enumerate(WORDS):
        g += txt(130, 196 + i * 56, w_, 24, INK, "end")
        g += vec(150, 188 + i * 56, P, 0.85, 6, 34, 42)
    parts = [
        ("Q", OK[1], "query", "what this position looks for"),
        ("K", OK[0], "key", "what it offers to the queries"),
        ("V", OK[2], "value", "what it passes on"),
    ]
    for k, (m, col, name, means) in enumerate(parts):
        yc = 190 + k * 125
        b = poly([(370, 300), (470, yc)], MUT, 2.5, marker="g")
        b += fo(480, yc - 28, 170, 56, rf"\(W_{m}\)", 36)
        b += line(640, yc, 700, yc, MUT, 2.5, marker="g")
        b += matrix(720, yc - 50, 5, 6, 30, 20, col)
        b += txt(920, yc - 8, f"{m} · {name}", 30, INK, weight=600)
        b += txt(1150 if m != "K" else 1110, yc - 8, "(L, D)", 26, MUT, mono=True)
        b += txt(920, yc + 28, means, 24, MUT)
        g += build(b)
    g += txt(480, 540, "three learned matrices W, each (D, D)", 24, MUT)
    return slide(
        "formula-qkv",
        3,
        ["4.2"],
        'Step 1: a <span class="v">query, a key and a value</span> per position',
        g,
        "Three learned matrices turn the vector of every position into a query, a key and a value. "
        "They are the parameters of attention, and they act on each position alone.",
        h=560,
    )


def grid(x0, y0, M, cw, labels_r, labels_c, fmt, shade, size=22):
    g = ""
    for i, row in enumerate(M):
        g += txt(x0 - 12, y0 + i * cw + cw / 2 + 8, labels_r[i], 22, INK, "end")
        for j, v in enumerate(row):
            if v is None:
                g += rect(
                    x0 + j * cw + 2, y0 + i * cw + 2, cw - 4, cw - 4, BG, RULE, 1.5
                )
                g += txt(
                    x0 + j * cw + cw / 2,
                    y0 + i * cw + cw / 2 + 8,
                    "0",
                    size,
                    GREY,
                    "middle",
                    mono=True,
                )
                continue
            t = shade(v)
            g += rect(x0 + j * cw + 2, y0 + i * cw + 2, cw - 4, cw - 4, V, op=t)
            g += txt(
                x0 + j * cw + cw / 2,
                y0 + i * cw + cw / 2 + 8,
                fmt(v),
                size,
                BG if t > 0.55 else INK,
                "middle",
                mono=True,
            )
    for j, l in enumerate(labels_c):
        g += txt(x0 + j * cw + cw / 2, y0 - 12, l, 20 if cw > 60 else 16, MUT, "middle")
    return g


def formula_scores():
    g = fo(0, 0, 1720, 90, F_SCORES, 46)
    S = [[math.log(v) + 2 for v in row] for row in WTS]
    cw = 70
    g += grid(
        230,
        160,
        S,
        cw,
        WORDS,
        WORDS,
        lambda v: f"{v:.1f}",
        lambda v: 0.08 + 0.25 * max(0, v) / 1.3,
    )
    g += txt(230, 112, "rows: queries · columns: keys", 22, MUT)
    g += txt(230, 540, "scores: query · key ÷ √d", 26, INK, weight=600)
    g += fo(
        230,
        552,
        700,
        50,
        r"\((L, D) \times (L, D)^{\top} \to (L, L)\)",
        28,
        align="left",
    )
    g += txt(230, 640, "÷ √d: keeps values that are large by chance", 22, MUT)
    g += txt(230, 668, "from taking over the softmax", 22, MUT)
    b = line(620, 335, 790, 335, MUT, 3, marker="g") + txt(
        705, 318, "softmax", 24, V, "middle", 600
    )
    b += txt(705, 366, "per row", 22, MUT, "middle")
    b += grid(
        940,
        160,
        WTS,
        cw,
        WORDS,
        WORDS,
        lambda v: f".{round(v * 100):02d}",
        lambda v: min(1, v / 0.45),
    )
    for i in range(5):
        b += txt(1310, 160 + i * cw + cw / 2 + 8, "Σ = 1", 22, V, mono=True)
    b += txt(940, 112, "rows: queries · columns: keys", 22, MUT)
    b += txt(940, 540, "weights (L, L)", 26, INK, weight=600)
    b += txt(940, 572, "every row sums to 1, as in the router of lesson 3", 24, MUT)
    g += build(b)
    return slide(
        "formula-scores",
        3,
        ["4.2"],
        'Step 2: a <span class="v">score</span> for every pair, a softmax per row',
        g,
        "Every query is compared with every key: one score per pair. "
        "A softmax per row turns the scores into weights that sum to 1.",
        "Example numbers for one sentence; notebook 4.2.2 computes them for a layer.",
        h=690,
    )


def one_word():
    i = WORDS.index("denied")
    ws = WTS[i]
    g = txt(0, 40, "the weights of “denied”: one row of (L, L)", 26, INK, weight=600)
    x = 0
    for j, (w_, v) in enumerate(zip(WORDS, ws, strict=True)):
        x0 = 40 + j * 330
        g += txt(x0 + 60, 96, f"{v:.2f}", 30, V, "middle", 600, mono=True)
        g += txt(x0 + 120, 96, "×", 30, INK, "middle")
        g += vec(x0 + 150, 86, OK[j], 0.95, 5, 26, 34)
        g += txt(x0 + 215, 150, w_, 24, INK, "middle")
        if j < 4:
            g += txt(x0 + 310, 96, "+", 36, INK, "middle", 600)
    ox, ow, oy = 40, 1400, 230
    b = txt(0, oy - 20, "=  the new vector of “denied”", 26, INK, weight=600)
    for j, v in enumerate(ws):
        b += rect(ox + x, oy, ow * v, 70, OK[j], op=0.95)
        if v >= 0.1:
            b += txt(ox + x + ow * v / 2, oy + 46, WORDS[j], 24, BG, "middle", 600)
        x += ow * v
    b += rect(ox - 4, oy - 4, ow + 8, 78, "none", INK, 3)
    b += txt(
        ox,
        oy + 120,
        "still “denied”, with its whole context taken in:",
        26,
        INK,
        weight=500,
    )
    b += txt(
        ox, oy + 156, "most from appeal and court, which say what was denied", 26, MUT
    )
    g += build(b)
    return slide(
        "one-word",
        3,
        ["4.2"],
        'Step 3 for one word: <span class="v">denied</span> takes in its context',
        g,
        "The new vector of denied is the weighted sum of the values of every word in the sentence, "
        "with the weights of its row.",
        "Example weights for one sentence.",
        h=440,
    )


def formula_sum():
    g = fo(0, 0, 1720, 90, F_SUM, 46)
    cw = 56
    g += grid(
        130,
        150,
        WTS,
        cw,
        WORDS,
        WORDS,
        lambda v: f".{round(v * 100):02d}",
        lambda v: min(1, v / 0.45),
        18,
    )
    g += rect(128, 150 + 2 * cw, 5 * cw + 4, cw, "none", INK, 3)
    g += txt(130, 470, "weights (L, L)", 22, MUT)
    g += txt(470, 300, "×", 44, INK, "middle")
    for i, w_ in enumerate(WORDS):
        g += vec(520, 150 + i * cw + cw / 2, OK[i], 0.95, 5, 34, 40)
        g += txt(700, 150 + i * cw + cw / 2 + 8, w_, 20, MUT)
    g += txt(520, 470, "values V (L, D)", 22, MUT)
    g += txt(830, 300, "=", 44, INK, "middle")
    ox, ow = 880, 340

    def mix(i):
        r, x = "", ox
        for j, v in enumerate(WTS[i]):
            r += rect(x, 150 + i * cw + 8, ow * v, cw - 16, OK[j], op=0.95)
            x += ow * v
        return r + txt(ox + ow + 16, 150 + i * cw + cw / 2 + 8, WORDS[i], 22, INK)

    g += build(mix(2) + rect(ox - 4, 150 + 2 * cw + 4, ow + 8, cw - 8, "none", INK, 3))
    g += build(
        "".join(mix(i) for i in (0, 1, 3, 4)) + txt(ox, 470, "out (L, D)", 22, MUT)
    )
    return slide(
        "formula-sum",
        3,
        ["4.2"],
        'Step 3 for every word at once: <span class="v">(L, L) × (L, D)</span>',
        g,
        "(L, D) goes in and (L, D) comes out. The weight follows the scores, "
        "not how far apart two words stand.",
        h=570,
    )


def weights_45():
    w = DATA["row45"]
    x0, cw, by, sc = 120, 30, 420, 1000
    cx = lambda i: x0 + i * cw + cw / 2
    g = line(x0, by, x0 + 48 * cw, by, MUT, 2)
    for i, v in enumerate(w):
        col = V if i == 2 else (INK if i == 45 else P)
        g += rect(x0 + i * cw + 4, by - v * sc, cw - 8, v * sc, col, op=0.9)
    g += row_cells(x0, by + 12, 48, cw, 36, hot=(2, 45))
    for i in (0, 2, 45, 47):
        g += txt(
            cx(i), by + 80, str(i), 22, V if i in (2, 45) else MUT, "middle", mono=True
        )
    g += txt(x0 + 24 * cw, by + 80, "position", 22, MUT, "middle")
    g += txt(
        cx(2) + 24, by - w[2] * sc + 10, f"position 2: {w[2]:.2f}", 28, V, weight=600
    )
    g += txt(cx(45), by - w[45] * sc - 16, f"itself: {w[45]:.2f}", 24, INK, "end", 600)
    ev = 1 / 48
    g += line(x0, by - ev * sc, x0 + 48 * cw, by - ev * sc, MUT, 2, dash="3 7")
    g += txt(x0 + 48 * cw + 14, by - ev * sc - 4, "even spread", 22, MUT)
    g += txt(x0 + 48 * cw + 14, by - ev * sc + 24, "1/48 = 0.02", 22, MUT, mono=True)
    return slide(
        "weights-45",
        3,
        ["4.2"],
        'Back to our <span class="v">toy example</span>',
        g,
        "In our toy example we built positions 2 and 45 to give each other their meaning. "
        "The trained attention layer indeed learns to pay attention to position 2 "
        "in order to understand position 45.",
        "Head 1 of the attention block of the far-apart task, averaged over 1,000 validation rows (notebook 4.2.2).",
        h=520,
    )


def mask():
    rnd = random.Random(7)
    base = [[0.3 + rnd.random() for _ in range(5)] for _ in range(5)]

    def norm(M, keep):
        out = []
        for i, row in enumerate(M):
            tot = sum(v for j, v in enumerate(row) if keep(i, j))
            out.append([v / tot if keep(i, j) else None for j, v in enumerate(row)])
        return out

    pad = ["the", "court", "ruled", "[PAD]", "[PAD]"]
    days = ["mon", "tue", "wed", "thu", "fri"]
    cw = 64
    fmt = lambda v: f".{min(99, round(v * 100)):02d}"
    shade = lambda v: min(1, v / 0.6)
    g = ""
    specs = [
        (
            140,
            "no mask",
            pad,
            norm(base, lambda i, j: True),
            "the words give weight to the padding",
        ),
        (
            720,
            "padding mask",
            pad,
            norm(base, lambda i, j: j < 3),
            "encoder: reads the whole text at once",
        ),
        (
            1300,
            "causal mask",
            days,
            norm(base, lambda i, j: j <= i),
            "a forecast: no peeking at later days",
        ),
    ]
    for k, (x, name, labels, M, under) in enumerate(specs):
        p = txt(x, 30, name, 30, INK, weight=600)
        p += grid(
            x,
            90,
            M,
            cw,
            labels,
            labels if k == 2 else ["" for _ in labels],
            fmt,
            shade,
            18,
        )
        if k == 0:
            p += rect(x + 3 * cw, 88, 2 * cw, 5 * cw + 4, "none", V, 3, dash="8 6")
        p += txt(x, 90 + 5 * cw + 44, under, 24, MUT)
        g += p if k == 0 else build(p)
    return slide(
        "mask",
        3,
        ["4.5"],
        'A <span class="v">mask</span> gives a weight of zero',
        g,
        "A padding mask keeps the real words from weighing the padding. A causal mask lets every day "
        "see only the days before it, so a model that forecasts the weather cannot peek ahead in time.",
        "Example weights; notebook 4.2.5 reads them with and without the mask.",
        h=470,
    )


def heads_split():
    D, h = 1024, 4
    x0, w = 120, 1480
    g = txt(0, 34, "the query of one position: D = 1,024 numbers", 26, INK, weight=600)
    g += rect(x0, 60, w, 56, P, op=0.25)
    for k in range(h):
        x = x0 + k * w / h
        g += rect(x + 3, 63, w / h - 6, 50, OK[k], op=0.9)
        g += txt(
            x + w / h / 2, 98, f"{D // h} numbers", 24, BG, "middle", 600, mono=True
        )
    b = ""
    for k in range(h):
        cx = x0 + k * w / h + w / h / 2
        b += line(cx, 122, cx, 176, MUT, 2.5, marker="g")
        b += rect(cx - 150, 182, 300, 72, BG, OK[k], 3)
        b += txt(cx, 214, f"head {k + 1}", 26, INK, "middle", 600)
        b += txt(cx, 242, f"attention on its {D // h}", 20, MUT, "middle")
        b += line(cx, 258, cx, 300, MUT, 2.5, marker="g")
    b += rect(x0, 306, w, 44, P, op=0.25)
    for k in range(h):
        b += rect(x0 + k * w / h + 3, 309, w / h - 6, 38, OK[k], op=0.6)
    b += txt(x0 + w / 2 + 20, 380, "concat: 1,024 numbers again", 22, MUT)
    b += line(x0 + w / 2, 354, x0 + w / 2, 392, MUT, 2.5, marker="g")
    b += opbox(x0 + w / 2 - 100, 424, "Linear", 200, 56, 26)
    g += build(b)
    r = txt(0, 520, "so D mod heads = 0:", 28, INK, weight=600)
    r += txt(330, 520, "1,024 / 4 = 256 ✓", 26, OK[2], weight=600, mono=True)
    r += txt(720, 520, "1,024 / 16 = 64 ✓ (bge)", 26, OK[2], weight=600, mono=True)
    r += txt(1220, 520, "1,024 / 3 = 341.3 ✗", 26, V, weight=600, mono=True)
    g += build(r)
    return slide(
        "heads-split",
        3,
        ["4.6"],
        'Multi-head: every head gets <span class="v">D / h</span> of the numbers',
        g,
        "The query, key and value of every position are cut into h pieces; every head computes its own "
        "attention on its own piece, and a Linear layer mixes the joined pieces. "
        "So the width D must be divisible by the number of heads.",
        h=550,
    )


def multi_head():
    H = DATA["heads"]
    toks = H["tokens"]
    n, cw = len(toks), 22
    xs = (150, 620, 1090)
    heads = (
        ("h2", "head 2: the token before", "0.92"),
        ("h11", "head 11: the token after", "0.52"),
        ("h10", "head 10: [SEP]", "0.60"),
    )
    g = ""
    for k, (key, name, mean) in enumerate(heads):
        x = xs[k]
        M = H[key]
        p = txt(x, 34, name, 26, INK, weight=600)
        for i in range(n):
            if k == 0:
                p += txt(x - 10, 60 + i * cw + 16, toks[i], 15, MUT, "end", mono=True)
            for j in range(n):
                p += rect(
                    x + j * cw,
                    60 + i * cw,
                    cw - 1,
                    cw - 1,
                    V,
                    op=max(0.04, min(1, M[i][j])),
                )
        p += txt(x, 60 + n * cw + 36, f"mean weight there: {mean}", 22, MUT)
        g += p if k == 0 else build(p)
    j = line(1440, 225, 1500, 225, MUT, 2.5, marker="g")
    j += opbox(1510, 225, "concat", 200, 64, 26)
    j += line(1610, 260, 1610, 320, MUT, 2.5, marker="g")
    j += opbox(1510, 356, "Linear", 200, 64, 26)
    j += txt(1610, 430, "16 heads × 64", 22, MUT, "middle")
    j += txt(1610, 458, "= 1,024 again", 22, MUT, "middle")
    g += build(j)
    return slide(
        "multi-head",
        3,
        ["4.6"],
        'Every head learns its own <span class="v">pattern</span>',
        g,
        "On its own 64 of the 1,024 numbers, every head of bge weighs the tokens in its own way: "
        "the token before, the token after, the end of the text.",
        "Three of the 16 heads of bge-large in layer 10, on one sentence; rows are the tokens that look (notebook 4.2.6).",
        h=480,
    )


def llm_block():
    y = 190
    g = txt(0, y + 9, "(L, D)", 24, MUT, mono=True)
    g += line(100, y, 150, y, MUT, 2.5, marker="g")
    g += opbox(160, y, "LayerNorm", 200, 64, 24)
    g += line(360, y, 400, y, MUT, 2.5, marker="g")
    g += opbox(410, y, "attention", 220, 72, 28)
    g += line(630, y, 672, y, MUT, 2.5, marker="g")
    g += circ(690, y, 18, BG, INK, 2.5) + txt(690, y + 9, "+", 28, INK, "middle", 600)
    g += line(708, y, 750, y, MUT, 2.5, marker="g")
    g += opbox(760, y, "LayerNorm", 200, 64, 24)
    g += line(960, y, 1000, y, MUT, 2.5, marker="g")
    g += opbox(1010, y, "MLP", 160, 72, 28)
    g += line(1170, y, 1212, y, MUT, 2.5, marker="g")
    g += circ(1230, y, 18, BG, INK, 2.5) + txt(1230, y + 9, "+", 28, INK, "middle", 600)
    g += line(1248, y, 1290, y, MUT, 2.5, marker="g")
    g += txt(1300, y + 9, "(L, D)", 24, MUT, mono=True)
    g += poly(
        [(130, y), (130, y - 90), (690, y - 90), (690, y - 20)], MUT, 2.5, marker="g"
    )
    g += poly(
        [(730, y), (730, y - 90), (1230, y - 90), (1230, y - 20)], MUT, 2.5, marker="g"
    )
    g += txt(410, y - 104, "skip", 22, MUT, "middle") + txt(
        980, y - 104, "skip", 22, MUT, "middle"
    )
    g += rect(120, y - 140, 1140, 230, "none", INK, 2, dash="10 8")
    g += txt(120, y + 124, "one block", 24, INK, weight=600)
    st = ""
    for i in range(7):
        st += rect(1470 + i * 10, y - 110 + i * 22, 180, 40, BG if i < 6 else PT, P, 2)
    st += txt(1580, y + 120, "× 24 in bge-large", 26, P, "middle", 600)
    st += txt(1580, y + 156, "× 96 in GPT-3", 26, P, "middle", 600)
    g += st
    tags = [
        (0, 110, "positions: RoPE", "Su et al. 2021"),
        (480, 520, "attention in tiles: FlashAttention", "Dao et al. 2022"),
        (960, 1090, "MLP → mixture of experts (lesson 3)", "Fedus et al. 2022"),
    ]
    t = ""
    for x, tx, name, cite in tags:
        t += line(tx, y + 44 if tx > 200 else y + 10, tx, 400, OK[2], 2, dash="5 4")
        t += rect(x, 400, 440, 92, BG, OK[2], 2.5)
        t += txt(x + 20, 438, name, 24, INK, weight=600) + txt(
            x + 20, 474, cite, 22, MUT
        )
    g += build(t)
    return slide(
        "llm-block",
        3,
        [],
        'One block, stacked: the core of <span class="v">today’s language models</span>',
        g,
        "Large language models stack this block, dozens of times. "
        "Since 2017 its parts have been improved; the block itself has stayed.",
        "The block: Vaswani et al. 2017. GPT-3: Brown et al. 2020.",
        h=510,
    )


def one_step():
    n, cw, x0 = 48, 29, 170
    g = ""
    for k, (name, y) in enumerate((("state", 90), ("attention", 300))):
        r = txt(0, y + 30, name, 30, INK, weight=600)
        r += txt(x0, y - 16, "ready at tick", 20, MUT)
        r += row_cells(x0, y, n, cw, 44, hot=(2, 45))
        for i in range(n):
            t = str(i + 1) if k == 0 else "1"
            r += txt(
                x0 + i * cw + cw / 2,
                y + 28,
                t,
                14,
                BG if i in (2, 45) else INK,
                "middle",
                mono=True,
            )
        r += txt(
            x0 + n * cw + 18,
            y + 30,
            "48 ticks" if k == 0 else "1 tick",
            26,
            V if k else INK,
            weight=600,
        )
        if k == 0:
            for i in range(n - 1):
                r += arc(
                    x0 + i * cw + cw / 2 + 4,
                    x0 + (i + 1) * cw + cw / 2 - 4,
                    y + 48,
                    -5,
                    MUT,
                    1.5,
                )
        g += r if k == 0 else build(r)
    return slide(
        "one-step",
        3,
        ["4.4"],
        'A state computes one position after another, attention <span class="v">all at once</span>',
        g,
        "A state must finish position 44 before it can start position 45. "
        "Attention computes all 48 positions in one matrix product, in parallel.",
        h=380,
    )


def long_context():
    n, cw = 16, 20
    xs = (100, 700, 1300)
    g = ""
    specs = [
        (
            "compute it in tiles",
            [
                "FlashAttention",
                "Dao et al. 2022",
                "memory O(L) · compute O(L²)",
                "the exact (L, L), a tile at a time, never stored whole",
            ],
        ),
        (
            "skip the pairs far apart",
            [
                "a sliding window",
                "Beltagy et al. 2020; Mistral 7B, Jiang et al. 2023",
                "memory O(L·w) · compute O(L·w)",
                "each row sees its w neighbours; the rest gets weight 0",
            ],
        ),
        (
            "spread it over GPUs",
            [
                "Ring Attention",
                "Liu et al. 2023",
                "compute O(L²), split over GPUs",
                "keys and values go round the ring of GPUs",
            ],
        ),
    ]
    for k, (head, notes) in enumerate(specs):
        x = xs[k]
        p = txt(x, 40, head, 28, INK, weight=600)
        for i in range(n):
            for j in range(n):
                if k == 0:
                    hot = i // 4 == 1 and j // 4 == 2
                    p += rect(
                        x + j * cw,
                        70 + i * cw,
                        cw - 1,
                        cw - 1,
                        V if hot else PT,
                        op=1 if hot else 0.8,
                    )
                elif k == 1:
                    if abs(i - j) <= 2:
                        p += rect(x + j * cw, 70 + i * cw, cw - 1, cw - 1, V, op=0.8)
                    else:
                        p += rect(x + j * cw, 70 + i * cw, cw - 1, cw - 1, BG, RULE, 1)
                else:
                    p += rect(
                        x + j * cw, 70 + i * cw, cw - 1, cw - 1, OK[i // 4], op=0.75
                    )
        if k == 0:
            for t in range(1, 4):
                p += line(x + t * 4 * cw, 70, x + t * 4 * cw, 70 + n * cw, INK, 2)
                p += line(x, 70 + t * 4 * cw, x + n * cw, 70 + t * 4 * cw, INK, 2)
        if k == 2:
            for s in range(4):
                p += txt(x + n * cw + 14, 70 + s * 4 * cw + 48, f"GPU {s + 1}", 20, MUT)
        p += txt(x, 70 + n * cw + 44, notes[0], 24, INK, weight=600)
        p += txt(x, 70 + n * cw + 76, notes[1], 20, MUT)
        p += txt(x, 70 + n * cw + 110, notes[2], 22, V, mono=True)
        p += txt(x, 70 + n * cw + 142, notes[3], 19, MUT)
        g += p if k == 0 else build(p)
    return slide(
        "long-context",
        3,
        ["4.4"],
        'Long context windows: never the whole <span class="v">(L, L)</span> at once',
        g,
        "Compute the matrix tile by tile, skip the pairs far apart, or spread it over many GPUs. "
        "Only skipping pairs makes the work smaller, and then a position no longer sees every other one.",
        h=560,
    )


def padding_mean():
    n, cw, ch, x0 = 13, 58, 46, 230
    docs = (1, 5, 12, 13)
    g = txt(x0, 28, "a batch, padded to 13 chunks", 24, INK, weight=600)
    for k, c in enumerate(docs):
        y = 56 + k * 66
        g += txt(x0 - 16, y + 32, f"{c} chunk{'s' if c > 1 else ''}", 24, INK, "end")
        for i in range(n):
            if i < c:
                g += rect(x0 + i * cw + 3, y, cw - 6, ch, P, op=0.85)
            else:
                g += rect(x0 + i * cw + 3, y, cw - 6, ch, BG, GREY, 2, dash="5 4")
                g += txt(
                    x0 + i * cw + cw / 2, y + 30, "0", 20, GREY, "middle", mono=True
                )
    g += rect(x0 - 2, 52, n * cw + 4, ch + 8, "none", V, 3)
    m = txt(x0 - 16, 400, "its mask", 22, MUT, "end")
    for i in range(n):
        m += rect(x0 + i * cw + 3, 372, cw - 6, 40, BG, MUT, 1.5)
        m += txt(
            x0 + i * cw + cw / 2,
            400,
            "1" if i == 0 else "0",
            20,
            INK,
            "middle",
            mono=True,
        )
    ax, L = 1100, 480
    g += txt(ax, 28, "the 1-chunk document", 24, INK, weight=600)
    g += line(ax, 100, ax + L, 100, P, 6, marker="p") + txt(
        ax, 140, "v, its one chunk", 24, P
    )
    g += build(
        line(ax, 210, ax + L / 13, 210, V, 6, marker="v")
        + txt(ax + L / 13 + 24, 218, "plain mean: v / 13", 26, V, weight=600)
    )
    g += build(
        line(ax, 320, ax + L, 320, OK[2], 6, marker="ok")
        + txt(ax, 360, "masked mean: v, divided by 1 real chunk", 26, OK[2], weight=600)
        + m
    )
    return slide(
        "padding-mean",
        4,
        ["4.9"],
        'A plain mean over padding pulls a short document <span class="v">towards zero</span>',
        g,
        "Padding fills every document up to 13 chunks with zero vectors. A plain mean counts them, "
        "so the one-chunk document shrinks to v / 13; the masked mean divides by the real chunks.",
        "The batch of notebook 4.3.3: documents of 1, 5, 12 and 13 chunks.",
        h=430,
    )


def bpe_merges():
    g = txt(0, 30, "1 · clean", 28, INK, weight=600)
    for i, s in enumerate(("Court", "court,", "(court)")):
        g += tok(0, 64 + i * 72, s, 150, GREYT, GREY, size=24, mono=True)
        g += line(156, 90 + i * 72, 250, 162, MUT, 2, marker="g")
    g += tok(262, 136, "court", 130, PT, P, size=24, mono=True)
    g += txt(0, 330, "distinct words", 22, MUT) + txt(
        0, 358, "in 100 opinions:", 22, MUT
    )
    g += txt(0, 398, "38,610 → 17,328", 26, INK, weight=600, mono=True)
    x0 = 520
    g += build(
        txt(
            x0,
            30,
            "2 · start from letters, merge the most frequent pair",
            28,
            INK,
            weight=600,
        )
    )
    rows = [
        ("0", ["t", "##h", "##e", "c", "##o", "##u", "##r", "##t"]),
        ("1", ["th", "##e", "c", "##o", "##u", "##r", "##t"]),
        ("2", ["the", "c", "##o", "##u", "##r", "##t"]),
        ("50", ["the", "c", "##ou", "##r", "##t"]),
        ("74", ["the", "court"]),
    ]
    # what happens between a row and the next, and after the last
    notes = [
        ("count the frequencies of pairs:", "t + ##h, 625,050 times"),
        ("now the frequency of", "th + ##e is the highest"),
        ("merge the most frequent", "pair, again and again"),
        ("court is one token; the alphabet", "stays, as a backup: a, b, c, …"),
    ]
    for k, (m, toks) in enumerate(rows):
        y = 64 + k * 80
        r = txt(x0 + 90, y + 34, f"merge {m}", 22, MUT, "end", mono=True)
        xx = x0 + 110
        for t in toks:
            w = 26 + 15 * len(t)
            r += tok(xx, y, t, w, PT, P, size=22, h=48, mono=True)
            xx += w + 8
        if k >= 1:
            a, b = notes[k - 1]
            ny = y - 40 if k < 4 else y + 4
            if k < 4:
                r += line(1240, ny - 4, 1240, ny + 30, V, 2.5, marker="v")
            r += txt(1264, ny + 4, a, 22, V, weight=600)
            r += txt(1264, ny + 32, b, 22, V, weight=600, mono=k <= 2)
        g += build(r)
    return slide(
        "bpe-merges",
        2,
        ["4.1"],
        'Byte-pair encoding: merge the <span class="v">most frequent pair</span>',
        g,
        "Cleaning makes Court, court, and (court) one word. Then start from letters and merge the pair "
        "that occurs most often, again and again: every merge adds one token to the vocabulary.",
        "Pairs counted in 1,000 opinions of train (notebook 4.1.3).",
        h=460,
    )


def bpe_certiorari():
    rows = [
        ("0", ["c", "##e", "##r", "##t", "##i", "##o", "##r", "##a", "##r", "##i"]),
        ("50", ["c", "##er", "##t", "##i", "##or", "##ar", "##i"]),
        ("500", ["cert", "##i", "##or", "##ar", "##i"]),
        ("1,326", ["certiorari"]),
    ]
    g = txt(0, 30, "our vocabulary, built on the Opinions corpus", 28, INK, weight=600)
    for k, (m, toks) in enumerate(rows):
        y = 60 + k * 74
        r = txt(150, y + 34, f"merge {m}", 22, MUT, "end", mono=True)
        xx = 170
        for t in toks:
            w = 26 + 15 * len(t)
            r += tok(
                xx,
                y,
                t,
                w,
                V if len(toks) == 1 else PT,
                V if len(toks) == 1 else P,
                BG if len(toks) == 1 else INK,
                size=22,
                h=48,
                mono=True,
            )
            xx += w + 8
        g += r
    x1 = 1120
    b = txt(x1, 30, "bge, built on general English", 28, INK, weight=600)
    xx = x1
    for t in ("ce", "##rti", "##ora", "##ri"):
        w = 26 + 15 * len(t)
        b += tok(xx, 60, t, w, PT, P, size=22, h=48, mono=True)
        xx += w + 8
    b += txt(x1, 150, "certiorari: 4 pieces", 24, MUT)
    b += tok(x1, 208, "guitar", 116, PT, P, size=22, h=48, mono=True)
    b += txt(x1, 298, "guitar: one token", 24, MUT)
    b += txt(x1, 336, "in our merges: never", 24, V, weight=600)
    g += build(b)
    d = rect(0, 380, 1040, 96, BG, MUT, 2)
    d += txt(20, 418, "certiorari", 24, INK, weight=600, mono=True)
    d += txt(
        190, 418, "the order by which the Supreme Court agrees to hear a case;", 22, INK
    )
    d += txt(
        20,
        454,
        "a term we only see in legal texts: 1,435 times in 1,000 opinions",
        22,
        MUT,
    )
    g += d
    return slide(
        "bpe-certiorari",
        2,
        ["4.1"],
        'BPE learns from the corpus <span class="v">which tokens to merge</span>',
        g,
        "Trained on our corpus, BPE meets certiorari often enough to merge it into one token at merge 1,326, "
        "well within the budget of our vocabulary of 16,000 tokens. "
        "bge built its vocabulary on general English: four pieces for certiorari, one for guitar.",
        "BPE trained on 1,000 opinions of train (notebook 4.1.3).",
        h=490,
    )


def parts():
    return {
        1: divider(
            "part-why",
            1,
            "why attention",
            'Why <span class="v">attention</span>',
            [
                (
                    "assumptions about the data",
                    "attention makes assumptions about the underlying geometry of the data",
                ),
                (
                    "data as a hologram",
                    (
                        "attention integrates all information from the full context window "
                        "into every single token, just like a hologram"
                    ),
                ),
                (
                    "showcase",
                    (
                        "we create a toy problem to illustrate how attention outperforms "
                        "other approaches"
                    ),
                ),
            ],
        ),
        2: divider(
            "part-tokens",
            2,
            "tokens",
            'From text to <span class="v">tokens</span>',
            [
                ("subwords", "between letters and words, learned with BPE"),
                ("a diagram", "from a text to its next token"),
                ("the window", "a number of tokens, not of words"),
            ],
        ),
        3: divider(
            "part-attention",
            3,
            "attention",
            '<span class="v">Attention</span>',
            [
                ("the formula", "query, key, value, softmax, sum"),
                ("order, masks, heads", "what the formula needs around it"),
                ("why and what it costs", "one step, all at once, L²"),
            ],
        ),
        5: divider(
            "part-rerank",
            5,
            "retrieve and rerank",
            'Retrieve and <span class="v">rerank</span>',
            [
                ("retrieve", "every text one vector, once; the cosine to the question"),
                (
                    "rerank",
                    "question and text together in one window, for the top only",
                ),
            ],
        ),
        4: divider(
            "part-long",
            4,
            "long documents",
            'Long <span class="v">documents</span>',
            [
                ("chunks", "a document longer than the window"),
                ("padding", "documents of unequal length in one batch"),
                ("one vector", "chunk, cache, pad, aggregate"),
            ],
        ),
        6: divider(
            "part-streams",
            6,
            "two streams",
            'Two streams, and <span class="v">your design</span>',
            [
                ("a designed feature", "58 legal patterns beside bge's vectors"),
                ("what a stream adds", "the same model, with and without it"),
                ("your design", "where attention pays (exercise 4.6)"),
            ],
        ),
    }


def retrieve_rerank():
    g = txt(0, 30, "1 · retrieve", 28, INK, weight=600)
    for i in range(6):
        g += rect(i * 10, 50 + i * 8, 200, 44, BG, P, 2)
    g += txt(120, 150, "39,056 chunks", 22, INK, "middle", 600)
    g += txt(120, 176, "of 1,400 opinions", 22, MUT, "middle")
    g += line(270, 90, 320, 90, MUT, 2.5, marker="g")
    g += opbox(330, 90, "bge, once", 180, 60, 26)
    g += line(510, 90, 556, 90, MUT, 2.5, marker="g")
    for i in range(6):
        g += vec(570, 58 + i * 13, P, 0.85, 6, 28, 9)
    g += txt(570, 150, "(39,056, 1024)", 22, P, mono=True)
    g += txt(570, 176, "the cache", 22, MUT)
    g += tok(
        0,
        210,
        "Can the police use a thermal imaging device to look into a home without a warrant?",
        900,
        BG,
        INK,
        size=22,
        h=48,
    )
    g += line(906, 234, 950, 234, MUT, 2.5, marker="g")
    g += opbox(960, 234, "bge", 90, 52, 24)
    g += line(1050, 234, 1084, 234, MUT, 2.5, marker="g")
    g += vec(1094, 234, OK[0], 0.95, 6, 28, 28)
    g += line(790, 90, 1250, 90, MUT, 2.5) + line(
        1250, 90, 1300, 140, MUT, 2.5, marker="g"
    )
    g += line(1264, 234, 1300, 190, MUT, 2.5, marker="g")
    g += opbox(1310, 165, "cosine", 150, 60, 26)
    g += txt(1385, 230, "10 ms", 22, MUT, "middle", mono=True)
    g += txt(1385, 258, "(39,056,) scores", 20, MUT, "middle", mono=True)
    g += txt(1178, 206, "(1024,)", 20, MUT, "middle", mono=True)
    g += line(1460, 165, 1510, 165, MUT, 2.5, marker="g")
    g += txt(1520, 174, "top 20", 26, INK, weight=600)
    g += txt(1520, 204, "20 chunk ids", 20, MUT, mono=True)
    x0, cw = 260, 56
    rule = {3, 9, 15}
    c = txt(0, 340, "cosine order", 26, INK, weight=600)
    for i in range(20):
        hot = (i + 1) in rule
        c += tok(
            x0 + i * cw,
            312,
            str(i + 1),
            cw - 6,
            V if hot else PT,
            V if hot else P,
            BG if hot else INK,
            size=20,
            h=40,
            mono=True,
        )
    c += txt(
        x0,
        296,
        "1: the end, “It is so ordered” and notes · 2: the Government’s argument, rejected",
        22,
        MUT,
    )
    g += build(c)
    r = txt(0, 488, "reranker", 26, V, weight=600) + txt(
        0, 516, "20 passes, 0.3 s", 22, MUT, mono=True
    )
    for i, src in enumerate((3, 15, 9)):
        r += poly(
            [
                (x0 + (src - 1) * cw + (cw - 6) / 2, 356),
                (x0 + i * cw + (cw - 6) / 2, 456),
            ],
            V,
            2.5,
            marker="v",
        )
    for i in range(20):
        if i < 3:
            r += tok(
                x0 + i * cw,
                460,
                str((3, 15, 9)[i]),
                cw - 6,
                V,
                V,
                BG,
                size=20,
                h=40,
                mono=True,
            )
        else:
            r += tok(x0 + i * cw, 460, "", cw - 6, PT, P, size=20, h=40)
    r += txt(
        x0 + 3 * cw + 10,
        530,
        "the three chunks that state the rule come first",
        22,
        V,
        weight=600,
    )
    g += build(r)
    return slide(
        "retrieve-rerank",
        5,
        ["4.7"],
        'Retrieve and <span class="v">rerank</span>',
        g,
        "The cosine to every stored chunk takes the top 20, all from the right opinion, but the rule only at rank 3. "
        "The reranker reads the question and each of the 20 together, and puts the rule first.",
        "Kyllo v. United States (2001); the SCOTUS test split, bge and cross-encoder/ms-marco-MiniLM-L-6-v2 (notebook 4.4).",
        h=550,
    )


def passes():
    g = txt(0, 34, "bge: question and chunk apart", 28, INK, weight=600)
    g += tok(0, 64, "question", 160, BG, INK, size=22, h=44)
    g += line(166, 86, 210, 86, MUT, 2.5, marker="g") + opbox(
        220, 86, "bge", 90, 48, 22
    )
    g += line(310, 86, 350, 86, MUT, 2.5, marker="g") + vec(
        360, 86, OK[0], 0.95, 5, 24, 24
    )
    g += tok(0, 128, "chunk", 160, PT, P, size=22, h=44)
    g += line(166, 150, 210, 150, MUT, 2.5, marker="g") + opbox(
        220, 150, "bge", 90, 48, 22
    )
    g += line(310, 150, 350, 150, MUT, 2.5, marker="g") + vec(
        360, 150, P, 0.95, 5, 24, 24
    )
    g += txt(500, 156, "made once, stored", 22, MUT)
    g += txt(
        0, 214, "a new question: 1 pass + 39,056 cosines, 10 ms", 24, OK[2], weight=600
    )
    x1 = 900
    b = txt(x1, 34, "reranker: question and chunk together", 28, INK, weight=600)
    b += tok(x1, 96, "[CLS] question [SEP] chunk [SEP]", 420, PT, V, size=22, h=44)
    b += line(x1 + 426, 118, x1 + 470, 118, MUT, 2.5, marker="g")
    b += opbox(x1 + 480, 118, "reranker", 150, 48, 22)
    b += line(x1 + 630, 118, x1 + 670, 118, MUT, 2.5, marker="g")
    b += txt(x1 + 680, 126, "score", 24, INK, weight=600)
    b += txt(x1, 184, "attention runs over both: nothing to store ahead", 22, MUT)
    b += txt(x1, 214, "a new question: a pass per chunk", 24, V, weight=600)
    g += build(b)
    x0, unit = 360, 1240 / 39056
    rows = (
        ("bge", 1, OK[2], "10 ms"),
        ("rerank the top 20", 20, P, "0.3 s"),
        ("rerank every chunk", 39056, V, "about 9 minutes"),
    )
    r = txt(0, 290, "passes per question", 26, INK, weight=600)
    for k, (name, n, col, t) in enumerate(rows):
        y = 312 + k * 70
        r += txt(0, y + 34, name, 24, col, weight=600)
        w = max(4, n * unit)
        r += rect(x0, y, w, 46, col, op=0.9)
        r += txt(
            x0 + w + 14 if k < 2 else x0 + w - 14,
            y + 32,
            f"{n:,} · {t}",
            24,
            INK if k < 2 else BG,
            "start" if k < 2 else "end",
            600,
            mono=True,
        )
    g += build(r)
    return slide(
        "passes",
        5,
        ["4.7"],
        'Why the reranker only reads <span class="v">the top 20</span>',
        g,
        "bge reads the question and every chunk apart, so the chunk vectors are made once and stored. "
        "The reranker reads them together, so every new question costs a pass per chunk: "
        "0.3 s for 20, about 9 minutes for all 39,056.",
        "Measured in notebook 4.4. That a reranker ranks better is the published rule of thumb (MS MARCO, Bajaj et al. 2016).",
        h=530,
    )


# ---------------------------------------------------------------- part 6
STREAM_E, STREAM_R = OK[1], OK[0]  # embedding, regex: the colours of notebook 4.5


def bits(x, y, vals, cw=34, ch=40, col=STREAM_R):
    """A 0/1 vector as cells, the ones filled, centred on y."""
    g = ""
    for i, v in enumerate(vals):
        g += rect(x + i * cw, y - ch / 2, cw - 4, ch, col if v else BG, col, 2)
        g += txt(
            x + i * cw + (cw - 4) / 2,
            y + 8,
            str(v),
            20,
            BG if v else MUT,
            "middle",
            600,
            mono=True,
        )
    return g


def designed_feature():
    g = rect(0, 40, 560, 270, BG, MUT, 2)
    lines = [
        ("On writ of ", ("certiorari", "certiorari"), "."),
        ("The search violated the ", ("Fourth Amendment", "amend:fourth"), ";"),
        ("see Mapp v. Ohio, ", ("367 U.S. 643", "cite:US"), "."),
        ("", ("Reversed", "reversed"), "."),
    ]
    for k, (pre, (hit, _), post) in enumerate(lines):
        y = 100 + k * 62
        g += (
            f'<text x="24" y="{y}" font-family="{SANS}" font-size="26" fill="{INK}">{pre}'
            f'<tspan fill="{STREAM_R}" font-weight="700">{hit}</tspan>{post}</text>'
        )
    g += txt(0, 26, "one chunk of an opinion (512 tokens)", 24, MUT)
    # the learned stream
    x0 = 700
    e = line(570, 130, x0 - 10, 130, MUT, 2.5, marker="g")
    e += opbox(x0, 130, "bge", 120, 56, 26)
    e += line(x0 + 124, 130, x0 + 170, 130, MUT, 2.5, marker="g")
    e += "".join(
        rect(
            x0 + 180 + i * 26,
            110,
            22,
            40,
            STREAM_E,
            op=0.25 + 0.7 * ((i * 37) % 11) / 10,
        )
        for i in range(16)
    )
    e += txt(x0 + 180 + 16 * 26 + 10, 140, "…", 30, MUT)
    e += txt(
        x0 + 180,
        186,
        "1,024 numbers, learned: nobody can read them",
        22,
        STREAM_E,
        weight=600,
    )
    g += build(e)
    # the designed stream
    names = [
        "certiorari",
        "amend:fourth",
        "cite:US",
        "reversed",
        "antitrust",
        "double jeopardy",
    ]
    r = line(570, 270, x0 - 10, 270, MUT, 2.5, marker="g")
    r += opbox(x0, 270, "58 regexes", 160, 56, 24)
    r += line(x0 + 164, 270, x0 + 200, 270, MUT, 2.5, marker="g")
    vals = [1, 1, 1, 1, 0, 0]
    cw = 60
    r += bits(x0 + 210, 270, vals, cw=cw, ch=40)
    r += txt(x0 + 210 + 6 * cw + 10, 280, "…", 30, MUT)
    for i, n in enumerate(names):
        cx = x0 + 210 + i * cw + (cw - 4) / 2
        r += f'<text x="{cx:.0f}" y="306" font-family="{MONO}" font-size="18" fill="{MUT}" text-anchor="end" transform="rotate(-35 {cx:.0f} 306)">{n}</text>'
    r += txt(
        x0 + 210,
        440,
        "58 numbers, designed: a person chose each pattern",
        22,
        STREAM_R,
        weight=600,
    )
    g += build(r)
    s = txt(0, 510, "every chunk:", 24, INK, weight=600)
    s += txt(170, 510, "(C, 1024)", 26, STREAM_E, weight=600, mono=True)
    s += txt(340, 510, "and", 24, MUT)
    s += txt(400, 510, "(C, 58)", 26, STREAM_R, weight=600, mono=True)
    s += txt(540, 510, "· the same C chunks, row k is the same 512 tokens", 24, MUT)
    g += build(s)
    return slide(
        "designed-feature",
        6,
        ["4.11"],
        'A <span class="v">designed feature</span> beside the embedding',
        g,
        "A designed feature is a number a person chose to measure: here 58 legal patterns, found with regular expressions in every chunk. "
        "An opinion becomes two matrices with one row per chunk: (C, 1024) from bge and (C, 58) of zeros and ones.",
        "A schematic chunk; the patterns are those of legal_patterns.py (notebook 4.5.1). The pattern counts are published as huggingface.co/datasets/pttrn-io/scotus-512-51-regex.",
        h=530,
    )


def fusion():
    w, xe, xr = 330, 260, 1000
    g = ""
    for x, col, head, rows in (
        (
            xe,
            STREAM_E,
            "embedding stream",
            [
                ("(B, C, 1024) + mask", None),
                ("Projection", "1024 → 64, every chunk"),
                ("(B, C, 64)", None),
                ("masked mean", "over the real chunks"),
                ("(B, 64)", None),
            ],
        ),
        (
            xr,
            STREAM_R,
            "regex stream",
            [
                ("(B, C, 58) + mask", None),
                ("masked mean", "the share of chunks per pattern"),
                ("(B, 58)", None),
                ("standardise", "mean and std of training"),
                ("(B, 58)", None),
            ],
        ),
    ):
        g += rect(x, 0, w, 54, col, op=0.9) + txt(
            x + w / 2, 36, head, 26, BG, "middle", 600
        )
        y = 70
        for label, sub in rows:
            if sub is None:
                g += txt(x + w / 2, y + 24, label, 22, col, "middle", 600, mono=True)
                y += 40
            else:
                g += line(x + w / 2, y - 12, x + w / 2, y + 4, MUT, 2, marker="g")
                g += rect(x, y + 8, w, 56, BG, col, 2.5) + txt(
                    x + w / 2, y + 36, label, 24, INK, "middle", 600
                )
                g += txt(x + w / 2, y + 58, sub, 18, MUT, "middle")
                y += 84
                g += line(x + w / 2, y - 12, x + w / 2, y + 2, MUT, 2, marker="g")
    j = line(xe + w / 2, 400, 760, 448, MUT, 2.5, marker="g") + line(
        xr + w / 2, 400, 920, 448, MUT, 2.5, marker="g"
    )
    j += opbox(690, 476, "Concatenate2D", 300, 56, 26)
    j += txt(1010, 484, "(B, 64 + 58) = (B, 122)", 24, INK, weight=600, mono=True)
    j += line(840, 506, 840, 534, MUT, 2.5, marker="g")
    j += opbox(690, 564, "Projection 122 → 13", 300, 56, 24)
    j += txt(1010, 572, "13 scores per opinion", 24, INK, weight=600)
    j += txt(0, 484, "the fusion:", 26, V, weight=600)
    g += build(j)
    return slide(
        "fusion",
        6,
        ["4.11"],
        'Two streams, one <span class="v">fusion</span>',
        g,
        "Each stream goes through its own branch to one vector per opinion. "
        "Joining the two vectors is the fusion: 64 + 58 = 122 numbers, and a linear head makes 13 scores.",
        "In vectormesh: Parallel for the two branches, then Concatenate2D (notebook 4.5.2).",
        h=610,
    )


def stream_scores():
    x0, x1 = 420, 1600
    sx = lambda f: x0 + (x1 - x0) * f / 0.8
    g = line(x0, 370, x1 + 20, 370, MUT, 2.5, marker="g")
    for t in (0, 0.2, 0.4, 0.6, 0.8):
        g += line(sx(t), 370, sx(t), 380, MUT, 2) + txt(
            sx(t), 410, f"{t:.1f}", 22, MUT, "middle"
        )
    g += txt(x1 + 20, 450, "test macro F1 →", 24, MUT, "end")
    rows = [
        ("a model that knows nothing", 0.03, 0, GREY, "≈ 0.03"),
        ("regex alone", 0.390, 0, STREAM_R, "0.390"),
        ("embedding alone", 0.673, 0.008, STREAM_E, "0.673 ± 0.008"),
        ("both streams", 0.677, 0.007, OK[3], "0.677 ± 0.007"),
    ]
    for k, (name, m, sd, col, lab) in enumerate(rows):
        y = (40, 120, 200, 254)[k]
        r = line(x0, y, x1, y, RULE, 1.5, dash="4 6")
        r += txt(x0 - 24, y + 9, name, 26, col if col != GREY else MUT, "end", 600)
        if sd:
            r += line(sx(m - sd), y, sx(m + sd), y, col, 5)
        r += circ(sx(m), y, 13, col)
        r += txt(
            sx(m) + (24 if m < 0.6 else -24),
            y - 22,
            lab,
            22,
            INK,
            "start" if m < 0.6 else "end",
            600,
            mono=True,
        )
        g += build(r)
    s = (
        line(sx(0.665), 244, sx(0.684), 244, STREAM_E, 3)
        + line(sx(0.665), 234, sx(0.665), 254, STREAM_E, 3)
        + line(sx(0.684), 234, sx(0.684), 254, STREAM_E, 3)
    )
    s += txt(
        sx(0.665) - 16,
        252,
        "three seeds of the embedding alone: 0.665 to 0.684",
        22,
        STREAM_E,
        "end",
    )
    g += build(s)
    return slide(
        "stream-scores",
        6,
        ["4.11"],
        'Beside bge, the patterns add <span class="v">nothing visible</span>',
        g,
        "Alone, the 58 patterns score far above a model that knows nothing. "
        "Beside bge they add nothing you can see: the seeds of one model lie further apart than the two means.",
        "Mean ± std over seeds 0–2 (notebook 4.5.3). A model that always calls the largest area: F1 0.33 there, 0 on the other twelve, 0.33 / 13 ≈ 0.03.",
        h=460,
    )


def already_carried():
    x0, x1 = 600, 1600
    sx = lambda f: x0 + (x1 - x0) * f
    g = txt(
        0,
        30,
        "a linear layer, 1024 → 58, reads bge's vector of a chunk: which patterns are in it?",
        26,
        INK,
        weight=600,
    )
    g += line(x0, 380, x1 + 20, 380, MUT, 2.5, marker="g")
    for t in (0, 0.25, 0.5, 0.75, 1):
        g += line(sx(t), 380, sx(t), 390, MUT, 2) + txt(
            sx(t), 420, f"{t:.0%}", 22, MUT, "middle"
        )
    g += txt(x1 + 20, 456, "precision at k on the test chunks →", 24, MUT, "end")
    rows = [
        (
            "about the subject",
            "amendments, doctrine",
            0.008,
            0.68,
            OK[4],
            "0.8%",
            "68%",
        ),
        ("about the form", "citations, procedure", 0.06, 0.41, OK[1], "6%", "41%"),
    ]
    for k, (name, sub, guess, found, col, lg, lf) in enumerate(rows):
        y = 130 + k * 150
        r = txt(x0 - 30, y + 2, name, 28, col, "end", 600) + txt(
            x0 - 30, y + 34, sub, 22, MUT, "end"
        )
        r += line(sx(guess), y, sx(found), y, col, 4, op=0.7)
        r += f'<circle cx="{sx(guess):.1f}" cy="{y}" r="11" fill="{BG}" stroke="{col}" stroke-width="3"/>'
        r += circ(sx(found), y, 14, col)
        r += txt(sx(guess) - 12, y + 44, f"a guess {lg}", 22, MUT, "start")
        r += txt(sx(found), y + 44, f"median {lf}", 22, col, "middle", 600)
        g += build(r)
    n = ""
    for name, v, dy in (
        ("Fourth Amendment", 0.73, -34),
        ("antitrust", 0.72, -64),
        ("freedom of speech", 0.31, -34),
    ):
        n += circ(sx(v), 130, 7, OK[4])
        n += line(sx(v), 130 - 10, sx(v), 130 + dy + 8, OK[4], 1.5)
        n += txt(sx(v), 130 + dy, f"{name} {v:.0%}", 22, INK, "middle")
    g += build(n)
    return slide(
        "already-carried",
        6,
        ["4.11"],
        'bge already carries <span class="v">the patterns</span>',
        g,
        "One linear layer reads from bge's vector of a chunk which patterns the chunk holds: a median of 68% for the patterns about the subject, where a guess finds 0.8%. "
        "The patterns come from the same words bge read, so beside bge they bring little that is new.",
        "Precision at k: of the k chunks the layer scores highest for a pattern, the share that holds it; k is the number of test chunks with the pattern (notebook 4.5.4).",
        h=470,
    )


def when_it_adds():
    g = txt(0, 30, "what an embedding cannot see", 28, INK, weight=600)
    cases = [
        (
            "text it never read",
            "past the window, data outside the text, what the aggregation throws away",
        ),
        ("the exact form of a string", "codes, amounts, statutes"),
        ("words it rarely saw", "terms that were rare in its training text"),
    ]
    for k, (head, sub) in enumerate(cases):
        y = 60 + k * 104
        g += build(
            rect(0, y, 700, 88, BG, STREAM_R, 2.5)
            + txt(24, y + 38, head, 26, INK, weight=600)
            + txt(24, y + 70, sub, 20, MUT)
        )
    # the statute example
    x = 820
    e = txt(x, 30, "two citations, one number apart", 28, INK, weight=600)
    for k, (cite, area, col) in enumerate(
        (
            ("42 U.S.C. § 1983", "civil rights", OK[2]),
            ("26 U.S.C. § 61", "taxation", OK[3]),
        )
    ):
        y = 60 + k * 104
        e += rect(x, y, 300, 88, PT, P, 2) + txt(
            x + 150, y + 54, cite, 26, INK, "middle", 600, mono=True
        )
        e += line(x + 306, y + 44, x + 380, y + 44, MUT, 2.5, marker="g")
        e += txt(x + 394, y + 54, area, 28, col, weight=600)
    e += txt(
        x, 300, "to an embedding they read almost the same;", 22, STREAM_E, weight=600
    )
    e += txt(x, 330, "a regex tells them apart exactly", 22, STREAM_R, weight=600)
    g += build(e)
    h = rect(0, 392, 1720, 96, BG, MUT, 2)
    h += txt(24, 432, "hybrid search:", 26, V, weight=600)
    h += txt(230, 432, "a word search (BM25) beside a dense retriever", 26, INK)
    h += txt(
        24,
        468,
        "BM25 wins on highly selective keywords, the dense retriever on other wordings; together they beat either alone",
        22,
        MUT,
    )
    g += build(h)
    return slide(
        "when-it-adds",
        6,
        ["4.11"],
        'When a second stream <span class="v">does add</span>',
        g,
        "A designed feature adds where it carries what the embedding does not. "
        "Search engines do this every day: a word search beside a dense retriever.",
        "Karpukhin et al. 2020, sec. 5.3 (BM25 and dense retrieval); Chen et al. 2022 (the hybrid beats either alone, most clearly out of domain). "
        "vectormesh: RegexVectorizer, ChunkedRegexVectorizer.",
        h=500,
    )


def where_attention():
    stages = [
        ("chunk", "512 tokens", None, None),
        ("bge", "(C, 1024)", "1", "within a chunk: 24 layers, done"),
        ("Projection", "(C, 64)", None, None),
        ("attention", "(C, 64)", "2", "across chunks: 4 heads, +16,640 parameters"),
        ("aggregate", "(64,)", "3", "a weighted mean: one query, +65 parameters"),
        ("Linear", "13 scores", None, None),
    ]
    w, gap = 220, 64
    g = ""
    for k, (name, shape, mark, note) in enumerate(stages):
        x = k * (w + gap)
        if k == 0:
            g += rect(x, 60, w, 80, PT, P, 2.5) + txt(
                x + w / 2, 110, name, 26, INK, "middle", 600
            )
        else:
            g += line(x - gap + 4, 100, x - 6, 100, MUT, 2.5, marker="g")
            dash = "8 6" if mark in ("2", "3") else ""
            g += rect(x, 60, w, 80, BG, V if mark else MUT, 3, dash=dash) + txt(
                x + w / 2, 110, name, 26, V if mark else INK, "middle", 600
            )
        g += txt(x + w / 2, 176, shape, 22, MUT, "middle", mono=True)
    order = {"1": 0, "2": 1, "3": 2}
    notes = sorted(
        ((m, k, n) for k, (_, _, m, n) in enumerate(stages) if m),
        key=lambda t: order[t[0]],
    )
    for m, k, note in notes:
        x = k * (w + gap) + w / 2
        y = 250 + order[m] * 64
        a = circ(x, 40, 20, V) + txt(x, 49, m, 24, BG, "middle", 700)
        a += line(x, 196, x, y - 10, V, 1.5, dash="4 4")
        a += circ(x, y, 18, V) + txt(x, y + 8, m, 22, BG, "middle", 700)
        a += (
            txt(x + 32, y + 9, note, 24, INK)
            if x < 900
            else txt(x - 32, y + 9, note, 24, INK, "end")
        )
        g += build(a)
    d = txt(0, 480, "trained on 4,000 opinions:", 26, INK, weight=600)
    d += txt(
        360,
        480,
        "835 of the largest area, down to 1 of the smallest",
        26,
        V,
        weight=600,
    )
    g += build(d)
    return slide(
        "where-attention",
        7,
        ["4.12"],
        'Where does attention <span class="v">pay</span>?',
        g,
        "Within a chunk bge has already attended, with 24 layers. "
        "Across the chunks, attention adds parameters that 4,000 opinions must train, 835 for one area and 1 for another.",
        "The design of exercise 4.6 (exercises/designs.py): attention in bge only, in the aggregation, or across the chunks.",
        h=500,
    )


def your_study():
    qs = [
        ("Where does attention across chunks pay?", "attention, share"),
        (
            "What does the regex stream add for the small areas?",
            "regex, at a small and a large share",
        ),
        ("What does the number of chunks cost?", "max_chunks, with attention"),
    ]
    g = txt(0, 30, "start from a question", 28, INK, weight=600)
    for k, (q, axes) in enumerate(qs):
        y = 56 + k * 120
        g += build(
            rect(0, y, 860, 100, BG, V, 2.5)
            + txt(24, y + 42, q, 26, INK, weight=600)
            + txt(24, y + 80, f"search: {axes}", 22, MUT, mono=True)
        )
    x = 960
    steps = [
        ("exercises/designs.py", "read the design, add a stage"),
        ("exercises/study.py", "IDEA, EXPECTS, SPACE"),
        ("make study LESSON=4", "the search"),
        ("make optuna-dashboard", "read the runs"),
        ("make page LESSON=4", "your reading, in your words"),
        ("make share LESSON=4", "hand it in"),
    ]
    c = txt(x, 30, "the loop", 28, INK, weight=600)
    for k, (cmd, what) in enumerate(steps):
        y = 56 + k * 62
        c += rect(x, y, 400, 48, PT, P, 2) + txt(
            x + 16, y + 32, cmd, 20, INK, mono=True
        )
        c += txt(x + 420, y + 32, what, 22, MUT)
        if k:
            c += line(x + 200, y - 14, x + 200, y - 2, MUT, 2, marker="g")
    g += build(c)
    return slide(
        "your-study",
        7,
        ["4.12"],
        'Your study: <span class="v">where attention pays</span>',
        g,
        "Run part 1 of exercise 4.6 as it is handed out; part 2 is one study of your own in exercises/. "
        "Pick a question, search its axes, and read the runs before you hand them in.",
        "The nine steps are in docs/your-study.md, the same in every lesson.",
        h=440,
    )


# ---------------------------------------------------------------- assemble
KATEX = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body,{delimiters:[{left:'\\\\(',right:'\\\\)',display:false}]})"></script>
"""


def deck():
    d = parts()
    return "".join(
        [
            cover(),
            agenda(),
            d[1],
            bets(),
            far_apart(),
            far_apart_curves(),
            d[2],
            subword(),
            bpe_merges(),
            bpe_certiorari(),
            text_to_vectors(),
            chain(),
            context_window(),
            tokenizer_decides(),
            d[3],
            formula_qkv(),
            formula_scores(),
            one_word(),
            formula_sum(),
            weights_45(),
            no_order(),
            timestamp(),
            mask(),
            heads_split(),
            multi_head(),
            llm_block(),
            one_step(),
            cost(),
            long_context(),
            everywhere(),
            d[4],
            chunks(),
            chunk_cost(),
            padding_mean(),
            one_vector(),
            d[5],
            retrieve_rerank(),
            passes(),
            d[6],
            designed_feature(),
            fusion(),
            stream_scores(),
            already_carried(),
            when_it_adds(),
            where_attention(),
            your_study(),
        ]
    )


def frame(body, title, base="../"):
    src = (DECKS / "les2.html").read_text(encoding="utf-8")
    head = (
        src[: src.index("<section")]
        .replace("Lesson 2 · Kernels, state and gates", title)
        .replace('data-lesson="2"', 'data-lesson="4"')
    )
    head = head.replace("</head>", KATEX + "</head>", 1)
    head = head.replace(
        '<div id="stage">',
        f'<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>{MARKERS}</defs></svg>\n<div id="stage">',
        1,
    )
    tail = src[src.rindex("</section>") + len("</section>") :]
    cut = tail.index("<script>(function(){\n  // instruments")
    tail = tail[:cut] + "</body>\n</html>\n"
    page = head + body + tail
    if base != "../":
        page = page.replace('"../', f'"{base}')
    return page


def main():
    body = deck()
    (DECKS / "les4.html").write_text(
        frame(body, "Lesson 4 · Language and attention"), encoding="utf-8"
    )
    print(body.count("<section"), "slides")


if __name__ == "__main__":
    main()

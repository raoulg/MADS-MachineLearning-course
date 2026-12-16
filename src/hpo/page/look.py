"""How the pictures look: the course's palette, a student's colour and marker, and the
frame every block draws in."""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import NamedTuple

import plotly.graph_objects as go

PAPER = "#f2f3ef"
INK = "#111111"
MUTED = "#5a544d"
RULE = "#d6d9d1"
SURFACE = "#e8eae3"
BLUE = "#1d5a73"
BLUE_WASH = "#c9dde4"
ORANGE = "#c43a14"
GREY = "#9a958c"  # a run of nobody on the course list, the teacher's
FONT = "Outfit, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, Menlo, monospace"

# Okabe and Ito's hues, distinct for colour-blind readers. Black is the front's, and
# yellow does not read on the paper.
HUES = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")
# A lesson's hues: the six above and black, seven distinct hues for the seven lessons.
LESSON_HUES = (*HUES, "#000000")
SYMBOLS = (
    "circle", "square", "diamond", "triangle-up", "x", "cross", "star",
    "triangle-down", "pentagon",
)  # fmt: skip
# The light and the dark end of a grid's one hue, as RGB.
LIGHT, DARK = (228, 238, 242), (18, 70, 90)


class Look(NamedTuple):
    """A student's colour and marker, the same in every picture of every lesson."""

    colour: str
    symbol: str


NOBODY = Look(GREY, "circle-open")


def lesson_colour(lesson: object) -> str:
    """The hue of a lesson, the same in every picture: lesson 1 the first of `LESSON_HUES`,
    lesson 2 the second, and so on round the palette."""
    return LESSON_HUES[(int(str(lesson)) - 1) % len(LESSON_HUES)]


def wash(colour: str, share: float = 0.55) -> str:
    """`colour` lightened towards the paper by `share` (0 to 1): the lighter part of a
    bar in its own hue."""
    rgb = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
    paper = [int(PAPER[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(
        f"{round(c + (p - c) * share):02x}" for c, p in zip(rgb, paper, strict=True)
    )


def looks(logins: Iterable[str]) -> dict[str, Look]:
    """A colour and a marker per login, by its place in `logins`, the course's list in
    an order that only grows at its end: the same login gets the same look in every
    lesson, whoever else ran that lesson, and a login that joins later shifts nobody.
    No two of the first `len(HUES) * len(SYMBOLS)` logins share both."""
    ordered = list(dict.fromkeys(logins))
    n = len(HUES)
    return {
        login: Look(HUES[i % n], SYMBOLS[(i + i // n) % len(SYMBOLS)])
        for i, login in enumerate(ordered)
    }


def plain(text: object) -> str:
    """Text for a label plotly draws: plotly reads a label as HTML, so the characters
    that would open a tag are escaped."""
    return html.escape(str(text), quote=False)


def style(fig: go.Figure, height: int, title: str = "", **layout: object) -> go.Figure:
    """The frame of every block: no background, the course's fonts, light grid lines,
    and `title` above the picture."""
    layout = {
        "margin": {"l": 64, "r": 24, "t": 56 if title else 24, "b": 52},
        "legend": {"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
        **layout,
    }
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "size": 14, "color": INK},
        hoverlabel={"font": {"family": FONT, "size": 13}},
        title={
            "text": plain(title),
            "x": 0,
            "xanchor": "left",
            "y": 0.99,
            "yanchor": "top",
            "font": {"size": 16, "color": INK},
        },
        **layout,
    )
    fig.update_xaxes(showline=True, linecolor=RULE, gridcolor="#e2e5dd", zeroline=False,
                     tickfont={"family": MONO, "size": 12}, ticks="outside", tickcolor=RULE)  # fmt: skip
    fig.update_yaxes(showline=True, linecolor=RULE, gridcolor="#e2e5dd", zeroline=False,
                     tickfont={"family": MONO, "size": 12}, ticks="outside", tickcolor=RULE)  # fmt: skip
    return fig


def empty(title: str, text: str, height: int = 200) -> go.Figure:
    """A block with nothing to draw: `text` where the picture would stand."""
    fig = go.Figure()
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, text=plain(text),
        font={"size": 14, "color": MUTED},
    )  # fmt: skip
    return style(fig, height, title)


def shade(t: float) -> str:
    """A point `t` (0 to 1) between the light and the dark end of the grids' hue."""
    t = min(max(t, 0.0), 1.0)
    return "rgb({},{},{})".format(
        *(round(a + (b - a) * t) for a, b in zip(LIGHT, DARK, strict=True))
    )

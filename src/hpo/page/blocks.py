"""The blocks: each draws one picture of a frame of runs and returns it as a plotly
figure with the title its caller sets. A block reads no file and knows no lesson: what
a lesson or a student wants drawn comes in as columns and arguments.

    front     the score against the cost of every run, the cheapest way to each score
    curves    the train and test loss of every run per epoch, a panel per size of the model
    grid      two axes crossed: the median score per cell, a cell nobody tried hatched
    contrast  what switching one choice moved, a dot per search that tried it both ways
    chain     a line of ideas, each built on the one before it, with their scores
    space     the runs of one search in parallel coordinates
    effort    per student a bar per lesson: how much of one thing they put in
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from hpo.page.look import (
    BLUE,
    BLUE_WASH,
    GREY,
    HUES,
    INK,
    MONO,
    MUTED,
    NOBODY,
    ORANGE,
    PAPER,
    RULE,
    Look,
    empty,
    lesson_colour,
    plain,
    shade,
    style,
    wash,
)
from hpo.page.read import (
    LEAST,
    best_cell,
    cells,
    is_number,
    levels,
    log_ticks,
    moved,
    pareto,
)

# a heatmap's scale: blue under its midpoint, red above it, pale at it
COLD_HOT = [
    [0, "#2166ac"],
    [0.25, "#92c5de"],
    [0.5, "#f7f4ee"],
    [0.75, "#f4a582"],
    [1, "#b2182b"],
]
# the same scale where a lower score is better: red stays the better side
HOT_COLD = [
    [0, "#b2182b"],
    [0.25, "#f4a582"],
    [0.5, "#f7f4ee"],
    [0.75, "#92c5de"],
    [1, "#2166ac"],
]
TITLE_EM = 9  # pixels a character of a figure's title takes, at its size of 16
LEGEND_PX = 72  # the frame above the front for its legend: three rows


def _records(table: pd.DataFrame) -> list[Any]:
    """The rows of `table`, each with its columns as attributes."""
    return [SimpleNamespace(**r) for r in table.to_dict("records")]


def _needs(block: str, runs: pd.DataFrame, *columns: str) -> None:
    """Raise a ValueError naming the columns of `columns` that `runs` lacks."""
    columns = tuple(dict.fromkeys(columns))
    missing = [c for c in columns if c not in runs]
    if missing:
        raise ValueError(
            f"{block} needs the columns {', '.join(columns)}; "
            f"this frame has no {', '.join(missing)}"
        )


def _name(names: Mapping[str, str] | None, value: object) -> str:
    return (names or {}).get(str(value), str(value))


def _score_range(scores: pd.Series) -> tuple[float, float]:
    """The lowest score a picture of many runs shows (the third percentile: a few runs
    that learned nothing get no room) and the highest."""
    ys = scores.sort_values().to_numpy()
    return float(ys[int(0.03 * (len(ys) - 1))]), float(ys[-1])


def _text_of(series: pd.Series | None, index: pd.Index) -> pd.Series:
    """`series` at `index` as plain text, empty where it has nothing."""
    if series is None:
        return pd.Series("", index=index, dtype=object)
    return series.reindex(index).fillna("").map(plain)


def _cards(
    runs: pd.DataFrame,
    *,
    label: pd.Series | None,
    detail: pd.Series | None,
    facts: pd.Series | None,
    key: pd.Series | None,
    people: Mapping[str, Look] | None,
    who: str,
    score: str,
    cost: str | None,
) -> dict[Any, list[Any]]:
    """The card of every run, by its index in `runs`: `[label, detail, facts, colour,
    symbol, score, cost, key]`, as `front` carries it in a dot's `customdata`. A score or
    cost the run does not have is NaN."""
    idx = runs.index
    faces = people or {}
    person = runs[who].astype(str) if who in runs else pd.Series("", index=idx, dtype=object)  # fmt: skip
    keys = key.reindex(idx).fillna("").astype(str) if key is not None else pd.Series("", index=idx)  # fmt: skip
    scores = pd.to_numeric(runs[score], errors="coerce") if score in runs else pd.Series(np.nan, index=idx)  # fmt: skip
    costs = pd.to_numeric(runs[cost], errors="coerce") if cost and cost in runs else pd.Series(np.nan, index=idx)  # fmt: skip
    text, more, lines = (
        _text_of(label, idx),
        _text_of(detail, idx),
        _text_of(facts, idx),
    )
    return {
        i: [t, m, f, faces.get(p, NOBODY).colour, faces.get(p, NOBODY).symbol, float(s), float(c), k]
        for i, t, m, f, p, s, c, k in zip(idx, text, more, lines, person, scores, costs, keys, strict=True)
    }  # fmt: skip


def front(
    runs: pd.DataFrame,
    *,
    title: str,
    cost: str,
    cost_label: str,
    score: str = "score",
    score_label: str = "score",
    colour: str = "student",
    colour_label: str = "",
    order: Sequence[str] | None = None,
    looks: Mapping[str, Look] | None = None,
    names: Mapping[str, str] | None = None,
    label: pd.Series | None = None,
    detail: pd.Series | None = None,
    facts: pd.Series | None = None,
    key: pd.Series | None = None,
    baseline: tuple[float, float] | None = None,
    strips: pd.DataFrame | None = None,
    strip_rows: Sequence[str] | None = None,
    people: Mapping[str, Look] | None = None,
    who: str = "student",
    context: pd.DataFrame | None = None,
    part_label: str = "",
    height: int = 560,
    lower_is_better: bool = False,
) -> go.Figure:
    """Every run as its `score` against its `cost` (log), and the cheapest way to each
    score as a black step line. With `lower_is_better` (a CRPS) the
    score axis runs downwards, so the better runs stand higher there too.

    With `context`, `runs` are a part of the class (`part_label` says which, as in "data
    share 128") and `context` the rest of it: the rest is drawn in grey behind the part,
    the axes are those of the whole class, the black line is the cheapest way of the
    whole class, and, coloured by who ran it, a dashed line the cheapest way of the part
    alone.

    With `looks`, a run is coloured and shaped by who ran it (`colour` holds the login),
    one trace per person whose `meta` is the login, named by `names`. Without `looks`, a
    run is coloured by its level of `colour` (`levels`, or with `order` the levels
    `colour` already holds, in that order, so a level has the same hue on every drawing),
    named `colour_label` in the legend, and a step line per level is the cheapest way to
    each score among the runs of that level; the dots and the line of a level carry the
    level as their `meta`, so a page can show one level at a time. The dots lie on top of
    every line.

    `strips`, runs of the people in `who`, adds a row under the picture per person (the
    `strip_rows`, else every person in `strips`), with a tick at the cost of each of
    their runs, in the colour of `people` (else `looks`). Rows given as `strip_rows` and a
    legend in a frame of its own keep the picture the same size whatever is drawn in it.

    Every dot carries a card in its `customdata`: `[label, detail, facts, colour, symbol,
    score, cost, key]`, `label` the name of who ran it, `detail` their idea, `facts` lines
    about the run, colour and symbol those of the person in `people` (else `looks`), `key`
    the run's `key` (empty without one), by which a page can open the whole run; its
    `hovertext` holds the same as plain text. `baseline` (score, spread) is a band, or a
    line of text when it lies under the scores drawn."""
    _needs("front", runs, score, cost, colour)
    pts = runs[(pd.to_numeric(runs[cost], errors="coerce") > 0) & runs[score].notna()]
    rest = (
        context[
            (pd.to_numeric(context[cost], errors="coerce") > 0) & context[score].notna()
        ]
        if context is not None
        else runs.iloc[:0]
    )
    if pts.empty and rest.empty:
        return empty(title, f"no run with a known {cost_label} and {score_label}")
    fig = go.Figure()
    if not rest.empty:
        fig.add_scatter(
            x=rest[cost], y=rest[score], mode="markers", name="the rest of the class",
            showlegend=True, hoverinfo="skip",
            marker={"color": GREY, "size": 4.5, "opacity": 0.22},
        )  # fmt: skip
    text = (
        label.reindex(pts.index).fillna("").map(plain)
        if label is not None
        else pd.Series("", index=pts.index)
    )
    more = (
        detail.reindex(pts.index).fillna("").map(plain)
        if detail is not None
        else pd.Series("", index=pts.index)
    )
    lines = (
        facts.reindex(pts.index).fillna("").map(plain)
        if facts is not None
        else pd.Series("", index=pts.index)
    )
    hover = [
        "<br>".join(p for p in (t, m, f, f"{s:.3f} at {c:.3g}") if p)
        for t, m, f, s, c in zip(text, more, lines, pts[score], pts[cost], strict=True)
    ]
    faces = people or looks or {}
    person = (
        pts[who].astype(str)
        if who in pts
        else pd.Series("", index=pts.index, dtype=object)
    )
    keys = (
        key.reindex(pts.index).fillna("").astype(str)
        if key is not None
        else pd.Series("", index=pts.index)
    )
    card = [
        [t, m, f, faces.get(p, NOBODY).colour, faces.get(p, NOBODY).symbol, float(s), float(c), k]
        for t, m, f, p, s, c, k in zip(text, more, lines, person, pts[score], pts[cost], keys, strict=True)
    ]  # fmt: skip
    pts = pts.assign(_hover=hover, _card=card)
    rows: list[str] = []
    if looks is not None:
        present = list(dict.fromkeys(pts[colour].astype(str)))
        order = [p for p in looks if p in present] + sorted(
            p for p in present if p not in looks
        )
        for one in order:
            mine = pts[pts[colour].astype(str) == one]
            look = looks.get(one, NOBODY)
            fig.add_scatter(
                x=mine[cost], y=mine[score], mode="markers", name=plain(_name(names, one)),
                meta=one, showlegend=False, hovertext=mine._hover, hoverinfo="text",
                customdata=list(mine._card),
                marker={"color": look.colour, "symbol": look.symbol, "size": 9, "opacity": 0.85,
                        "line": {"width": 0.8, "color": "#ffffff"}},
            )  # fmt: skip
    else:
        named, found = (
            levels(pts[colour]) if order is None else (pts[colour], list(order))
        )
        pts = pts.assign(_level=named)
        for k, value in enumerate(found):
            mine = pts[pts._level == value]
            if mine.empty:
                continue
            hue = HUES[k % len(HUES)]
            group = f"{colour_label or colour} {value}"
            fig.add_scatter(
                x=mine[cost], y=mine[score], mode="markers", legendgroup=group, showlegend=False,
                meta=value, hovertext=mine._hover, hoverinfo="text", customdata=list(mine._card),
                marker={"color": hue, "size": 7.5, "opacity": 0.8,
                        "line": {"width": 0.6, "color": "#ffffff"}},
            )  # fmt: skip
            ahead = pareto(mine, cost, score, lower_is_better=lower_is_better)
            fig.add_scatter(
                x=ahead[cost], y=ahead[score], mode="lines", name=plain(group), legendgroup=group,
                meta=value, line={"shape": "hv", "color": hue, "width": 3}, hoverinfo="skip",
            )  # fmt: skip
    best = pareto(pts, cost, score, lower_is_better=lower_is_better)
    if context is None:
        fig.add_scatter(
            x=best[cost], y=best[score], mode="lines", name="the cheapest way to each score",
            line={"shape": "hv", "color": INK, "width": 1.6}, hoverinfo="skip",
        )  # fmt: skip
    else:
        whole = pareto(
            pd.concat([pts[[cost, score]], rest[[cost, score]]]), cost, score
        )
        fig.add_scatter(
            x=whole[cost], y=whole[score], mode="lines", name="the cheapest way, whole class",
            line={"shape": "hv", "color": INK, "width": 1.6}, hoverinfo="skip",
        )  # fmt: skip
        if not best.empty and looks is not None:
            # a white casing under the part's line keeps it apart where it lies on the class's
            fig.add_scatter(
                x=best[cost], y=best[score], mode="lines", showlegend=False, hoverinfo="skip",
                line={"shape": "hv", "color": "#ffffff", "width": 6},
            )  # fmt: skip
            fig.add_scatter(
                x=best[cost], y=best[score], mode="lines",
                name=plain(f"the cheapest way, {part_label}" if part_label else "the cheapest way of these runs"),
                line={"shape": "hv", "color": ORANGE, "width": 3, "dash": "dash"}, hoverinfo="skip",
            )  # fmt: skip
    # the dots lie on top, where a line of the front would hide them
    top = {id(t) for t in fig.data if t.mode == "markers" and t.meta is not None}
    fig.data = tuple(t for t in fig.data if id(t) not in top) + tuple(
        t for t in fig.data if id(t) in top
    )
    if strips is not None:
        has = set(strips[who].astype(str)) if who in strips else set()
        rows = (
            list(strip_rows)
            if strip_rows is not None
            else [p for p in faces if p in has]
        )
    lo, hi = _score_range(pd.concat([pts[score], rest[score]]))
    # the cost axis spans the part and the rest alike, so a part keeps the class's axes
    costs = np.log10(pd.concat([pts[cost], rest[cost]]).astype(float))
    pad = 0.05 * (costs.max() - costs.min() or 1)
    x_range = [costs.min() - pad, costs.max() + pad] if len(costs) else None
    notes: list[dict] = []
    # the legend has a frame of its own above the picture; the cost axis sits under the
    # picture, above the rows of strips, and nothing stands under those
    top_px, bottom_px = LEGEND_PX + 56, 14 if rows else 50
    strip_px = 24 * len(rows) + 30 if rows else 0  # a row per person under the picture
    axis_px = 56 if rows else 0
    height += strip_px + axis_px + LEGEND_PX + (bottom_px - 50)
    inner = height - top_px - bottom_px
    split = (strip_px + axis_px) / inner if rows else 0.0
    shapes: list[dict] = []
    y0 = lo
    if baseline is not None:
        center, spread = baseline
        if center < lo - 0.03:
            notes.append({
                "xref": "paper", "yref": "paper", "x": 1, "xanchor": "right", "y": split + 0.01,
                "yanchor": "bottom", "showarrow": False, "font": {"size": 12.5, "color": BLUE},
                "text": f"the handed-out baseline scores {center:.3f} ± {spread:.3f}, under this axis",
            })  # fmt: skip
        else:
            y0 = min(lo, center - spread - 0.008)
            shapes += [
                {"type": "rect", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": center - spread,
                 "y1": center + spread, "fillcolor": BLUE, "opacity": 0.18, "line": {"width": 0}},
                {"type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y", "y0": center,
                 "y1": center, "line": {"color": BLUE, "width": 1.2, "dash": "dot"}},
            ]  # fmt: skip
            notes.append({
                "xref": "paper", "x": 1, "xanchor": "right", "y": center, "yanchor": "bottom",
                "text": f"the handed-out baseline {center:.3f} ± {spread:.3f}", "showarrow": False,
                "font": {"size": 12, "color": BLUE},
            })  # fmt: skip
    if rows and strips is not None:
        has = strips[pd.to_numeric(strips[cost], errors="coerce") > 0]
        for k, person_ in enumerate(rows):
            mine = has[has[who].astype(str) == person_] if who in has else has.iloc[:0]
            fig.add_scatter(
                x=mine[cost], y=[k] * len(mine), yaxis="y2", mode="markers",
                meta=person_, showlegend=False, hoverinfo="skip",
                marker={"symbol": "line-ns-open", "size": 11, "color": faces.get(person_, NOBODY).colour,
                        "opacity": 0.7, "line": {"width": 1.3}},
            )  # fmt: skip
    # the front of a level rises from the foot of the axis at its cheapest run and runs on
    # to the right edge after its best, so a front of one run is a corner and not a dot
    foot = hi + 0.04 * (hi - y0) if lower_is_better else y0 - 0.04 * (hi - y0)
    for t in fig.data:
        if t.mode == "lines" and t.meta is not None and t.x is not None and len(t.x):
            xs, ys = list(t.x), list(t.y)
            edge = 10 ** x_range[1] if x_range else xs[-1]
            t.x, t.y = [xs[0], *xs, edge], [foot, *ys, ys[-1]]
    style(
        fig, height, title,
        margin={"l": 110 if rows else 70, "r": 16, "t": top_px, "b": bottom_px},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "font": {"size": 12.5}},
    )  # fmt: skip
    ticks = log_ticks(10 ** x_range[0], 10 ** x_range[1]) if x_range else []
    fig.update_layout(
        shapes=shapes,
        annotations=notes,
        hovermode="closest",
        xaxis={
            "type": "log",
            "title": {"text": plain(cost_label)},
            "tickvals": ticks,
            "ticktext": [power_text(t) for t in ticks],
            "anchor": "y",
            "range": x_range,
        },
        yaxis={
            "domain": [split, 1],
            "title": {"text": plain(score_label)},
            "range": [hi + 0.04 * (hi - y0), y0 - 0.09 * (hi - y0)]
            if lower_is_better
            else [y0 - 0.04 * (hi - y0), hi + 0.09 * (hi - y0)],
        },
    )
    if rows:
        fig.update_layout(
            yaxis2={
                "domain": [0, strip_px / inner],
                "tickvals": list(range(len(rows))),
                "ticktext": [plain(_name(names, w)) for w in rows],
                "range": [len(rows) - 0.5, -0.5],
                "zeroline": False,
                "fixedrange": True,
                "tickfont": {"size": 12},
                "showline": False,
                "gridcolor": "#e3e5de",
            }
        )
    return fig


def curves(
    runs: pd.DataFrame,
    *,
    title: str,
    groups: Sequence[tuple[float, float, str]],
    size: str = "n_params",
    losses: str = "losses",
    noun: str = "runs",
    most: int | None = None,
    height: int = 460,
    score: str = "score",
    cost: str | None = None,
    label: pd.Series | None = None,
    detail: pd.Series | None = None,
    facts: pd.Series | None = None,
    key: pd.Series | None = None,
    people: Mapping[str, Look] | None = None,
    who: str = "student",
) -> go.Figure:
    """The loss of every run after every epoch, a line per run, test in one hue and train in
    another, one panel per group of `groups` (from, up to, its name) of the runs' `size`, with the
    number of runs in its title (counted as `noun`). `losses` holds a run's (train, test)
    loss per epoch. The loss axis ends just above what all but a few points reach, so a
    run that blew up does not flatten the others. A panel of more than `most` runs draws
    `most` of them, spread evenly from its lowest `score` to its highest, and its title
    says so (`150 of 2725 runs`).

    With a `key`, every point of a run's two lines carries the run's card in its
    `customdata`, as `front` does for a dot: `[label, detail, facts, colour, symbol, score,
    cost, key]`, `score` and `cost` the run's columns of those names (`cost` None: no
    cost), colour and symbol those of its `who` in `people`; its `hovertext` holds the
    same as plain text. A page can then show the card on hover and open the whole run on
    a click."""
    _needs("curves", runs, losses, size)
    has = runs[runs[losses].map(lambda v: isinstance(v, list | tuple) and len(v) == 2)]
    if has.empty or not groups:
        return empty(title, "no run logged its train and test loss")
    sizes = pd.to_numeric(has[size], errors="coerce")
    parts = [has[(sizes >= lo) & (sizes < hi)] for lo, hi, _ in groups]
    counts = [f"{len(p)} {noun}" for p in parts]
    if most is not None:
        for k, part in enumerate(parts):
            if len(part) > most:
                ranked = part.sort_values(score) if score in part else part
                parts[k] = ranked.iloc[
                    np.linspace(0, len(part) - 1, most).round().astype(int)
                ]
                counts[k] = f"{most} of {len(part)} {noun}"
    fig = make_subplots(
        rows=1, cols=len(groups), shared_yaxes=True, horizontal_spacing=0.04,
        subplot_titles=[plain(f"{w} · {n}") for (_, _, w), n in zip(groups, counts, strict=True)],
    )  # fmt: skip
    seen: list[float] = []
    cards = None
    if key is not None:
        cards = _cards(
            has, label=label, detail=detail, facts=facts, key=key,
            people=people, who=who, score=score, cost=cost,
        )  # fmt: skip
    for k, part in enumerate(parts):
        ref = "" if k == 0 else str(k + 1)
        if part.empty:
            fig.add_annotation(
                x=0.5, y=0.5, xref=f"x{ref} domain", yref=f"y{ref} domain", showarrow=False,
                text=f"no {noun} of this size", font={"size": 13, "color": MUTED},
            )  # fmt: skip
            continue
        for at, name, hue in ((0, "train loss", HUES[1]), (1, "test loss", HUES[0])):
            # a trace per run, so that lines lying over each other show as a darker band
            for i, pair in part[losses].items():
                values = [float(v) for v in pair[at]]
                seen += values
                card = {} if cards is None else {
                    "customdata": [cards[i]] * len(values), "hoverinfo": "text",
                    "hovertext": "<br>".join(p for p in cards[i][:2] if p),
                }  # fmt: skip
                fig.add_scatter(
                    x=list(range(1, len(values) + 1)), y=values, mode="lines", name=name, legendgroup=name,
                    showlegend=False, line={"color": hue, "width": 1}, opacity=0.22,
                    row=1, col=k + 1,
                    **(card or {"hovertemplate": f"epoch %{{x}}: {name} %{{y:.3f}}<extra></extra>"}),
                )  # fmt: skip
        fig.update_xaxes(title_text="epoch", row=1, col=k + 1)
    for name, hue in (("train loss", HUES[1]), ("test loss", HUES[0])):
        # the legend's key to a hue, at full strength; it holds no point
        fig.add_scatter(
            x=[None], y=[None], mode="lines", name=name, legendgroup=name, showlegend=True,
            line={"color": hue, "width": 2.5}, hoverinfo="skip", row=1, col=1,
        )  # fmt: skip
    top = float(np.quantile(seen, 0.99)) if seen else 1.0
    fig.update_yaxes(range=[0, 1.05 * top])
    fig.update_yaxes(title_text="loss", row=1, col=1)
    style(fig, height, title, margin={"l": 64, "r": 16, "t": 96, "b": 50})
    # the key above the titles of the panels, clear of the first one
    return fig.update_layout(
        legend={
            "orientation": "h",
            "y": 1.13,
            "yanchor": "bottom",
            "x": 1,
            "xanchor": "right",
        }
    )


def power_text(value: float) -> str:
    """A tick of a log axis as a power of ten: `10⁴`, `3·10⁴`."""
    e = math.floor(math.log10(value) + 1e-9)
    m = round(value / 10**e)
    ten = "10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return ten if m == 1 else f"{m}·{ten}"


SCALE_PX = 96  # the width the colour scale beside a grid takes


def grid(
    runs: pd.DataFrame,
    rows: str,
    cols: str,
    *,
    title: str,
    order: Mapping[str, list[str]],
    row_label: str,
    col_label: str,
    score: str = "score",
    who: str = "student",
    baseline: float | None = None,
    scale: float = 100,
    least: int = LEAST,
    around: tuple[float, float] | None = None,
    span: tuple[float, float] | None = None,
    min_width: int = 0,
    lower_is_better: bool = False,
) -> go.Figure:
    """Two axes crossed: a cell per level of `rows` and of `cols` (columns of levels, in
    `order`), its median `score` (in points above `baseline` where there is one: times
    `scale`) with its number of runs and of students (`who`; a run whose `who` is
    missing counts as no student). Every cell somebody tried shows its value and is
    coloured by it on a scale from blue through pale to red, centred on `around` (the
    midpoint and how far the scale reaches either way, in the cells' unit; by default the
    median of this grid's cells and the farthest cell); with `lower_is_better` the scale
    is turned, so red is the better side in every lesson. The best cell of `least` runs
    or more has a black frame. A cell nobody tried is hatched. Beside the grid stands its colour scale
    over `span` (the lowest and highest cell of the lesson; by default the reach of the
    colours), with a black bar along it from this grid's lowest cell to its highest, so a part of
    the class on the lesson's scale shows where its own cells lie. The picture is at least
    `min_width` wide, so grids of one pair can share one size."""
    _needs("grid", runs, score, rows, cols, who)
    ys, xs = list(order[rows]), list(order[cols])
    if not ys or not xs:
        return empty(title, "no run has both axes")
    table = cells(runs, rows, cols, {rows: ys, cols: xs}, score, who)
    value = (
        table["median"] if baseline is None else scale * (table["median"] - baseline)
    )
    table = table.assign(
        value=value, r=table.row.map(ys.index), c=table.col.map(xs.index)
    )
    read = table[table.n > 0]
    lo, hi = (read.value.min(), read.value.max()) if len(read) else (0.0, 1.0)
    if around is not None:
        mid, reach = around
    else:
        mid = float(read.value.median()) if len(read) else 0.5
        reach = max(abs(hi - mid), abs(lo - mid))
    reach = reach or 1e-9
    hues = HOT_COLD if lower_is_better else COLD_HOT
    z = np.full((len(ys), len(xs)), np.nan)
    for r in _records(read):
        z[r.r, r.c] = r.value
    fig = go.Figure()
    fig.add_heatmap(
        z=z, x=list(range(len(xs))), y=list(range(len(ys))), showscale=False, xgap=3, ygap=3,
        zmin=mid - reach, zmax=mid + reach, colorscale=hues, hoverinfo="skip",
    )  # fmt: skip
    hatch_x: list[float | None] = []
    hatch_y: list[float | None] = []
    words, colours, hover = [], [], []
    number = (lambda v: f"{v:+.1f}".replace("-", "−")) if baseline is not None else (lambda v: f"{v:.3f}")  # fmt: skip
    for r in _records(table):
        if r.n == 0:
            d = 0.47
            hatch_x += [r.c - d, r.c + d, r.c + d, r.c - d, r.c - d, None]
            hatch_y += [r.r - d, r.r - d, r.r + d, r.r + d, r.r - d, None]
            words.append("not tried")
            colours.append(MUTED)
            hover.append(f"{plain(r.row)} × {plain(r.col)}: nobody tried it")
            continue
        people = (
            f" · {r.people} {'student' if r.people == 1 else 'students'}"
            if r.people
            else ""
        )
        t = min(1.0, abs(r.value - mid) / reach)
        words.append(f"<b>{number(r.value)}</b><br><span style='font-size:10.5px'>n {r.n}{people}</span>")  # fmt: skip
        colours.append("#ffffff" if t > 0.6 else INK)
        hover.append(
            f"{plain(r.row)} × {plain(r.col)}: median {r.median:.3f} of {r.n} runs{people}"
        )
    if hatch_x:
        fig.add_scatter(
            x=hatch_x, y=hatch_y, mode="lines", fill="toself", hoverinfo="skip", showlegend=False,
            line={"width": 0}, fillcolor=PAPER,
            fillpattern={"shape": "/", "fgcolor": RULE, "bgcolor": PAPER, "size": 8, "solidity": 0.35},
        )  # fmt: skip
    fig.add_scatter(
        x=table.c, y=table.r, mode="text", text=words, showlegend=False, hovertext=hover,
        hoverinfo="text", textfont={"family": MONO, "size": 12.5, "color": colours},
    )  # fmt: skip
    found = best_cell(table, least, lower_is_better=lower_is_better)
    if found is not None:
        r, c = ys.index(found[0]), xs.index(found[1])
        fig.add_shape(
            type="rect", x0=c - 0.47, x1=c + 0.47, y0=r - 0.47, y1=r + 0.47,
            line={"color": INK, "width": 3},
        )  # fmt: skip
    # wide enough for its title, which names the part of the class on a grid of one column
    width = max(150 + 116 * len(xs), 24 + TITLE_EM * len(title), min_width) + SCALE_PX
    style(
        fig, 110 + 62 * len(ys), title, width=width,
        margin={"l": 100, "r": 10, "t": 56, "b": 54},
    )  # fmt: skip
    # the colour scale: a strip from the bottom of the scale to its top, the bar of this
    # grid's cells to its left, the numbers to its right
    inner = width - 110
    bottom, top = span if span is not None else (mid - reach, mid + reach)
    steps = np.linspace(bottom, top, 65)
    fig.add_heatmap(
        z=[[v] for v in steps], x=[0], y=steps, xaxis="x2", yaxis="y2", showscale=False,
        zmin=mid - reach, zmax=mid + reach, colorscale=hues, hoverinfo="skip",
    )  # fmt: skip
    if len(read):
        fig.add_scatter(
            x=[-1.1, -1.1], y=[lo, hi], xaxis="x2", yaxis="y2", mode="lines+markers",
            line={"color": INK, "width": 3}, marker={"symbol": "line-ew", "size": 9, "line": {"width": 2.5, "color": INK}},
            showlegend=False, hovertext=[f"lowest cell {number(lo)}", f"highest cell {number(hi)}"], hoverinfo="text",
        )  # fmt: skip
    fig.update_layout(
        xaxis={"domain": [0, 1 - SCALE_PX / inner]},
        xaxis2={"domain": [1 - 76 / inner, 1 - 42 / inner], "range": [-1.6, 0.5], "visible": False, "fixedrange": True},
        yaxis2={
            "anchor": "x2", "side": "right", "range": [bottom, top], "showgrid": False,
            "zeroline": False, "ticks": "outside", "ticklen": 3, "fixedrange": True, "nticks": 6,
            "tickformat": "+.0f" if baseline is not None else ".2f", "tickfont": {"size": 11},
        },
    )  # fmt: skip
    fig.layout.xaxis.update(
        tickvals=list(range(len(xs))), ticktext=[plain(x) for x in xs], range=[-0.5, len(xs) - 0.5],
        title_text=plain(col_label), showgrid=False, showline=False, ticks="", fixedrange=True,
    )  # fmt: skip
    fig.layout.yaxis.update(
        tickvals=list(range(len(ys))), ticktext=[plain(y) for y in ys], range=[-0.5, len(ys) - 0.5],
        title_text=plain(row_label), showgrid=False, showline=False, ticks="", fixedrange=True,
    )  # fmt: skip
    return fig


def contrast(
    runs: pd.DataFrame,
    axes: Sequence[str],
    *,
    title: str,
    search: str = "experiment",
    searches: Mapping[str, str] | None = None,
    who: str = "student",
    score: str = "score",
    looks: Mapping[str, Look] | None = None,
    names: Mapping[str, str] | None = None,
    distinct: Mapping[str, str] | None = None,
    band: float | None = None,
    scale: float = 100,
    unit: str = "pt",
    detail: pd.Series | None = None,
    key: pd.Series | None = None,
    lower_is_better: bool = False,
) -> go.Figure:
    """What switching one choice moved: a row per axis of `axes` (per level switched to,
    for a choice), a dot per search that tried it both ways (`moved`) at the difference
    of the medians, times `scale`. The column `search` names the search of a run;
    `searches` names another column for an axis (a search per encoder, say, for every
    axis but the encoder itself). A dot has the colour and marker of who ran the search
    (`looks`); a search of `distinct` is a black diamond named as it says. A dot of
    fewer than `LEAST` runs at one of its two levels is open. `band`, in `unit`, is a
    band around zero: how far one run moves when run again.

    With `detail` (the idea of each run) or `key` (the key of each run), every dot carries
    a card in its `customdata`, `[label, detail, facts, colour, symbol, score, cost, key]`
    as `front` does: `label` who ran the search, `detail` the idea of the run shown,
    `facts` what was switched and how far the median moved, colour and symbol those of the
    dot, `score` the score of the run shown and `cost` NaN. The run shown is the best
    scoring run of that search with a `key`, on the side of the switch whose median is
    better (the level switched to when they are level); with `lower_is_better` the
    better run and the better side are the lower ones; `key` is empty and `score` NaN
    for a dot without such a run, so a page can open the run on a click only where there
    is one."""
    column = {a: (searches or {}).get(a, search) for a in axes}
    _needs("contrast", runs, score, *column.values())
    found = [m for a in axes if not (m := moved(runs, a, column[a], score)).empty]
    if not found:
        return empty(title, "no search tried one of these choices both ways")
    table = pd.concat(found, ignore_index=True)
    owner = pd.Series(dtype=str)
    if who in runs:
        for c in dict.fromkeys(column.values()):
            owner = pd.concat([owner, runs.groupby(c)[who].first().astype(str)])
        owner = owner[~owner.index.duplicated()]
    table["who"] = table.search.map(owner).fillna("")
    numeric = {a: f"p_{a}" in runs and is_number(runs[f"p_{a}"]) for a in axes}
    table["row"] = [
        f"{a} up" if numeric[a] else f"{a} {to}"
        for a, to in zip(table.axis, table.to, strict=True)
    ]
    order = list(dict.fromkeys(table.row))
    distinct = distinct or {}
    fig = go.Figure()
    carded = detail is not None or key is not None
    named = {a: levels(runs[f"p_{a}"])[0] for a in axes if f"p_{a}" in runs}
    keys = key.reindex(runs.index).fillna("").astype(str) if key is not None else pd.Series("", index=runs.index)  # fmt: skip
    scores = pd.to_numeric(runs[score], errors="coerce")
    text = _text_of(detail, runs.index)
    groups = [("search", s) for s in distinct if s in set(table.search)]
    people = list(dict.fromkeys(table[~table.search.isin(list(distinct))].who))
    groups += [("who", p) for p in [p for p in (looks or {}) if p in people] + sorted(p for p in people if p not in (looks or {}))]  # fmt: skip
    legend: set[str] = (
        set()
    )  # a name stands once in the legend, however many searches it has
    for kind, which in groups:
        mine = table[table.search == which] if kind == "search" else table[(table.who == which) & ~table.search.isin(list(distinct))]  # fmt: skip
        if kind == "search":
            look, name, size = Look(INK, "diamond"), distinct[which], 15
        else:
            look, name, size = (looks or {}).get(which, NOBODY), _name(names, which), 12
        base = look.symbol.removesuffix("-open")
        thin = base in ("x", "cross")
        symbols = [base if e else (f"{base}-thin-open" if thin else f"{base}-open") for e in mine.enough]  # fmt: skip
        shown: dict[str, Any] = {}
        if carded:
            cards = []
            for sym, d in zip(symbols, _records(mine), strict=True):
                went_better = d.moved <= 0 if lower_is_better else d.moved >= 0
                pool = (runs[column[d.axis]].astype(str) == d.search) & (named[d.axis] == (d.to if went_better else d.start)) & scores.notna() & (keys != "")  # fmt: skip
                pick = scores[pool]
                best = (
                    (pick.idxmin() if lower_is_better else pick.idxmax())
                    if pool.any()
                    else None
                )
                facts = f"{d.axis} {str(d.start).replace(' ', chr(160))}→{str(d.to).replace(' ', chr(160))} · moved {scale * d.moved:+.1f}{unit}"  # fmt: skip
                cards.append([
                    plain(name), text[best] if best is not None else "", plain(facts), look.colour, sym,
                    float(scores[best]) if best is not None else float("nan"), float("nan"),
                    keys[best] if best is not None else "",
                ])  # fmt: skip
            shown = {"customdata": cards}
        fig.add_scatter(
            x=scale * mine.moved, y=mine.row, mode="markers", name=plain(name), meta=which,
            legendgroup=name, showlegend=name not in legend,
            marker={"size": size, "symbol": symbols, "color": look.colour, "line": {"width": 1.6, "color": look.colour}},
            hovertext=[
                plain(f"{name} · {s}<br>{a} {f} → {t}: {scale * m:+.1f} {unit}")
                for s, a, f, t, m in zip(mine.search, mine.axis, mine.start, mine.to, mine.moved, strict=True)
            ],
            hoverinfo="text", **shown,
        )  # fmt: skip
        legend.add(name)
    if band:
        fig.add_vrect(x0=-band, x1=band, fillcolor=BLUE_WASH, opacity=0.5, line_width=0, layer="below")  # fmt: skip
    fig.add_vline(x=0, line_color=INK, line_width=1.3)
    style(
        fig, 120 + 38 * len(order), title, margin={"l": 190, "r": 20, "t": 84, "b": 52}
    )
    fig.update_yaxes(
        type="category", categoryorder="array", categoryarray=order[::-1],
        tickfont={"family": MONO, "size": 13},
    )  # fmt: skip
    fig.update_xaxes(
        title_text=f"how far the change moved the median ({unit})",
        ticksuffix=f" {unit}",
    )
    fig.update_layout(
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0}
    )
    return fig


def chain(
    ideas: pd.DataFrame,
    *,
    title: str,
    label: str = "label",
    score: str = "final",
    spread: str = "final_std",
    height: int = 360,
) -> go.Figure:
    """A line of ideas, each built on the one before it, in the order of `ideas`: per
    idea its `score` with its `spread`, named by `label`."""
    _needs("chain", ideas, score, label)
    has = ideas[pd.to_numeric(ideas[score], errors="coerce").notna()]
    if has.empty:
        return empty(title, "no idea with a score")
    steps = list(range(1, len(has) + 1))
    errors = (
        pd.to_numeric(has[spread], errors="coerce").fillna(0) if spread in has else None
    )
    fig = go.Figure()
    fig.add_scatter(
        x=steps, y=has[score], mode="lines+markers+text", text=[plain(t) for t in has[label]],
        textposition="top center", line={"color": INK, "width": 1.6},
        marker={"size": 11, "color": HUES[0]}, showlegend=False,
        error_y={"type": "data", "array": list(errors), "color": MUTED, "thickness": 1.2, "width": 4}
        if errors is not None else None,
        hovertemplate="%{text}: %{y:.3f}<extra></extra>",
    )  # fmt: skip
    style(fig, height, title)
    fig.update_xaxes(tickvals=steps, title_text="step", range=[0.5, len(steps) + 0.5])
    fig.update_yaxes(title_text=score)
    return fig


def space(
    runs: pd.DataFrame,
    axes: Sequence[str],
    *,
    title: str,
    score: str = "score",
    height: int = 440,
) -> go.Figure:
    """The runs of one search in parallel coordinates: an axis per param of `axes` the
    runs have, the score last, each line coloured by its score."""
    _needs("space", runs, score)
    has = runs[runs[score].notna()]
    dims = []
    for a in axes:
        col = has.get(f"p_{a}")
        if col is None or col.isna().all():
            continue
        if is_number(col):
            dims.append(
                {
                    "label": plain(a),
                    "values": pd.to_numeric(col, errors="coerce").tolist(),
                }
            )
            continue
        named, order = levels(col)
        dims.append({
            "label": plain(a), "values": named.map({v: i for i, v in enumerate(order)}).tolist(),
            "tickvals": list(range(len(order))), "ticktext": [plain(v) for v in order],
        })  # fmt: skip
    if has.empty or not dims:
        return empty(title, "no run with these axes and a score")
    dims.append({"label": plain(score), "values": has[score].tolist()})
    fig = go.Figure(
        go.Parcoords(
            dimensions=dims,
            line={
                "color": has[score].tolist(),
                "colorscale": [[0, shade(0.1)], [1, shade(1)]],
                "showscale": False,
            },
            labelfont={"family": MONO, "size": 13},
            tickfont={"family": MONO, "size": 11},
        )
    )
    return style(fig, height, title, margin={"l": 60, "r": 60, "t": 84, "b": 30})


def _number(x: float) -> str:
    """A number of an amount: whole, but one decimal under 1 so a bar never stands beside
    a 0."""
    return f"{x:.1f}" if 0 < x < 1 else f"{x:.0f}"


def _amount(value: float, light: float) -> str:
    """A number at the end of a row: `value`, or `value + light` where a lighter part exists."""
    return _number(value) if not light else f"{_number(value)} + {_number(light)}"


def effort(
    runs: pd.DataFrame,
    *,
    title: str,
    value: str,
    light: str | None = None,
    who: str = "student",
    lesson: str = "lesson",
    names: Mapping[str, str] | None = None,
    people: Sequence[str] = (),
    by_amount: bool = False,
) -> go.Figure:
    """What each student put in: a row per student, a bar per lesson stacked in the
    lesson's colour (`lesson_colour`), the sum over the lessons as a number at the end
    of the row. `runs` has rows of student (`who`) and lesson (`lesson`, a whole number)
    with the amount in `value`; rows of the same student and lesson add up. `light`, a
    second column, is drawn as the lighter part of the same lesson's bar, and the end
    number reads `value + light`, or `value` where the lighter part is 0.
    The rows are the students of `runs` and of `people`, in the alphabetical order of
    their shown names (`names`), or with `by_amount` from the largest end number down
    (alphabetical among equals); a student without runs in a lesson has no bar for it,
    one without runs at all has the row and a 0. No colour depends on an amount."""
    _needs("effort", runs, who, lesson, value, *([light] if light else []))
    logins = list(dict.fromkeys([*runs[who].astype(str), *map(str, people)]))
    if not logins:
        return empty(title, "no student")
    shown = {p: _name(names, p) for p in logins}
    order = sorted(logins, key=lambda p: (shown[p].casefold(), p))
    columns = [value, *([light] if light else [])]
    amount = runs[[who, lesson, *columns]].copy()
    amount[who] = amount[who].astype(str)
    amount[lesson] = (
        pd.to_numeric(amount[lesson], errors="coerce").round().astype("Int64")
    )
    for c in columns:
        amount[c] = pd.to_numeric(amount[c], errors="coerce").fillna(0)
    amount = (
        amount.dropna(subset=[lesson])
        .groupby([who, lesson], as_index=False)[columns]
        .sum()
    )
    total = {p: float(amount.loc[amount[who] == p, value].sum()) for p in order}
    extra = {
        p: float(amount.loc[amount[who] == p, light].sum()) if light else 0.0
        for p in order
    }
    if by_amount:
        order = sorted(order, key=lambda p: -(total[p] + extra[p]))
    fig = go.Figure()
    for n in sorted(amount[lesson].unique()):
        n = int(n)
        mine = amount[amount[lesson] == n].set_index(who)
        parts = [(value, lesson_colour(n), "")]
        if light:
            parts.append((light, wash(lesson_colour(n)), " (stopped early)"))
        for column, fill, word in parts:
            xs = [float(mine.at[p, column]) if p in mine.index else None for p in order]
            fig.add_bar(
                orientation="h",
                y=order,
                x=xs,
                name=f"lesson {n}{word}",
                legendgroup=str(n),
                showlegend=False,
                marker={"color": fill},
                hovertext=[
                    ""
                    if x is None
                    else plain(f"{shown[p]}, lesson {n}{word}: {_number(x)}")
                    for p, x in zip(order, xs, strict=True)
                ],
                hoverinfo="text",
            )
    ends = [total[p] + extra[p] for p in order]
    labels = [_amount(total[p], extra[p]) for p in order]
    fig.add_scatter(
        x=ends,
        y=order,
        mode="text",
        showlegend=False,
        hoverinfo="skip",
        cliponaxis=False,
        text=labels,
        textposition="middle right",
        textfont={"family": MONO, "size": 12, "color": INK},
    )
    # the end label of the longest bar stands in the margin: about 8 px a character
    margin = {"l": 130, "r": 24 + 8 * max(map(len, labels)), "t": 56, "b": 40}
    style(fig, 90 + 40 * len(order), title, margin=margin)
    fig.update_layout(barmode="stack", bargap=0.28)
    fig.update_yaxes(
        type="category", categoryorder="array", categoryarray=order[::-1],
        tickvals=order, ticktext=[plain(shown[p]) for p in order], tickfont={"size": 14},
    )  # fmt: skip
    fig.update_xaxes(range=[0, max(max(ends), 1) * 1.05], rangemode="tozero")
    return fig

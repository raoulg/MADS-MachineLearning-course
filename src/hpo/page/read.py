"""What the blocks read from a frame of runs: the front, an axis in
the levels a picture shows, a grid of two axes, and what one choice moved per search.

A frame of runs has one row per run, its score in a column (`score` unless a block is
told otherwise), the params as `p_<name>` columns and, where a picture needs them, the
search a run belongs to and who ran it."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pandas as pd

LEAST = 3  # runs at a value, or in a cell, before their median is read
MAX_LEVELS = 8  # values of a number shown as they are; more fall in ranges
RANGES = 5  # ranges of a number without a few values or a wide span
OFF_WORDS = ("False", "none", "off", "no", "0")


def pareto(
    points: pd.DataFrame,
    cost: str,
    score: str = "score",
    *,
    lower_is_better: bool = False,
) -> pd.DataFrame:
    """The points no other point beats on both `cost` and `score`: the cheapest way to
    each score, from the cheapest up. With `lower_is_better` a lower score beats a
    higher one (a CRPS)."""
    sign = -1.0 if lower_is_better else 1.0
    best = -math.inf
    keep = []
    order = points.sort_values([cost, score], ascending=[True, lower_is_better])
    for i, value in zip(order.index, order[score], strict=True):
        if sign * value > best:
            keep.append(i)
            best = sign * value
    return points.loc[keep]


def log_ticks(lo: float, hi: float, least: int = 5, most: int = 7) -> list[float]:
    """Ticks of a log axis from `lo` to `hi`: the coarsest marks of every power of ten
    (10ⁿ; then 1 and 3; 1, 2 and 5; 1, 2, 3, 5 and 7; every digit) that give `least`
    ticks or more. Powers of ten alone over a wide span keep every k-th, at most `most`."""
    if not (0 < lo < hi):
        return []
    first, last = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    ticks: list[float] = []
    for marks in ((1,), (1, 3), (1, 2, 5), (1, 2, 3, 5, 7), tuple(range(1, 10))):
        ticks = [m * 10.0**e for e in range(first, last + 1) for m in marks if lo <= m * 10.0**e <= hi]  # fmt: skip
        if len(ticks) > most and marks == (1,):
            return ticks[:: math.ceil(len(ticks) / most)]
        if len(ticks) >= least:
            return ticks
    return ticks


def is_number(values: pd.Series) -> bool:
    """Whether a param is a number and not a choice (a switch counts as a choice)."""
    kind = pd.api.types.infer_dtype(values.dropna(), skipna=True)
    return kind in {"integer", "floating", "mixed-integer-float"}


def word(value: object) -> str:
    """One value of a param as a picture names it: a switch `on` or `off`, a number
    short."""
    if isinstance(value, bool | np.bool_) or str(value) in ("True", "False"):
        return "on" if str(value) == "True" else "off"
    if isinstance(value, int | float | np.number):
        return f"{float(value):g}"
    return str(value)


def levels(values: pd.Series) -> tuple[pd.Series, list[str]]:
    """An axis as the rows or columns of a picture, and those levels in order: a choice
    or a number with up to `MAX_LEVELS` values as it is, a positive number over a wide
    span at its nearest power of two, any other number in `RANGES` ranges of about as
    many runs each. A run without the param has no level."""
    present = values.dropna()
    if present.empty:
        return pd.Series(np.nan, index=values.index, dtype=object), []
    if not is_number(present):
        names = present.map(word)
        order = sorted(names.unique(), key=lambda v: (v not in ("off", "none"), v))
        return names.reindex(values.index), order
    numbers = pd.to_numeric(present)
    if numbers.nunique() <= MAX_LEVELS:
        order = [word(v) for v in sorted(numbers.unique())]
        return numbers.map(word).reindex(values.index), order
    if (numbers > 0).all() and numbers.max() / numbers.min() >= 8:
        power = np.exp2(np.round(np.log2(numbers)))
        order = [word(v) for v in sorted(power.unique())]
        return power.map(word).reindex(values.index), order
    edges = sorted(set(numbers.quantile(np.linspace(0, 1, RANGES + 1))))
    order = [f"{lo:.3g}–{hi:.3g}" for lo, hi in pairwise(edges)]
    cut = pd.cut(numbers, edges, include_lowest=True, labels=order).astype(str)
    return cut.reindex(values.index), order


def cells(
    runs: pd.DataFrame,
    rows: str,
    cols: str,
    order: dict[str, list[str]],
    score: str = "score",
    who: str = "student",
) -> pd.DataFrame:
    """Two columns of levels crossed: per row level and column level (in `order`, every
    pair of them, also those no run has) the median `score`, the number of runs and of
    people (`who`) that ran them."""
    full = pd.MultiIndex.from_product([order[rows], order[cols]], names=["row", "col"])
    has = runs.dropna(subset=[rows, cols])
    group = has.groupby([has[rows].rename("row"), has[cols].rename("col")])
    out = pd.DataFrame(
        {
            "median": group[score].median(),
            "n": group.size(),
            "people": group[who].nunique() if who in has else group.size() * 0,
        }
    )
    out = out.reindex(full)
    out["n"] = out["n"].fillna(0).astype(int)
    out["people"] = out["people"].fillna(0).astype(int)
    return out.reset_index()


def best_cell(
    table: pd.DataFrame, least: int = LEAST, *, lower_is_better: bool = False
) -> tuple[str, str] | None:
    """The row and column level of the cell of `cells` with the best median among those
    with `least` runs or more, the lowest with `lower_is_better`; None when no cell has
    that many."""
    read = table[table.n >= least]
    if read.empty:
        return None
    at = read["median"].idxmin() if lower_is_better else read["median"].idxmax()
    best = read.loc[at]
    return str(best.row), str(best.col)


def searches(
    runs: pd.DataFrame, axis: str, search: str = "experiment", score: str = "score"
) -> list[tuple[str, pd.DataFrame]]:
    """Per search that tried `axis` at two levels or more (`levels`, shared by every
    search): its name and, per level in order, the median `score` of its runs there and
    their number."""
    col = f"p_{axis}"
    if col not in runs or search not in runs:
        return []
    names, order = levels(runs[col])
    has = runs.assign(_level=names).dropna(subset=["_level"])
    out = []
    for name, g in has.groupby(search, sort=False):
        table = pd.DataFrame(g.groupby("_level")[score].agg(["median", "size"]))
        table = table.reindex([v for v in order if v in table.index])
        if len(table) >= 2:
            out.append((str(name), table))
    return out


def moved(
    runs: pd.DataFrame, axis: str, search: str = "experiment", score: str = "score"
) -> pd.DataFrame:
    """What changing `axis` moved, per search that tried it both ways (`searches`): the
    level it is read from and to, the difference of their medians, and whether both
    stand on `LEAST` runs or more. A number is read from its lowest to its highest
    level in that search; a choice from the level that switches it off (`OFF_WORDS`),
    or else its first, to each other level."""
    numeric = f"p_{axis}" in runs and is_number(runs[f"p_{axis}"])
    out = []
    for name, table in searches(runs, axis, search, score):
        values = list(table.index)
        start = (
            values[0]
            if numeric
            else next((v for v in values if v in OFF_WORDS), values[0])
        )
        targets = [values[-1]] if numeric else [v for v in values if v != start]
        for to in targets:
            out.append(
                {
                    "search": name,
                    "axis": axis,
                    "start": start,
                    "to": to,
                    "moved": float(table.loc[to, "median"] - table.loc[start, "median"]),
                    "enough": bool(min(table.loc[to, "size"], table.loc[start, "size"]) >= LEAST),
                }
            )  # fmt: skip
    return pd.DataFrame(
        out, columns=["search", "axis", "start", "to", "moved", "enough"]
    )

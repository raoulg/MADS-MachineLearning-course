"""The class page: one page per lesson that shows what the whole class did, in five views
in the same order every lesson.

    uv run scripts/class_analysis.py --lesson 1          # fetch main, write the page, print its path
    uv run scripts/class_analysis.py --lesson 1 --open   # ... and open it in the browser
    uv run scripts/class_analysis.py --demo              # the page on made-up data
    uv run scripts/class_analysis.py --plotly cdn        # plotly.js from cdnjs: a small page

The class's runs are the `lesson<N>/<student>/<run_id>.json` files on the class
repository's `main`; they are read with git exactly as `collect_runs.py` reads them. The
result is one self-contained HTML page, `artefacts/class-analysis/lesson<N>/index.html`,
with the yardstick every comparison is read against in its header, and five views:

    1 Pareto curve               every finished trial as its score against its cost
    2 Learning curves            the train and test loss of every trial per epoch, per size
    3 Heatmaps                   grids of two axes over every search that tried both
    4 What a choice moved        a dot per search that tried a choice both ways
    5 Ideas to build on          a sortable row per idea: score, gain, cost, what it builds on

Beside the lesson pages stands one over the lessons, `artefacts/class-analysis/course/index.html`,
written on every run without `--out` (a page written at `--out` stands alone, without a
chip to it): per student the ideas of their own, the trials of their own
studies (the ones the pruner stopped as a lighter part) and the minutes of training, a bar
per lesson in that lesson's colour (`effort_of`, `course_page`). The handed-out search is
left out of every number. The row of chips on every page links the lessons and this page.

The pictures are the blocks of `hpo.page`, the same a student's page draws. What differs
per lesson is its card (`CARDS`, `LessonCard`): the metric, the cost, the axes to colour
by, the axis never pooled over, the size groups, the pairs of the grids and the lesson's
own picture (`OWN`). A lesson without a card reads its runs on FLOPs, by who ran them.

A student is named by the teacher's roster (`--roster`, a TOML file of `login = "Name"`
lines outside the repository; `MADS_ROSTER` names it too), else by login, and keeps one
colour and marker through every lesson (`hpo.page.looks`, over the course's logins). The
teacher is the owner of the class repository (`--teacher` names another login); the
teacher's runs are drawn and named as the teacher's, and the teacher counts as no
student.

Every figure reads one metric, named on it: by default the card's, else the objective
most studies of the lesson search, or `--metric macro_recall`, or one class of a metric
per class, `--metric recall/F`. Where the card reads a metric per class, the page is
written once per metric of its family (`metric_family`: `index.html` on the macro mean,
`recall-S.html` on one class), each linking the others.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import itertools
import json
import math
import os
import re
import sys
import tomllib
import webbrowser
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, TypedDict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs, get_plotlyjs_version

from hpo.measure.metrics import is_share, lower_is_better
from hpo.page import blocks
from hpo.page.look import (
    BLUE,
    HUES,
    MUTED,
    NOBODY,
    ORANGE,
    Look,
    lesson_colour,
    looks,
    wash,
)
from hpo.page.look import style as look_style
from hpo.page.read import LEAST, cells, levels
from hpo.page.read import is_number as is_number_axis

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_submission import COURSE, Submission, explain, idea_parents, is_number

COURSE_ROOT = Path(__file__).resolve().parents[1]
METRIC = "accuracy"


# ---- the runs as a table ---------------------------------------------------------------


def origin_of(experiment: str) -> str:
    """`notebook` for the studies of the notebook as handed out, `study` for a student's
    own, `other` for anything else."""
    if re.fullmatch(r"lesson\d+-notebook(-runs)?", experiment):
        return "notebook"
    if re.match(r"lesson\d+-study", experiment):
        return "study"
    return "other"


def study_of(experiment: str) -> str | None:
    """The student's name for a study: `lesson1-study-sam-depth-runs` -> `sam-depth`."""
    m = re.fullmatch(r"lesson\d+-study-(.+?)(-runs)?", experiment)
    return m.group(1) if m else None


def word(value: object, default: str = "") -> str:
    """A user attr that is read as text: `default` when a submission holds another type.
    The format leaves user attrs free, so the page reads none of them on trust."""
    return value if isinstance(value, str) else default


def plain(text: object) -> str:
    """Text of a student for a label plotly draws: plotly reads a label as HTML, so the
    characters that would open a tag or a link are escaped. Quotes stay as they are:
    plotly would show an escaped quote as its entity."""
    return html.escape(str(text), quote=False)


TEACHER = " · teacher"  # beside the teacher's name wherever a student's would stand


def as_teacher(df: pd.DataFrame, teacher: str | None) -> pd.DataFrame:
    """`df` with the teacher's runs, and the ideas the teacher wrote, under the teacher's
    name with `TEACHER` beside it: every picture that names a student then names the
    teacher as the teacher."""
    if not teacher or df.empty:
        return df
    out = df.copy()
    label = teacher + TEACHER
    out.loc[out.student == teacher, "student"] = label
    if "idea_author" in out:
        out.loc[out.idea_author == teacher, "idea_author"] = label
    return out


def is_teacher(name: object) -> bool:
    return isinstance(name, str) and name.endswith(TEACHER)


def students_only(who: pd.Series) -> pd.Series:
    """`who` with the teacher left out (None), so a count of it counts students."""
    return who.where(~who.map(is_teacher).astype(bool), None)


def students(df: pd.DataFrame) -> list[str]:
    """The students of `df`, the teacher left out."""
    if df.empty:
        return []
    return sorted(s for s in df.student.unique() if not is_teacher(s))


def people(names: Iterable[str]) -> str:
    """`names` counted in words: "4 students", "4 students and the teacher"."""
    names = set(names)
    n = sum(1 for s in names if not is_teacher(s))
    text = f"{n} student" + ("" if n == 1 else "s")
    return text + (" and the teacher" if any(map(is_teacher, names)) else "")


def page_metric(subs: Iterable[Submission]) -> str:
    """The metric a page reads when none is asked for: the objective most studies of
    the lesson search, accuracy when there is no study."""
    counts = Counter(sub.objective() for sub in subs)
    return counts.most_common(1)[0][0] if counts else METRIC


def minimised_of(runs: pd.DataFrame) -> set[str]:
    """The measures the studies of `runs` (`runs_frame`) name as better lower, the data
    `lower_is_better` reads."""
    if runs.empty or "minimised" not in runs:
        return set()
    return {m for names in runs.minimised for m in (names or ())}


def scale_of(metric: str) -> float:
    """What a difference of `metric` is multiplied by to read it: 100 for a share, read
    in points, 1 for a measure, read in its own units."""
    return 100.0 if is_share(metric) else 1.0


def unit_of(metric: str) -> str:
    """The unit a difference of `metric` is written in: " pt" for a share, nothing for a
    measure."""
    return " pt" if is_share(metric) else ""


def upward(lower: bool) -> float:
    """1, or -1 where a lower score is better: a score times it is higher the better."""
    return -1.0 if lower else 1.0


def best_of(scores: pd.Series, lower: bool) -> object:
    """The index of the best of `scores`: the highest, or the lowest with `lower`."""
    return scores.idxmin() if lower else scores.idxmax()


def metric_names(subs: Iterable[Submission]) -> list[str]:
    """Every metric any of `subs` logs, scalars first, as `--metric` takes them."""
    seen: dict[str, None] = {}
    for sub in subs:
        for name in sub.metric_names():
            seen.setdefault(name, None)
    return sorted(seen, key=lambda n: ("/" in n, n))


MAX_CLASSES = 6  # classes a page can still show side by side


def metric_head(metric: str) -> str:
    """The metric per class that `metric` is of: `recall` for `macro_recall` and for
    `recall/S`."""
    return metric.removeprefix("macro_").split("/")[0]


def metric_family(metric: str, known: Iterable[str]) -> list[str]:
    """`metric` with the metrics it is read beside: the macro mean first, then one per
    class (`macro_recall`, `recall/N`, `recall/S`, `recall/V`). `metric` alone when the
    runs log no macro mean of it, or more than `MAX_CLASSES` classes."""
    known = list(known)
    head = metric_head(metric)
    per_class = [m for m in known if m.startswith(f"{head}/")]
    if f"macro_{head}" not in known or not 0 < len(per_class) <= MAX_CLASSES:
        return [metric]
    return [f"macro_{head}", *per_class]


def metric_file(metric: str, family: list[str]) -> str:
    """The file of the page that reads `metric`: `index.html` for the first of its
    family, else the metric's name (`recall-S.html`)."""
    return "index.html" if metric == family[0] else f"{metric.replace('/', '-')}.html"


def by_class(sub: Submission, metric: str) -> dict[str, object] | None:
    """A run's score per class on the metric per class behind `metric`
    (`metric_head`), as `{"of": "recall", "values": {"N": 0.95, ...}}`; None when the
    run logs none, or more than `MAX_CLASSES` classes."""
    head = metric_head(metric)
    values = {
        name.split("/", 1)[1]: sub.metric(name)
        for name in sub.metric_names()
        if name.startswith(f"{head}/")
    }
    values = {c: v for c, v in values.items() if v is not None}
    if not 0 < len(values) <= MAX_CLASSES:
        return None
    return {"of": head, "values": values}


def curve_of(sub: Submission, metric: str) -> list[float] | None:
    """`metric` after every epoch of a run: the curve a trial logs as the user attr of
    that name, or, for a trial of a search on `metric`, the values it reported per
    epoch. None for a run without one."""
    attrs = sub.run.attrs
    logged = attrs.get(metric)
    if isinstance(logged, list) and logged and all(is_number(v) for v in logged):
        return [float(v) for v in logged]
    if attrs.get("role") == "trial" and metric == sub.objective():
        return [p.value for p in sub.run.intermediate] or None
    return None


def loss_curves(attrs: Mapping[str, object]) -> tuple[list[float], list[float]] | None:
    """A run's train and test loss after every epoch, as it logged them; None for a run
    that logs neither."""
    train, test = attrs.get("train_loss"), attrs.get("test_loss")
    if not (isinstance(train, list) and isinstance(test, list) and train and test):
        return None
    if not all(is_number(v) for v in [*train, *test]):
        return None
    return [float(v) for v in train], [float(v) for v in test]


def graph_of(architecture: object) -> dict[str, object] | None:
    """The graph of the blocks a run's forward pass ran, from its `architecture.json`
    (a dict, or its JSON text), drawn small: per node its id, kind and a label of what it
    does, and the edges between them. None for a run that logged no graph."""
    if isinstance(architecture, str):
        try:
            architecture = json.loads(architecture)
        except ValueError:
            return None
    graph = architecture.get("graph") if isinstance(architecture, dict) else None
    if not isinstance(graph, dict) or not graph.get("nodes"):
        return None
    nodes = [
        {"id": n.get("id"), "kind": word(n.get("kind")), "label": node_label(n)}
        for n in graph["nodes"]
        if isinstance(n, dict)
    ]
    edges = [
        [e.get("source"), e.get("target")]
        for e in graph.get("edges", [])
        if isinstance(e, dict)
    ]
    return {"nodes": nodes, "edges": edges}


def node_label(node: Mapping[str, object]) -> str:
    """What a node of a graph does, in a few words. A block with weights gives its widths
    in and out (the channels, for a convolution), then the attrs that set it apart:
    `Dense 384→64 · gelu`, `SparseMoE 384→321 · 8 × Head · k 1`, `Conv2D 2→8 · kernel 3`."""
    attrs = node.get("attrs")
    attrs = attrs if isinstance(attrs, dict) else {}
    kind = word(node.get("kind"))
    if kind[:1].islower():  # the input, the output, or a join such as add or cat
        return kind
    shapes, out = node.get("input_shapes"), node.get("output_shape")
    first = shapes[0] if isinstance(shapes, list) and shapes and isinstance(shapes[0], list) else []  # fmt: skip
    out = out if isinstance(out, list) else []
    axis = 1 if kind.startswith("Conv") else -1
    parts = [kind]
    if node.get("params") and len(first) > 1 and len(out) > 1:
        parts = [f"{kind} {first[axis]}→{out[axis]}"]
    if attrs.get("n_experts"):
        parts.append(
            " × ".join(str(v) for v in (attrs["n_experts"], attrs.get("expert")) if v)
        )
    if attrs.get("kernel_size"):
        parts.append(f"kernel {attrs['kernel_size']}")
    for key in ("activation", "norm", "kind"):
        if attrs.get(key) not in (None, "", "none"):
            parts.append(str(attrs[key]))
    if attrs.get("k"):
        parts.append(f"k {attrs['k']}")
    dropout = attrs.get("dropout", attrs.get("p"))
    if isinstance(dropout, int | float) and dropout > 0:
        parts.append(f"dropout {dropout:g}")
    return " · ".join(parts)


def runs_frame(subs: Iterable[Submission], metric: str = METRIC) -> pd.DataFrame:
    """One row per submitted run, with the params as `p_<name>` columns. `score` and
    `std` are `metric` (a scalar such as `macro_recall`, one class as `recall/F`, or a
    measure such as `total_cost`) and its spread between runs, `minimised` the measures
    its study names as better lower, `curve` the metric per epoch; a run that does not log it has no score."""
    rows = []
    for sub in subs:
        run = sub.run
        attrs = run.attrs
        study_attrs = run.study.attrs
        budget = study_attrs.get("budget")
        row = {
            "student": sub.student,
            "lesson": sub.lesson,
            "ref": sub.ref(),
            "experiment": run.experiment,
            "origin": origin_of(run.experiment),
            "study": study_of(run.experiment),
            "name": run.run_name,
            "role": word(attrs.get("role"), "-"),
            "dataset": word(attrs.get("dataset")) or "unknown",
            "session": word(attrs.get("session")) or None,
            "status": run.status,
            # every run is read on one metric, whatever its study searched
            "score": sub.metric(metric),
            "std": sub.spread(metric),
            "by_class": by_class(sub, metric),
            "macro": sub.metric(f"macro_{metric_head(metric)}"),
            "objective": sub.objective(),
            # the metric `score` reads, and the measures the run's study names as
            # better lower (`lower_is_better`)
            "metric": metric,
            "minimised": tuple(sub.minimised()),
            "measures": attrs.get("measures")
            if isinstance(attrs.get("measures"), dict)
            else None,
            "n": attrs.get("n_repeats"),
            "n_params": attrs.get("n_params"),
            "flops_per_image": attrs.get("flops_per_image"),
            "latency_us": attrs.get("latency_us"),
            "n_train": attrs.get("n_train"),
            "rows_per_epoch": attrs.get("rows_per_epoch"),
            "train_seconds": attrs.get("train_seconds"),
            "architecture": word(attrs.get("architecture")) or None,
            "builds_on": word(attrs.get("builds_on")),
            "search_space": word(study_attrs.get("search_space")) or None,
            "searched_axes": study_attrs.get("searched_axes"),
            "space_is_default": study_attrs.get("space_is_default"),
            "idea": word(study_attrs.get("idea")),
            "idea_name": word(study_attrs.get("idea_name")),
            "idea_author": word(study_attrs.get("idea_author")),
            "idea_parents": word(study_attrs.get("idea_parents")),
            "expects": word(study_attrs.get("expects")),
            "budget": budget if isinstance(budget, dict) else None,
            "curve": curve_of(sub, metric),
            "losses": loss_curves(attrs),
            "epochs_run": len(run.intermediate),
            "start": run.start_time,
            "design": "design.py" in run.artifacts,
            "design_script": word(run.artifacts.get("design.py")) or None,
            "graph": graph_of(run.artifacts.get("architecture.json")),
        }
        row.update({f"p_{k}": v for k, v in run.params.items()})
        # a trial's fixed axes (the dataset, ...) are in its config, not its params
        config = attrs.get("config")
        for k, v in (config if isinstance(config, dict) else {}).items():
            row.setdefault(f"p_{k}", v)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("score", "std", "macro", "n", "n_params", "flops_per_image", "latency_us", "n_train", "rows_per_epoch", "train_seconds"):  # fmt: skip
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["training_flops"] = training_flops(df)
    # A student who ran a handed-out notebook twice submits both sessions; only the latest
    # counts, so the class compares one execution per student.
    handed = df.origin == "notebook"
    latest = (
        df[handed]
        .groupby(["student", "experiment"])
        .session.transform("max")
        .reindex(df.index)
    )
    return df[~(handed & df.session.notna() & (df.session != latest))].reset_index(
        drop=True
    )


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline against final, per student and study: both scores with their spread
    between runs, the gain in points (in its own units for a measure, `scale_of`), and
    how much of the best single trial is left in the final, the best being the lowest
    where a lower score is better (`lower_is_better`). Own studies only; one row per student and study."""
    rows = []
    own = df[df.origin == "study"]
    for (student, study), group in own.groupby(["student", "study"]):
        base = group[(group.role == "baseline") & group.score.notna()]
        final = group[(group.role == "final") & group.score.notna()]
        if base.empty or final.empty:
            continue
        b, f = base.sort_values("start").iloc[-1], final.sort_values("start").iloc[-1]
        trials = group[(group.role == "trial") & (group.status == "COMPLETE")]
        up = upward(lower_is_better(f.metric, minimised_of(group)))
        best = up * (up * trials.score).max() if len(trials) else float("nan")
        gain = f.score - b.score
        rows.append(
            {
                "student": student,
                "study": study,
                "dataset": f.dataset,
                "objective": f.objective,
                "base": b.score,
                "base_std": b["std"],
                "base_n": b["n"],
                "final": f.score,
                "final_std": f["std"],
                "final_n": f["n"],
                "gain_pt": scale_of(f.metric) * gain,
                "final_classes": f.get("by_class"),
                "best_trial": best,
                "survived": gain / (best - b.score)
                if up * best > up * b.score
                else float("nan"),
                "n_trials": len(trials),
                "pruned": int((group.role == "trial").sum() - len(trials)),
                "search_space": f.search_space,
                "searched_axes": f.searched_axes,
            }
        )
    return pd.DataFrame(rows)


# ---- the noise and the ideas ----------------------------------------------------------


class Noise(NamedTuple):
    """How far one model's score moves when it is run again. `center` is the median
    score of the handed-out baseline's runs, the line every picture reads a score
    against. `spread` is the standard deviation between the `n` runs of one model the
    class ran again and again (`repeated`), each a mean over its own seeds: the
    handed-out design the lesson states its hypothesis on, where the class ran one, else
    the baseline. `of` names that run, `dataset` is where they ran. A baseline may train
    nothing (always the largest class) and then scores the same every time; the design
    is a trained model."""

    center: float
    spread: float
    n: int
    dataset: str
    of: str = "baseline"

    @property
    def between(self) -> float:
        """The standard deviation of the difference between two runs of one model: the
        spread beside a difference of two single runs."""
        return math.sqrt(2) * self.spread


def config_of(row: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """A run's config as one value: every param it carries, as text."""
    return tuple(
        sorted(
            (k, str(v))
            for k, v in row.items()
            if k.startswith("p_")
            and v is not None
            and not (isinstance(v, float) and math.isnan(v))
        )
    )


def reruns(df: pd.DataFrame) -> pd.DataFrame:
    """Every baseline run, handed out or in a study, with the config of the handed-out
    baseline (the config most handed-out baselines have; of all baselines when none is
    handed out): the same model run again and again."""
    base = df[(df.role == "baseline") & df.score.notna()]
    if base.empty:
        return base
    configs = base.apply(config_of, axis=1)
    handed = configs[base.origin == "notebook"]
    common = (handed if len(handed) else configs).value_counts().index[0]
    return base[configs == common].sort_values("score").reset_index(drop=True)


REPEATED_ROLES = ("baseline", "hypothesis")

MIN_REPEATS = 3  # runs of one config before their spread is read


def repeated(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The models the class ran again and again, each with its runs sorted by score:
    the handed-out baseline (`reruns`) first, then every other handed-out run outside
    the search (`REPEATED_ROLES`) that `MIN_REPEATS` or more runs share one name and one
    config of, the most runs first."""
    base = reruns(df)
    out = [("baseline", base)] if len(base) else []
    sel = df[
        (df.origin == "notebook") & df.role.isin(REPEATED_ROLES) & df.score.notna()
    ]
    if sel.empty:
        return out
    keys = sel.apply(config_of, axis=1)
    handed = config_of(base.iloc[0]) if len(base) else None
    groups = [
        (str(name), g.sort_values("score").reset_index(drop=True))
        for (name, role, key), g in sel.groupby([sel.name, sel.role, keys])
        if len(g) >= MIN_REPEATS and not (role == "baseline" and key == handed)
    ]
    return out + sorted(groups, key=lambda x: -len(x[1]))


def class_noise(df: pd.DataFrame) -> Noise | None:
    """The noise of the class: None with fewer than `MIN_REPEATS` runs of the handed-out
    baseline, too few to say how far a score moves, or when every repeated model scores
    the same each time, which says nothing either."""
    groups = [(name, g) for name, g in repeated(df) if len(g) >= MIN_REPEATS]
    if not groups or groups[0][0] != "baseline":
        return None
    base = groups[0][1]
    # groups[1:] holds the trained handed-out designs, the most runs first
    trained = [g for g in groups[1:] if (g[1].role == "hypothesis").all()]
    name, runs = trained[0] if trained else groups[0]
    spread = float(runs.score.std(ddof=1))
    if math.isnan(spread) or spread < 1e-9:
        return None
    return Noise(
        center=float(base.score.median()),
        spread=spread,
        n=len(runs),
        dataset=str(base.dataset.iloc[0]),
        of=name,
    )


IDEA_COLUMNS = [
    "name", "idea", "author", "parents", "missing", "students", "n_runs", "student",
    "study", "dataset", "objective", "base", "base_std", "base_n", "final", "final_std",
    "final_n", "gain_pt", "expects", "budget", "axes", "start",
]  # fmt: skip


def number(value: object) -> float:
    """`value` as a float; NaN for anything that is not a finite number."""
    try:
        out = float(value)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def standard_error(*runs: tuple[object, object]) -> float:
    """The pooled standard error of the means of `runs`, each (spread, repeats): the
    spread beside a difference of two means. A run logs its spread as the standard
    deviation over its n repeats (ddof=0); the standard error of its mean is the sample
    standard deviation over √n, so s²/(n−1). NaN when one of them has a single run, no
    spread or no count."""
    total = 0.0
    for std, n in runs:
        s, k = number(std), number(n)
        if math.isnan(s) or math.isnan(k) or k <= 1:
            return float("nan")
        total += s**2 / (k - 1)
    return math.sqrt(total) if total > 0 else float("nan")


# What an idea's row takes from the study that stands for it, when it has a final.
RESULT = (
    "base",
    "base_std",
    "base_n",
    "final",
    "final_std",
    "final_n",
    "gain_pt",
)


def first_of(values: Iterable[object], kind: type) -> object | None:
    """The first of `values` that is a non-empty `kind`."""
    return next((v for v in values if isinstance(v, kind) and v), None)


def ideas(df: pd.DataFrame, cmp: pd.DataFrame) -> pd.DataFrame:
    """One row per idea of the class: its name, words, author, parents (the names it
    builds on; `missing` those not among the submissions), the students who ran it and
    their number of runs, and the study that stands for it: the one `comparisons` has with the most trials, or else
    the one with the most trials. Of that study: the winner against its own baseline, in
    points, both with their spread and repeats, its dataset
    and objective, what its author `expects`, its `budget` and the axes it searched.

    An idea is its name, so the handed-out idea of author `course` is one row for the
    whole class; it has no final of its own, the class's baselines and pooled search
    are its outcome, and its axes are those of the handed-out search."""
    if df.empty or "idea_name" not in df:
        return pd.DataFrame(columns=IDEA_COLUMNS)
    carried = df[df.idea_name.astype(bool)]
    names = set(carried.idea_name)
    idea_of = {
        (s, st): n
        for s, st, n in zip(carried.student, carried.study, carried.idea_name)
        if isinstance(st, str)
    }
    result: dict[str, SimpleNamespace] = {}
    for r in rows(cmp):
        name = idea_of.get((r.student, r.study))
        if name is not None and (
            name not in result or r.n_trials > result[name].n_trials
        ):
            result[name] = r
    out = []
    for name, group in carried.groupby("idea_name", sort=False):
        first = group.iloc[0]
        parents = idea_parents(first.idea_parents)
        c = result.get(str(name))
        if c is not None:
            student, study = c.student, c.study
        else:
            own = group[group.study.map(lambda s: isinstance(s, str))]
            counts = own[own.role == "trial"].groupby(["student", "study"]).size()
            if counts.empty:
                counts = own.groupby(["student", "study"]).size()
            student, study = counts.idxmax() if len(counts) else (None, None)
        if study is None:
            ran = group[(group.origin == "notebook") & (group.role == "trial")]
        else:
            ran = group[(group.student == student) & (group.study == study)]
        axes = first_of(ran.searched_axes, str)
        out.append(
            {
                "name": name,
                "idea": first.idea,
                "author": first.idea_author,
                "parents": parents,
                "missing": [p for p in parents if p not in names],
                "students": sorted(group.student.unique()),
                "n_runs": len(group),
                "student": student,
                "study": study,
                "dataset": None if c is None else c.dataset,
                "objective": None if c is None else c.objective,
                **{key: np.nan if c is None else getattr(c, key) for key in RESULT},
                "expects": first_of(ran.expects, str) or "",
                "budget": first_of(ran.budget, dict),
                "axes": str(axes).split(",") if axes else [],
                "start": ran.start.min() if len(ran) else group.start.min(),
            }
        )
    out.sort(key=lambda r: (r["author"] != COURSE, r["author"], r["name"]))
    return pd.DataFrame(out, columns=IDEA_COLUMNS)


EDGE_COLUMNS = [
    "parent", "child", "parent_author", "child_author", "diff_pt", "spread_pt", "number",
    "why",
]  # fmt: skip


def arrow_between(
    parent: SimpleNamespace, child: SimpleNamespace, noise: Noise | None = None
) -> tuple[float, float]:
    """What an arrow compares, as (difference, spread): the child's final minus the
    parent's final, both on the page's metric, so what building on the parent gave.
    The spread is that of a difference between two runs: from the class's reruns of one
    model (`Noise.between`) when they ran on the same dataset, else the standard error
    from the seeds of the two finals, NaN when a final has a single run. Every number an
    arrow carries comes from here."""
    diff = child.final - parent.final
    if noise is not None and noise.dataset == child.dataset:
        return diff, noise.between
    se = standard_error(
        (child.final_std, child.final_n), (parent.final_std, parent.final_n)
    )
    return diff, se


def edges(
    ids: pd.DataFrame, noise: Noise | None = None, metric: str = METRIC
) -> pd.DataFrame:
    """One row per link of the graph, from a parent to the idea that builds on it. The
    number on it, `diff_pt`, is the child's final minus the parent's final on `metric`
    in points, in its own units for a measure (`arrow_between`, `scale_of`), and
    `spread_pt` the spread of that difference likewise, NaN
    where a final has a single run. A link has no number (`number` False, `why` says
    why) from a parent that is not submitted, from the course's idea (the child's own
    card holds its score against the handed-out baseline), from or to an idea without a
    final, and between ideas of different datasets."""
    by = {r.name: r for r in rows(ids)}
    out = []
    for child in rows(ids):
        for p in child.parents:
            parent = by.get(p)
            row = {
                "parent": p, "child": child.name, "child_author": child.author,
                "parent_author": None if parent is None else parent.author,
                "diff_pt": np.nan, "spread_pt": np.nan, "number": False, "why": "",
            }  # fmt: skip
            if parent is None:
                row["why"] = "the parent is not among the submissions"
            elif parent.author == COURSE:
                row["why"] = (
                    "the handed-out idea: the card holds its score on the baseline"
                )
            elif math.isnan(number(parent.final)) or math.isnan(number(child.final)):
                row["why"] = "no final at both ends"
            elif parent.dataset != child.dataset:
                row["why"] = f"different datasets ({parent.dataset}, {child.dataset})"
            else:
                diff, spread = arrow_between(parent, child, noise)
                scale = scale_of(metric)
                row.update(diff_pt=scale * diff, spread_pt=scale * spread, number=True)
            out.append(row)
    return pd.DataFrame(out, columns=EDGE_COLUMNS)


def rows(df: pd.DataFrame) -> list[SimpleNamespace]:
    """The rows of `df` as objects with the columns as attributes."""
    return [SimpleNamespace(**r) for r in df.to_dict("records")]


# ---- words and numbers -----------------------------------------------------------------


def signed(value: float, digits: int = 1) -> str:
    """`value` with its sign, a minus sign rather than a hyphen; no sign on a value that
    rounds to zero."""
    text = f"{value:+.{digits}f}"
    if float(text) == 0:
        return f"{0:.{digits}f}"
    return text.replace("-", "−")


def plural(n: object, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def searches_text(n: int) -> str:
    return "1 search" if n == 1 else f"{n} searches"


def chip_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.0f}" if value.is_integer() else f"{value:.3g}"
    return str(value)


def esc(text: object) -> str:
    return html.escape(str(text))


def idea_depths(ids: pd.DataFrame) -> dict[str, int]:
    """How many links lie between every idea, and every parent that is not submitted,
    and a root: the longest path, a root at 0, a parent not submitted one left of its
    first child."""
    parents = dict(zip(ids.name, ids.parents, strict=True))
    depth: dict[str, int] = {}

    def depth_of(name: str, seen: frozenset[str] = frozenset()) -> int:
        if name not in depth:
            known = [p for p in parents[name] if p in parents and p not in seen]
            depth[name] = 1 + max(
                (depth_of(p, seen | {name}) for p in known), default=-1
            )
            if any(p not in parents for p in parents[name]):
                depth[name] = max(depth[name], 1)
        return depth[name]

    for name in parents:
        depth_of(name)
    for name, ps in parents.items():
        for p in ps:
            if p not in parents:
                depth[p] = min(depth.get(p, depth[name] - 1), depth[name] - 1)
    return depth


def finished(trials: pd.DataFrame) -> pd.DataFrame:
    """The trials of `trials` that ran to the end and have a score."""
    return trials[(trials.status == "COMPLETE") & trials.score.notna()]


# Rows in the train split of a dataset's cache, where the page knows them.
TRAIN_ROWS = {"dtd": 3760}


def train_flops(trials: pd.DataFrame) -> pd.Series:
    """The compute of training each trial's head on the cached vectors: about six
    FLOPs per parameter per training row per epoch (a forward and a backward pass),
    over `n_train` rows when the trial took a subset, else the dataset's train split
    (`TRAIN_ROWS`). NaN where the parameters, the epochs or the rows are unknown. The
    encoder ran once, when the cache was made, and is not in it."""
    params = column(trials, "n_params")
    epochs = column(trials, "epochs_run")
    if "p_epochs" in trials:
        epochs = epochs.fillna(pd.to_numeric(trials.p_epochs, errors="coerce"))
    rows_ = pd.to_numeric(trials.dataset.map(TRAIN_ROWS), errors="coerce")
    if "p_n_train" in trials:
        rows_ = pd.to_numeric(trials.p_n_train, errors="coerce").fillna(rows_)
    return 6 * params * epochs * rows_


def training_flops(runs: pd.DataFrame) -> pd.Series:
    """What training a run cost, from what it logged: three times the FLOPs of one
    forward pass (a forward and a backward pass, the backward about twice the forward),
    for every row of every epoch it ran: the rows an epoch passes (`rows_per_epoch`)
    where the run logs them, else its train rows (`n_train`). NaN where one is unknown."""
    rows_ = column(runs, "rows_per_epoch").fillna(column(runs, "n_train"))
    return 3 * runs.flops_per_image * rows_ * runs.epochs_run


MEASURED, FROM_PARAMS, TRAINING = "measured", "from parameters", "training"


def with_cost(runs: pd.DataFrame) -> pd.DataFrame:
    """`runs` with `flops`, what a run costs, and `flops_kind`, how that is known. Where
    runs log the FLOPs of one forward pass (`flops_per_image`), that is the cost
    (`MEASURED`); a run that logs none stands at the FLOPs its parameters predict, by
    the straight line on log axes through the runs that log both (`FROM_PARAMS`). Where
    no run logs them, the cost is the compute of training the head (`train_flops`,
    `TRAINING`)."""
    out = runs.copy()
    measured = column(out, "flops_per_image")
    if not measured.notna().any():
        out["flops"], out["flops_kind"] = train_flops(out), TRAINING
        return out
    params = column(out, "n_params")
    both = measured.notna() & (params > 0)
    predicted = pd.Series(np.nan, index=out.index)
    if both.sum() >= 3 and params[both].nunique() > 1:
        slope, at = np.polyfit(np.log(params[both]), np.log(measured[both]), 1)
        predicted = np.exp(at + slope * np.log(params.where(params > 0)))
    out["flops"] = measured.fillna(predicted)
    out["flops_kind"] = np.where(measured.notna(), MEASURED, FROM_PARAMS)
    return out


def all_trials(df: pd.DataFrame) -> pd.DataFrame:
    """Every finished trial of the class, handed-out search and own studies alike, with
    `flops`, what it costs (`with_cost`)."""
    return with_cost(finished(df[df.role == "trial"])).reset_index(drop=True)


MAX_AXES = 12  # choices of one view that still read on one screen


def varied_axes(trials: pd.DataFrame, most: int = MAX_AXES) -> list[str]:
    """The axes the class searched, those most studies varied first: an axis counts for
    a study when its trials take more than one value of it. The learning rate, which
    nearly every study tunes along the way, stands last."""
    if trials.empty or "experiment" not in trials:
        return []
    counts: Counter[str] = Counter()
    for _, g in trials.groupby("experiment"):
        for c in g.columns:
            if (
                c.startswith("p_")
                and g[c].astype(str).nunique() > 1
                and g[c].notna().any()
            ):
                counts[c.removeprefix("p_")] += 1
    tuned = [a for a in ("lr",) if a in counts]
    rest = [a for a, _ in counts.most_common() if a not in ALONG_THE_WAY]
    return rest[: most - len(tuned)] + tuned


# Axes nearly every study tunes along the way, which make no theme of their own.
ALONG_THE_WAY = {"lr", "dataset", "seed", "n_train"}


def idea_axes(df: pd.DataFrame, r: SimpleNamespace) -> list[str]:
    """What an idea investigated: the axes its study searched, or, for one that searched
    none, the params in which its final (else its runs) differs from the handed-out
    baseline."""
    searched = [a for a in r.axes if a and a not in ALONG_THE_WAY]
    if searched:
        return searched
    base = reruns(df)
    if base.empty:
        return []
    handed = dict(config_of(base.iloc[0]))
    mine = df[(df.idea_name == r.name) & (df.student == r.student)]
    run = mine[mine.role == "final"]
    run = run if len(run) else mine
    if run.empty:
        return []
    own = dict(config_of(run.iloc[0]))
    return sorted(
        k.removeprefix("p_") for k in set(own) | set(handed)
        if own.get(k) != handed.get(k) and k.removeprefix("p_") not in ALONG_THE_WAY
    )  # fmt: skip


# The words an idea can be tagged with: a tag, the axes a study searches or changes when
# it investigates that (none: the question alone decides), and the words of a question
# that name it, in Dutch or English.
TAGS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("two encoders", ("encoder", "head", "embed_dim"), r"fusi|fuse|two encoders|tweede encoder|second encoder"),
    ("encoder", ("encoder", "embed_dim"), r"encoder"),
    ("linear head", ("skip", "gate", "head", "n_hidden_layers"), r"linea\w* head|\blinear\b"),
    ("depth", ("n_hidden_layers",), r"diep|depth|deep|\blagen\b|\blayers\b|\blaag\b"),
    ("width", ("hidden_dim",), r"bred|breed|\bwid|width|smaller|smallere|kleiner|narrow|hidden dim|units"),
    ("dropout", ("dropout",), r"dropout"),
    ("norm", ("norm",), r"\bnorm"),
    ("activation", ("activation",), r"gelu|relu|activ"),
    ("skip", ("skip",), r"skip"),
    ("gate", ("gate",), r"\bgate"),
    ("noise", ("sigma",), r"\bnoise|\bruis|sigma"),
    ("epochs", ("epochs",), r"epoch"),
    ("pruner", (), r"prun"),
)  # fmt: skip

AXIS_TAGS = {"n_hidden_layers": "depth", "hidden_dim": "width", "sigma": "noise",
             "head": "head form", "embed_dim": "encoder"}  # fmt: skip

WHOLE_HEAD = (
    5  # searched axes from which an idea is tagged as a search of the whole head
)


def idea_tags(df: pd.DataFrame, r: SimpleNamespace) -> list[str]:
    """What an idea is about, in the words of `TAGS`: those its question names, where its
    study searched or changed that axis (`idea_axes`). A question that names none is
    tagged by its axes, or as `whole head` when it searched `WHOLE_HEAD` or more."""
    if r.author == COURSE:
        return ["handed-out search"]
    axes = set(idea_axes(df, r))
    text = str(r.idea).lower()
    tags = [
        t
        for t, on, words in TAGS
        if re.search(words, text) and (not on or axes & set(on))
    ]
    if "two encoders" in tags and "encoder" in tags:
        tags.remove("encoder")
    if tags:
        return tags
    if len(axes) >= WHOLE_HEAD:
        return ["whole head"]
    return sorted({AXIS_TAGS.get(a, a) for a in axes})


def column(frame: pd.DataFrame, name: str) -> pd.Series:
    """A numeric column of `frame`, all NaN when it has none of that name."""
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def flops_text(v: float) -> str:
    """A count of FLOPs with its SI prefix: 1e9 as 1 G."""
    for div, unit in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if v >= div:
            return f"{v / div:g} {unit}"
    return f"{v:g}"


def number_text(v: object, digits: int = 3) -> str:
    """A score on a card: `.599`, a dash when there is none."""
    x = number(v)
    return "–" if math.isnan(x) else f"{x:.{digits}f}".removeprefix("0")


def count_text(v: object) -> str:
    """A count of parameters on a card: `5.9k`."""
    x = number(v)
    return "–" if math.isnan(x) else flops_text(float(f"{x:.2g}")).replace(" ", "")


def held_text(value: object) -> str:
    """A value of a param as a chip writes it: a switch on or off, a whole number whole,
    any other number in three digits."""
    if isinstance(value, bool | np.bool_):
        return "on" if value else "off"
    if isinstance(value, int | float | np.number):
        x = float(value)
        return f"{x:.0f}" if x.is_integer() else f"{x:.3g}"
    return str(value)


def is_set(value: object) -> bool:
    """Whether a run has a value of a param."""
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def encoder_order(encoders: Iterable[str]) -> list[str]:
    """The encoders from small to large: by the size word in the name (small, base,
    large) and then by name."""
    size = {"tiny": 0, "small": 1, "base": 2, "large": 3, "giant": 4}

    def key(e: str) -> tuple[int, str]:
        return next((v for k, v in size.items() if k in e), 9), e

    return sorted(set(encoders), key=key)


# ---- the lesson card -------------------------------------------------------------------


class LessonCard(NamedTuple):
    """What a lesson sets on the class page; the five views and their order are the
    same every lesson.

    `metric` is what the page reads when no `--metric` is asked and the runs log it;
    with `per_class` the page is written once more per class of that metric. `costs`
    are the columns a run's cost is read from, each with its label, the first drawn
    first. `colour` are the design axes view 1 can colour by, `never_pooled` the axes
    no view pools over: chips split a view by the first of them, and every point names
    them all. `sizes` are the groups of view 2 by parameters (from, up to, name),
    `grids` the pairs of axes of view 3, `choices` the axes of view 4 (none: every axis
    a search tried both ways). View 2 reads the runs whose param `curves_of` names has
    that value, or the handed-out search where it is None, or every finished trial with
    `every_curve`; `panels` are the axes whose levels view 2 can also take as its panels.
    `themes` names what a run of the lesson has, read from its params (`THEMES`): each
    theme is an axis like any other, to colour by, to take as panels or to cross. A card
    without `grids` crosses every pair of axes one search tried together
    (`crossed_pairs`). `own` names the lesson's own picture (`OWN`)."""

    title: str
    metric: str = METRIC
    per_class: bool = False
    costs: tuple[tuple[str, str], ...] = (("flops", "FLOPs"),)
    colour: tuple[str, ...] = ()
    never_pooled: tuple[str, ...] = ()
    sizes: tuple[tuple[float, float, str], ...] = ((0, math.inf, "every size"),)
    grids: tuple[tuple[str, str], ...] = ()
    choices: tuple[str, ...] = ()
    curves_of: tuple[str, str] | None = None
    every_curve: bool = False
    panels: tuple[str, ...] = ()
    themes: str = ""
    own: str = ""


CARDS: dict[int, LessonCard] = {
    1: LessonCard(
        title="Representation and head",
        metric="accuracy",
        costs=(("flops", "FLOPs of training the head"),),
        colour=("n_hidden_layers", "hidden_dim", "encoder"),
        never_pooled=("encoder",),
        sizes=((0, 1e5, "under 100k params"), (1e5, 4e5, "100k to 400k"), (4e5, math.inf, "over 400k")),
        grids=(("n_hidden_layers", "hidden_dim"),),
        choices=("skip", "gate", "norm", "activation", "encoder"),
        curves_of=("encoder", "dinov2-small"),
        own="encoder",
    ),
    2: LessonCard(
        title="Kernels, state and gates",
        metric="macro_recall",
        per_class=True,
        costs=(("flops", "FLOPs of one forward pass"),),
        colour=("depth", "kernel_size", "width"),
        sizes=((0, 1.5e4, "under 15k params"), (1.5e4, 6e4, "15k to 60k"), (6e4, math.inf, "over 60k")),
        grids=(("depth", "width"), ("kernel_size", "depth"), ("skip", "depth")),
        choices=("skip", "state", "gate", "excite", "parallel", "fold", "downsample", "norm",
                 "rhythm", "neighbours", "context"),
        own="field",
    ),
    3: LessonCard(
        title="Scaling and search",
        metric="accuracy",
        costs=(("flops_per_image", "FLOPs per image"), ("training_flops", "FLOPs of training")),
        colour=("input", "width", "depth"),
        never_pooled=("encoder", "per_class"),
        sizes=((0, 2e4, "under 20k params"), (2e4, 1e5, "20k to 100k"), (1e5, math.inf, "over 100k")),
        grids=(("depth", "width"), ("depth", "n_params"), ("depth", "training_flops"),
               ("input", "width"), ("dropout", "width"),
               ("dropout", "n_params"), ("dropout", "training_flops")),
        choices=("input", "kernel", "skip", "gate", "moe", "norm"),
        own="plain",
    ),
    4: LessonCard(
        title="Language",
        metric="macro_f1",
        costs=(("flops_per_image", "FLOPs per opinion"), ("training_flops", "FLOPs of training")),
        themes="language",
        colour=("max_chunks", "regulariser", "data", "first_layer", "projection", "mixing",
                "pooling", "classifier", "loss", "width"),
        sizes=((0, 3e4, "under 30k params"), (3e4, 1e5, "30k to 100k"), (1e5, math.inf, "over 100k")),
        every_curve=True,
        panels=("regulariser", "data", "first_layer", "loss"),
        choices=("attention", "aggregate", "regex", "dense", "conv", "moe", "skip", "position",
                 "class_weight", "chunk_dropout", "input_dropout", "max_chunks", "share", "years",
                 "projection", "width"),
    ),
    5: LessonCard(
        title="Unsupervised",
        metric="accuracy",
        costs=(("flops_per_image", "FLOPs per image"), ("training_flops", "FLOPs of training")),
        colour=("unfrozen", "schedule", "n_labels", "start", "pool", "depth", "width"),
        every_curve=True,
        panels=("unfrozen", "n_labels"),
    ),
    6: LessonCard(
        title="Uncertainty",
        # the CRPS on the validation year, in scaled units, so it reads the same for
        # every series; a run forecasts one series, and no view pools over series
        metric="crps",
        costs=(("flops_per_image", "FLOPs of one forecast"), ("training_flops", "FLOPs of training")),
        colour=("hidden", "depth", "kernel_size"),
        never_pooled=("series",),
        sizes=((0, 1e4, "under 10k params"), (1e4, 4e4, "10k to 40k"), (4e4, math.inf, "over 40k")),
        grids=(("depth", "hidden"), ("kernel_size", "hidden"), ("dropout", "hidden")),
        choices=("head", "kernels"),
    ),
}  # fmt: skip


def card_of(lesson: int) -> LessonCard:
    """The card of `lesson`; a lesson without one reads its runs on FLOPs, by who ran
    them, with no grids and no picture of its own."""
    return CARDS.get(lesson, LessonCard(title=""))


AXIS_WORDS = {"n_hidden_layers": "hidden layers", "hidden_dim": "width",
              "kernel_size": "kernel size", "per_class": "data share", "n_params": "parameters",
              "max_chunks": "chunks read", "first_layer": "first layer", "n_labels": "labels",
              "training_flops": "FLOPs of training", "flops_per_image": "FLOPs per image"}  # fmt: skip


def axis_word(axis: str) -> str:
    """An axis as the page names it."""
    return AXIS_WORDS.get(axis, axis.replace("_", " "))


# ---- themes: what a run has -------------------------------------------------------------


def is_on(value: object) -> bool:
    """Whether a value of a param switches something on: a switch that is on, a number
    above zero, a word other than none or off. A run without the param has it off."""
    if not is_set(value):
        return False
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | float | np.number):
        return float(value) > 0
    return str(value).lower() not in ("", "none", "off", "false", "0", "0.0")


def switched(trials: pd.DataFrame, *axes: str) -> pd.Series:
    """Per trial, whether it has one of `axes` on (`is_on`)."""
    on = pd.Series(False, index=trials.index)
    for a in axes:
        if f"p_{a}" in trials:
            on |= trials[f"p_{a}"].map(is_on)
    return on


def worded(trials: pd.DataFrame, axis: str, *words: str) -> pd.Series:
    """Per trial, whether its value of `axis` is one of `words`."""
    if f"p_{axis}" not in trials:
        return pd.Series(False, index=trials.index)
    return trials[f"p_{axis}"].astype(str).isin(words)


def named(trials: pd.DataFrame, *cases: tuple[pd.Series, str], other: str) -> pd.Series:
    """Per trial, the name of the first of `cases` (a mask, its name) it falls in, else
    `other`."""
    out = pd.Series(other, index=trials.index, dtype=object)
    for mask, name in reversed(cases):
        out[mask] = name
    return out


def regulariser(trials: pd.DataFrame) -> pd.Series:
    """Where a run of lesson 4 holds overfitting back: by leaving chunks out while it
    trains, by dropout or noise on the vectors it reads, both, or only by dropout further
    on in the model."""
    chunk = (
        switched(trials, "chunk_dropout")
        | worded(trials, "front_drop", "chunk", "both")
        | worded(trials, "front_reg", "both", "both40")
    )
    read = (
        switched(trials, "input_dropout", "input_noise", "noise")
        | worded(trials, "front_drop", "both")
        | switched(trials, "front_reg")
    )
    later = switched(
        trials, "dropout", "detector_dropout", "expert_dropout", "drophead"
    )
    return named(
        trials, (chunk & read, "chunk + input"), (chunk, "chunk dropout"),
        (read, "on the input"), (later, "dropout in the model"), other="no regulariser",
    )  # fmt: skip


OPINIONS = 4000  # training opinions of lesson 4 as handed out


def data_of(trials: pd.DataFrame) -> pd.Series:
    """How many opinions a run of lesson 4 trains on, beside the 4000 handed out."""
    rows_ = column(trials, "n_train")
    out = named(
        trials, (rows_ < OPINIONS, f"under {OPINIONS} opinions"),
        (rows_ > OPINIONS, f"over {OPINIONS} opinions"), other=f"{OPINIONS} opinions",
    )  # fmt: skip
    return out.where(rows_.notna())


def first_layer(trials: pd.DataFrame) -> pd.Series:
    """What brings a chunk's vector down to the model's width: a projection that is
    learned, or one that is fixed and has no weights (a selection of its numbers, or a
    fixed mix of them)."""
    return named(
        trials, (worded(trials, "projection", "first", "best"), "fixed selection"),
        (worded(trials, "projection", "random", "hash"), "fixed mix"),
        other="learned projection",
    )  # fmt: skip


def mixing(trials: pd.DataFrame) -> pd.Series:
    """What lets a chunk read other chunks before they are pooled."""
    kernels, attention = switched(trials, "conv"), switched(trials, "attention")
    return named(
        trials, (kernels & attention, "kernels + attention"), (kernels, "kernels"),
        (attention, "attention"), other="no mixing",
    )  # fmt: skip


def pooling(trials: pd.DataFrame) -> pd.Series:
    """How the chunks of an opinion become one vector."""
    out = trials.p_aggregate.map(word) if "p_aggregate" in trials else pd.Series("mean", index=trials.index, dtype=object)  # fmt: skip
    out[switched(trials, "beta")] = "smooth max"
    return out


def classifier(trials: pd.DataFrame) -> pd.Series:
    """What stands between the opinion's vector and the scores."""
    experts = switched(trials, "moe") | (column(trials, "p_experts") > 1)
    return named(
        trials,
        (experts, "experts"),
        (switched(trials, "dense"), "dense"),
        other="linear",
    )


def loss_of(trials: pd.DataFrame) -> pd.Series:
    """What a run changes in the loss, beside plain cross-entropy."""
    parts = (
        (switched(trials, "class_weight"), "class weights"),
        (switched(trials, "gamma"), "focal"),
        (switched(trials, "tau"), "logit adjusted"),
        (switched(trials, "handicap"), "handicap"),
    )
    out = pd.Series("", index=trials.index, dtype=object)
    for mask, name in parts:
        out[mask] = out[mask].map(
            lambda had, name=name: f"{had} + {name}" if had else name
        )
    return out.where(out != "", "plain loss")


class Theme(NamedTuple):
    """An axis a lesson reads from a run's params: its name, how it reads the trials, and
    its levels in the order a picture shows them (a level not named there comes after)."""

    name: str
    of: Callable[[pd.DataFrame], pd.Series]
    order: tuple[str, ...] = ()


THEMES: dict[str, tuple[Theme, ...]] = {
    "language": (
        Theme("regulariser", regulariser, ("no regulariser", "dropout in the model", "on the input", "chunk dropout", "chunk + input")),
        Theme("data", data_of, (f"under {OPINIONS} opinions", f"{OPINIONS} opinions", f"over {OPINIONS} opinions")),
        Theme("first_layer", first_layer, ("learned projection", "fixed selection", "fixed mix")),
        Theme("mixing", mixing, ("no mixing", "attention", "kernels", "kernels + attention")),
        Theme("pooling", pooling, ("mean", "weighted")),
        Theme("classifier", classifier, ("linear", "dense", "experts")),
        Theme("loss", loss_of, ("plain loss", "class weights")),
    ),
}  # fmt: skip


def themes_of(card: LessonCard) -> tuple[Theme, ...]:
    """The themes of a card's lesson."""
    return THEMES.get(card.themes, ())


def with_themes(trials: pd.DataFrame, card: LessonCard) -> pd.DataFrame:
    """`trials` with every theme of the card as a param of its own, `p_<theme>`."""
    if trials.empty:
        return trials
    return trials.assign(**{f"p_{t.name}": t.of(trials) for t in themes_of(card)})


def in_order(card: LessonCard, axis: str, found: list[str]) -> list[str]:
    """The levels `found` of `axis` as a picture shows them: a theme's in its own order,
    any other axis as found."""
    theme = next((t for t in themes_of(card) if t.name == axis), None)
    if theme is None:
        return found
    return [v for v in theme.order if v in found] + [
        v for v in found if v not in theme.order
    ]


# ---- who is who ------------------------------------------------------------------------


def read_roster(path: Path | None) -> dict[str, str]:
    """The teacher's roster: a TOML file of `login = "Name"` lines, under a `[names]`
    table or at the top. Empty when there is no such file."""
    if path is None or not path.is_file():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    table = data.get("names", data)
    return {str(k): v for k, v in table.items() if isinstance(v, str)}


def course_logins(
    subs: Iterable[Submission], teacher: str | None, roster: Iterable[str] = ()
) -> list[str]:
    """The course's logins in the order that gives them their looks (`looks`): the
    roster's first, then every other login as first seen in the class repository (by
    lesson, then earliest submission, then login), so a login that joins later comes
    last. The teacher is none of them."""
    seen = sorted(subs, key=lambda s: (s.lesson, s.submitted_at, s.student.lower()))
    order = dict.fromkeys([*roster, *(s.student for s in seen)])
    skip = (teacher or "").lower()
    return [login for login in order if login.lower() != skip]


def display_names(people: Iterable[str], roster: Mapping[str, str]) -> dict[str, str]:
    """The name the page shows for each of `people`: the roster's, else the login; the
    teacher keeps `TEACHER` beside it."""
    out = {}
    for p in people:
        login = p.removesuffix(TEACHER)
        name = roster.get(login, login)
        out[p] = name + TEACHER if is_teacher(p) else name
    return out


def swatch(look: Look) -> str:
    """A student's colour and marker as a small picture beside their name."""
    c = look.colour
    shape = {
        "circle": "<circle cx='8' cy='8' r='5'/>",
        "square": "<rect x='3.5' y='3.5' width='9' height='9'/>",
        "diamond": "<path d='M8 2l6 6-6 6-6-6z'/>",
        "triangle-up": "<path d='M8 2.5l6 10.5H2z'/>",
        "triangle-down": "<path d='M8 13.5L2 3h12z'/>",
        "x": f"<path d='M3 3l10 10M13 3L3 13' stroke-width='3' stroke='{c}'/>",
        "cross": f"<path d='M8 2v12M2 8h12' stroke-width='3.4' stroke='{c}'/>",
        "star": "<path d='M8 1.5l1.9 4.3 4.6.4-3.5 3 1.1 4.6L8 11.3 3.9 13.8 5 9.2l-3.5-3 4.6-.4z'/>",
        "pentagon": "<path d='M8 2l6 4.4-2.3 7.1H4.3L2 6.4z'/>",
    }.get(look.symbol, f"<circle cx='8' cy='8' r='4.5' fill='none' stroke='{c}' stroke-width='1.5'/>")  # fmt: skip
    return f"<svg width='16' height='16' viewBox='0 0 16 16' fill='{c}' aria-hidden='true'>{shape}</svg>"


def what_of(trials: pd.DataFrame, tags: Mapping[str, list[str]]) -> pd.Series:
    """What each run is, in words: the tags of its idea, or the handed-out search."""
    return pd.Series(
        [
            "handed-out search"
            if o == "notebook" or not name
            else " + ".join(tags.get(name, [])) or str(name)
            for o, name in zip(trials.origin, trials.idea_name, strict=True)
        ],
        index=trials.index,
        dtype=object,
    )


class RunCards(TypedDict, total=False):
    """The arguments of `blocks.front` that give each run its card and its click."""

    names: Mapping[str, str]
    label: pd.Series
    detail: pd.Series
    facts: pd.Series | None
    key: pd.Series
    people: Mapping[str, Look]


def params_per_image(trials: pd.DataFrame) -> pd.Series:
    """Parameters per training image of every trial, NaN where the parameters or the
    training rows are unknown."""
    params, rows_ = column(trials, "n_params"), column(trials, "n_train")
    return (params / rows_.where(rows_ > 0)).where(params > 0)


def run_cards(
    trials: pd.DataFrame,
    card: LessonCard,
    names: Mapping[str, str],
    tags: Mapping[str, list[str]],
    people: Mapping[str, Look],
) -> RunCards:
    """What the card of each run says, as the arguments of `blocks.front` that carry it:
    who ran it, its idea, where it lies on the axes no view pools over and on the axes the
    card colours by, and its `ref`, by which a click opens the whole run."""
    point = list(
        dict.fromkeys(
            a for a in (*card.never_pooled, *card.colour) if f"p_{a}" in trials
        )
    )
    per_image = params_per_image(trials)

    def facts_of(i: int, vals: tuple[object, ...]) -> str:
        parts = [
            f"{axis_word(a)} {chip_value(v)}"
            for a, v in zip(point, vals, strict=True)
            if is_set(v)
        ]
        v = per_image.iloc[i]
        if math.isfinite(v):
            parts.append(
                f"params per image {v:.0f}" if v >= 10 else f"params per image {v:.1f}"
            )
        return " · ".join(parts)

    rows_of = (
        zip(*(trials[f"p_{a}"] for a in point), strict=True)
        if point
        else [()] * len(trials)
    )
    facts = (
        pd.Series([facts_of(i, vals) for i, vals in enumerate(rows_of)], index=trials.index)
        if point or per_image.notna().any()
        else None
    )  # fmt: skip
    return {
        "names": names,
        "label": trials.student.map(lambda s: names.get(s, s)),
        "detail": what_of(trials, tags),
        "facts": facts,
        "key": trials.ref,
        "people": people,
    }


# ---- view 1: where the class searched --------------------------------------------------


# a layer of a signature that shapes the numbers; the rest (GELU, Dropout) acts on its output
SHAPED = re.compile(r"^(\w+)\((\d+)->(\d+)\)$")


def layer_lines(signature: object) -> list[str]:
    """A run's `architecture` signature (`Linear(384->16) > Identity > GELU > ...`) as one
    line per layer that shapes the numbers, with what acts on its output after it:
    `Linear 384→16 · GELU · Dropout`. `Identity` is a part left out and is not shown."""
    lines: list[list[str]] = []
    for part in word(signature).split(" > "):
        part = part.strip()
        if not part or part == "Identity":
            continue
        shaped = SHAPED.match(part)
        if shaped or not lines:
            lines.append([f"{shaped[1]} {shaped[2]}→{shaped[3]}" if shaped else part])
        else:
            lines[-1].append(part)
    return [" · ".join(line) for line in lines]


def rounded(values: object, digits: int = 4) -> list[float | None] | None:
    """A curve with its numbers rounded, so a page carries hundreds of them; None stays."""
    if not isinstance(values, list | tuple):
        return None
    return [round(v, digits) if isinstance(v, int | float) and math.isfinite(v) else None for v in values]  # fmt: skip


def run_details(
    trials: pd.DataFrame,
    names: Mapping[str, str],
    tags: Mapping[str, list[str]],
    themes: Iterable[str] = (),
) -> dict[str, dict[str, object]]:
    """Per run, keyed by its `ref`, what a click on it in view 1 opens: who ran it under
    which idea, the idea's question and expectation, what it scores and costs, its graph
    (`graph_of`, None for a run that logged none) and its layers (`layer_lines`), every
    param it was run with (`themes` are read from those and are none of them), and its
    curves epoch by epoch."""
    what = what_of(trials, tags)
    read = {f"p_{t}" for t in themes}
    params = [c for c in trials.columns if c.startswith("p_") and c not in read]
    out: dict[str, dict[str, object]] = {}
    for i, r in trials.iterrows():
        losses = r.get("losses")
        train, test = losses if isinstance(losses, list | tuple) and len(losses) == 2 else (None, None)  # fmt: skip
        out[str(r.ref)] = {
            "who": "the handed-out search" if is_teacher(r.student) else names.get(r.student, r.student),
            "what": what[i],
            "idea": word(r.get("idea")) if r.origin != "notebook" else "",
            "expects": word(r.get("expects")) if r.origin != "notebook" else "",
            "builds_on": word(r.get("builds_on")),
            "costs": {
                k: number(r.get(k))
                for k in ("flops_per_image", "training_flops", "n_params", "n_train")
                if math.isfinite(number(r.get(k)))
            },
            "layers": layer_lines(r.get("architecture")),
            "graph": r.get("graph") if isinstance(r.get("graph"), dict) else None,
            "config": {c[2:]: chip_value(r[c]) for c in params if is_set(r[c])},
            "curve": rounded(r.get("curve")),
            "train": rounded(train),
            "test": rounded(test),
        }  # fmt: skip
    return out


def cost_text(value: object) -> str:
    """A cost short: `6.4 M`, a dash when there is none."""
    x = number(value)
    return "–" if math.isnan(x) or x <= 0 else flops_text(float(f"{x:.2g}"))


def split_levels(trials: pd.DataFrame, axis: str | None, least: int = 2) -> list[str]:
    """The values a view can be split by, of `axis`, when the trials take `least` of them
    or more; an encoder from small to large."""
    if axis is None or f"p_{axis}" not in trials:
        return []
    values = trials[f"p_{axis}"].dropna()
    if values.astype(str).nunique() < least:
        return []
    if axis == "encoder":
        return encoder_order(values.astype(str))
    return levels(values)[1]


def split_axis(trials: pd.DataFrame, card: LessonCard) -> str | None:
    """The axis never pooled over that the trials take more than one value of."""
    return next((a for a in card.never_pooled if split_levels(trials, a)), None)


def split_value(trials: pd.DataFrame, axis: str) -> pd.Series:
    """Each trial's value of `axis` as the split chips name it."""
    col = trials[f"p_{axis}"]
    return col.astype(str) if axis == "encoder" else levels(col)[0]


def with_split(trials: pd.DataFrame, axis: str | None) -> pd.DataFrame:
    """`trials` with `_split`, each trial's value of `axis` as the split chips name it."""
    if axis is None:
        return trials.assign(_split="all")
    return trials.assign(_split=split_value(trials, axis))


def in_split(trials: pd.DataFrame, value: str) -> pd.DataFrame:
    """The trials of `with_split` at `value` (`all`: every trial)."""
    return trials if value == "all" else trials[trials._split == value]


def front_view(
    trials: pd.DataFrame,
    card: LessonCard,
    noise: Noise | None,
    metric: str,
    people: Mapping[str, Look],
    names: Mapping[str, str],
    tags: Mapping[str, list[str]],
    ids: pd.DataFrame,
    finals: pd.DataFrame,
) -> tuple[str, dict[str, go.Figure]]:
    """View 1: every finished trial as its score against its cost, coloured by who ran
    it or by a design axis of the card, each level of it in one hue on every drawing, with
    a strip per person under it of the cost of every trial they ran. Every drawing has the
    same rows of strips and the axes of the whole class, so a chip changes what is drawn
    and not where. Each drawing is one figure keyed `cost|colour|split`; chips pick it."""
    costs = [(c, w) for c, w in card.costs if (column(trials, c) > 0).any()] or list(
        card.costs[:1]
    )
    colours = ["student"] + [a for a in card.colour if f"p_{a}" in trials and trials[f"p_{a}"].dropna().astype(str).nunique() > 1]  # fmt: skip
    axis = split_axis(trials, card)
    splits = ["all", *split_levels(trials, axis)]
    trials = with_split(trials, axis)
    busiest = trials._split.value_counts().idxmax() if axis else "all"
    # the levels of an axis over the whole class, so a level keeps its hue on every part
    order_of: dict[str, list[str]] = {}
    for a in colours[1:]:
        level, found = levels(trials[f"p_{a}"])
        order_of[a] = in_order(card, a, found)
        trials = trials.assign(**{f"_level_{a}": level})
    cards = run_cards(trials, card, names, tags, people)
    # a row under every drawing for each student who ran a trial of the class, in every part
    lined = [p for p in people if (trials.student == p).any() and not is_teacher(p)]
    figs: dict[str, go.Figure] = {}
    baseline = (noise.center, noise.spread) if noise is not None else None
    lower = lower_is_better(metric, minimised_of(trials))
    for cost, cost_label in costs:
        for colour in colours:
            for s in splits:
                part = in_split(trials, s)
                rest = None if s == "all" else trials.drop(part.index)
                by = "who ran it" if colour == "student" else axis_word(colour)
                title = f"Every finished trial, by {by}" + (
                    "" if s == "all" else f" · {axis_word(axis or '')} {s}"
                )
                figs[f"{cost}|{colour}|{s}"] = blocks.front(
                    part, title=title, cost=cost, cost_label=cost_label, score_label=metric,
                    colour="student" if colour == "student" else f"_level_{colour}",
                    colour_label=axis_word(colour), order=order_of.get(colour),
                    looks=people if colour == "student" else None, baseline=baseline,
                    strips=part, strip_rows=lined, context=rest,
                    part_label=f"{axis_word(axis or '')} {s}", lower_is_better=lower, **cards,
                )  # fmt: skip
    chips = "".join(
        f"<div class='chips' data-dim='{dim}' data-busy='{esc(busiest)}'{hidden}><span class='lbl'>{esc(lbl)}</span>"
        + "".join(
            f"<button type='button' class='chip' data-value='{esc(v)}' aria-pressed='{str(i == 0).lower()}'>{esc(t)}</button>"
            for i, (v, t) in enumerate(opts)
        )
        + "</div>"
        for dim, lbl, opts, hidden in (
            ("cost", "cost", [(c, w) for c, w in costs], "" if len(costs) > 1 else " hidden"),
            ("colour", "colour by", [(c, "who" if c == "student" else axis_word(c)) for c in colours], ""),
            ("split", axis_word(axis or ""), [(s, "all" if s == "all" else s) for s in splits], "" if axis else " hidden"),
        )
    )  # fmt: skip
    present = [p for p in people if (trials.student == p).any()]
    present = [p for p in present if not is_teacher(p)] + [p for p in present if is_teacher(p)]  # fmt: skip
    cost = costs[0][0]
    whos, details = "", ""
    for p in present:
        own = trials[(trials.student == p) & (trials.origin == "study")]
        spent = column(own, cost)
        spent = spent[spent > 0]
        if is_teacher(p):
            name, reach = "teacher · the handed-out search", ""
        else:
            name = names.get(p, p)
            reach = f"{cost_text(spent.min())}–{cost_text(spent.max())}" if len(spent) else "no study of their own"  # fmt: skip
        whos += (
            f"<button type='button' data-who='{esc(p)}' data-colour='{esc(people[p].colour)}' "
            f"data-symbol='{esc(people[p].symbol)}' aria-pressed='false'>{swatch(people[p])}"
            f"<span>{esc(name)}</span><small class='num'>{reach}</small></button>"
        )
        mine = ids[(ids.student == p) & (ids.author != COURSE)].sort_values("start")
        items = "".join(
            f"<li><span>{esc(' + '.join(tags.get(r.name, [])) or r.name)}</span>"
            f"<span class='num'>{number_text(r.final)}</span>"
            f"<span class='num muted'>{cost_text(final_cost(finals, r, cost))}</span></li>"
            for r in rows(mine)
        )
        details += (
            f"<div data-who='{esc(p)}' hidden><h4>{esc(names.get(p, p))}: {plural(len(mine), 'idea')}</h4>"
            f"<ul>{items}</ul></div>"
        )
    left = int((~(column(trials, cost) > 0)).sum())
    out = (
        (
            f"<p class='muted'>Left out: {plural(left, 'trial')} that logged no {esc(costs[0][1])}.</p>"
            if left
            else ""
        )
        + "<div class='front-wrap'><div><div class='controls'>"
        + chips
        + "<div class='chips' id='front-level' hidden></div>"
        + "</div><div class='fig' id='front-fig' data-runs></div></div><aside class='who'><div class='who-list'>"
        + whos
        + "</div><div class='detail'><p class='muted' data-who=''>Click a student to light up "
        "their runs and list their ideas.</p>"
        + details
        + "</div></aside></div>"
        + "<section class='run' aria-live='polite' hidden></section>"
        + "<script type='application/json' id='front-runs'>"
        + json.dumps(
            run_details(trials, names, tags, [t.name for t in themes_of(card)])
        ).replace("</", "<\\/")
        + "</script>"
    )
    return out, figs


def final_cost(finals: pd.DataFrame, idea: SimpleNamespace, cost: str) -> float:
    """The cost of the latest final of an idea's study."""
    mine = finals[(finals.student == idea.student) & (finals.study == idea.study)]
    if mine.empty or cost not in mine:
        return float("nan")
    return number(mine.sort_values("start")[cost].iloc[-1])


# ---- view 2: how the models learn ------------------------------------------------------


# the groups of view 2 by data share (images per class, a decade each) and by parameters
# per training image (under one a model has more images than weights to learn them by heart)
BY_SHARE = (
    (0, 100, "under 100 per class"),
    (100, 1000, "100 to 1000"),
    (1000, math.inf, "over 1000"),
)
BY_IMAGE = (
    (0, 1, "under 1 param per image"),
    (1, 3, "1 to 3"),
    (3, math.inf, "over 3"),
)
MAX_PANELS = 6  # levels of an axis that still read as panels side by side
MOST_LINES = 150  # trials a panel draws; more only darken the band they make


def curves_view(
    trials: pd.DataFrame,
    card: LessonCard,
    metric: str,
    cards: RunCards | None = None,
) -> tuple[str, dict[str, go.Figure]]:
    """View 2: the train and test loss of every trial per epoch, on the runs the card names,
    or the handed-out search, or every trial, in panels by the size of the model (the card's
    `sizes`). Where the trials carry a data share or know their parameters and training rows,
    a chip regroups the same curves by data share or by parameters per training image, and
    a chip per axis of the card's `panels` gives a panel to each level of that axis (up to
    `MAX_PANELS`). A panel draws `MOST_LINES` trials at most, spread over its scores. One
    figure per grouping, keyed `curves|<column>`. Hovering a line shows the card of its
    trial and a click opens the trial in the run panel under the picture (`cards`, as
    `run_cards` gives them; the cost on the card is the card's first)."""
    axis, value = card.curves_of or ("", "")
    on = trials[f"p_{axis}"].astype(str) == value if f"p_{axis}" in trials else None
    if on is not None and on.any():
        part, which = trials[on], f"every trial on {axis_word(axis)} {value}"
    elif card.every_curve:
        part, which = trials, "every finished trial"
    elif (trials.origin == "notebook").any():
        part, which = trials[trials.origin == "notebook"], "the handed-out search"
    else:
        part, which = trials, "every finished trial"
    part = part.assign(_per_image=params_per_image(part))
    cost, cost_label = next(
        ((c, w) for c, w in card.costs if (column(trials, c) > 0).any()), card.costs[0]
    )
    have = cards or RunCards()
    groupings = [("n_params", "parameters", card.sizes, "n_params")]
    if "p_per_class" in part and column(part, "p_per_class").notna().any():
        groupings.append(("per_class", axis_word("per_class"), BY_SHARE, "p_per_class"))
    if part._per_image.notna().any():
        groupings.append(("per_image", "parameters per image", BY_IMAGE, "_per_image"))
    for a in card.panels:
        if f"p_{a}" not in part:
            continue
        level, found = levels(part[f"p_{a}"])
        order = in_order(card, a, found)
        if not 2 <= len(order) <= MAX_PANELS:
            continue
        # a level is a panel: the block groups by a number, here the place of the level
        part = part.assign(
            **{f"_panel_{a}": level.map({v: k for k, v in enumerate(order)})}
        )
        groups = tuple((k, k + 1, v) for k, v in enumerate(order))
        groupings.append((a, axis_word(a), groups, f"_panel_{a}"))
    figs = {
        f"curves|{by}": blocks.curves(
            part,
            title=f"Loss per epoch, {which}",
            groups=groups,
            size=size,
            noun="trials",
            most=MOST_LINES,
            cost=cost,
            label=have.get("label"),
            detail=have.get("detail"),
            facts=have.get("facts"),
            key=have.get("key"),
            people=have.get("people"),
        )
        for by, _, groups, size in groupings
    }
    lead = (
        f"The test loss and the train loss after every epoch of {which}, a line per trial, by the size of "
        "the model. A test loss that turns up while the train loss keeps falling is a model learning "
        "its training set by heart."
    )
    if len(part) > MOST_LINES:
        lead += (
            f" A panel draws at most {MOST_LINES} of its trials, spread from its lowest score to its "
            "highest; its title counts them all."
        )
    chips = ""
    if len(groupings) > 1:
        names = [name for _, name, _, _ in groupings[1:]]
        lead += f" The panels can also be grouped by {' and by '.join(names)}."
        chips = (
            "<div class='chips' id='curves-by'><span class='lbl'>panels by</span>"
            + "".join(
                f"<button type='button' class='chip' data-fig='curves|{by}' "
                f"aria-pressed='{str(k == 0).lower()}'>{esc(name)}</button>"
                for k, (by, name, _, _) in enumerate(groupings)
            )
            + "</div>"
        )
    return (
        f"<p class='lead'>{esc(lead)}</p>{chips}<div class='fig' id='curves' data-fig='curves|n_params' data-runs "
        f"data-score='{esc(metric)}' data-cost='{esc(cost_label)}'></div>"
        "<section class='run' aria-live='polite' hidden></section>"
    ), figs


# ---- view 3: two choices together ------------------------------------------------------


# axes a grid reads in bins of a fixed width, whatever values a search drew
BINS = {"dropout": 0.05, "chunk_dropout": 0.05, "input_dropout": 0.05}
# what a run cost, which a grid may cross with a choice; it reads them per half a power of ten
COSTS = ("n_params", "flops_per_image", "training_flops")
# sizes a grid reads at their nearest power of two
TWOS = ("width", "hidden_dim")


def binned(values: pd.Series, width: float) -> tuple[pd.Series, list[str]]:
    """A number in bins of `width`, each named by its edges (`0.10–0.15`), and the bins
    that hold a value, in order."""
    present = pd.to_numeric(values, errors="coerce").dropna()
    low = np.floor(present / width + 1e-9) * width

    def name(x: float) -> str:
        return f"{x:.2f}–{x + width:.2f}"

    return low.map(name).reindex(values.index), [name(x) for x in sorted(low.unique())]


def decades(values: pd.Series) -> tuple[pd.Series, list[str]]:
    """A positive number per half a power of ten, its edges at 10ⁿ and 3·10ⁿ (each about
    half a power apart), each bin named by its edges (`10⁴–3·10⁴`, `3·10⁴–10⁵`), and the
    bins that hold a value, in order."""
    present = pd.to_numeric(values, errors="coerce")
    present = present[present > 0]
    power = np.floor(np.log10(present) + 1e-9).astype(int)
    upper = (present >= 3 * 10.0**power - 1e-9).astype(int)  # 1 from 3·10ⁿ up
    up = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def ten(k: int) -> str:
        return f"10{str(k).translate(up)}"

    def name(k: int, half: int) -> str:
        return f"3·{ten(k)}–{ten(k + 1)}" if half else f"{ten(k)}–3·{ten(k)}"

    bins = list(zip(power, upper, strict=True))
    named = pd.Series([name(k, h) for k, h in bins], index=present.index, dtype=object)
    return named.reindex(values.index), [name(k, h) for k, h in sorted(set(bins))]


def twos(values: pd.Series) -> tuple[pd.Series, list[str]]:
    """A positive number at its nearest power of two, and those powers that hold a value,
    in order."""
    present = pd.to_numeric(values, errors="coerce")
    present = present[present > 0]
    power = np.exp2(np.round(np.log2(present))).astype(int)
    return power.astype(str).reindex(values.index), [
        str(v) for v in sorted(power.unique())
    ]


class Range(NamedTuple):
    """What the class tried of one axis: the level of every finished trial that sets it
    (`levels` over all of them), those levels in order, and the search of each trial."""

    level: pd.Series
    order: list[str]
    search: pd.Series


def class_range(scope: pd.DataFrame, axis: str) -> Range:
    """The `Range` of `axis` over `scope`, every finished trial of the class (within one
    value of the axis never pooled over)."""
    col = f"p_{axis}"
    if col not in scope:
        return Range(pd.Series(dtype=object), [], pd.Series(dtype=object))
    width = BINS.get(axis)
    level, order = (
        decades(scope[col]) if axis in COSTS
        else twos(scope[col]) if axis in TWOS
        else binned(scope[col], width) if width
        else levels(scope[col])
    )  # fmt: skip
    has = level.notna()
    return Range(level[has], order, scope.experiment[has])


def edge_line(
    axis: str, value: str, shown: list[str], tried: Range, numeric: bool, what: str
) -> str:
    """A line for a best `what` at `value` of `axis` that lies at an edge of the levels
    `shown`. At the edge of what the class `tried` of the axis: nobody looked past it.
    Where other searches tried past that edge: how many trials did, and of how many
    searches. Empty when the best lies inside, or the axis is no number."""
    order = tried.order
    if not numeric or value not in order or value not in shown or len(order) < 2:
        return ""
    if value == order[-1]:
        return f"The best {what} is at {axis_word(axis)} {value}, the largest anyone tried: nobody looked past it."  # fmt: skip
    if value == order[0]:
        return f"The best {what} is at {axis_word(axis)} {value}, the smallest anyone tried: nobody looked below it."  # fmt: skip
    at = order.index(value)
    for edge, past in ((shown[-1], order[at + 1 :]), (shown[0], order[:at])):
        if value != edge or not past:
            continue
        mask = tried.level.isin(past)
        n, k = int(mask.sum()), tried.search[mask].nunique()
        span = past[0] if len(past) == 1 else f"{past[0]} to {past[-1]}"
        of = "one search" if k == 1 else f"{k} searches"
        text = f"{axis_word(axis)} {span} was tried in {plural(n, 'trial')} of {of}, outside these searches."  # fmt: skip
        return text[0].upper() + text[1:]
    return ""


def tried_both(trials: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """The trials of every search that tried both axes at more than one value."""
    cols = [f"p_{a}", f"p_{b}"]
    if any(c not in trials for c in cols) or trials.empty:
        return trials.iloc[:0]
    varied = trials.groupby("experiment")[cols].transform(lambda v: v.dropna().astype(str).nunique())  # fmt: skip
    return trials[(varied > 1).all(axis=1)]


MAX_GRIDS = 14  # heatmaps one row of chips still holds
# what a search repeats or fixes, which is no choice to cross with another
NO_CHOICE = {"dataset", "seed", "repeat", "epochs", "n_train"}


def crossed_pairs(
    trials: pd.DataFrame, skip: Iterable[str] = (), most: int = MAX_GRIDS
) -> list[tuple[str, str]]:
    """The pairs of axes that one search tried together, each at more than one value,
    `most` pairs at most. A search shares its trials over the pairs it crossed, and the
    pair with the most trials comes first: a search of two axes counts in full for its
    one pair, a search of four axes for a sixth in each of its six. `skip` and `NO_CHOICE`
    are no axis of a pair."""
    if trials.empty or "experiment" not in trials:
        return []
    out = NO_CHOICE | set(skip)
    axes = [c for c in trials.columns if c.startswith("p_") and c[2:] not in out]
    count: dict[tuple[str, str], float] = {}
    for _, g in trials.groupby("experiment"):
        varied = [c[2:] for c in axes if g[c].dropna().astype(str).nunique() > 1]
        pairs = list(itertools.combinations(varied, 2))
        for pair in pairs:
            count[pair] = count.get(pair, 0.0) + len(g) / len(pairs)
    return sorted(count, key=lambda pair: -count[pair])[:most]


def grid_name(rows: str, cols: str, *facets: str) -> str:
    """A grid's name as a file name takes it: its two axes and, when the grid is one part of
    the class (a data share, an encoder, or both), that part: `depth_width_256`."""
    parts = [rows, cols, *(f for f in facets if f != "all")]
    return "_".join(re.sub(r"[^A-Za-z0-9.]+", "-", str(x)).strip("-") for x in parts)


def grids_view(
    trials: pd.DataFrame,
    card: LessonCard,
    noise: Noise | None,
    metric: str,
    cards: RunCards | None = None,
) -> tuple[str, dict[str, go.Figure]]:
    """View 3: one grid at a time. A chip per pair of the card (a card that names none:
    per pair of axes one search tried together, `crossed_pairs`), a grid over every search
    that tried both axes (a cost of the run, `COSTS`, may be one of the two). Every axis
    never pooled over that is not one of the two has a row of chips, also when the class
    tried one value of it: a chip per value narrows the grid to that part, `all` reads
    every part, and the rows combine (encoder and data share at once). A chip carries how
    many trials its part holds; the page hides a chip whose part holds none. Every part
    keeps the rows, columns and size of `all`, so a part shows what is not tried in it as
    hatched cells. Grid `grid<i>-<k>` is pair `i` at its `k`-th combination of the rows,
    `all` first; a combination no trial holds has no grid. Then the lesson's own picture, whose runs carry `cards` where it has them."""
    figs: dict[str, go.Figure] = {}
    pairs, facets, missing = [], [], []
    center = noise.center if noise is not None else None
    # a difference with the baseline in points for a share, in its own units for a measure
    scale, lower = scale_of(metric), lower_is_better(metric, minimised_of(trials))
    # every grid, drawn once the lesson's scale is known
    drawn: list[tuple[str, Callable[..., go.Figure]]] = []
    seen: list[float] = []  # the value of every tried cell of the lesson's grids
    # a cost crosses a choice as if it were one: under the name of a param
    crossed = trials.assign(**{f"p_{c}": trials[c] for c in COSTS if c in trials and f"p_{c}" not in trials})  # fmt: skip
    pairs_of = card.grids or crossed_pairs(trials, [t.name for t in themes_of(card)])
    for i, (a, b) in enumerate(pairs_of):
        tried = tried_both(crossed, a, b)
        title = f"{axis_word(a)} × {axis_word(b)}"
        if tried.empty:
            missing.append(title)
            continue
        axes = [x for x in card.never_pooled if x not in (a, b) and split_levels(tried, x, least=1)]  # fmt: skip
        tried = tried.assign(**{f"_split_{x}": split_value(tried, x) for x in axes})
        # the levels of the grid over every part, which every part keeps
        ra, rb = class_range(crossed, a), class_range(crossed, b)
        tried = tried.assign(
            _a=ra.level.reindex(tried.index),
            _b=rb.level.reindex(tried.index),
            _student=students_only(tried.student),
        )
        order = {
            "_a": [v for v in ra.order if v in set(tried._a)],
            "_b": [v for v in rb.order if v in set(tried._b)],
        }
        values = {x: ["all", *split_levels(tried, x, least=1)] for x in axes}
        combos = list(itertools.product(*values.values()))
        where = [
            "".join(f" · {axis_word(x)} {v}" for x, v in zip(axes, combo, strict=True) if v != "all")
            for combo in combos
        ]  # fmt: skip
        widest = max(24 + blocks.TITLE_EM * len(title + w) for w in where)
        parts: dict[str, dict[str, object]] = {}
        for k, combo in enumerate(combos):
            part = tried
            for x, v in zip(axes, combo, strict=True):
                if v != "all":
                    part = part[part[f"_split_{x}"] == v]
            if part.empty:
                continue
            fkey = f"grid{i}-{k}"
            drawn.append((fkey, partial(
                blocks.grid, part, "_a", "_b", title=f"{title}{where[k]}", order=order,
                row_label=axis_word(a), col_label=axis_word(b), baseline=center,
                who="_student", min_width=widest, scale=scale, lower_is_better=lower,
            )))  # fmt: skip
            table = cells(part, "_a", "_b", order, who="_student")
            tried_cells = table[table.n > 0]["median"]
            seen += list(
                tried_cells if center is None else scale * (tried_cells - center)
            )
            of = (
                f"{searches_text(part.experiment.nunique())} that tried both, "
                f"{plural(len(part), 'trial')} of {plural(part._student.nunique(), 'student')}"
            )
            parts["|".join(combo)] = {
                "key": fkey, "name": grid_name(a, b, *combo), "of": of, "n": len(part),
            }  # fmt: skip
        pairs.append(
            f"<button type='button' class='chip' data-pair='{i}'>{esc(title)}</button>"
        )
        rows_ = "".join(
            f"<div class='chips' data-axis='{esc(x)}'><span class='lbl'>{esc(axis_word(x))}</span>"
            + "".join(
                f"<button type='button' class='chip' data-value='{esc(v)}'>{esc(v)} <small class='n'></small></button>"
                for v in vs
            )
            + "</div>"
            for x, vs in values.items()
        )  # fmt: skip
        facets.append(
            f"<div class='grid-facets' data-pair='{i}' data-parts='{esc(json.dumps(parts))}' hidden>{rows_}</div>"
        )
    # one scale for the lesson: pale at its median cell, as far as its farthest cell
    mid = float(np.median(seen)) if seen else 0.0
    around = (mid, max((abs(v - mid) for v in seen), default=1.0))
    span = (min(seen), max(seen)) if seen else None
    for fkey, draw_grid in drawn:
        figs[fkey] = draw_grid(around=around, span=span)
    own = OWN.get(card.own)
    extra = ""
    if own is not None:
        found = own(trials, noise, metric, cards or RunCards())
        if found is not None:
            title, lead, fig = found
            figs["own"] = fig
            extra = (
                f"<h3 class='own'>The lesson’s own picture: {esc(title)}</h3><p class='of'>{esc(lead)}</p>"
                "<div class='fig' id='own' data-fig='own' data-runs></div>"
                "<section class='run' aria-live='polite' hidden></section>"
            )
    above = "points" if scale == 100 else metric
    unit = f"{above} above the baseline" if noise is not None else metric
    head = (
        f"<p class='lead'>Two choices crossed, as a map of where the class has been. A cell is the median "
        f"of its trials in {unit}, with how many trials and students it holds; a cell of one or two trials "
        f"says little on its own. Every heatmap of the lesson has one colour scale, drawn beside it: pale is the lesson's median cell, {'red lies under it, blue above it: red is the better side, a lower ' + metric if lower else 'blue lies under it, red above it'}; the black bar along the scale runs from the lowest cell of the grid on show to its highest. The black frame is the best cell of {LEAST} trials or more, hatched is a "
        "cell nobody tried. A cost (parameters, FLOPs) is read per half a power of ten (10ⁿ, 3·10ⁿ), a width at its nearest power of two, dropout in steps of 0.05.</p>"
    )
    body = (
        "<div class='controls'><div class='chips' id='grid-pair'><span class='lbl'>heatmap</span>"
        + "".join(pairs) + "</div>" + "".join(facets) + "</div>"
        "<p class='of' id='grid-of'></p><div class='fig' id='grid-fig'></div>"
        if pairs
        else "<p class='muted'>No search tried both axes of any pair this lesson names.</p>"
    ) + (
        f"<p class='muted'>No search tried both: {esc(', '.join(missing))}.</p>" if missing and pairs else ""
    )  # fmt: skip
    return head + body + extra, figs


BEAT = 187  # steps of one heartbeat in lesson 2's data


def receptive_field(k: float, depth: float, downsample: object) -> int:
    """How many input steps one position sees after the first kernel and `depth` blocks
    of a kernel `k`, each followed by a downsample of 2 (lesson 2's handed-out design)."""
    k, depth = int(k), int(depth)
    field, jump = k, 1
    for _ in range(depth):
        field += (k - 1) * jump
        field += (1 if str(downsample) == "pool" else 2) * jump
        jump *= 2
    return field


def one_two_five(values: Iterable[float]) -> list[float]:
    """Ticks of a log axis at 1, 2 and 5 of every decade `values` span: 10, 20, 50, 100."""
    v = [float(x) for x in values if float(x) > 0]
    if not v:
        return []
    low, high = math.floor(math.log10(min(v))), math.ceil(math.log10(max(v)))
    return [m * 10.0**e for e in range(low, high + 1) for m in (1, 2, 5)]


def own_field(
    trials: pd.DataFrame, noise: Noise | None, metric: str, cards: RunCards
) -> tuple[str, str, go.Figure] | None:
    """Lesson 2: the receptive field in steps against the score, over the trials of the
    handed-out search, with a line at the length of a beat."""
    need = ["p_kernel_size", "p_depth", "p_downsample"]
    part = trials[trials.origin == "notebook"]
    if any(c not in part for c in need):
        return None
    part = part.dropna(subset=need)
    if part.empty:
        return None
    field = [receptive_field(k, d, s) for k, d, s in zip(part.p_kernel_size, part.p_depth, part.p_downsample, strict=True)]  # fmt: skip
    by = part.assign(_rf=field).groupby("_rf").score.agg(["median", "size"])
    by = by[by["size"] >= LEAST]
    if by.empty:
        return None
    scale = scale_of(metric)
    y = scale * (by["median"] - noise.center) if noise is not None else by["median"]
    fig = go.Figure()
    fig.add_scatter(
        x=by.index, y=y, mode="markers", marker={"size": 7 + 1.6 * np.sqrt(by["size"]) * 3, "color": BLUE, "opacity": 0.8},
        customdata=by["size"], hovertemplate="sees %{x} steps: %{y:.1f} · %{customdata} trials<extra></extra>",
    )  # fmt: skip
    fig.add_vline(x=BEAT, line_color=ORANGE, line_width=1.5, line_dash="dot")
    fig.add_annotation(x=math.log10(BEAT), yref="paper", y=0.04, xanchor="right", showarrow=False,
                       text=f"the whole beat, {BEAT} steps ", font={"size": 13, "color": ORANGE})  # fmt: skip
    page_style(fig, 360, "Receptive field against the score")
    ticks = one_two_five(by.index)
    fig.update_xaxes(
        type="log", tickvals=ticks, ticktext=[f"{t:g}" for t in ticks],
        title_text="steps one position sees (receptive field)",
    )  # fmt: skip
    fig.update_yaxes(
        title_text=f"{'points' if scale == 100 else metric} above the baseline"
        if noise is not None
        else metric
    )
    lead = (
        "The handed-out search by how many steps of the beat one position sees after the last block, "
        "from kernel size, depth and downsample. A dot is the median of the trials with that field; "
        "its size, how many."
    )
    return "kernel size and depth as one number", lead, fig


def own_encoder(
    trials: pd.DataFrame, noise: Noise | None, metric: str, cards: RunCards
) -> tuple[str, str, go.Figure] | None:
    """Lesson 1: the score of every trial per encoder, from the small to the large."""
    if "p_encoder" not in trials or trials.p_encoder.dropna().empty:
        return None
    fig = go.Figure()
    for k, e in enumerate(encoder_order(trials.p_encoder.dropna().astype(str))):
        scores = trials[trials.p_encoder.astype(str) == e].score
        fig.add_box(
            y=scores, name=plain(f"{e} · {len(scores)}"), boxpoints="all", jitter=0.4, pointpos=0,
            marker={"size": 4, "color": HUES[k % len(HUES)], "opacity": 0.5},
            line={"color": HUES[k % len(HUES)]}, fillcolor="rgba(0,0,0,0)",
        )  # fmt: skip
    if noise is not None:
        fig.add_hrect(y0=noise.center - noise.spread, y1=noise.center + noise.spread, fillcolor=BLUE, opacity=0.18, line_width=0)  # fmt: skip
        fig.add_hline(y=noise.center, line_color=BLUE, line_dash="dot", line_width=1.2)
    page_style(fig, 400, "The encoder against the score", showlegend=False)
    fig.update_yaxes(title_text=metric)
    lead = (
        "Every finished trial per encoder, whatever its head: a dot is one trial, the box its middle half. "
        "The band is the handed-out baseline with its spread."
    )
    return "the encoder against the score", lead, fig


LESSON3_OPTIONS = ("kernel", "skip", "gate", "moe")


def own_plain(
    trials: pd.DataFrame, noise: Noise | None, metric: str, cards: RunCards
) -> tuple[str, str, go.Figure] | None:
    """Lesson 3: the front of the trials with an option on against that of a plain head,
    every option off, at the same FLOPs per image; a run carries its card, as on the
    Pareto curve."""
    if (
        "flops_per_image" not in trials
        or not (column(trials, "flops_per_image") > 0).any()
    ):
        return None
    on = pd.Series(False, index=trials.index)
    for o in LESSON3_OPTIONS:
        if f"p_{o}" in trials:
            on |= trials[f"p_{o}"].map(
                lambda v: is_set(v) and str(v) not in ("False", "none", "0")
            )
    part = trials.assign(p_head=np.where(on, "with an option", "plain head"))
    fig = blocks.front(
        part, title="A plain head against a head with an option", cost="flops_per_image",
        cost_label="FLOPs per image", score_label=metric, colour="p_head", **cards,
    )  # fmt: skip
    lead = (
        "Every finished trial, a plain head (every option off) against one with an option on. A "
        "coloured line is the cheapest way to each score within one group: where the two part, the "
        "option buys something a plain head of the same compute does not."
    )
    return "the front against a plain head of equal compute", lead, fig


OWN: dict[
    str,
    Callable[
        [pd.DataFrame, Noise | None, str, RunCards],
        tuple[str, str, go.Figure] | None,
    ],
] = {
    "encoder": own_encoder,
    "field": own_field,
    "plain": own_plain,
}


# ---- view 4: what a choice moved -------------------------------------------------------


def choices_of(trials: pd.DataFrame, card: LessonCard) -> list[str]:
    """The axes view 4 reads: the card's, else every axis a search varied."""
    axes = list(card.choices) or [a for a in varied_axes(trials) if a != "lr"]
    return [a for a in axes if f"p_{a}" in trials]


def effects_view(
    trials: pd.DataFrame,
    card: LessonCard,
    noise: Noise | None,
    people: Mapping[str, Look],
    names: Mapping[str, str],
    metric: str,
    cards: RunCards | None = None,
) -> tuple[str, go.Figure]:
    """View 4: per axis a dot per search that tried it both ways, and per value of the
    axis never pooled over, so no dot mixes two encoders; the never-pooled axis itself
    is one dot per search. The handed-out search is a black diamond. Under it a line
    for a number whose best value lies at an edge (`edge_line`).

    Hovering a dot shows who ran the search, its idea, what was switched and how far the
    median moved. A click opens the best finished trial of that search on the side of the
    switch whose median is better (lower where `lower_is_better`), in the run panel
    under the picture (`cards`, as
    `run_cards` gives them). A dot with no trial that has a `ref` shows its card without
    the click."""
    axes = choices_of(trials, card)
    split = split_axis(trials, card)
    trials = with_split(trials, split)
    lower = lower_is_better(metric, minimised_of(trials))
    apart = (
        trials.experiment + f" · {axis_word(split)} " + trials._split
        if split
        else trials.experiment
    )
    trials = trials.assign(_search=apart)
    searches = {a: "_search" for a in axes if a != split}
    handed = trials[trials.origin == "notebook"]
    distinct = {
        k: "the handed-out search" for k in {*handed.experiment, *handed._search}
    }
    fig = blocks.contrast(
        trials, axes, title="What a choice moved", searches=searches, looks=people,
        names=names, distinct=distinct,
        band=scale_of(metric) * noise.spread if noise is not None else None,
        scale=scale_of(metric), unit=unit_of(metric).strip(), lower_is_better=lower,
        detail=(cards or {}).get("detail"), key=(cards or {}).get("key"),
    )  # fmt: skip
    lines = []
    for a in axes:
        if not is_number_axis(trials[f"p_{a}"]):
            continue
        for facet in [*split_levels(trials, split if a != split else None)] or ["all"]:
            scope = in_split(trials, facet)
            tried = class_range(scope, a)
            col = searches.get(a, "experiment")
            varied = scope.groupby(col)[f"p_{a}"].transform(lambda v: v.dropna().astype(str).nunique()) > 1  # fmt: skip
            part = scope[varied].assign(_l=tried.level).dropna(subset=["_l"])
            by = part.groupby("_l").score.agg(["median", "size"])
            by = by[by["size"] >= LEAST]
            if by.empty:
                continue
            shown = [v for v in tried.order if v in set(part._l)]
            line = edge_line(
                a, str(best_of(by["median"], lower)), shown, tried, True, "median"
            )
            if line and facet != "all":
                line = (
                    f"On {axis_word(split or '')} {facet}: {line[0].lower()}{line[1:]}"
                )
            lines.append(line)
    lead = (
        "What switching one choice moved, everything else as that search had it. A dot is one search that "
        "tried both; the black diamond is the handed-out search. A number is read from the lowest value its "
        f"search tried to the highest. An open marker stands on fewer than {LEAST} trials at one of the two."
        + (
            " The band is how far one run of the handed-out model moves when run again."
            if noise
            else ""
        )
    )
    return (
        f"<p class='lead'>{esc(lead)}</p><div class='fig' id='effects' data-fig='effects' data-runs "
        f"data-score='{esc(metric)}'></div><section class='run' aria-live='polite' hidden></section>"
        + "".join(f"<p class='callout'>{esc(t)}</p>" for t in lines if t)
    ), fig


# ---- view 5: ideas to build on ---------------------------------------------------------


def config_dict(run: Mapping[str, object]) -> dict[str, object]:
    """A run's params that are set, by name."""
    return {k[2:]: v for k, v in run.items() if k.startswith("p_") and is_set(v)}


def changes(
    new: Mapping[str, object], old: Mapping[str, object]
) -> list[tuple[str, str]]:
    """What `new` sets otherwise than `old`, each as (chip, what `new` holds after it):
    (`+ skip`, `+ skip`), (`− gate`, `− gate`), (`depth 5 → 4`, `depth 4`), and
    (`kernel size 9`, `kernel size 9`) for a param `old` does not have. A param only
    `new` has, switched off or at 0, changed nothing. Axes tuned along the way stay
    out."""
    out = []
    for axis in sorted(set(new) | set(old)):
        if axis in ALONG_THE_WAY:
            continue
        a = None if axis not in old else held_text(old[axis])
        b = "off" if axis not in new else held_text(new[axis])
        nothing = ("off", "none", "0")
        if a == b or (b in nothing and (a is None or a in nothing)):
            continue
        name = axis_word(axis)
        if b == "on" and a in (None, "off", "0", "none"):
            out.append((f"+ {name}", f"+ {name}"))
        elif b in ("off", "none") and a == "on":
            out.append((f"− {name}", f"− {name}"))
        elif a is None:
            out.append((f"{name} {b}", f"{name} {b}"))
        else:
            out.append((f"{name} {a} → {b}", f"{name} {b}"))
    return out


def changed(new: Mapping[str, object], old: Mapping[str, object]) -> list[str]:
    """The chips of `changes`: `+ skip`, `− gate`, `depth 5 → 4`, `kernel size 9`."""
    return [chip for chip, _ in changes(new, old)]


def handed_design(
    df: pd.DataFrame, noise: Noise | None
) -> tuple[dict[str, object], str]:
    """The config a root idea is read against, with its name: the handed-out design the
    class ran again (the noise's `of`), where it ran one, else the handed-out baseline."""
    if noise is not None and noise.of != "baseline":
        runs = df[
            (df.origin == "notebook")
            & (df.role == "hypothesis")
            & (df["name"] == noise.of)
        ]
        if len(runs):
            configs = runs.apply(config_of, axis=1)
            common = runs[configs == configs.value_counts().index[0]]
            return config_dict(vars(rows(common.iloc[[0]])[0])), "the handed-out design"
    base = reruns(df)
    if base.empty:
        base = df[(df.origin == "notebook") & (df.role == "baseline")]
    config = config_dict(vars(rows(base.iloc[[0]])[0])) if len(base) else {}
    return config, "the handed-out baseline"


def card_id(name: object) -> str:
    """The HTML id of an idea's row in view 5."""
    return "idea-" + re.sub(r"[^A-Za-z0-9_-]", "-", str(name))


def builds_on(
    r: SimpleNamespace,
    ids: pd.DataFrame,
    tags: Mapping[str, list[str]],
    names: Mapping[str, str],
    elsewhere: Mapping[str, int],
) -> str:
    """The line in an idea's open row that says what it builds on, each parent by its
    tags and its student, linked to the parent's row."""
    own = {i.name: i for i in rows(ids[ids.author != COURSE])}
    parts = []
    for p in r.parents:
        if p in own:
            who = names.get(own[p].student, own[p].student)
            label = " + ".join(tags.get(p, [])) or "an idea"
            parts.append(f"<a href='#{esc(card_id(p))}'>{esc(label)} · {esc(who)}</a>")
        elif p in elsewhere:
            parts.append(f"an idea of lesson {elsewhere[p]}")
        elif p in r.missing:
            parts.append("an idea that was not submitted")
    if not parts:
        parts = ["the handed-out baseline"]
    return f"<p class='on small'>builds on {'; '.join(dict.fromkeys(parts))}</p>"


class Lineage(NamedTuple):
    """Where an idea stands in the tree of the class. `up` holds every idea it builds
    on, up the whole chain to the handed-out design, nearest first; a parent that is
    not among the ideas ends its branch of the chain. `down` holds the ideas that build
    on it directly, `tree` every idea that builds on it, directly or further down."""

    up: list[str]
    down: list[str]
    tree: list[str]


def lineage(parents: Mapping[str, Iterable[str]]) -> dict[str, Lineage]:
    """The `Lineage` of every idea of `parents` (an idea's name to the names it builds
    on)."""
    of = {name: list(ps) for name, ps in parents.items()}
    children: dict[str, list[str]] = {name: [] for name in of}
    for name, ps in of.items():
        for p in dict.fromkeys(ps):
            if p in children:
                children[p].append(name)

    def walk(start: str, step: Callable[[str], list[str]]) -> list[str]:
        seen, todo, out = {start}, [start], []
        while todo:
            for n in step(todo.pop(0)):
                if n not in seen:
                    seen.add(n)
                    out.append(n)
                    todo.append(n)
        return out

    return {
        name: Lineage(
            up=walk(name, lambda n: of.get(n, [])),
            down=children[name],
            tree=walk(name, lambda n: children.get(n, [])),
        )
        for name in of
    }


def start_text(ms: object) -> str:
    """When a run started, short: `12 Nov 14:03`; empty when it is not known."""
    x = number(ms)
    if math.isnan(x):
        return ""
    at = datetime.fromtimestamp(x / 1000)
    return f"{at.day} {at:%b %H:%M}"


def attr(value: object, digits: int = 6) -> str:
    """A number as a `data-*` attribute the list sorts by; empty for none."""
    x = number(value)
    return "" if math.isnan(x) else f"{x:.{digits}g}"


# The changes a row of view 5 shows; the open row shows them all.
ROW_CHANGES = 4


def filter_button(
    kind: str, value: str, text: str | None = None, extra: bool = False
) -> str:
    """A tag or a change as a button that narrows the list of ideas to the ideas that
    carry it: `kind` is `tags` or `ch`, `value` the key it filters on. An `extra` one
    stands in a row beyond the changes it shows, and shows only while it is the
    filter."""
    more = " extra" if extra else ""
    return (
        f"<button type='button' class='tag f{more}' data-f='{kind}' data-v='{esc(value)}'>"
        f"{esc(text if text is not None else value)}</button>"
    )


def bar_range(scores: list[float]) -> tuple[float, float]:
    """The scale of the bars of view 5: from the lower Tukey fence (the first quartile
    less 1.5 times the spread between the quartiles) or the lowest score when that is
    higher, to the highest score. A few far lower finals then leave the bars of the
    other ideas their room. A score that is better lower comes in turned (`upward`), so the
    best is the longest bar there too."""
    if not scores:
        return 0.0, 1.0
    q1, q3 = np.quantile(scores, [0.25, 0.75])
    return max(min(scores), float(q1 - 1.5 * (q3 - q1))), max(scores)


def score_cell(r: SimpleNamespace, lo: float, hi: float, up: float = 1.0) -> str:
    """An idea's score in its row: the number, its spread when its final ran more than
    once, and a bar on the lesson's scale from `lo` to `hi`, of the score times `up`
    (`upward`); a score under `lo` gets a stub with a dashed end."""
    shown = number(r.final)
    if math.isnan(shown):
        return "<span class='sc'><span class='muted small'>no final</span></span>"
    x = up * shown
    pad = 0.04 * (hi - lo)
    width = 100 if hi <= lo else 100 * (x - lo + pad) / (hi - lo + pad)
    cut = x < lo
    spread = (
        f"<small> ± {number_text(r.final_std)}</small>"
        if number(r.final_n) > 1 and not math.isnan(number(r.final_std))
        else ""
    )
    return (
        f"<span class='sc'><span class='num'>{number_text(shown)}{spread}</span>"
        f"<i class='bar{' cut' if cut else ''}' aria-hidden='true'><i style='width:{max(width, 1.5):.1f}%'></i></i></span>"
    )


def gain_cell(on: SimpleNamespace | None, up: float = 1.0) -> str:
    """The points an idea's final gained on the final of the idea it builds on (in its
    own units for a measure), signed, with the spread of that difference; empty without
    a number on the link. Coloured as a gain where it is one: up, or down where a lower
    score is better (`up`, `upward`)."""
    if on is None:
        return "<span class='gain'></span>"
    spread = (
        f"<small> ± {on.spread_pt:.1f}</small>"
        if not math.isnan(number(on.spread_pt))
        else ""
    )
    text = signed(on.diff_pt)
    better = signed(up * on.diff_pt)
    kind = {"+": " plus", "−": " minus"}.get(better[0], "")
    return f"<span class='gain num{kind}'>{text}{spread}</span>"


def lineage_cells(line: Lineage, root: bool = False) -> str:
    """The two lineage buttons of a row: ↑ how many ideas it builds on, up the chain,
    and ↓ how many build on it directly, with all of its descendants beside when they
    are more. A `root`, the handed-out idea, builds on nothing and has no ↑."""
    up = len(line.up)
    down, tree = len(line.down), len(line.tree)
    up_b = (
        f"<button type='button' class='lin' data-lin='up' title='builds on {plural(up, 'idea')}, "
        f"up to the handed-out design: show the chain'>↑ {up}</button>"
        if up
        else f"<span class='lin muted'>{'' if root else '↑ 0'}</span>"
    )
    more = f" · {tree} in all" if tree > down else ""
    down_b = (
        f"<button type='button' class='lin' data-lin='down' title='{plural(down, 'idea')} build on it "
        f"directly, {tree} in all: show them'>↓ {down}{more}</button>"
        if down
        else "<span class='lin muted'>↓ 0</span>"
    )
    return up_b + down_b


def ideas_view(
    df: pd.DataFrame,
    ids: pd.DataFrame,
    eds: pd.DataFrame,
    card: LessonCard,
    people: Mapping[str, Look],
    names: Mapping[str, str],
    tags: Mapping[str, list[str]],
    elsewhere: Mapping[str, int],
    metric: str,
    noise: Noise | None = None,
) -> str:
    """View 5: every idea of a student as one row of a list, best score first. A row
    holds its tags and student, what its final changed against the final of the idea it
    builds on (or the handed-out design, `handed_design`), its score with a bar on the
    lesson's scale (`bar_range`), the points it gained on what it builds on, its cost, and its
    `lineage`: ↑ how many ideas it builds on, ↓ how many build on it. A click on a column
    sorts the list; on a tag or a change it keeps the ideas that carry it; on ↑ it keeps
    the idea's chain, on ↓ the ideas that build on it; chips keep one student's ideas.
    A click on a row opens it: its question, what it builds on, its score per class,
    its parameters and the line to copy into `study.py`. The handed-out idea stands
    above the list, so the ideas that build on it are one click away."""
    own = ids[ids.author != COURSE]
    if own.empty:
        return "<p class='lead'>No submitted run carries an idea of a student yet.</p>"
    finals = df[(df.role == "final") & (df.origin == "study")].sort_values("start")
    cost, cost_label = card.costs[0]
    finals = with_cost(finals) if cost == "flops" and len(finals) else finals
    last = {(r.student, r.study): r for r in rows(finals)}
    final_of = {r.name: last.get((r.student, r.study)) for r in rows(ids)}
    handed, handed_name = handed_design(df, noise)
    arrows = {(e.parent, e.child): e for e in rows(eds) if e.number}
    lines = lineage(dict(zip(ids.name, ids.parents, strict=True)))
    # a score that is better lower (a cost) is read turned upward: the best is first
    # and has the longest bar
    up = upward(lower_is_better(metric, minimised_of(df)))
    unit = unit_of(metric)
    scores = [up * x for x in map(number, own.final) if not math.isnan(x)]
    lo, hi = bar_range(scores)
    order = {p: i for i, p in enumerate(people)}
    ordered = sorted(rows(own), key=lambda r: (-up * number(r.final) if not math.isnan(number(r.final)) else math.inf, order.get(r.student, len(order)), number(r.start)))  # fmt: skip
    out = []
    for r in ordered:
        final = final_of.get(r.name)
        parent = next((p for p in r.parents if final_of.get(p) is not None), None)
        old = config_dict(vars(final_of[parent])) if parent else handed
        chips = changes(config_dict(vars(final)), old) if final is not None else []
        against = "what it builds on" if parent else handed_name
        on = arrows.get((parent, r.name)) if parent else None
        gain = (
            f" · {signed(on.diff_pt)}"
            + (f" ± {on.spread_pt:.1f}" if not math.isnan(number(on.spread_pt)) else "")
            + f"{unit} on what it builds on"
            if on is not None
            else ""
        )
        classes = getattr(r, "final_classes", None)
        per = (
            " · "
            + " ".join(
                f"{esc(c)} {number_text(v, 2)}" for c, v in classes["values"].items()
            )
            if isinstance(classes, dict) and classes.get("values")
            else ""
        )
        spread = (
            f" ± {number_text(r.final_std)}"
            if number(r.final_n) > 1 and not math.isnan(number(r.final_std))
            else ""
        )
        price = getattr(final, cost, None) if final is not None else None
        found = (
            f"<b>{number_text(r.final)}</b>{spread} {esc(metric)}{per}<br>"
            f"{cost_text(price)} {esc(cost_label)} · "
            f"{count_text(getattr(final, 'n_params', None) if final is not None else None)} params{gain}"
            if not math.isnan(number(r.final))
            else "<i>no final handed in</i>"
        )
        look = people.get(r.student)
        who = names.get(r.student, r.student)
        own_tags = tags.get(r.name, [])
        title = " + ".join(own_tags) or "an idea"
        keys = list(dict.fromkeys(key for _, key in chips))
        change_buttons = [filter_button("ch", key, c) for c, key in chips]
        rest = len(chips) - ROW_CHANGES
        in_row = "".join(
            filter_button("ch", key, c, extra=k >= ROW_CHANGES)
            for k, (c, key) in enumerate(chips)
        ) + (f"<span class='muted small'>+{rest} more</span>" if rest > 0 else "")
        line = lines[r.name]
        out.append(
            f"<article class='idea' id='{esc(card_id(r.name))}' data-name='{esc(r.name)}' data-who='{esc(r.student)}' "
            f"data-title='{esc(title)} · {esc(who)}' data-parents='{esc('|'.join(p for p in r.parents if p in lines))}' "
            f"data-tags='{esc('|'.join(own_tags))}' data-ch='{esc('|'.join(keys))}' "
            f"data-score='{attr(up * number(r.final))}' data-gain='{attr(up * on.diff_pt if on is not None else None)}' "
            f"data-cost='{attr(price)}' data-up='{len(line.up)}' data-down='{len(line.down)}' "
            f"data-tree='{len(line.tree)}' data-start='{attr(r.start, 15)}' "
            f"style='--c:{look.colour if look else '#9a958c'}'>"
            "<div class='line'>"
            "<button type='button' class='open' aria-expanded='false' aria-label='open the idea'>▸</button>"
            f"<span class='what'>{swatch(look) if look else ''}"
            f"<span class='tags'>{''.join(filter_button('tags', t) for t in own_tags) or '<b>an idea</b>'}</span>"
            f"<span class='muted'>{esc(who)}</span></span>"
            f"<span class='chs'>{in_row}</span>"
            + score_cell(r, lo, hi, up)
            + gain_cell(on, up)
            + f"<span class='cost num'>{cost_text(price) if final is not None else ''}</span>"
            + lineage_cells(line)
            + f"<span class='start num muted'>{start_text(r.start)}</span>"
            "</div><div class='more' hidden>"
            + f"<p class='q'>{esc(r.idea)}</p>"
            + builds_on(r, ids, tags, names, elsewhere)
            + (
                f"<div><span class='muted small'>changed against {esc(against)}</span><div class='changed'>"
                + "".join(change_buttons)
                + "</div></div>"
                if chips
                else ""
            )
            + f"<div class='found'>{found}</div>"
            + f"<code class='build'>builds_on = \"{esc(r.name)}\"</code></div></article>"
        )  # fmt: skip
    handed_out = []
    for r in rows(ids[ids.author == COURSE]):
        line = lines[r.name]
        if not line.tree:
            continue
        title = " + ".join(tags.get(r.name, [])) or "the handed-out idea"
        handed_out.append(
            f"<article class='idea handed' id='{esc(card_id(r.name))}' data-name='{esc(r.name)}' data-who='' "
            f"data-title='{esc(title)}' data-parents='' data-up='0' data-down='{len(line.down)}' "
            f"data-tree='{len(line.tree)}'>"
            "<div class='line'>"
            "<button type='button' class='open' aria-expanded='false' aria-label='open the idea'>▸</button>"
            f"<span class='what'><b>handed out</b><span class='muted'>{esc(title)}</span></span>"
            "<span class='chs'></span><span class='sc'></span><span class='gain'></span><span class='cost'></span>"
            + lineage_cells(line, root=True)
            + "<span class='start'></span></div><div class='more' hidden>"
            + f"<p class='q'>{esc(r.idea)}</p>"
            + f"<code class='build'>builds_on = \"{esc(r.name)}\"</code></div></article>"
        )  # fmt: skip
    present = [p for p in people if (own.student == p).any()] + sorted(
        {str(s) for s in own.student} - set(people)
    )
    chips_ = (
        "<div class='chips' id='idea-chips'><span class='lbl'>of</span>"
        "<button type='button' class='chip' data-who='' aria-pressed='true'>everyone</button>"
        + "".join(
            f"<button type='button' class='chip' data-who='{esc(p)}' aria-pressed='false'>{esc(names.get(p, p))}</button>"
            for p in present
        )
        + "</div>"
        "<div class='chips' id='idea-filter' hidden><span class='lbl'>only</span>"
        "<button type='button' class='chip' aria-pressed='true' aria-label='show every idea again'></button></div>"
    )  # fmt: skip

    def sort(key: str, text: str, tip: str) -> str:
        return (
            f"<button type='button' data-sort='{key}' aria-pressed='false' title='{esc(tip)}'>"
            f"{text}<span class='dir'></span></button>"
        )

    head = (
        "<div class='ihead' id='idea-head'><span></span><span>idea · student</span>"
        "<span>what its final changed</span>"
        + sort("score", esc(metric), f"sort by {metric}")
        + sort(
            "gain",
            f"gain{unit}",
            f"sort by the {'points' if unit else 'amount'} gained on what it builds on",
        )
        + sort("cost", esc(cost_label), f"sort by {cost_label}")
        + sort("up", "↑ builds on", "sort by how many ideas it builds on")
        + sort("down", "↓ built on", "sort by how many ideas build on it")
        + sort("start", "started", "sort by when it started")
        + "</div>"
    )
    lead = (
        f"<p class='lead'>Every idea of the class, the best {esc(metric)} first, with what it gained on the "
        "idea it builds on and what it cost. <b>↑</b> counts the ideas it builds on, up to the handed-out "
        "design; <b>↓</b> the ideas that build on it. Click a column to sort, a tag or a change to see every "
        "idea that made it, an arrow to see its chain or the ideas that build on it, a row to open it. "
        "To build on an idea, copy its line into <code>study.py</code>.</p>"
    )
    return (
        lead
        + chips_
        + "<div class='ideas'>"
        + head
        + f"<div class='ilist' id='idea-list'>{''.join(handed_out)}{''.join(out)}</div>"
        + "<p class='muted' id='idea-none' hidden>No idea matches.</p></div>"
    )


# ---- the page --------------------------------------------------------------------------

VIEWS = (
    ("front", "Pareto curve"),
    ("curves", "Learning curves"),
    ("grids", "Heatmaps"),
    ("effects", "What a choice moved"),
    ("ideas", "Ideas to build on"),
)


def page_style(fig: go.Figure, height: int, title: str, **layout: object) -> go.Figure:
    """A picture of the page's own in the blocks' frame."""
    return look_style(fig, height, title, **layout)


def class_summary(df: pd.DataFrame, ids: pd.DataFrame) -> str:
    """The page's opening sentence: students, ideas and trials."""
    own = ids[ids.author != COURSE]
    trials = df[df.role == "trial"]
    text = (
        f"<b>{plural(len(students(df)), 'student')}</b> handed in <b>{plural(len(own), 'idea')}</b>"
        f" and ran {plural(len(trials), 'trial')}, {int((trials.status == 'COMPLETE').sum())} to the end."
    )
    return f"<p class='lede'>{text}</p>"


COURSE_CHIP = "over the lessons"


def lesson_chips(
    lesson: int | None, lessons: Iterable[int], over_lessons: bool = True
) -> str:
    """The row of chips on every page of the class: a link to the class page of each
    lesson with runs, and a last one to the page over the lessons (`course_page`). The
    chip of the page itself is pressed: `lesson`, or None for the page over the
    lessons. `over_lessons` False leaves that chip out: a page written on its own, at
    `--out`, has no page over the lessons beside it."""
    shown = sorted({*([lesson] if lesson is not None else []), *lessons})

    def chip(text: str, href: str, here: bool) -> str:
        if here:
            return f"<span class='chip' aria-current='page'>{text}</span>"
        return f"<a class='chip' href='{href}'>{text}</a>"

    return (
        "<nav class='chips lessons' aria-label='Lessons'>"
        + "".join(
            chip(f"lesson {n}", f"../lesson{n}/index.html", n == lesson) for n in shown
        )
        + (
            chip(COURSE_CHIP, "../course/index.html", lesson is None)
            if over_lessons
            else ""
        )
        + "</nav>"
    )


LESSON_NAV = re.compile(
    r"<nav class='chips lessons' aria-label='Lessons'>.*?</nav>", re.DOTALL
)


def relink(root: Path, lessons: Iterable[int]) -> list[Path]:
    """Give every page of a lesson in `lessons` under `root` (`lesson<N>/*.html`) the row
    of chips of `lessons`, so a page built before a later lesson had runs links that
    lesson too. The pages it changed."""
    shown = list(lessons)
    changed = []
    for n in shown:
        chips = lesson_chips(n, shown)
        for page in sorted((root / f"lesson{n}").glob("*.html")):
            text = page.read_text(encoding="utf-8")
            new = LESSON_NAV.sub(lambda _, c=chips: c, text, count=1)
            if new != text:
                page.write_text(new, encoding="utf-8")
                changed.append(page)
    return changed


def page_open(title: str, chips: str, course: str, plotly: str) -> str:
    """The head of a class page, up to and with the row of the title and its chips: the
    same on a lesson's page and on the page over the lessons."""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{esc(title)}</title><style>{font_faces()}{CSS}</style>{plotly_script(plotly)}</head><body>"
        f"<header class='top'>{course_link(course)}<div class='title-row'><h1>{esc(title)}</h1>"
        f"{chips}</div>"
    )


def figures_json(figs: Mapping[str, go.Figure]) -> str:
    """Every figure of the page as one JSON object by key, safe inside a script tag."""
    body = ",".join(f"{json.dumps(k)}:{fig.to_json()}" for k, fig in figs.items())
    return ("{" + body + "}").replace("</", "<\\/")


def is_card(value: object) -> bool:
    """Whether a point's `customdata` is the card of a run, as the blocks write it."""
    return isinstance(value, list) and len(value) == 8 and isinstance(value[0], str)


def figures_and_cards(figs: Mapping[str, go.Figure]) -> tuple[str, str]:
    """The figures of a class page and the cards of their runs, each as JSON safe inside
    a script tag. A run's card stands at every point of it in every figure it is drawn
    in; here each card is written once, in a table, and a point holds its place in that
    table. The second JSON is that table (`table`) and, per figure, the traces whose
    `customdata` are places in it (`at`); the page puts the cards back when it draws a
    figure. The hover text of such a trace per point says what its card says and is left
    out."""
    table: dict[str, int] = {}
    at: dict[str, list[int]] = {}
    out: dict[str, object] = {}
    for key, fig in figs.items():
        drawn = json.loads(fig.to_json())
        for i, trace in enumerate(drawn.get("data", [])):
            points = trace.get("customdata")
            if (
                not isinstance(points, list)
                or not points
                or not all(map(is_card, points))
            ):
                continue
            trace["customdata"] = [
                table.setdefault(json.dumps(card), len(table)) for card in points
            ]
            if isinstance(trace.get("hovertext"), list):
                del trace["hovertext"]
            at.setdefault(key, []).append(i)
        out[key] = drawn
    cards = {"table": [json.loads(card) for card in table], "at": at}
    drawn, written = (
        json.dumps(x, separators=(",", ":")).replace("</", "<\\/") for x in (out, cards)
    )
    return drawn, written


def build_page(
    df: pd.DataFrame,
    lesson: int,
    source: str = "",
    metric: str = METRIC,
    others: Iterable[str] = (),
    elsewhere: Mapping[str, int] | None = None,
    teacher: str | None = None,
    submitted: int | None = None,
    plotly: str = "inline",
    course: str = "",
    family: Iterable[str] = (),
    roster: Mapping[str, str] | None = None,
    logins: Iterable[str] = (),
    lessons: Iterable[int] = (),
    over_lessons: bool = True,
) -> str:
    """The class page of `lesson` from `df` (`runs_frame`): five views in a fixed
    order, filled by the lesson's card (`card_of`). `family` names the metrics this page
    stands among (`metric_family`): with more than one, the header links the page of
    each (`metric_file`). `source` names where the runs came from, `submitted` how many
    submission files `df` was read from. The `teacher`'s runs are drawn as the
    teacher's (`as_teacher`). A student is named by `roster` (login to name), else by
    login, and keeps one colour and marker (`looks`) over `logins`, the course's list.
    `lessons` are the other lessons with runs, linked in the header, beside a link to
    the page over the lessons unless `over_lessons` is False. `plotly` is `inline`
    or `cdn` (`plotly_script`); `course`, when given, is the address of the course's
    start page, linked above the title (`course_link`)."""
    elsewhere = elsewhere or {}
    roster = roster or {}
    card = card_of(lesson)
    title = f"Lesson {lesson}: what the class did"
    family = list(family)
    reads_on = ""
    if len(family) > 1:
        reads_on = (
            "<nav class='chips metrics' aria-label='The metric the page reads'><span class='lbl'>read on</span>"
            + "".join(
                f"<a class='chip' href='{esc(metric_file(m, family))}'"
                f"{" aria-current='page'" if m == metric else ''}>{esc(m.replace('/', ' '))}</a>"
                for m in family
            )
            + "</nav>"
        )  # fmt: skip
    head = page_open(title, lesson_chips(lesson, lessons, over_lessons), course, plotly)
    if df.empty:
        return (
            head + "</header><main><p class='lead'>No runs of lesson "
            f"{lesson} were handed in yet. Once students share them with <code>make share LESSON={lesson}</code> "
            "and they are merged, this page shows them.</p></main></body></html>"
        )
    df = as_teacher(df, teacher)
    cmp = comparisons(df)
    noise = class_noise(df)
    ids = ideas(df, cmp)
    if "final_classes" in cmp:  # the final of every idea, per class
        per = {(c.student, c.study): c.final_classes for c in rows(cmp)}
        ids["final_classes"] = [per.get((r.student, r.study)) for r in rows(ids)]
    eds = edges(ids, noise, metric)
    trials = with_themes(all_trials(df), card)
    tags = {r.name: idea_tags(df, r) for r in rows(ids)}
    seen = df.sort_values("start").student
    newcomers = [s for s in dict.fromkeys(seen) if not is_teacher(s)]
    people = looks([*logins, *newcomers])
    present = [p for p in people if p in set(df.student)]
    teacher_of = [s for s in df.student.unique() if is_teacher(s)]
    people = {p: people[p] for p in present} | dict.fromkeys(teacher_of, NOBODY)
    names = display_names(df.student.unique(), roster)
    finals = df[(df.role == "final") & (df.origin == "study")]
    finals = with_cost(finals) if len(finals) else finals
    figs: dict[str, go.Figure] = {}
    front_html, front_figs = front_view(
        trials, card, noise, metric, people, names, tags, ids, finals
    )
    figs |= front_figs
    cards = run_cards(trials, card, names, tags, people)
    curves_html, curves_figs = curves_view(trials, card, metric, cards)
    figs |= curves_figs
    grids_html, grid_figs = grids_view(trials, card, noise, metric, cards)
    figs |= grid_figs
    effects_html, effects_fig = effects_view(
        trials, card, noise, people, names, metric, cards
    )
    figs["effects"] = effects_fig
    bodies = {
        "front": front_html,
        "curves": curves_html,
        "grids": grids_html,
        "effects": effects_html,
        "ideas": ideas_view(
            df, ids, eds, card, people, names, tags, elsewhere, metric, noise
        ),
    }
    bar = "".join(
        f"<button type='button' role='tab' id='tab-{v}' aria-controls='view-{v}' "
        f"aria-selected='{str(k == 0).lower()}'><b>{k + 1}</b>{esc(name)}</button>"
        for k, (v, name) in enumerate(VIEWS)
    )
    panels = "".join(
        f"<section role='tabpanel' class='view' id='view-{v}' aria-labelledby='tab-{v}'"
        f"{'' if k == 0 else ' hidden'}>{bodies[v]}</section>"
        for k, (v, _) in enumerate(VIEWS)
    )
    yardstick = (
        f"<p class='yardstick'>The handed-out baseline scores <span class='num'>{noise.center:.3f}</span>"
        + (" and moves " if noise.of == "baseline" else f"; the {esc(noise.of)} moves ")
        + f"<b class='num'>± {noise.spread:.3f}</b> when run again "
        f"(the standard deviation over {noise.n} runs).</p>"
        if noise is not None
        else "<p class='yardstick'>Too few runs of the handed-out baseline to say how far a score moves.</p>"
    )
    drawn, run_cards_json = figures_and_cards(figs)
    other = [m for m in others if m != metric and "/" not in m]
    reads = (
        f" The runs also log {esc(', '.join(other))}; read one with "
        f"<code>make dashboard LESSON={lesson} METRIC=&lt;name&gt;</code>."
        if other
        else ""
    )
    return (
        head + f"{yardstick}{class_summary(df, ids)}{reads_on}"
        f"<nav class='views' role='tablist' aria-label='Views'>{bar}</nav></header>"
        f"<main>{panels}</main>"
        f"<footer><details><summary>Where these runs come from</summary>"
        f"<p class='source'>{esc(source_line(source, submitted, len(df)))} Every picture reads "
        f"<b>{esc(metric)}</b>.{reads}</p></details></footer>"
        f"<script type='application/json' id='figs'>{drawn}</script>"
        f"<script type='application/json' id='cards'>{run_cards_json}</script>"
        f"<script>{SCRIPT}</script></body></html>"
    )


# ---- over the lessons: what each student put in -----------------------------------------

EFFORT_COLUMNS = ["student", "lesson", "ideas", "finished", "pruned", "minutes"]


def effort_of(
    by: Mapping[int, Iterable[Submission]],
    teacher: str | None = None,
    logins: Iterable[str] = (),
) -> pd.DataFrame:
    """What each student put in, one row per student and lesson they have runs in: the
    `ideas` of their own (the ideas they are the author of), the trials of their own
    studies that `finished` and those the pruner stopped (`pruned`), and the `minutes`
    their machine trained, summed over every run of their own studies (the trials, the
    baseline and the final model). The handed-out search is the class's, not the
    student's, and counts for none of them.

    A student is their login in lower case, shown as `logins` spell it, else as first
    seen. Only students the course knows (a login of `logins` or of a run) are counted,
    so an idea of an unknown author makes no row. `by` holds the submissions per lesson;
    the `teacher` is no student."""
    skip = (teacher or "").lower()
    frames = {n: runs_frame(subs) for n, subs in sorted(by.items())}
    frames = {n: df for n, df in frames.items() if not df.empty}
    spelling: dict[str, str] = {}
    for login in [*logins, *(s for df in frames.values() for s in df.student)]:
        spelling.setdefault(login.lower(), login)
    spelling.pop(skip, None)
    out = []
    for lesson, df in frames.items():
        key = df.student.str.lower()
        own = df[df.origin == "study"]
        trials = own[own.role == "trial"]
        named = own[(own.idea_name != "") & (own.idea_author != COURSE)]
        authors = named.drop_duplicates("idea_name").idea_author.str.lower()
        ideas_by = Counter(a for a in authors if a in spelling)
        for student in sorted({*key[key.isin(spelling)], *ideas_by}):
            of = trials.student.str.lower() == student
            out.append(
                {
                    "student": spelling[student],
                    "lesson": lesson,
                    "ideas": ideas_by.get(student, 0),
                    "finished": int((of & (trials.status == "COMPLETE")).sum()),
                    "pruned": int((of & (trials.status == "PRUNED")).sum()),
                    "minutes": float(
                        own.train_seconds[own.student.str.lower() == student]
                        .fillna(0)
                        .sum()
                    )
                    / 60,
                }
            )
    return pd.DataFrame(out, columns=EFFORT_COLUMNS)


# key, title, the column drawn, the column of its lighter part
EFFORT_FIGURES = (
    ("ideas", "Ideas of their own", "ideas", None),
    ("trials", "Trials run to the end", "finished", "pruned"),
    ("minutes", "Minutes of training", "minutes", None),
)


def effort_figures(
    effort: pd.DataFrame, people: Iterable[str], names: Mapping[str, str]
) -> dict[str, go.Figure]:
    """The pictures of the page over the lessons: `blocks.effort` drawn for ideas, trials
    and minutes, each with its rows from the largest amount down. `ideas`, `trials` and
    `minutes` read every lesson; `ideas|<N>` and the like read lesson N alone."""
    people = list(people)
    scopes = [("", effort)] + [
        (f"|{n}", effort[effort.lesson == n]) for n in sorted(effort.lesson.unique())
    ]
    return {
        key + suffix: blocks.effort(
            part,
            title=title,
            value=value,
            light=light,
            names=names,
            people=people,
            by_amount=True,
        )
        for suffix, part in scopes
        for key, title, value, light in EFFORT_FIGURES
    }


def effort_legend(lessons: Iterable[int]) -> str:
    """One legend for the three pictures: a swatch per lesson in its hue, and the lighter
    part of a bar of trials (a lesson's hue beside its lighter shade) with what it is."""
    items = "".join(
        f"<span class='key'><i style='background:{lesson_colour(n)}'></i>lesson {n}</span>"
        for n in sorted(lessons)
    )
    first = lesson_colour(min(lessons, default=1))
    light = (
        f"<span class='key'><i style='background:{first}'></i>"
        f"<i style='background:{wash(first)}'></i>"
        "trials that ran to the end, and the lighter part stopped early by the pruner</span>"
    )
    return f"<p class='legend'>{items}{light}</p>"


def course_page(
    effort: pd.DataFrame,
    lessons: Iterable[int],
    logins: Iterable[str] = (),
    roster: Mapping[str, str] | None = None,
    plotly: str = "inline",
    course: str = "",
    source: str = "",
    submitted: int | None = None,
) -> str:
    """The page over the lessons: what each student put in, ideas, trials and minutes of
    training, as three pictures with a row per student, from the largest amount down,
    and a bar per lesson; chips read every lesson or one. `effort` is `effort_of`; `logins` are the course's, so a student on the
    roster without runs keeps a row; `lessons` are the lessons whose class page the row
    of chips links. `source` and `submitted` say where the runs came from, as on a
    lesson's page. The head, the row of chips and the footer are those of a lesson's
    page."""
    people = list(dict.fromkeys([*logins, *effort.student]))
    named = {k.lower(): v for k, v in (roster or {}).items()}
    names = {p: named.get(p.lower(), p) for p in people}
    head = page_open("Over the lessons", lesson_chips(None, lessons), course, plotly)
    lead = (
        "<p class='lead'>What each student put in, lesson by lesson: the ideas they wrote, the "
        "trials of their own studies and the minutes their machine trained on them, every "
        "run of their own studies, the baseline and the final model included. The "
        "handed-out search is left out of every number. Each picture puts the most at the top.</p>"
    )
    foot = (
        "<footer><details><summary>Where these runs come from</summary>"
        f"<p class='source'>{esc(source_line(source, submitted, submitted or 0))}</p>"
        "</details></footer>"
    )
    if effort.empty:
        none = "<p class='lead'>No runs were handed in yet.</p>"
        return head + f"</header><main>{lead}{none}</main>{foot}</body></html>"
    figs = effort_figures(effort, people, names)
    grid = "".join(
        f"<div class='fig' data-fig='{k}' data-base='{k}'></div>"
        for k, *_ in EFFORT_FIGURES
    )
    lessons_in = sorted(int(n) for n in effort.lesson.unique())
    chips = (
        "<div class='chips' id='effort-of'><span class='lbl'>of</span>"
        "<button type='button' class='chip' data-of='' aria-pressed='true'>every lesson</button>"
        + "".join(
            f"<button type='button' class='chip' data-of='|{n}' aria-pressed='false'>lesson {n}</button>"
            for n in lessons_in
        )
        + "</div>"
    )
    return (
        head + f"</header><main><section class='view' id='view-effort'>{lead}{chips}"
        f"{effort_legend(effort.lesson.unique())}<div class='effort-grid'>{grid}</div></section></main>{foot}"
        f"<script type='application/json' id='figs'>{figures_json(figs)}</script>"
        f"<script>{SCRIPT}</script></body></html>"
    )


CSS = """
:root{--paper:#f2f3ef;--ink:#111;--muted:#5a544d;--rule:#d6d9d1;--surface:#e8eae3;--card:#fafaf7;
  --blue:#1d5a73;--blue-wash:#c9dde4;--orange:#c43a14;--orange-wash:#f3cdbf;
  --sans:'Outfit','Segoe UI',Helvetica,Arial,sans-serif;--mono:'JetBrains Mono',ui-monospace,Menlo,monospace}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.45 var(--sans)}
h1,h2,h3,h4,p{margin:0}
h1{font-size:24px;font-weight:500}
h3{font-size:15.5px;font-weight:500}
button{font:inherit;color:inherit;cursor:pointer}
code{font-family:var(--mono);font-size:.86em}
a{color:var(--blue)}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.muted{color:var(--muted)}
.small{font-size:12.5px}
header.top{padding:14px 22px 0;max-width:1500px;margin:0 auto}
.title-row{display:flex;flex-wrap:wrap;align-items:center;gap:10px 22px}
.yardstick,.lede{font-size:15px;margin-top:6px}
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chips .lbl{font-size:13px;color:var(--muted);margin-right:2px}
.chip{border:1px solid var(--rule);background:var(--card);border-radius:6px;padding:4px 10px;font-size:14px;text-decoration:none;color:var(--ink)}
.chip[aria-pressed=true],.chip[aria-current=page]{background:var(--blue-wash);border-color:var(--blue)}
.chip .n{color:var(--muted);font-size:12px;font-family:var(--mono)}
.chips.metrics{margin-top:8px}
.tag{font-family:var(--mono);font-size:11.5px;border-radius:4px;padding:2px 7px;background:var(--surface);white-space:nowrap}
nav.views{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid var(--rule);margin-top:14px}
nav.views button{border:0;background:none;padding:8px 14px 9px;border-bottom:3px solid transparent;font-size:15.5px}
nav.views button b{font-family:var(--mono);font-weight:400;font-size:12px;color:var(--muted);margin-right:6px}
nav.views button[aria-selected=true]{border-bottom-color:var(--blue);font-weight:500}
main{max-width:1500px;margin:0 auto;padding:14px 22px 60px}
.lead{font-size:15.5px;max-width:92ch;margin-bottom:10px}
.front-wrap{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px}
.controls{display:flex;flex-wrap:wrap;gap:8px 22px;margin-bottom:6px}
aside.who{display:flex;flex-direction:column;gap:10px;min-width:0}
.tip{position:fixed;z-index:20;pointer-events:none;max-width:320px;background:var(--card);border:1px solid var(--rule);border-left:5px solid var(--c,var(--ink));border-radius:10px;box-shadow:0 8px 28px rgba(0,0,0,.14);padding:10px 13px;font-size:13px;line-height:1.4}
.tip-head{display:flex;align-items:center;gap:7px;font-size:14.5px;font-weight:600}
.tip-idea{margin:3px 0 7px}
.tip-facts{display:grid;grid-template-columns:auto 1fr;gap:1px 12px;margin:0 0 7px;font-size:12.5px}
.tip-facts dt{color:var(--muted)}
.tip-facts dd{margin:0;font-family:var(--mono)}
.tip-xy{display:flex;flex-wrap:wrap;gap:4px 16px;border-top:1px solid var(--rule);padding-top:6px;font-size:12.5px;color:var(--muted)}
.tip-xy b{font-family:var(--mono);color:var(--ink);font-weight:600}
.tip-click{margin-top:5px;font-size:11.5px;color:var(--muted);font-style:italic}
.fig[data-runs] .nsewdrag{cursor:pointer}
.run{margin-top:18px;background:var(--card);border:1px solid var(--rule);border-left:6px solid var(--c,var(--ink));border-radius:12px;padding:14px 18px 16px;scroll-margin:12px}
.run header{display:flex;justify-content:space-between;align-items:center;gap:12px}
.run .tip-head{font-size:17px;flex-wrap:wrap}
.run-what{font-weight:400;color:var(--muted);font-size:14.5px}
.run-close{border:none;background:none;font-size:22px;line-height:1;color:var(--muted);cursor:pointer;padding:2px 6px}
.run-costs{display:flex;flex-wrap:wrap;gap:4px 20px;margin:8px 0 12px;padding-bottom:10px;border-bottom:1px solid var(--rule);font-size:13px;color:var(--muted)}
.run-costs b{font-family:var(--mono);color:var(--ink);font-weight:600;font-size:14px}
.run-body{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:8px 32px;align-items:start}
.run h4{margin:12px 0 5px;font-size:14px;font-weight:600}
.run-words{display:grid;grid-template-columns:78px minmax(0,1fr);gap:5px 12px;margin:0;font-size:14px}
.run-words dt{color:var(--muted);font-size:13px;padding-top:1px}
.run-words dd{margin:0}
.run-layers{margin:0;padding-left:22px;font:12.5px/1.6 var(--mono)}
.run-config{display:flex;flex-wrap:wrap;gap:4px 14px;font:12px var(--mono)}
.run-config i{font-style:normal;color:var(--muted)}
.run-note{margin:5px 0 0;font-size:12.5px;color:var(--muted)}
.run-graph{display:block;margin:4px 0 2px;font:12px var(--mono);overflow:visible}
.run-graph text{text-anchor:middle;fill:var(--ink)}
.run-graph .ge path{fill:none;stroke:#8a8d86;stroke-width:1.4}
.run-graph marker path{fill:#8a8d86}
.run-graph .gb rect{fill:var(--card);stroke:var(--c);stroke-width:1.6}
.run-graph .gio rect{fill:#ecede8;stroke:none}
.run-graph .gio text{fill:var(--muted)}
.run-graph .gj circle{fill:var(--card);stroke:var(--ink);stroke-width:1.4}
.run-graph .gj text{font-size:15px;font-weight:600}
.run details{margin-top:10px}
.run summary{cursor:pointer;color:var(--muted);font-size:13px}
@media (max-width:900px){.run-body{grid-template-columns:1fr}}
.who-list{display:flex;flex-direction:column;gap:2px}
.who-list button{display:grid;grid-template-columns:18px 1fr auto;gap:8px;align-items:center;text-align:left;border:1px solid transparent;background:none;border-radius:6px;padding:4px 8px}
.who-list button[aria-pressed=true]{background:var(--card);border-color:var(--rule)}
.who-list button small{font-size:11.5px;color:var(--muted)}
.who-list.dim button:not([aria-pressed=true]){opacity:.45}
.detail{background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:10px 12px;font-size:14px}
.detail h4{margin:0 0 6px;font-size:15px;font-weight:500}
.detail ul{margin:0;padding:0;list-style:none}
.detail li{display:grid;grid-template-columns:1fr auto auto;gap:10px;padding:3px 0;border-top:1px solid var(--rule)}
.detail li:first-child{border-top:0}
.grids{display:flex;flex-wrap:wrap;gap:26px 34px;align-items:flex-start}
.grid{max-width:100%}
.grid .of{font-size:13px;color:var(--muted);margin:6px 0 2px}
h3.own{margin-top:30px}
.of{font-size:13px;color:var(--muted);max-width:86ch}
.callout{border-left:3px solid var(--orange);background:var(--card);padding:8px 12px;font-size:14.5px;max-width:70ch;margin-top:10px}
#idea-filter{margin-top:8px}
.ideas{margin-top:10px}
.ihead,article.idea .line{display:grid;grid-template-columns:18px minmax(150px,1fr) minmax(220px,2fr) 140px 58px 58px 44px 104px 70px;gap:8px;align-items:center;min-width:940px}
.ihead{position:sticky;top:0;z-index:2;background:var(--paper);border-bottom:1px solid var(--ink);padding:4px 8px 5px 12px;font-size:12.5px;color:var(--muted)}
.ihead button{border:0;background:none;padding:0;text-align:left;color:var(--muted);line-height:1.2}
.ihead button:hover{color:var(--blue)}
.ihead button[aria-pressed=true]{color:var(--ink);font-weight:600}
.ihead .dir{margin-left:3px}
article.idea{border-bottom:1px solid var(--rule);border-left:4px solid var(--c,#999);font-size:14px;scroll-margin:60px}
article.idea .line{padding:5px 8px;cursor:pointer}
article.idea .line:hover,article.idea.open{background:var(--card)}
article.idea.handed{border-left-color:var(--ink);background:var(--surface)}
article.idea.lit{outline:2px solid var(--blue);outline-offset:-2px;animation:lit 2.4s ease-out}
@keyframes lit{from{background:var(--blue-wash)}}
article.idea button.open{border:0;background:none;padding:0;color:var(--muted);font-size:12px;transition:transform .15s}
article.idea button.open[aria-expanded=true]{transform:rotate(90deg)}
article.idea .what{display:flex;flex-wrap:wrap;align-items:center;gap:3px 6px;min-width:0}
article.idea .what b{font-weight:600}
article.idea .tags,article.idea .chs,.changed{display:flex;flex-wrap:wrap;gap:3px}
article.idea .tags .tag{font:500 13.5px var(--sans);padding:1px 6px}
article.idea .chs .tag,.changed .tag{background:none;border:1px solid var(--rule)}
article.idea .chs .tag{font-size:12px;padding:0 5px;line-height:1.55}
.tag.f{border:1px solid transparent;color:var(--ink);cursor:pointer}
.tag.f:hover{border-color:var(--blue);color:var(--blue)}
.tag.f.hit{background:var(--blue-wash);border-color:var(--blue)}
article.idea .chs .extra:not(.hit){display:none}
article.idea .sc{display:flex;align-items:center;gap:8px}
article.idea .sc .num{min-width:3.2em;white-space:nowrap}
article.idea small{font-size:11px;color:var(--muted)}
article.idea .bar{flex:1;height:7px;background:var(--surface);border-radius:2px}
article.idea .bar>i{display:block;height:100%;background:var(--blue);border-radius:2px}
article.idea .bar.cut{border-left:2px dashed var(--muted)}
article.idea .gain.plus{color:var(--blue)}
article.idea .gain.minus{color:var(--orange)}
article.idea .cost,article.idea .start{font-size:12.5px}
article.idea .lin{justify-self:start;font:12.5px var(--mono);white-space:nowrap;border:1px solid var(--rule);background:var(--card);border-radius:5px;padding:1px 6px}
article.idea button.lin:hover{border-color:var(--blue);color:var(--blue)}
article.idea span.lin{border-color:transparent;background:none}
article.idea .more{display:flex;flex-direction:column;gap:6px;padding:2px 12px 12px 40px;max-width:110ch}
article.idea .q{line-height:1.35}
article.idea p.on{margin:0;color:var(--muted)}
article.idea p.on a{color:var(--blue)}
article.idea .found{font-family:var(--mono);font-size:12.5px}
article.idea .found b{font-size:16px;font-weight:400}
article.idea code.build{background:var(--surface);border-radius:4px;padding:3px 7px;align-self:flex-start;user-select:all}
#idea-none{padding:10px 12px}
footer{max-width:1500px;margin:0 auto;padding:0 22px 30px;font-size:14px;color:var(--muted)}
.effort-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin:8px 0 6px}
.chips .tick{display:inline-flex;align-items:center;gap:5px;font-size:13px;margin:0 10px 0 4px;cursor:pointer}
.legend .key{display:inline-flex;align-items:center;gap:6px}
.legend .key i{display:inline-block;width:14px;height:14px;border-radius:3px}
@media (max-width:900px){.front-wrap,.effort-grid{grid-template-columns:1fr}}
"""

SCRIPT = r"""
const FIGS = JSON.parse(document.getElementById('figs').textContent);
// the card of every run, written once; a point of a trace named in CARDS.at holds its place
const CARDS = JSON.parse(document.getElementById('cards')?.textContent || '{"table":[],"at":{}}');
const CFG = {displayModeBar: false, responsive: true};
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
function draw(div, key) {
  const f = FIGS[key];
  if (!div || !f) return;
  // plotly draws a copy, so a restyle of the picture leaves the figure as built in FIGS;
  // a run of a figure marked data-runs is told by a card of its own, not by plotly's label
  const runs = 'runs' in div.dataset;
  const data = structuredClone(f.data);
  (CARDS.at[key] || []).forEach(i => { data[i].customdata = data[i].customdata.map(n => CARDS.table[n]); });
  if (runs) data.forEach(t => { if (t.customdata) t.hoverinfo = 'none'; });
  Plotly.react(div, data, structuredClone(f.layout), CFG);
  div.dataset.drawn = key;
  if (runs) hook(div);
}
const tip = document.createElement('div');
tip.className = 'tip';
tip.hidden = true;
document.body.append(tip);
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
function sci(v) {
  const [m, e] = Number(v).toExponential(1).split('e');
  const n = Number(e);
  return `${m}·10${n < 0 ? '⁻' : ''}${String(Math.abs(n)).split('').map(d => SUP[d]).join('')}`;
}
function html(t) {
  return String(t ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}
const SHAPES = {
  circle: "<circle cx='8' cy='8' r='5'/>", square: "<rect x='3.5' y='3.5' width='9' height='9'/>",
  diamond: "<path d='M8 2l6 6-6 6-6-6z'/>", 'triangle-up': "<path d='M8 2.5l6 10.5H2z'/>",
  'triangle-down': "<path d='M8 13.5L2 3h12z'/>", star: "<path d='M8 1.5l1.9 4.3 4.6.4-3.5 3 1.1 4.6L8 11.3 3.9 13.8 5 9.2l-3.5-3 4.6-.4z'/>",
  pentagon: "<path d='M8 2l6 4.4-2.3 7.1H4.3L2 6.4z'/>",
  x: "<path d='M3 3l10 10M13 3L3 13' fill='none' stroke-width='3'/>", cross: "<path d='M8 2v12M2 8h12' fill='none' stroke-width='3.4'/>",
};
function icon(symbol, c) {
  const open = /-open$/.test(symbol || '');
  const shape = SHAPES[(symbol || 'circle').replace(/-open$/, '')] || SHAPES.circle;
  return `<svg width='16' height='16' viewBox='0 0 16 16' fill='${open ? 'none' : c}' stroke='${c}' stroke-width='${open ? 1.6 : 0}' aria-hidden='true'>${shape}</svg>`;
}
// the words for the two numbers of a card: a picture names them itself or its axes do
function axisWords(div) {
  return {
    score: div.dataset.score || div.layout.yaxis?.title?.text || 'score',
    cost: div.dataset.cost || div.layout.xaxis?.title?.text || 'cost',
  };
}
function card(d, div) {
  const [name, idea, facts, colour, symbol, score, cost] = d;
  const lines = (facts || '').split(' · ').filter(Boolean).map(f => {
    const at = f.lastIndexOf(' ');
    return `<dt>${html(f.slice(0, at))}</dt><dd>${html(f.slice(at + 1))}</dd>`;
  }).join('');
  const w = axisWords(div);
  const nums = [[score, w.score, v => Number(v).toFixed(3)], [cost, w.cost, sci]]
    .filter(([v]) => v != null && Number.isFinite(Number(v)))
    .map(([v, t, f]) => `<span>${html(t)} <b>${f(v)}</b></span>`).join('');
  tip.style.setProperty('--c', colour);
  return `<div class='tip-head'>${icon(symbol, colour)}<span>${html(name)}</span></div>`
    + (idea ? `<div class='tip-idea'>${html(idea)}</div>` : '')
    + (lines ? `<dl class='tip-facts'>${lines}</dl>` : '')
    + (nums ? `<div class='tip-xy'>${nums}</div>` : '')
    + (d[7] ? `<div class='tip-click'>click to open the whole run</div>` : '');
}
// above and left of the mouse, where the front has already been read, with room around the mouse
function place(ev) {
  const gap = 28, r = tip.getBoundingClientRect();
  let x = ev.clientX - gap - r.width, y = ev.clientY - gap - r.height;
  if (x < 8) x = ev.clientX + gap;
  if (y < 8) y = ev.clientY + gap;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
function hook(div) {
  if (div.dataset.hooked) return;
  div.dataset.hooked = '1';
  div.on('plotly_hover', e => {
    const p = e.points.find(q => q.customdata);
    if (!p) return;
    tip.innerHTML = card(p.customdata, div);
    tip.hidden = false;
    place(e.event);
  });
  div.on('plotly_unhover', () => { tip.hidden = true; });
  div.on('plotly_click', e => {
    const p = e.points.find(q => q.customdata && q.customdata[7]);
    if (p) openRun(p.customdata, div);
  });
}
// a run's graph, top to bottom: a node one row below the lowest node that feeds it, the
// nodes of a row side by side; a block is a box, a join a circle, the input and output pills
const JOINS = {add: '+', sub: '−', mul: '×', cat: '∥', stack: '∥', matmul: '@'};
function graphSvg(g, colour) {
  const byId = new Map(g.nodes.map(n => [n.id, n]));
  const into = new Map(g.nodes.map(n => [n.id, []]));
  g.edges.forEach(([s, t]) => { if (into.has(t) && byId.has(s)) into.get(t).push(s); });
  const row = new Map();
  const rowOf = id => {
    if (row.has(id)) return row.get(id);
    row.set(id, 0);
    const r = Math.max(-1, ...into.get(id).map(rowOf)) + 1;
    row.set(id, r);
    return r;
  };
  g.nodes.forEach(n => rowOf(n.id));
  // a branch sits as low as it can, beside the path it joins, rather than up at its source
  const out = new Map(g.nodes.map(n => [n.id, []]));
  g.edges.forEach(([s, t]) => { if (out.has(s) && byId.has(t)) out.get(s).push(t); });
  [...g.nodes].sort((a, b) => row.get(b.id) - row.get(a.id)).forEach(n => {
    const next = out.get(n.id).map(t => row.get(t));
    if (next.length && n.kind !== 'input') row.set(n.id, Math.max(row.get(n.id), Math.min(...next) - 1));
  });
  const held = [];
  g.nodes.forEach(n => (held[row.get(n.id)] ||= []).push(n));
  const rows = held.filter(Boolean);
  const CH = 7.2, H = 26, GAP = 18, STEP = 52, PAD = 10;
  const isJoin = n => n.kind in JOINS || (n.kind[0] === n.kind[0].toLowerCase() && !['input', 'output'].includes(n.kind));
  const w = n => (isJoin(n) ? H : Math.max(56, n.label.length * CH + 22));
  const widths = rows.map(r => r.reduce((a, n) => a + w(n), 0) + GAP * (r.length - 1));
  const W = Math.max(...widths) + 2 * PAD, pos = new Map();
  rows.forEach((r, k) => {
    let x = (W - widths[k]) / 2;
    r.forEach(n => { pos.set(n.id, {x, y: PAD + k * STEP, w: w(n)}); x += w(n) + GAP; });
  });
  const Ht = PAD * 2 + (rows.length - 1) * STEP + H;
  const edges = g.edges.filter(([s, t]) => pos.has(s) && pos.has(t)).map(([s, t]) => {
    const a = pos.get(s), b = pos.get(t), x1 = a.x + a.w / 2, y1 = a.y + H, x2 = b.x + b.w / 2, y2 = b.y - 3;
    return `<path d='M${x1},${y1} C${x1},${y1 + 26} ${x2},${y2 - 26} ${x2},${y2}' marker-end='url(#gh)'/>`;
  }).join('');
  const boxes = g.nodes.map(n => {
    const p = pos.get(n.id), cx = p.x + p.w / 2, cy = p.y + H / 2;
    if (isJoin(n)) return `<g class='gj'><circle cx='${cx}' cy='${cy}' r='${H / 2}'/><text x='${cx}' y='${cy + 5}'>${html(JOINS[n.kind] || n.kind)}</text><title>${html(n.kind)}</title></g>`;
    const io = n.kind === 'input' || n.kind === 'output';
    return `<g class='${io ? 'gio' : 'gb'}'><rect x='${p.x}' y='${p.y}' width='${p.w}' height='${H}' rx='${io ? H / 2 : 5}'/>`
      + `<text x='${cx}' y='${cy + 4}'>${html(n.label)}</text></g>`;
  }).join('');
  return `<svg class='run-graph' viewBox='0 0 ${W} ${Ht}' width='${W}' style='--c:${colour};max-width:100%' role='img' aria-label='the graph of the model'>`
    + `<defs><marker id='gh' viewBox='0 0 8 8' refX='7' refY='4' markerWidth='7' markerHeight='7' orient='auto'><path d='M0,0 L8,4 L0,8 z'/></marker></defs>`
    + `<g class='ge'>${edges}</g>${boxes}</svg>`;
}
// a click on a run opens it whole in the run panel of its view
const RUNS =JSON.parse(document.getElementById('front-runs')?.textContent || '{}');
const COST_WORDS = {flops_per_image: 'FLOPs per image', training_flops: 'FLOPs of training', n_params: 'parameters', n_train: 'train rows'};
function openRun(d, div) {
  const [, , , colour, symbol, score, , key] = d;
  const r = RUNS[key], box = div.closest('section.view')?.querySelector('section.run');
  if (!r || !box) return;
  tip.hidden = true;
  const metric = axisWords(div).score;
  const costs = Object.entries(r.costs).map(([k, v]) =>
    `<span><b>${k === 'n_train' ? Math.round(v).toLocaleString('en') : sci(v)}</b> ${COST_WORDS[k] || html(k)}</span>`).join('');
  const words = [['Asked', r.idea], ['Expected', r.expects], ['Builds on', r.builds_on]]
    .filter(([, v]) => v).map(([k, v]) => `<dt>${k}</dt><dd>${html(v)}</dd>`).join('');
  const layers = r.layers.map(l => `<li>${html(l)}</li>`).join('');
  const config = Object.entries(r.config).map(([k, v]) => `<span><i>${html(k)}</i> ${html(v)}</span>`).join('');
  box.style.setProperty('--c', colour);
  box.innerHTML = `<header><div class='tip-head'>${icon(symbol, colour)}<span>${html(r.who)}</span>`
    + `<span class='run-what'>${html(r.what)}</span></div>`
    + `<button type='button' class='run-close' aria-label='close'>×</button></header>`
    + `<p class='run-costs'><span><b>${Number(score).toFixed(3)}</b> ${html(metric)}</span>${costs}</p>`
    + `<div class='run-body'><div>`
    + (words ? `<dl class='run-words'>${words}</dl>` : '')
    + (r.graph
      ? `<h4>Its model, block by block</h4>${graphSvg(r.graph, colour)}`
        + `<p class='run-note'>A box is a block of the components; a circle joins two paths (+ adds them, ∥ puts them side by side).</p>`
        + (layers ? `<details><summary>the layers its forward pass ran · ${r.layers.length}</summary><ol class='run-layers'>${layers}</ol></details>` : '')
      : layers ? `<h4>The layers its forward pass ran, in order</h4><ol class='run-layers'>${layers}</ol>`
        + `<p class='run-note'>A layer that reads the input's width again (a skip, a router) runs beside the line, `
        + `not after it; of a mixture of experts only the expert that ran shows.</p>` : '')
    + `<details><summary>every param of the run · ${Object.keys(r.config).length}</summary><p class='run-config'>${config}</p></details>`
    + `</div><div><h4>Its run, epoch by epoch</h4><div class='run-curves'></div></div></div>`;
  box.hidden = false;
  box.querySelector('.run-close').onclick = () => { box.hidden = true; };
  const ep = a => (a || []).map((_, i) => i + 1);
  const lines = [
    ...(r.train ? [{x: ep(r.train), y: r.train, name: 'train loss', line: {color: '#8a8d86', width: 2}}] : []),
    ...(r.test ? [{x: ep(r.test), y: r.test, name: 'test loss', line: {color: colour, width: 2, dash: 'dot'}}] : []),
    ...(r.curve ? [{x: ep(r.curve), y: r.curve, name: metric, yaxis: 'y2', line: {color: colour, width: 2.5}}] : []),
  ].map(t => ({...t, type: 'scatter', mode: 'lines', hovertemplate: `%{y:.3f}<extra>${t.name}</extra>`}));
  const curves = box.querySelector('.run-curves');
  if (!lines.length) { curves.innerHTML = "<p class='muted'>This run logged no curve.</p>"; }
  else Plotly.react(curves, lines, {
    height: 260, margin: {l: 54, r: 58, t: 8, b: 40}, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {family: getComputedStyle(document.body).fontFamily, size: 12},
    xaxis: {title: {text: 'epoch'}, gridcolor: '#e6e6e1'}, yaxis: {title: {text: 'loss'}, gridcolor: '#e6e6e1'},
    yaxis2: {title: {text: metric}, overlaying: 'y', side: 'right', showgrid: false, tickformat: '.2f'},
    legend: {orientation: 'h', y: 1.12, x: 0},
  }, CFG);
  box.scrollIntoView({behavior: 'smooth', block: 'nearest'});
}
function drawIn(view) {
  view.querySelectorAll('.fig[data-fig]').forEach(d => { if (d.dataset.drawn !== d.dataset.fig) draw(d, d.dataset.fig); });
  if (view.id === 'view-front') front();
}
function openView(b) {
  $$('nav.views button').forEach(o => o.setAttribute('aria-selected', o === b));
  $$('section.view').forEach(s => s.hidden = s.id !== b.getAttribute('aria-controls'));
  history.replaceState(null, '', '#' + b.getAttribute('aria-controls').replace('view-', ''));
  drawIn(document.getElementById(b.getAttribute('aria-controls')));
}
$$('nav.views button').forEach(b => b.onclick = () => openView(b));
// the open view goes along to the page of another lesson or metric
$$('nav.lessons a, nav.metrics a').forEach(a => a.addEventListener('click', () => {
  if (location.hash) a.href = a.href.split('#')[0] + location.hash;
}));
const st = {};
$$('#view-front .chips[data-dim]').forEach(g => {
  const first = g.querySelector('button');
  if (first) st[g.dataset.dim] = first.dataset.value;
  g.querySelectorAll('button').forEach(b => b.onclick = () => {
    st[g.dataset.dim] = b.dataset.value;
    front();
  });
});
st.who = null;
function frontKey() {
  const want = [st.cost, st.colour, st.split].join('|');
  if (FIGS[want]) return want;
  // a split the colour has no drawing of opens on the part with the most trials
  const busy = $('#view-front .chips[data-dim=split]')?.dataset.busy;
  const keys = Object.keys(FIGS).filter(k => k.split('|').length === 3);
  const at = (k, n) => k.split('|').slice(0, n).join('|') === want.split('|').slice(0, n).join('|');
  return [st.cost, st.colour, busy].join('|') in FIGS ? [st.cost, st.colour, busy].join('|')
    : keys.find(k => at(k, 2)) || keys.find(k => at(k, 1)) || keys[0];
}
function front() {
  const div = document.getElementById('front-fig');
  if (!div) return;
  const key = frontKey();
  if (!key) return;
  [st.cost, st.colour, st.split] = key.split('|');
  $$('#view-front .chips[data-dim]').forEach(g => g.querySelectorAll('button').forEach(b =>
    b.setAttribute('aria-pressed', st[g.dataset.dim] === b.dataset.value)));
  $$('#view-front .chips[data-dim=split] button').forEach(b =>
    b.hidden = !([st.cost, st.colour, b.dataset.value].join('|') in FIGS));
  const people = st.colour === 'student';
  $('aside.who').hidden = !people;
  if (div.dataset.drawn !== key) draw(div, key);
  light();
  focus();
}
// coloured by a choice: the runs of the chosen values in colour, each value with its front,
// the rest grey. A chip per value with runs in the drawing, opening on the value with the
// most runs: a click moves to that value, or, with `multiselect` ticked, adds it to the
// chosen ones or takes it off (`all`: every one, and ticks it). The chosen runs take
// the hue of their value, or, with `dots by who`, the colour and marker of who ran them;
// then a click on a student lights up their runs among the chosen ones.
st.levels = new Set();
st.dots = 'level';
st.multi = false;
function focus() {
  const div = document.getElementById('front-fig'), box = $('#front-level');
  if (!div || !box || !div._fullData) return;
  // read the traces as given: plotly leaves a hidden trace's meta and mode out of _fullData
  const where = ok => div.data.map((t, i) => (ok(t) ? i : -1)).filter(i => i >= 0);
  const dots = where(t => t.mode === 'markers' && t.legendgroup);
  const lines = where(t => t.mode === 'lines' && t.legendgroup);
  box.hidden = st.colour === 'student' || !dots.length;
  if (box.hidden) return;
  const value = i => String(div.data[i].meta);
  const size = i => (div._fullData.find(f => f.index === i)?.x || []).length;
  // the values in the order of the drawing as built, however the traces were moved since
  const pos = {}, hue = {};
  FIGS[div.dataset.drawn].data.forEach((t, i) => {
    if (t.mode === 'markers' && t.legendgroup) { pos[String(t.meta)] = i; hue[String(t.meta)] = t.marker.color; }
  });
  const counts = dots.map(i => [value(i), size(i)]).sort((x, y) => pos[x[0]] - pos[y[0]]);
  const here = counts.map(([v]) => v);
  st.levels = new Set(here.filter(v => st.levels.has(v)));
  if (!st.levels.size) st.levels = new Set([counts.reduce((a, b) => (b[1] > a[1] ? b : a))[0]]);
  const every = st.levels.size === here.length;
  const word = $('#view-front .chips[data-dim=colour] button[aria-pressed=true]')?.textContent || '';
  const chip = (v, text, pressed, group) =>
    `<button type='button' class='chip' data-${group}='${html(v)}' aria-pressed='${pressed}'>${html(text)}</button>`;
  box.innerHTML = `<span class='lbl'>${html(word)}</span>` + chip('all', 'all', every, 'every')
    + counts.map(([v]) => chip(v, v, st.levels.has(v), 'value')).join('')
    + `<label class='tick'><input type='checkbox' id='front-multi'${st.multi ? ' checked' : ''}> multiselect</label>`
    + `<span class='lbl'>dots by</span>` + chip('level', word, st.dots === 'level', 'dots')
    + chip('who', 'who', st.dots === 'who', 'dots');
  box.querySelectorAll('button[data-value]').forEach(b => b.onclick = () => {
    const v = b.dataset.value, chosen = new Set(st.multi ? st.levels : []);
    if (!chosen.has(v)) chosen.add(v);
    else if (chosen.size > 1) chosen.delete(v);
    st.levels = chosen;
    focus();
  });
  box.querySelector('button[data-every]').onclick = () => {
    st.multi = !every;
    st.levels = new Set(every ? [] : here);
    focus();
  };
  // unticked with several chosen: the one with the most runs stays
  box.querySelector('#front-multi').onchange = e => {
    st.multi = e.target.checked;
    if (!st.multi) st.levels = new Set([counts.filter(([v]) => st.levels.has(v)).reduce((a, b) => (b[1] > a[1] ? b : a))[0]]);
    focus();
  };
  box.querySelectorAll('button[data-dots]').forEach(b => b.onclick = () => { st.dots = b.dataset.dots; focus(); });
  const who = st.dots === 'who';
  $('aside.who').hidden = !who;
  const face = who && st.who ? $$('.who-list button').find(x => x.dataset.who === st.who)?.dataset : null;
  const on = i => st.levels.has(value(i));
  const cards = i => div.data[i].customdata || [];
  Plotly.restyle(div, {
    'marker.color': dots.map(i => (!on(i) ? '#bdbfb8' : who ? cards(i).map(c => c[3]) : hue[value(i)])),
    'marker.symbol': dots.map(i => (on(i) && who ? cards(i).map(c => c[4]) : 'circle')),
    'marker.opacity': dots.map(i => (!on(i) ? 0.3 : !face ? 0.9
      : cards(i).map(c => (c[3] === face.colour && c[4] === face.symbol ? 0.95 : 0.08)))),
    'marker.size': dots.map(i => (on(i) ? 9 : 6)),
  }, dots);
  Plotly.restyle(div, {visible: lines.map(on)}, lines);
  // the chosen dots on top of the grey ones
  const chosen = dots.filter(on), top = div.data.length - chosen.length;
  if (chosen.some(i => i < top)) Plotly.moveTraces(div, chosen);
}
// view 3: one grid at a time, its pair and its part kept as the reader moves between them;
// a row of chips per axis never pooled over, the rows combined into one part
const gst = {pair: null, at: {}, last: null};
function gridShow(pair) {
  const div = document.getElementById('grid-fig'), box = $(`.grid-facets[data-pair='${pair}']`);
  if (!div || !box) return;
  gst.pair = pair;
  $$('#grid-pair button').forEach(b => b.setAttribute('aria-pressed', b.dataset.pair === pair));
  $$('.grid-facets').forEach(g => { g.hidden = g !== box || !g.children.length; });
  const parts = JSON.parse(box.dataset.parts), rows = [...box.querySelectorAll('.chips[data-axis]')];
  const axes = rows.map(r => r.dataset.axis), at = c => parts[c.join('|')];
  const asked = axes.map(x => gst.at[x] ?? 'all');
  // a part no trial holds gives way: the axis chosen last keeps its value, the others go to all
  const combo = [asked, asked.map((v, j) => (axes[j] === gst.last ? v : 'all')), asked.map(() => 'all')].find(at);
  axes.forEach((x, j) => { gst.at[x] = combo[j]; });
  // a chip says how many trials its part holds beside the other rows' choice; with none it hides
  rows.forEach((r, j) => r.querySelectorAll('button').forEach(b => {
    const p = at(combo.map((w, i) => (i === j ? b.dataset.value : w)));
    b.hidden = !p;
    b.querySelector('.n').textContent = p ? `(${p.n})` : '';
    b.setAttribute('aria-pressed', b.dataset.value === combo[j]);
  }));
  const part = at(combo);
  $('#grid-of').textContent = part.of;
  div.dataset.fig = part.key;
  div.dataset.name = part.name;
  if (!div.closest('section.view').hidden) draw(div, part.key);
}
$$('#grid-pair button').forEach(b => b.onclick = () => gridShow(b.dataset.pair));
$$('.grid-facets .chips[data-axis] button').forEach(b => b.onclick = () => {
  const x = b.closest('.chips').dataset.axis;
  gst.at[x] = b.dataset.value;
  gst.last = x;
  gridShow(gst.pair);
});
gridShow($('#grid-pair button')?.dataset.pair);
function light() {
  const div = document.getElementById('front-fig');
  if (!div || !div.data) return;
  const people = st.colour === 'student';
  const idx = [], op = [];
  div.data.forEach((t, i) => {
    if (!people || typeof t.meta !== 'string') return;
    idx.push(i);
    op.push(!st.who ? (t.yaxis === 'y2' ? .7 : .85) : (t.meta === st.who ? .95 : .08));
  });
  if (idx.length) Plotly.restyle(div, {'marker.opacity': op}, idx);
  const named = people || st.dots === 'who';
  $('.who-list').classList.toggle('dim', !!(named && st.who));
  $$('.who-list button').forEach(b => b.setAttribute('aria-pressed', b.dataset.who === st.who));
  $$('.detail [data-who]').forEach(d => d.hidden = d.dataset.who !== (st.who || ''));
}
$$('.who-list button').forEach(b => b.onclick = () => { st.who = st.who === b.dataset.who ? null : b.dataset.who; light(); focus(); });
$$('#curves-by button').forEach(b => b.onclick = () => {
  $$('#curves-by button').forEach(o => o.setAttribute('aria-pressed', o === b));
  const div = document.getElementById('curves');
  div.dataset.fig = b.dataset.fig;
  draw(div, b.dataset.fig);
});
// view 5: the ideas as one list, sorted by a column and narrowed by a student and by one
// filter: a tag, a change, an idea's chain (↑) or the ideas that build on it (↓)
const ist = {sort: 'score', dir: -1, who: '', f: null, back: null};
const ilist = document.getElementById('idea-list');
if (ilist) {
  const own = [...ilist.querySelectorAll('article.idea:not(.handed)')];
  const handed = [...ilist.querySelectorAll('article.idea.handed')];
  const byName = new Map([...handed, ...own].map(a => [a.dataset.name, a]));
  const parentsOf = n => (byName.get(n)?.dataset.parents || '').split('|').filter(Boolean);
  const kids = new Map([...byName.keys()].map(n => [n, []]));
  byName.forEach((a, n) => parentsOf(n).forEach(p => kids.get(p)?.push(n)));
  const walk = (start, step) => {
    const seen = new Set([start]), todo = [start];
    while (todo.length) step(todo.pop()).forEach(n => { if (!seen.has(n)) { seen.add(n); todo.push(n); } });
    return seen;
  };
  const value = (a, k) => (a.dataset[k] ? Number(a.dataset[k]) : NaN);
  // a column's first click sorts the way a reader looks for: the best score, the largest gain,
  // the cheapest, the nearest the handed-out design, the most built on, the earliest
  const FIRST = {score: -1, gain: -1, cost: 1, up: 1, down: -1, start: 1};
  const THEN = {down: 'tree'};
  const by = k => (x, y) => {
    const a = value(x, k), b = value(y, k);
    if (isNaN(a) || isNaN(b)) return isNaN(a) - isNaN(b);
    return ist.dir * (a - b);
  };
  function iShow() {
    const f = ist.f;
    const set = f && f.kind === 'up' ? walk(f.name, parentsOf)
      : f && f.kind === 'down' ? walk(f.name, n => kids.get(n) || []) : null;
    const keep = a => (!ist.who || a.dataset.who === ist.who)
      && (!f || (set ? set.has(a.dataset.name) : (a.dataset[f.kind] || '').split('|').includes(f.value)));
    const order = [by(ist.sort), ...(THEN[ist.sort] ? [by(THEN[ist.sort])] : [])];
    own.slice().sort((x, y) => order.reduce((d, c) => d || c(x, y), 0)
      || value(y, 'score') - value(x, 'score') || 0).forEach(a => ilist.append(a));
    let n = 0;
    own.forEach(a => { a.hidden = !keep(a); n += !a.hidden; });
    handed.forEach(a => { a.hidden = set ? !set.has(a.dataset.name) : !!(f || ist.who); });
    $$('#idea-head button[data-sort]').forEach(b => {
      const on = b.dataset.sort === ist.sort;
      b.setAttribute('aria-pressed', on);
      b.querySelector('.dir').textContent = on ? (ist.dir < 0 ? '▼' : '▲') : '';
    });
    const box = $('#idea-filter');
    box.hidden = !f;
    if (f) box.querySelector('button').innerHTML = `${html(f.label)} · ${n} idea${n === 1 ? '' : 's'} <span aria-hidden='true'>×</span>`;
    $('#idea-none').hidden = n > 0 || handed.some(a => !a.hidden);
    // the tag or change filtered on is marked in every row, also where the row holds it back
    $$('#idea-list .f').forEach(b => b.classList.toggle('hit', Boolean(f) && b.dataset.f === f.kind && b.dataset.v === f.value));
  }
  function iOpen(a, open) {
    own.concat(handed).forEach(o => {
      const on = o === a && open;
      o.classList.toggle('open', on);
      o.querySelector('.more').hidden = !on;
      o.querySelector('button.open').setAttribute('aria-expanded', on);
    });
  }
  // a chain and a tree read from the handed-out design down; the sort the reader had
  // comes back with the next filter that is not a lineage
  function iFilter(f) {
    const lineage = !!f && (f.kind === 'up' || f.kind === 'down');
    if (lineage) {
      ist.back ||= [ist.sort, ist.dir];
      [ist.sort, ist.dir] = ['up', 1];
    } else if (ist.back) {
      [ist.sort, ist.dir] = ist.back;
      ist.back = null;
    }
    ist.f = f;
    iShow();
  }
  $$('#idea-head button[data-sort]').forEach(b => b.onclick = () => {
    const k = b.dataset.sort;
    ist.dir = ist.sort === k ? -ist.dir : FIRST[k];
    ist.sort = k;
    ist.back = null;
    iShow();
  });
  $$('#idea-chips button').forEach(b => b.onclick = () => {
    $$('#idea-chips button').forEach(o => o.setAttribute('aria-pressed', o === b));
    ist.who = b.dataset.who;
    iShow();
  });
  $('#idea-filter button').onclick = () => iFilter(null);
  ilist.addEventListener('click', e => {
    const a = e.target.closest('article.idea'), b = e.target.closest('button, a');
    if (!a) return;
    if (b && b.matches('.f')) {
      iFilter({kind: b.dataset.f, value: b.dataset.v, label: (b.dataset.f === 'tags' ? 'tag ' : '') + b.dataset.v});
    } else if (b && b.matches('.lin')) {
      iFilter({kind: b.dataset.lin, name: a.dataset.name,
               label: b.dataset.lin === 'up' ? `the chain to ${a.dataset.title}` : `${a.dataset.title} and what builds on it`});
    } else if (b && b.matches('a[href^="#idea-"]')) {
      // the idea linked to is shown, whatever narrows the list, and lit
      e.preventDefault();
      const to = document.getElementById(b.getAttribute('href').slice(1));
      if (!to) return;
      ist.who = '';
      $$('#idea-chips button').forEach(o => o.setAttribute('aria-pressed', o.dataset.who === ''));
      iFilter(null);
      $$('article.idea.lit').forEach(o => o.classList.remove('lit'));
      void to.offsetWidth;
      to.classList.add('lit');
      to.scrollIntoView({behavior: 'smooth', block: 'center'});
    } else if (b ? b.matches('button.open') : e.target.closest('.line')) {
      iOpen(a, !a.classList.contains('open'));
    }
  });
  iShow();
  // a page opened with #idea-<name> opens the ideas with that idea open
  const at = location.hash.startsWith('#idea-') && document.getElementById(location.hash.slice(1));
  if (at && ilist.contains(at)) {
    openView(document.getElementById('tab-ideas'));
    iOpen(at, true);
    at.classList.add('lit');
    at.scrollIntoView({block: 'center'});
  }
}
$$('#effort-of button').forEach(b => b.onclick = () => {
  $$('#effort-of button').forEach(o => o.setAttribute('aria-pressed', o === b));
  $$('#view-effort .fig[data-base]').forEach(d => { d.dataset.fig = d.dataset.base + b.dataset.of; draw(d, d.dataset.fig); });
});
// a page opened with #<view> opens on that view
const asked = location.hash && document.querySelector(`nav.views button[aria-controls="view-${location.hash.slice(1)}"]`);
if (asked) openView(asked);
else drawIn(document.querySelector('section.view:not([hidden])'));
"""


# ---- writing and reading -------------------------------------------------------------


def plotly_script(how: str) -> str:
    """The page's plotly.js: inside it (`inline`), or (`cdn`) loaded from cdnjs in the
    exact version plotly.py bundles, checked against the bundled file's hash, which keeps
    the page small enough to commit."""
    js = get_plotlyjs()
    if how == "inline":
        return f"<script>{js}</script>"
    if how != "cdn":
        raise ValueError(f"plotly is inline or cdn, not {how!r}")
    digest = base64.b64encode(hashlib.sha384(js.encode()).digest()).decode()
    url = f"https://cdnjs.cloudflare.com/ajax/libs/plotly.js/{get_plotlyjs_version()}/plotly.min.js"
    return (
        f'<script src="{url}" integrity="sha384-{digest}" '
        'crossorigin="anonymous"></script>'
    )


def source_line(source: str, submitted: int | None, read: int) -> str:
    """Where the runs came from and how many the page reads, one number: the submitted
    runs, and the earlier executions of a handed-out notebook among them that the page
    leaves out."""
    if submitted is None:
        return source
    text = f"{plural(submitted, 'run')} submitted" + (f" to {source}" if source else "")
    left = submitted - read
    if left > 0:
        text += (
            f". {left} of them are earlier executions of the handed-out notebook by "
            f"someone who ran it again; only the latest one counts, so the page reads "
            f"{plural(read, 'run')}"
        )
    return text + "."


COURSE_LINK_CSS = (
    ".course-link { margin: 0 0 14px; font-size: 14px; }"
    f" .course-link a {{ color: {MUTED}; text-decoration: none; }}"
    " .course-link a:hover { text-decoration: underline; }"
)


def course_link(course: str) -> str:
    """A link back to the course's start page at `course`, for a class page published
    among the course pages; nothing when `course` is empty."""
    if not course:
        return ""
    return (
        f"<style>{COURSE_LINK_CSS}</style><p class='course-link'>"
        f"<a href='{html.escape(course, quote=True)}'>← MADS-ML start</a></p>"
    )


def font_faces() -> str:
    """The course's faces, inside the page so it opens from disk as the course pages
    look; nothing when the font files are not there."""
    fonts = COURSE_ROOT / "pages" / "fonts"
    out = []
    for family, weight, file in (("Outfit", 400, "Outfit-400.woff2"),
                                 ("Outfit", 500, "Outfit-500.woff2"),
                                 ("JetBrains Mono", 400, "JetBrainsMono-400.woff2")):  # fmt: skip
        path = fonts / file
        if path.exists():
            data = base64.b64encode(path.read_bytes()).decode()
            out.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;"
                       f"font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2')}}")  # fmt: skip
    return "".join(out)


def ideas_elsewhere(subs: Iterable[Submission], lesson: int) -> dict[str, int]:
    """The name of every idea of another lesson than `lesson`, with its lesson: an idea
    may build on one of an earlier lesson."""
    out: dict[str, int] = {}
    for sub in subs:
        idea = sub.idea()
        if idea is not None and sub.lesson != lesson:
            out.setdefault(idea[0], sub.lesson)
    return out


GITHUB = re.compile(r"github\.com[:/]+([^/]+)/([^/]+?)(?:\.git)?/?$")


def class_repository(repo: Path) -> tuple[str, str] | None:
    """(owner, name) of the class repository a clone reads from: its `upstream` remote,
    else its `origin`, as `collect_runs.class_ref` picks them. None when neither is a
    GitHub URL."""
    from collect_runs import git

    for remote in ("upstream", "origin"):
        got = git(repo, "config", "--get", f"remote.{remote}.url")
        if got.returncode == 0:
            m = GITHUB.search(got.stdout.decode().strip())
            return (m.group(1), m.group(2)) if m else None
    return None


def read_course(
    repo: Path, fetch: bool
) -> tuple[dict[int, list[Submission]], str, list[str]]:
    """Every valid submission on the class repository's main, by lesson; where they came
    from (`owner/name at main`); and the files that were skipped, each with why."""
    from collect_runs import class_ref, read_submission, submission_files

    ref = class_ref(repo, fetch=fetch)
    by: dict[int, list[Submission]] = {}
    skipped = []
    for rel, mode in submission_files(repo, ref, None):
        try:
            sub = read_submission(repo, ref, rel, mode)
        except ValueError as e:
            skipped.append(f"{rel}: " + "; ".join(explain(e)))
            continue
        by.setdefault(sub.lesson, []).append(sub)
    slug = class_repository(repo)
    branch = ref.rsplit("/", 1)[-1]
    where = f"{slug[0]}/{slug[1]}" if slug else repo.name
    return by, f"{where} at {branch}", skipped


def read_class(
    repo: Path, lesson: int, fetch: bool
) -> tuple[list[Submission], str, dict[str, int]]:
    """The valid submissions of `lesson` on the class repository's main, where they came
    from (`owner/name at main`), and the ideas of the other lessons
    (`ideas_elsewhere`); invalid files of `lesson` are reported and skipped."""
    by, source, skipped = read_course(repo, fetch)
    for line in skipped:
        if line.startswith(f"lesson{lesson}/"):
            print(f"skipped {line}")
    others = [s for n, subs in by.items() if n != lesson for s in subs]
    return by.get(lesson, []), source, ideas_elsewhere(others, lesson)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lesson", type=int, default=1)
    parser.add_argument(
        "--runs-repo",
        type=Path,
        default=Path(
            os.environ.get("MADS_RUNS_REPO", COURSE_ROOT.parent / "mads-runs")
        ),
    )
    parser.add_argument("--no-pull", action="store_true")
    parser.add_argument(
        "--plotly",
        choices=["inline", "cdn"],
        default="inline",
        help="plotly.js inside the page (opens from disk) or from cdnjs (a small page)",
    )
    parser.add_argument(
        "--teacher",
        help="the teacher's login (default: the owner of the class repository)",
    )
    parser.add_argument(
        "--roster",
        type=Path,
        default=Path(os.environ["MADS_ROSTER"])
        if os.environ.get("MADS_ROSTER")
        else None,
        help='the teacher\'s roster: a TOML file of login = "Name" lines (default: '
        "$MADS_ROSTER); without it the page shows logins",
    )
    parser.add_argument("--demo", action="store_true", help="made-up data of a class")
    parser.add_argument(
        "--out",
        type=Path,
        help="the page (default: artefacts/class-analysis/lesson<N>/index.html)",
    )
    parser.add_argument(
        "--open", action="store_true", help="open the page in the browser"
    )
    parser.add_argument(
        "--metric",
        help="the metric every figure reads: accuracy, macro_recall, or one class of a "
        "metric per class, as recall/F (default: the lesson card's, else the objective "
        "most studies search)",
    )
    parser.add_argument(
        "--source",
        help="what the page says its runs were submitted to, in place of the class "
        "repository's name: for a page of a rehearsal",
    )
    parser.add_argument(
        "--course-link",
        default="",
        metavar="URL",
        help="link the course's start page at URL above the title: for a class page "
        "published among the course pages",
    )
    args = parser.parse_args()

    if args.demo:
        from class_demo import DEMO_TEACHER, demo_submissions

        subs = demo_submissions(args.lesson)
        source, elsewhere, teacher = "made-up data of a class", {}, DEMO_TEACHER
        course_subs: list[Submission] = subs
        in_course = {args.lesson: subs}
        lessons: list[int] = []
    else:
        repo = args.runs_repo.resolve()
        by, source, skipped = read_course(repo, fetch=not args.no_pull)
        for line in skipped:
            if line.startswith(f"lesson{args.lesson}/"):
                print(f"skipped {line}")
        subs = by.get(args.lesson, [])
        others = [s for n, ss in by.items() if n != args.lesson for s in ss]
        elsewhere = ideas_elsewhere(others, args.lesson)
        course_subs = [s for ss in by.values() for s in ss]
        in_course = by
        lessons = sorted(by)
        owner = class_repository(repo)
        teacher = owner[0] if owner else None
    teacher = args.teacher or teacher
    source = args.source or source
    roster = read_roster(args.roster)
    logins = course_logins(course_subs, teacher, roster)
    card = card_of(args.lesson)
    known = metric_names(subs)
    metric = args.metric or (card.metric if card.metric in known else page_metric(subs))
    if subs and metric not in known:
        sys.exit(f"no run logs the metric {metric!r}; the runs log {known}")
    df = runs_frame(subs, metric)
    folder = COURSE_ROOT / "artefacts" / "class-analysis" / f"lesson{args.lesson}"
    # one page per metric of the family, linked to each other; a page asked for at
    # `--out` stands alone
    family = (
        metric_family(metric, known) if card.per_class and not args.out else [metric]
    )
    out = args.out or folder / metric_file(metric, family)
    out.parent.mkdir(parents=True, exist_ok=True)
    built = [n for n in lessons if (folder.parent / f"lesson{n}" / "index.html").exists() or n == args.lesson]  # fmt: skip
    for m in family:
        page = build_page(
            df if m == metric else runs_frame(subs, m),
            args.lesson,
            source,
            m,
            known,
            elsewhere,
            teacher,
            len(subs),
            args.plotly,
            args.course_link,
            family,
            roster,
            logins,
            built,
            not args.out,
        )
        (out if m == metric else folder / metric_file(m, family)).write_text(
            page, encoding="utf-8"
        )
    over = None
    if not args.out:
        relink(folder.parent, built)
        over = folder.parent / "course" / "index.html"
        over.parent.mkdir(parents=True, exist_ok=True)
        over.write_text(
            course_page(
                effort_of(in_course, teacher, logins),
                built,
                logins,
                roster,
                args.plotly,
                args.course_link,
                source,
                sum(len(ss) for ss in in_course.values()),
            ),
            encoding="utf-8",
        )
    if subs:
        who = people(as_teacher(df, teacher).student)
        trials, studies = (
            int((df.role == "trial").sum()),
            int((df.origin == "study").sum()),
        )
        print(
            f"{len(df)} of {len(subs)} runs, of {who}: {trials} trials, {studies} runs of own studies"
        )
    else:
        print(f"no runs of lesson {args.lesson} yet")
    print(f"page: {out}")
    if over:
        print(f"page over the lessons: {over}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()

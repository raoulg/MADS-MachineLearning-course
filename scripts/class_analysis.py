"""The class view: one page that shows what the whole class did in a lesson.

    uv run scripts/class_analysis.py --lesson 1          # fetch main, write the page, print its path
    uv run scripts/class_analysis.py --lesson 1 --open   # ... and open it in the browser
    uv run scripts/class_analysis.py --demo              # the page on made-up data
    uv run scripts/class_analysis.py --plotly cdn        # plotly.js from cdnjs: a small page

The class's runs are the `lesson<N>/<student>/<run_id>.json` files on the class
repository's `main`; they are read with git exactly as `collect_runs.py` reads them. The
result is one self-contained HTML page, `artefacts/class-analysis/lesson<N>/index.html`,
that fills one screen: a header with the yardstick every comparison is read against, and
one view per tab. It opens on the front page (`highlights_view`): the best model of the
class, the models on the cheapest way to each score with what they are made of, the
lesson's pairs of axes read together (`HIGHLIGHT_PAIRS`) and what each choice of the
lesson moved. A click on a model of the front opens it: its idea and the ideas that lead
to it, its curves, and its architecture, read from the `designs.py` its student handed
in (`design_flow`: the stages `forward` calls, with the options of this model's config
on or off). Then what the class investigated: per learning goal of the
lesson (`THEMES`), one picture of the class's evidence beside the students whose ideas
asked about it, each idea named by its tags (`TAGS`) and its final; a click on a name
lights up that student's trials. A goal without a picture of its own shows, per axis, one
line per search that varied it (`fig_contrasts`), on every metric of the page's family at
once (`metric_switch`), and under the lines what each search varied with that axis and
what it held fixed (`contrast_table`). The other tabs: who built on whom, as a
tree in which an idea stands right of the idea it builds on, or one row per student; the
handed-out models run again by everyone, whose spread is the noise; the class's trials
above the baseline in parallel coordinates, with under them what a kept subset (a floor
on the score, a student, a range on an axis) has in common (`subset_rows`); heatmaps of
two axes crossed, per encoder for the head of lesson 1 and over the handed-out search
otherwise (`GRID_PAIRS`); the score against what a model costs, where a click sets a trial beside the others of about the same compute; and how
much each student tried. A click on an idea opens it in a drawer.

A lesson's own choices are its entries in `THEMES`, `LINE_AXES`, `GRID_PAIRS`,
`HIGHLIGHT_AXES` and `HIGHLIGHT_PAIRS`; a
lesson without one gets a theme per searched axis, the axes its studies varied and the
pairs of `grid_pairs`.

The teacher is the owner of the class repository (`--teacher` names another login). The
teacher's runs are drawn and named as the teacher's, and the teacher counts as no
student.

optuna-dashboard (`make dashboard LESSON=<N>` opens both) shows one study at a time; this
page is what it cannot show: the class pooled, and a student, a role or a dataset as the
thing to filter on.

Scores of different datasets are never compared with each other: every picture that
compares scores does so per dataset. Every figure reads one metric, named on it: by
default the objective most studies of the lesson search, or `--metric macro_recall`, or
one class of a metric per class, `--metric recall/F`. A run that does not log the
metric has no score on the page. Where the runs log a macro mean and up to
`MAX_CLASSES` classes of it, the page is written once per metric (`metric_family`:
`index.html` on the macro mean, `recall-S.html` on one class), each linking the others,
and an idea's card names its final per class.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import html
import json
import math
import operator
import os
import re
import sys
import webbrowser
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from itertools import combinations, pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs, get_plotlyjs_version
from plotly.subplots import make_subplots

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


def classes_line(found: object) -> str:
    """A score per class (`by_class`) as one line of words: the metric, then each class
    with its score."""
    if not isinstance(found, dict) or not found.get("values"):
        return ""
    cells = "".join(
        f"<span><i>{esc(c)}</i> <span class='num'>{float(v):.2f}</span></span>"
        for c, v in found["values"].items()
    )
    return f"<span class='by-class'><span>{esc(found['of'])}</span>{cells}</span>"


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


def runs_frame(subs: Iterable[Submission], metric: str = METRIC) -> pd.DataFrame:
    """One row per submitted run, with the params as `p_<name>` columns. `score` and
    `std` are `metric` (a scalar such as `macro_recall`, or one class as `recall/F`) and
    its spread between runs, `curve` the metric per epoch; a run that does not log it
    has no score."""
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
            "n": attrs.get("n_repeats"),
            "n_params": attrs.get("n_params"),
            "flops_per_image": attrs.get("flops_per_image"),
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
    for col in ("score", "std", "macro", "n", "n_params", "flops_per_image", "train_seconds"):  # fmt: skip
        df[col] = pd.to_numeric(df[col], errors="coerce")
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
    between runs, the gain in points, and how much of the best single trial
    is left in the final. Own studies only; one row per student and study."""
    rows = []
    own = df[df.origin == "study"]
    for (student, study), group in own.groupby(["student", "study"]):
        base = group[(group.role == "baseline") & group.score.notna()]
        final = group[(group.role == "final") & group.score.notna()]
        if base.empty or final.empty:
            continue
        b, f = base.sort_values("start").iloc[-1], final.sort_values("start").iloc[-1]
        trials = group[(group.role == "trial") & (group.status == "COMPLETE")]
        best = trials.score.max() if len(trials) else float("nan")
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
                "gain_pt": 100 * gain,
                "final_classes": f.get("by_class"),
                "best_trial": best,
                "survived": gain / (best - b.score) if best > b.score else float("nan"),
                "n_trials": len(trials),
                "pruned": int((group.role == "trial").sum() - len(trials)),
                "search_space": f.search_space,
                "searched_axes": f.searched_axes,
            }
        )
    return pd.DataFrame(rows)


def handed_out_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """The handed-out baseline of every student, one each: the latest one they ran."""
    sel = df[(df.origin == "notebook") & (df.role == "baseline") & df.score.notna()]
    sel = sel.sort_values("start").groupby("student").tail(1)
    return sel.sort_values("score").reset_index(drop=True)


def handed_out_trials(df: pd.DataFrame) -> pd.DataFrame:
    """The trials of the handed-out search, pooled over the class: one search of the
    space many times the size. Pruned trials are not scores and stay out."""
    sel = df[
        (df.origin == "notebook")
        & (df.role == "trial")
        & (df.status == "COMPLETE")
        & df.score.notna()
    ]
    return sel.reset_index(drop=True)


# ---- the noise: one model, run again ----------------------------------------------------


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
    "final_n", "gain_pt", "expects", "budget", "axes", "studies",
    "round", "start",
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
    their number of runs, its round (the column of the graph, `idea_layout`), its
    `studies` (student, study, trials; the one that stands for it first), and the
    study that stands for it: the one `comparisons` has with the most trials, or else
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
        own = group[group.study.map(lambda s: isinstance(s, str))]
        studies = [
            (s, st, int((g.role == "trial").sum()))
            for (s, st), g in own.groupby(["student", "study"])
        ]
        studies.sort(key=lambda x: (x[:2] != (student, study), -x[2], x[0], x[1]))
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
                "studies": studies,
                "start": ran.start.min() if len(ran) else group.start.min(),
            }
        )
    out.sort(key=lambda r: (r["author"] != COURSE, r["author"], r["name"]))
    frame = pd.DataFrame(out, columns=IDEA_COLUMNS)
    depth = idea_depths(frame)
    frame["round"] = [depth[n] for n in frame.name]
    return frame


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


def edges(ids: pd.DataFrame, noise: Noise | None = None) -> pd.DataFrame:
    """One row per link of the graph, from a parent to the idea that builds on it. The
    number on it, `diff_pt`, is the child's final minus the parent's final in points
    (`arrow_between`), and `spread_pt` the spread of that difference in points, NaN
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
                row.update(diff_pt=100 * diff, spread_pt=100 * spread, number=True)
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


def tick(value: float) -> str:
    """A number at the end of an axis, short: two digits below 0.01, three above."""
    return f"{value:.2g}" if abs(value) < 0.01 else f"{value:.3g}"


def plural(n: object, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def budget_text(budget: object, n_trials: int) -> str:
    """The budget of a study in words: its minutes and its trials."""
    if isinstance(budget, dict) and is_number(budget.get("minutes")):
        minutes = float(budget["minutes"])
        trials = budget.get("n_trials", n_trials)
        unit = "minute" if minutes == 1 else "minutes"
        return f"{minutes:g} {unit}, {plural(trials, 'trial')}"
    return plural(n_trials, "trial")


OPTION = re.compile(r"""@option\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']""")
ON = (True, "true", "on", "yes", 1)
OFF = (False, "false", "off", "no", 0)


def chip_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.0f}" if value.is_integer() else f"{value:.3g}"
    return str(value)


def esc(text: object) -> str:
    return html.escape(str(text))


WHEN_TZ = "Europe/Amsterdam"


def moment(start: object) -> pd.Timestamp | None:
    """A run's start (milliseconds since the epoch) in the course's time zone."""
    ms = number(start)
    if math.isnan(ms):
        return None
    when = pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(WHEN_TZ)
    return when if isinstance(when, pd.Timestamp) else None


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


# ---- the ideas of one study ------------------------------------------------------------


def idea_trials(df: pd.DataFrame, ids: pd.DataFrame, name: str) -> pd.DataFrame:
    """The trials of the study that stands for the idea `name` (the pooled handed-out
    search for the course's idea), in the order they ran, with a column `winner`: True
    for the finished trial with the best score."""
    [r] = rows(ids[ids.name == name])
    if df.empty:
        return df.assign(winner=pd.Series(dtype=bool))
    trial = (df.idea_name == name) & (df.role == "trial")
    if not isinstance(r.study, str):  # the course's idea has no study of its own
        sel = df[trial & (df.origin == "notebook")]
    else:
        sel = df[trial & (df.student == r.student) & (df.study == r.study)]
    sel = sel.sort_values("start").reset_index(drop=True)
    done = sel[(sel.status == "COMPLETE") & sel.score.notna()]
    winner = done.score.idxmax() if len(done) else None
    return sel.assign(winner=sel.index == winner)


def with_curve(trials: pd.DataFrame) -> pd.DataFrame:
    """The trials of `trials` that logged a curve."""
    if trials.empty or "curve" not in trials:
        return trials.iloc[:0]
    return trials[
        trials.curve.map(lambda c: isinstance(c, list) and len(c) > 0).astype(bool)
    ]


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


def cost_kind(runs: pd.DataFrame) -> str:
    """Which cost `runs` carry (`with_cost`): `MEASURED` or `TRAINING`."""
    kinds = set(runs.flops_kind) if "flops_kind" in runs else {TRAINING}
    return TRAINING if TRAINING in kinds else MEASURED


def all_trials(df: pd.DataFrame) -> pd.DataFrame:
    """Every finished trial of the class, handed-out search and own studies alike, with
    `flops`, what it costs (`with_cost`)."""
    return with_cost(finished(df[df.role == "trial"])).reset_index(drop=True)


# ---- the pictures ----------------------------------------------------------------------

PAPER = "#f2f3ef"
INK = "#111111"
MUTED = "#5a544d"
RULE = "#d6d9d1"
SURFACE = "#e8eae3"
BLUE = "#1d5a73"
BLUE_WASH = "#c9dde4"
ORANGE = "#c43a14"
GREEN = "#1c6b48"
FONT = "Outfit, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, Menlo, monospace"
# A score above the baseline, from just above it to the best: one hue, light to dark.
SCORE_SCALE = [[0.0, "#d6e6ec"], [0.35, "#7fb0c3"], [0.7, "#2f7491"], [1.0, "#0c3445"]]
# The score of a line among many: the hue changes with the score as well as the
# lightness, so a high line stands out of the lines it crosses.
LINE_SCALE = [[0.0, "#e9dfa6"], [0.3, "#a9cf9a"], [0.55, "#4fa9a8"], [0.8, "#2a6f97"],
              [1.0, "#12264f"]]  # fmt: skip


# Okabe and Ito's colours, distinct for colour-blind readers, one per encoder.
ENCODER_COLOURS = [
    "#0072B2",
    "#009E73",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
    "#E69F00",
    "#000000",
    "#7F7F7F",
    "#8C6D00",
]

AXES = [
    "encoder", "n_hidden_layers", "hidden_dim", "dropout", "activation", "norm",
    "skip", "gate", "sigma", "lr", "epochs",
]  # fmt: skip
CATEGORICAL = {"activation", "norm", "skip", "encoder", "dataset", "gate", "head"}
LOG_AXES = {"lr", "hidden_dim"}
# Per lesson, the axes of the parallel coordinates in their order. A lesson without an
# entry gets the axes its studies varied (`varied_axes`).
LINE_AXES: dict[int, list[str]] = {1: AXES}
MAX_AXES = 11  # axes of parallel coordinates that still read on one screen
NOT_SET = "not set"  # the tick of a trial whose design has no such axis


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


def group_of(trials: pd.DataFrame) -> tuple[str, pd.Series]:
    """What the pictures set the class's trials apart by, and each trial's value of it:
    the encoder where the trials have one, else the student who ran it."""
    if "p_encoder" in trials and trials.p_encoder.notna().any():
        return "encoder", trials.p_encoder.fillna("unknown").astype(str)
    if "student" in trials:
        return "student", trials.student.fillna("unknown").astype(str).map(plain)
    return "encoder", pd.Series("unknown", index=trials.index)


def style(fig: go.Figure, height: int, **layout) -> go.Figure:
    layout = {
        "margin": {"l": 64, "r": 24, "t": 24, "b": 52},
        "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        **layout,
    }
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "size": 14, "color": INK},
        hoverlabel={"font": {"family": FONT, "size": 13}},
        **layout,
    )
    fig.update_xaxes(showline=True, linecolor=RULE, gridcolor="#e2e5dd", zeroline=False,
                     tickfont={"family": MONO, "size": 13}, ticks="outside", tickcolor=RULE)  # fmt: skip
    fig.update_yaxes(showline=True, linecolor=RULE, gridcolor="#e2e5dd", zeroline=False,
                     tickfont={"family": MONO, "size": 13}, ticks="outside", tickcolor=RULE)  # fmt: skip
    return fig


def empty_note(fig: go.Figure, text: str) -> None:
    """`text` in the middle of a picture that has nothing to draw, without its axes."""
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, text=plain(text),
        font={"size": 14, "color": MUTED},
    )  # fmt: skip


def score_range(scores: Iterable[float], noise: Noise | None) -> list[float]:
    """The score axis of a picture: from under the baseline's band (or the lowest score
    when there is no baseline) to just over the best score. The pictures show what the
    class found above the baseline, so what lies under the band gets no room."""
    values = [float(s) for s in scores if not math.isnan(number(s))]
    if not values:
        return [0, 1]
    high = max(values)
    low = noise.center - 2 * noise.spread if noise is not None else min(values)
    low = min(low, high - 0.01)
    pad = (high - low) * 0.06
    return [low, high + pad]


def axis_values(
    col: pd.Series, axis: str, not_set: bool = False
) -> tuple[pd.Series, dict]:
    """A param's values for a parallel axis, and the axis's ticks: a choice spread over
    its values, a number on a log scale for `LOG_AXES` when all are positive. With
    `not_set`, a trial without the param stands at a tick of its own (`NOT_SET`) under
    the others, so its line is drawn."""
    if not_set and col.isna().any():
        values, ticks = axis_values(col.dropna(), axis)
        real = pd.to_numeric(values, errors="coerce").dropna()
        low, high = (float(real.min()), float(real.max())) if len(real) else (0.0, 1.0)
        under = low - max((high - low) * 0.18, 0.5 if "ticktext" in ticks else 1e-9)
        vals = list(ticks.get("tickvals") or np.linspace(low, high, 4))
        text = list(ticks.get("ticktext") or [f"{v:.3g}" for v in vals])
        out = {**ticks, "tickvals": [under, *vals], "ticktext": [NOT_SET, *text],
               "range": [under, max(high, low + 1e-9)]}  # fmt: skip
        return values.reindex(col.index).fillna(under), out
    if (
        axis in CATEGORICAL
        or col.dtype == bool
        or not pd.api.types.is_numeric_dtype(col)
    ):
        cats = sorted(
            col.dropna().astype(str).unique(), key=lambda v: order_key(v, axis)
        )
        if axis == "encoder":
            cats = list(encoder_order(cats))  # smallest to largest
        codes = col.astype(str).map({c: i for i, c in enumerate(cats)})
        return codes, {"tickvals": list(range(len(cats))), "ticktext": cats,
                       "range": [-0.3, max(len(cats) - 0.7, 0.7)]}  # fmt: skip
    values = pd.to_numeric(col, errors="coerce")
    positive = values[values > 0]
    if axis in LOG_AXES and len(positive):
        # a zero (no hidden layer, so no width) sits a step under the smallest value
        low = float(positive.min()) / 2
        logs = np.log10(values.where(values > 0, low))
        if axis == "hidden_dim":
            ticks = [v for v in (16, 32, 64, 128, 256, 512, 1024, 2048)
                     if positive.min() <= v <= positive.max()]  # fmt: skip
        else:
            ticks = [10.0**e for e in range(math.ceil(math.log10(positive.min())),
                                            math.floor(math.log10(positive.max())) + 1)]  # fmt: skip
        vals = [math.log10(t) for t in ticks]
        text = [f"{t:g}" if t >= 1 else tick(t) for t in ticks]
        if (values <= 0).any():
            vals, text = [math.log10(low), *vals], ["none", *text]
        return logs, {"tickvals": vals, "ticktext": text}
    whole = values.dropna()
    if len(whole) and (whole == whole.round()).all() and whole.max() - whole.min() <= 8:
        steps = list(range(int(whole.min()), int(whole.max()) + 1))
        return values, {"tickvals": steps, "ticktext": [str(v) for v in steps]}
    if 1 < whole.nunique() <= 8:  # a number that takes a few values: a tick at each
        steps = sorted(whole.unique())
        return values, {"tickvals": steps, "ticktext": [f"{v:g}" for v in steps]}
    return values, {}


def value_groups(values: pd.Series) -> pd.Series:
    """A param's values as the groups a subset of trials is counted in: a choice as it
    is, and a number with up to `MAX_BINS` values too. Of a number with more, a value
    that one trial in twenty takes stands alone and the others stand in ranges
    (`grid_bins`), so a value most studies fixed is not lost in a range."""
    if not is_number_axis(values):
        return values.astype(str)
    numbers = pd.to_numeric(values, errors="coerce")
    names = numbers.map(lambda v: f"{v:.3g}")
    if numbers.nunique() <= MAX_BINS:
        return names
    share = numbers.value_counts(normalize=True)
    rest = ~numbers.isin(share[share >= 0.05].index)
    if numbers[rest].nunique() > 1:
        names[rest] = grid_bins(numbers[rest])
    return names


def subset_rows(shown: pd.DataFrame, noise: Noise | None) -> dict[str, object]:
    """What the page needs to say what a subset of `shown` trials has in common, a list
    per trial in the order of `shown`: who ran it and under which idea, its points above
    the baseline (its score without one), its score per class, and per param that
    differs among the trials the group its value stands in (`value_groups`; `NOT_SET`
    for a trial whose design has no such param)."""
    first = varied_axes(shown, most=99)
    params = [c.removeprefix("p_") for c in shown.columns if c.startswith("p_")]
    names = [*first, *sorted(a for a in params if a not in first)]
    axes = []
    for a in names:
        col = shown[f"p_{a}"]
        if a in ("dataset", "seed") or col.nunique() + int(col.isna().any()) < 2:
            continue
        groups = value_groups(col.dropna()).reindex(col.index).fillna(NOT_SET)
        cats = sorted(set(groups), key=lambda v, a=a: (v == NOT_SET, order_key(v, a)))
        at = {c: i for i, c in enumerate(cats)}
        axes.append({"name": a, "values": cats, "codes": [at[g] for g in groups]})

    def text(name: str) -> pd.Series:
        return shown[name].fillna("").astype(str) if name in shown else pd.Series("", index=shown.index)  # fmt: skip

    handed = text("origin") == "notebook"
    idea = text("idea_name")
    found = [f for f in shown.by_class if isinstance(f, dict)] if "by_class" in shown else []  # fmt: skip
    classes = list(found[0]["values"]) if found else []
    per_class = beside(shown, "", [f"{found[0]['of']}/{c}" for c in classes]) if found else {}  # fmt: skip
    center = noise.center if noise is not None else 0.0
    return {
        "who": [plain(w) for w in text("student")],
        "idea": ["" if h else i for h, i in zip(handed, idea, strict=True)],
        "gain": [round(100 * (v - center), 2) if noise is not None else round(v, 4)
                 for v in shown.score],
        "unit": "pt above the baseline" if noise is not None else "",
        "classes": {m.replace("/", " "): listed(v.round(4)) for m, v in per_class.items()},
        "axes": axes,
    }  # fmt: skip


def fig_lines(
    trials: pd.DataFrame,
    axes: list[str] | None,
    noise: Noise | None,
    metric: str,
    height: int = 420,
) -> tuple[go.Figure, int]:
    """Parallel coordinates of the finished `trials` that beat the baseline, over the
    `axes` that vary among them (`varied_axes` when none are given), coloured by score:
    the palest tenth of the lines share the lightest colour, so the colour is spent on
    the scores the class reached. The figure also carries the colours per group
    (`group_of`) and what the page counts a kept subset of the lines by
    (`subset_rows`). Also the number of finished trials left out because they scored under
    the baseline (all are drawn when there is no baseline)."""
    done = finished(trials)
    floor = noise.center if noise is not None else -math.inf
    shown = done[done.score > floor].sort_values("score")
    below = len(done) - len(shown)
    fig = go.Figure()
    generic = axes is None
    axes = varied_axes(shown) if axes is None else axes
    used = [a for a in axes if f"p_{a}" in shown and shown[f"p_{a}"].nunique() > 1]
    if shown.empty or not used:
        empty_note(fig, "no finished trial above the baseline" if used or shown.empty
                   else "the trials above the baseline share every value")  # fmt: skip
        return style(fig, 200), below
    dims = []
    for axis in used:
        values, ticks = axis_values(shown[f"p_{axis}"], axis, not_set=generic)
        label = "hidden width" if axis == "hidden_dim" else (
            "hidden layers" if axis == "n_hidden_layers" else axis)  # fmt: skip
        dims.append({"label": label, "values": values, **ticks})
    low = noise.center if noise is not None else float(shown.score.min())
    top = float(shown.score.max())
    score = {"label": metric, "values": shown.score, "range": [low, top]}
    if noise is not None:
        # points above the baseline, the only reading of a score this page makes
        gains = range(math.floor(100 * (top - low)) + 1)
        step = max(1, math.ceil(len(gains) / 6))
        score["label"] = "pt above baseline"
        score["tickvals"] = [low + g / 100 for g in gains[::step]]
        score["ticktext"] = [f"+{g}" for g in gains[::step]]
    dims.append(score)
    pale = float(shown.score.quantile(0.1)) if len(shown) >= 20 else low
    by_score = {
        "color": shown.score.tolist(),
        "colorscale": LINE_SCALE,
        "cmin": min(max(low, pale), top - 1e-6),
        "cmax": top,
        "showscale": False,
    }
    group, of = group_of(shown)
    encoders = list(encoder_order(of)) if group == "encoder" else sorted(set(of))
    if "p_encoder" not in shown and group == "encoder":
        encoders = []
    codes = [encoders.index(e) if e in encoders else 0 for e in of]
    steps = max(len(encoders), 1)
    by_encoder = {
        "color": codes,
        "cmin": -0.5,
        "cmax": steps - 0.5,
        "showscale": False,
        "colorscale": [
            [edge, ENCODER_COLOURS[i % len(ENCODER_COLOURS)]]
            for i in range(steps)
            for edge in (i / steps, (i + 1) / steps)
        ],
    }
    fig.update_layout(
        meta={
            "by_score": by_score,
            "by_encoder": by_encoder,
            "encoders": [
                [e, ENCODER_COLOURS[i % len(ENCODER_COLOURS)]]
                for i, e in enumerate(encoders)
            ],
            "encoder_axis": used.index("encoder") if "encoder" in used else None,
            "group": group,
            "floor": [low, top] if noise is not None else None,
            "rows": subset_rows(shown, noise),
        }
    )
    fig.add_trace(
        go.Parcoords(
            line=by_score,
            dimensions=dims,
            labelfont={"family": FONT, "size": 15, "color": INK},
            tickfont={"family": MONO, "size": 13, "color": MUTED},
            unselected={"line": {"color": "#b9b4aa", "opacity": 0.18}},
            rangefont={"size": 1, "color": "rgba(0,0,0,0)"},
        )
    )  # fmt: skip
    return style(fig, height, margin={"l": 110, "r": 90, "t": 54, "b": 24}), below


def fig_reruns(
    groups: list[tuple[str, pd.DataFrame]],
    noise: Noise,
    metric: str,
    best: float | None = None,
) -> go.Figure:
    """Every model the class ran again (`repeated`) as one row of dots, a dot one run
    with its seeds' spread, on one score axis that runs on to `best`, the class's best
    final: the spread of a model is read against the differences the class found. The
    band is the median ± the standard deviation between runs of the model the noise is
    of."""
    fig = go.Figure()
    rows_ = list(reversed(groups))
    for k, (name, runs) in enumerate(rows_):
        n = len(runs)
        # the dots of a row fan out over its height, in the order of their score
        lift = [k + (0.56 * (i / (n - 1)) - 0.28 if n > 1 else 0.0) for i in range(n)]
        mine = name == noise.of
        if mine:
            mid = float(runs.score.median())
            fig.add_shape(type="rect", x0=mid - noise.spread, x1=mid + noise.spread,
                          y0=k - 0.42, y1=k + 0.42, fillcolor=BLUE_WASH, opacity=0.7,
                          line_width=0, layer="below")  # fmt: skip
            fig.add_shape(type="line", x0=mid, x1=mid, y0=k - 0.42, y1=k + 0.42,
                          line={"color": BLUE, "width": 1.5, "dash": "dot"})  # fmt: skip
        fig.add_scatter(
            x=runs.score, y=lift, mode="markers",
            marker={"size": 10, "color": BLUE if mine else MUTED,
                    "line": {"color": PAPER, "width": 1.5}},
            error_x={"type": "data", "array": runs["std"].fillna(0),
                     "color": BLUE if mine else MUTED, "thickness": 1.2, "width": 0},
            text=[plain(f"{r.student} · {r.study}" if isinstance(r.study, str)
                        else f"{r.student} · notebook") for r in rows(runs)],
            hovertemplate=f"{plain(name)}<br>%{{text}}<br>%{{x:.4f}} (bar: one standard "
                          "deviation over its seeds)<extra></extra>",
            showlegend=False,
        )  # fmt: skip
    scores = pd.concat([g.score for _, g in groups])
    low, high = float(scores.min()), float(scores.max())
    if best is not None and not math.isnan(best) and best > high:
        high = best
        fig.add_vline(x=best, line_color=ORANGE, line_width=1.5)
        fig.add_annotation(x=best, y=1, yref="paper", text="best final of the class",
                           xanchor="right", yanchor="bottom", showarrow=False,
                           font={"family": FONT, "size": 13, "color": ORANGE})  # fmt: skip
    pad = (high - low) * 0.05 or 0.01
    fig.update_xaxes(title=metric, tickformat=".2f", range=[low - pad, high + pad])
    fig.update_yaxes(
        tickvals=list(range(len(rows_))),
        ticktext=[plain(f"{name} · {plural(len(g), 'run')}") for name, g in rows_],
        range=[-0.6, len(rows_) - 0.4], showgrid=False,
        tickfont={"family": MONO, "size": 13},
    )  # fmt: skip
    return style(
        fig, 110 * len(rows_) + 110, margin={"l": 250, "r": 24, "t": 30, "b": 56}
    )


BIN_ORDER = {
    "hidden_dim": ["< 64", "64–127", "128–255", "256–511", "≥ 512"],
    "dropout": ["0–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "≥ 0.4"],
    "flops": ["< 30 G", "30–100 G", "100–300 G", "300 G–1 T", "≥ 1 T"],
    "form": [
        "linear",
        "hidden layers",
        "+ skip",
        "+ gate",
        "+ skip + gate",
        "two encoders fused",
    ],
}


def bins_of(values: pd.Series, axis: str) -> pd.Series:
    """A param's values as the rows or columns of an interaction grid: hidden widths in
    powers of two, dropout in tenths, layers and choices as they are."""
    if axis == "hidden_dim":
        edges_ = [0, 64, 128, 256, 512, 1e9]
        names = BIN_ORDER["hidden_dim"]
        return pd.cut(pd.to_numeric(values), edges_, right=False, labels=names).astype(
            str
        )
    if axis == "dropout":
        edges_ = [0, 0.1, 0.2, 0.3, 0.4, 1.01]
        names = BIN_ORDER["dropout"]
        return pd.cut(pd.to_numeric(values), edges_, right=False, labels=names).astype(
            str
        )
    if axis == "flops":
        edges_ = [0, 3e10, 1e11, 3e11, 1e12, math.inf]
        return pd.cut(
            pd.to_numeric(values), edges_, right=False, labels=BIN_ORDER["flops"]
        ).astype(str)
    if axis == "n_hidden_layers":
        return pd.to_numeric(values).astype("Int64").astype(str)
    return values.astype(str)


PAIR_NAMES = {"n_hidden_layers": "hidden layers", "hidden_dim": "hidden width",
              "dropout": "dropout", "flops": "FLOPs", "form": "head"}  # fmt: skip
PAIRS = [("n_hidden_layers", "hidden_dim"), ("hidden_dim", "dropout"),
         ("n_hidden_layers", "dropout")]  # fmt: skip
# Grids against the compute of training the head, over every trial of an encoder, a
# linear head included.
FLOPS_PAIRS = [("form", "flops"), ("dropout", "flops")]
MIN_CELL = 3  # trials in a cell before its median is shown
MIN_FACET = 30  # finished trials of an encoder before it gets a row of grids


MIN_HEADS = (
    4  # heads (layers × width) with MIN_CELL trials before an encoder gets grids
)


def head_cells(trials: pd.DataFrame) -> int:
    """How many heads, hidden layers × width bin, have at least `MIN_CELL` trials."""
    keys = pd.Series(
        list(
            zip(
                bins_of(trials.p_n_hidden_layers, "n_hidden_layers"),
                bins_of(trials.p_hidden_dim, "hidden_dim"),
                strict=True,
            )
        )
    )
    return int((keys.value_counts() >= MIN_CELL).sum())


def interaction_facets(trials: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The encoders that have enough finished trials over the head's axes for a row of
    interaction grids, the most trials first, each with its trials."""
    need = [f"p_{a}" for a in ("n_hidden_layers", "hidden_dim", "dropout")]
    if any(c not in trials for c in need):
        return []
    usable = trials.dropna(subset=need)
    if "p_encoder" not in usable:
        return [("all", usable)] if len(usable) >= MIN_FACET else []
    out = [
        (str(enc), g)
        for enc, g in usable.groupby("p_encoder")
        if len(g) >= MIN_FACET and head_cells(g) >= MIN_HEADS
    ]
    return sorted(out, key=lambda x: -len(x[1]))


def facets_left_out(trials: pd.DataFrame) -> list[str]:
    """The encoders with finished trials over the head's axes that get no row of grids,
    each with why."""
    need = [f"p_{a}" for a in ("n_hidden_layers", "hidden_dim", "dropout")]
    if any(c not in trials for c in need) or "p_encoder" not in trials:
        return []
    out = []
    for enc, g in trials.dropna(subset=need).groupby("p_encoder"):
        if len(g) < MIN_FACET:
            out.append(
                f"{enc} ({plural(len(g), 'finished trial')}, fewer than {MIN_FACET})"
            )
        elif head_cells(g) < MIN_HEADS:
            out.append(f"{enc} (its trials tried {plural(head_cells(g), 'head')} with "
                       f"{MIN_CELL} trials or more, fewer than {MIN_HEADS})")  # fmt: skip
    return out


ROW_GAP = 150  # pixels between two rows of grids


def fig_interactions(
    trials: pd.DataFrame, noise: Noise, metric: str
) -> go.Figure | None:
    """Per encoder, grids of two head choices against each other, and of the shape of
    the head and dropout against the FLOPs of training it: a cell is the median score
    of the finished trials that fell in it, in points above the baseline; a cell under the baseline, or with fewer than `MIN_CELL` trials, gets no
    colour. Each encoder has its own colour scale, from its weakest coloured cell to its
    best, and its best cell is set in bold. Widths count only where the head has a hidden
    layer."""
    facets = interaction_facets(trials)
    if not facets:
        return None
    pairs = PAIRS + (FLOPS_PAIRS if "flops" in trials else [])
    titles = [
        plain(f"{enc} · {PAIR_NAMES[a]} × {PAIR_NAMES[b]}")
        for enc, _ in facets for a, b in pairs
    ]  # fmt: skip
    # a row's slanted tick labels and axis title above the next row's titles, in pixels
    height = 300 * len(facets) + ROW_GAP * (len(facets) - 1) + 90
    fig = make_subplots(rows=len(facets), cols=len(pairs), subplot_titles=titles,
                        horizontal_spacing=0.065, vertical_spacing=ROW_GAP / (height - 90) if len(facets) > 1 else 0.1)  # fmt: skip
    for i, (enc, g) in enumerate(facets):
        axis_name = "coloraxis" if i == 0 else f"coloraxis{i + 1}"
        grids = []
        every = trials if enc == "all" else trials[trials.p_encoder.astype(str) == enc]
        every = every.assign(
            p_flops=every.flops, p_form=[head_form(r) for r in rows(every)]
        )
        for a, b in pairs:
            part = every if (a, b) in FLOPS_PAIRS else g
            part = part.dropna(subset=[f"p_{a}", f"p_{b}"])
            if "hidden_dim" in (a, b):
                part = part[pd.to_numeric(part.p_n_hidden_layers) > 0]
            ya, xb = bins_of(part[f"p_{a}"], a), bins_of(part[f"p_{b}"], b)
            grid = part.assign(_y=ya.values, _x=xb.values).groupby(["_y", "_x"]).score
            med, cnt = grid.median().unstack(), grid.size().unstack().fillna(0)
            ys = sorted(med.index, key=lambda v, a=a: order_key(v, a))
            xs = sorted(med.columns, key=lambda v, b=b: order_key(v, b))
            med = med.reindex(index=ys, columns=xs)
            cnt = cnt.reindex(index=ys, columns=xs).fillna(0)
            gain = 100 * (med - noise.center)
            grids.append(
                (a, b, xs, ys, gain, cnt, gain.where((cnt >= MIN_CELL) & (gain > 0)))
            )
        # one colour scale per encoder, from its weakest coloured cell to its best, which
        # is set in bold
        shown = [z.values[~np.isnan(z.values)] for *_, z in grids]
        values = np.concatenate(shown) if shown else np.array([])
        low, best = (
            (float(values.min()), float(values.max())) if len(values) else (0.0, 1.0)
        )
        for j, (a, b, xs, ys, gain, cnt, z) in enumerate(grids):
            text = [
                [cell_text(gain.iloc[r, c], int(cnt.iloc[r, c]), top=best)
                 for c in range(len(xs))]
                for r in range(len(ys))
            ]  # fmt: skip
            fig.add_heatmap(
                z=z.values, x=xs, y=ys, text=text, texttemplate="%{text}",
                textfont={"family": MONO, "size": 13},
                coloraxis=axis_name, xgap=2, ygap=2, hoverinfo="skip",
                row=i + 1, col=j + 1,
            )  # fmt: skip
            fig.update_xaxes(
                title_text=PAIR_NAMES[b], type="category", row=i + 1, col=j + 1
            )
            # the subplot's title names both choices; a y title would crowd the labels
            short = [
                str(y).replace("hidden layers", "hidden").replace(" + ", "+")
                for y in ys
            ]
            fig.update_yaxes(
                type="category", tickvals=ys, ticktext=short, row=i + 1, col=j + 1
            )
        fig.update_layout({axis_name: {"colorscale": SCORE_SCALE, "cmin": low,
                                       "cmax": max(best, low + 1e-6), "showscale": False}})  # fmt: skip
    fig.update_annotations(font={"size": 14, "family": FONT})
    style(fig, height, margin={"l": 70, "r": 24, "t": 40, "b": 50})
    fig.update_xaxes(showgrid=False, showline=False, ticks="")
    fig.update_yaxes(showgrid=False, showline=False, ticks="")
    fig.update_layout(plot_bgcolor=SURFACE)
    return fig


MAX_BINS = 5  # bins of a number that takes more values than that
GRID_AXES = 3  # numbers, and choices, of the handed-out search that get grids


def grid_bins(values: pd.Series) -> pd.Series:
    """A searched axis as the rows or columns of a grid: a choice, or a number with up
    to `MAX_BINS` values, as it is; a number with more values in `MAX_BINS` ranges with
    about as many trials each."""
    numbers = pd.to_numeric(values, errors="coerce")
    if not is_number_axis(values) or numbers.isna().any():
        return values.astype(str)
    if numbers.nunique() <= MAX_BINS:
        return numbers.map(lambda v: f"{v:g}")
    edges_ = sorted(set(numbers.quantile(np.linspace(0, 1, MAX_BINS + 1))))
    names = [f"{lo:.3g}–{hi:.3g}" for lo, hi in pairwise(edges_)]
    return pd.cut(numbers, edges_, include_lowest=True, labels=names).astype(str)


# Per lesson, the pairs of axes of the handed-out search that get a grid, rows first. A
# lesson without an entry gets `grid_pairs`.
GRID_PAIRS: dict[int, list[tuple[str, str]]] = {
    2: [("depth", "width"), ("kernel_size", "depth"), ("kernel_size", "width"),
        ("skip", "depth"), ("gate", "depth"), ("downsample", "depth"),
        ("downsample", "width"), ("class_weight", "depth"), ("dropout", "width")],
}  # fmt: skip


def is_number_axis(values: pd.Series) -> bool:
    """Whether a param is a number and not a choice (a switch counts as a choice)."""
    kind = pd.api.types.infer_dtype(values.dropna(), skipna=True)
    return kind in {"integer", "floating", "mixed-integer-float"}


def grid_pairs(trials: pd.DataFrame) -> list[tuple[str, str]]:
    """The pairs of axes a search gets grids of: its numbers against each other, its
    choices against each other, and each choice against the first number, over the
    first `GRID_AXES` of each (`varied_axes`)."""
    axes = [a for a in varied_axes(trials, most=99) if a != "lr"]
    numbers = [a for a in axes if is_number_axis(trials[f"p_{a}"].dropna())][:GRID_AXES]
    choices = [a for a in axes if a not in numbers][:GRID_AXES]
    return [*combinations(numbers, 2), *combinations(choices, 2),
            *[(c, numbers[0]) for c in choices if numbers]]  # fmt: skip


def fig_search_grids(
    trials: pd.DataFrame,
    noise: Noise,
    metric: str,
    pairs: list[tuple[str, str]] | None = None,
) -> go.Figure | None:
    """Grids of two axes of the handed-out search against each other (`pairs`, those of
    them the search varied, or `grid_pairs`),
    over the class's trials of that search pooled: one search of the space, many times
    the size. A cell is the median score of its finished trials in points above the
    baseline; a cell with fewer than `MIN_CELL` trials gets no colour, and the best cell
    is set in bold. None when the search has fewer than `MIN_FACET` finished trials or
    no pair of axes."""
    handed = (
        finished(trials[trials.origin == "notebook"])
        if "origin" in trials
        else trials.iloc[:0]
    )
    if len(handed) < MIN_FACET:
        return None
    varied = set(varied_axes(handed, most=99))
    pairs = (
        grid_pairs(handed)
        if pairs is None
        else [(a, b) for a, b in pairs if a in varied and b in varied]
    )
    if not pairs:
        return None
    cols = min(3, len(pairs))
    n_rows = math.ceil(len(pairs) / cols)
    height = 300 * n_rows + ROW_GAP * (n_rows - 1) + 90
    fig = make_subplots(rows=n_rows, cols=cols, subplot_titles=[f"{a} × {b}" for a, b in pairs],
                        horizontal_spacing=0.08,
                        vertical_spacing=ROW_GAP / (height - 90) if n_rows > 1 else 0.1)  # fmt: skip
    grids = []
    for a, b in pairs:
        grid = handed.assign(_y=grid_bins(handed[f"p_{a}"]).values,
                             _x=grid_bins(handed[f"p_{b}"]).values).groupby(["_y", "_x"]).score  # fmt: skip
        med, cnt = grid.median().unstack(), grid.size().unstack().fillna(0)
        ys = sorted(med.index, key=lambda v, a=a: order_key(v, a))
        xs = sorted(med.columns, key=lambda v, b=b: order_key(v, b))
        gain = 100 * (med.reindex(index=ys, columns=xs) - noise.center)
        cnt = cnt.reindex(index=ys, columns=xs).fillna(0)
        grids.append(
            (a, b, xs, ys, gain, cnt, gain.where((cnt >= MIN_CELL) & (gain > 0)))
        )
    values = np.concatenate([z.values[~np.isnan(z.values)] for *_, z in grids])
    low, best = (
        (float(values.min()), float(values.max())) if len(values) else (0.0, 1.0)
    )
    for j, (a, b, xs, ys, gain, cnt, z) in enumerate(grids):
        text = [[cell_text(gain.iloc[r, c], int(cnt.iloc[r, c]), top=best)
                 for c in range(len(xs))] for r in range(len(ys))]  # fmt: skip
        at = {"row": j // cols + 1, "col": j % cols + 1}
        fig.add_heatmap(z=z.values, x=xs, y=ys, text=text, texttemplate="%{text}",
                        textfont={"family": MONO, "size": 13}, coloraxis="coloraxis",
                        xgap=2, ygap=2, hoverinfo="skip", **at)  # fmt: skip
        fig.update_xaxes(title_text=b, type="category", **at)
        fig.update_yaxes(title_text=a, type="category", **at)
    fig.update_layout(coloraxis={"colorscale": SCORE_SCALE, "cmin": low,
                                 "cmax": max(best, low + 1e-6), "showscale": False})  # fmt: skip
    fig.update_annotations(font={"size": 14, "family": FONT})
    style(fig, height, margin={"l": 70, "r": 24, "t": 40, "b": 50})
    fig.update_xaxes(showgrid=False, showline=False, ticks="")
    fig.update_yaxes(showgrid=False, showline=False, ticks="")
    fig.update_layout(plot_bgcolor=SURFACE)
    return fig


def order_key(label: object, axis: str) -> tuple[float, str]:
    """A bin's place in its axis: as `BIN_ORDER` lists it, else by its number."""
    text = str(label)
    if text in BIN_ORDER.get(axis, []):
        return (BIN_ORDER[axis].index(text), text)
    m = re.search(r"\d+(\.\d+)?", str(label))
    return (float(m.group()) if m else math.inf, str(label))


def cell_text(gain: float, n: int, top: float = math.inf) -> str:
    """A cell's words: its points above the baseline (bold from `top` up) and its
    number of trials; `below` under the baseline, only the count under `MIN_CELL`."""
    if n == 0:
        return ""
    if n < MIN_CELL:
        return f"<span style='color:{MUTED}'>n {n}</span>"
    if math.isnan(gain) or gain <= 0:
        return f"<span style='color:{MUTED}'>below<br>n {n}</span>"
    value = f"<b>{signed(gain)}</b>" if gain >= top else signed(gain)
    return f"{value}<br><span style='font-size:12px'>n {n}</span>"


def encoder_order(encoders: Iterable[str]) -> list[str]:
    """The encoders from small to large: by the size word in the name (small, base,
    large) and then by name."""
    size = {"tiny": 0, "small": 1, "base": 2, "large": 3, "giant": 4}

    def key(e: str) -> tuple[int, str]:
        return next((v for k, v in size.items() if k in e), 9), e

    return sorted(set(encoders), key=key)


def pareto(points: pd.DataFrame, cost: str = "flops") -> pd.DataFrame:
    """The points no other point beats on both `cost` and score: the cheapest way to
    each score."""
    best = -math.inf
    keep = []
    for i, r in points.sort_values([cost, "score"], ascending=[True, False]).iterrows():
        if r.score > best:
            keep.append(i)
            best = r.score
    return points.loc[keep]


def flops_text(v: float) -> str:
    """A count of FLOPs with its SI prefix: 1e9 as 1 G."""
    for div, unit in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if v >= div:
            return f"{v / div:g} {unit}"
    return f"{v:g}"


ENCODER_SYMBOLS = ["circle", "diamond", "square", "triangle-up", "cross", "x", "star"]


def fig_cost(
    trials: pd.DataFrame,
    noise: Noise,
    metric: str,
    tags: Mapping[str, list[str]] | None = None,
) -> tuple[go.Figure, int]:
    """Every finished trial that beat the baseline: its score against what it costs
    (`with_cost`), a colour and a marker shape per group (`group_of`), an open marker
    where the cost is predicted from the parameters, and the cheapest way to each score
    as a line whose points name their idea. The figure carries every point's FLOPs,
    score, group, student, idea, tags and head, so a click can set a trial beside the
    others of about the same compute. Also the number left out under the baseline."""
    has = trials[trials.flops.notna() & (trials.flops > 0)]
    shown = has[has.score > noise.center].reset_index(drop=True)
    below = len(has) - len(shown)
    fig = go.Figure()
    if shown.empty:
        empty_note(fig, "no trial with known parameters and epochs beat the baseline")
        return style(fig, 200), below
    tags = tags or {}
    group, enc = group_of(shown)
    if "p_encoder" not in shown and group == "encoder":
        enc = pd.Series("all", index=shown.index)
    order = encoder_order(enc) if group == "encoder" else sorted(set(enc))
    kind = cost_kind(shown)
    predicted = (
        (shown.flops_kind == FROM_PARAMS)
        if "flops_kind" in shown
        else pd.Series(False, index=shown.index)
    )
    names = shown.idea_name.fillna("").astype(str)
    points = [
        [float(r.flops), float(r.score), e, plain(r.student), n,
         ", ".join(tags.get(n, [])) or "handed-out search", head_form(r)]
        for r, e, n in zip(rows(shown), enc, names, strict=True)
    ]  # fmt: skip
    for k, e in enumerate(order):
        part = shown[enc == e]
        symbol = ENCODER_SYMBOLS[k % len(ENCODER_SYMBOLS)]
        colour = ENCODER_COLOURS[k % len(ENCODER_COLOURS)]
        fig.add_scatter(
            x=part.flops, y=part.score, mode="markers", name=plain(e),
            marker={"size": 8, "color": colour, "opacity": 0.6,
                    "symbol": [f"{symbol}-open" if o else symbol for o in predicted[part.index]],
                    "line": {"color": [colour if o else PAPER for o in predicted[part.index]],
                             "width": [1.4 if o else 0.6 for o in predicted[part.index]]}},
            customdata=list(part.index),
            text=[plain(f"{r.student} · {r.idea_name or 'handed-out search'}") for r in rows(part)],
            hovertemplate="%{text}<br>%{y:.3f} at %{x:.2s} FLOPs<extra></extra>",
        )  # fmt: skip
    front = pareto(shown)
    # each idea named once on the front, at its first point, alternately above and below
    names_on = front.idea_name.fillna("").astype(str).tolist()
    labels, side, k = [], [], 0
    for i, n in enumerate(names_on):
        first = n and (i == 0 or names_on[i - 1] != n) and n not in names_on[:i]
        labels.append(plain(n) if first else "")
        side.append(
            "top right" if i == 0 else "top left" if k % 2 == 0 else "bottom right"
        )
        k += bool(first)
    fig.add_scatter(
        x=front.flops, y=front.score, mode="lines+markers+text", name="cheapest way to each score",
        line={"color": INK, "width": 1.5, "shape": "hv"}, marker={"size": 9, "color": INK},
        customdata=list(front.index), text=labels, textposition=side,
        textfont={"family": MONO, "size": 12, "color": INK},
        hovertemplate="%{text}<br>%{y:.3f} at %{x:.2s} FLOPs<extra></extra>",
    )  # fmt: skip
    band_shape(fig, noise, accuracy=True)
    ticks, words = decade_ticks(shown.flops)
    fig.update_xaxes(
        type="log", tickvals=ticks, ticktext=words,
        title="compute of training the head (FLOPs, about 6 × parameters × rows × epochs)"
        if kind == TRAINING else "FLOPs of one forward pass",
    )  # fmt: skip
    fig.update_yaxes(title=metric)
    fit_range(fig, [shown.score])
    fig.update_layout(meta={"points": points, "near": NEAR, "group": group})
    return style(fig, 460), below


# How far a trial's compute may lie from a clicked one to count as about the same.
NEAR = 1.6


def fig_trials(
    trials: pd.DataFrame,
    r: SimpleNamespace,
    parent: SimpleNamespace | None,
    noise: Noise | None,
    metric: str,
) -> go.Figure:
    """One study's trials in the order they ran (pruned ones open), the baseline and the
    parent's final as lines, the final as a diamond with its seeds' spread. The axis
    starts just under the baseline; trials further down sit on its floor."""
    fig = go.Figure()
    scores = [*trials.score.dropna(), number(r.final)]
    yr = score_range(scores, noise)
    clip = trials.score.clip(lower=yr[0] + (yr[1] - yr[0]) * 0.01)
    done = trials.status == "COMPLETE"
    if noise is not None:
        fig.add_hline(y=noise.center, line_color=BLUE, line_dash="dot", line_width=1.2,
                      annotation_text="handed-out baseline", annotation_position="bottom right",
                      annotation_font={"size": 11, "color": BLUE})  # fmt: skip
    if parent is not None and not math.isnan(number(parent.final)):
        fig.add_hline(y=parent.final, line_color=ORANGE, line_dash="dash", line_width=1.2,
                      annotation_text=plain(f"final of {parent.name}"), annotation_position="top left",
                      annotation_font={"size": 11, "color": ORANGE})  # fmt: skip
    fig.add_scatter(x=trials.index[~done] + 1, y=clip[~done], mode="markers", name="stopped early",
                    marker={"size": 7, "color": PAPER, "line": {"color": MUTED, "width": 1.2}},
                    hovertemplate="trial %{x}, stopped early: %{y:.4f}<extra></extra>")  # fmt: skip
    fig.add_scatter(x=trials.index[done] + 1, y=clip[done], mode="markers", name="finished",
                    marker={"size": 8, "color": BLUE, "opacity": 0.75},
                    hovertemplate="trial %{x}: %{y:.4f}<extra></extra>")  # fmt: skip
    if not math.isnan(number(r.final)):
        fig.add_scatter(x=[len(trials) + 2], y=[r.final], mode="markers", name="final, rerun",
                        marker={"size": 13, "color": INK, "symbol": "diamond"},
                        error_y={"type": "data", "array": [number(r.final_std) if not math.isnan(number(r.final_std)) else 0],
                                 "color": INK, "thickness": 1.5, "width": 4},
                        hovertemplate="final: %{y:.4f}<extra></extra>")  # fmt: skip
    if trials.empty and math.isnan(number(r.final)):
        empty_note(fig, "no trial and no final submitted")
    fig.update_xaxes(title="trial, in the order it ran")
    fig.update_yaxes(title=metric, range=yr, tickformat=".3f")
    return style(fig, 300, margin={"l": 64, "r": 16, "t": 30, "b": 48})


def fig_curves(
    trials: pd.DataFrame, noise: Noise | None, metric: str, top: int = 5
) -> go.Figure:
    """The metric per epoch of the `top` best finished trials, the winner dark; the
    axis starts just under the baseline."""
    fig = go.Figure()
    has = finished(with_curve(trials)).sort_values("score", ascending=False).head(top)
    if has.empty:
        empty_note(fig, "no finished trial logged its curve")
        return style(fig, 200)
    for k, r in enumerate(rows(has)):
        fig.add_scatter(
            x=list(range(1, len(r.curve) + 1)), y=r.curve, mode="lines",
            line={"color": INK if k == 0 else "#8fb8c8", "width": 2.5 if k == 0 else 1.5},
            name="the winner" if k == 0 else f"number {k + 1}", showlegend=k < 2,
            hovertemplate="epoch %{x}: %{y:.4f}<extra></extra>",
        )  # fmt: skip
    if noise is not None:
        fig.add_hline(y=noise.center, line_color=BLUE, line_dash="dot", line_width=1.2)
    tops = [max(c) for c in has.curve]
    fig.update_yaxes(title=metric, range=score_range(tops, noise), tickformat=".3f")
    fig.update_xaxes(title="epoch")
    return style(fig, 280, margin={"l": 64, "r": 16, "t": 30, "b": 48})


# ---- the page --------------------------------------------------------------------------


# ---- what the class investigated, by learning goal --------------------------------------


class Theme(NamedTuple):
    """A learning goal of the lesson as the class could investigate it: its number in
    the lesson's goals, the goal said short, and the axes whose search or change puts
    an idea under it."""

    key: str
    goal: str
    title: str
    axes: tuple[str, ...]


# Per lesson, the goals a study can investigate, each with the axes that touch it. A
# lesson without an entry gets one theme per searched axis (`themes_of`).
THEMES: dict[int, tuple[Theme, ...]] = {
    1: (
        Theme("encoder", "1.5", "The encoder can move the score more than the head", ("encoder",)),
        Theme("capacity", "1.6", "Capacity of the head: depth and width",
              ("n_hidden_layers", "hidden_dim", "activation")),
        Theme("overfitting", "1.9", "Overfitting: train and test loss over the epochs, and dropout",
              ("dropout", "sigma", "norm", "epochs")),
        Theme("simpler", "1.10", "A more complex head against a simpler one, for what it costs",
              ("skip", "gate", "head")),
    ),
    2: (
        Theme("field", "2.4", "Kernels and how far a position sees: kernel size, depth, downsampling, width",
              ("kernel_size", "depth", "downsample", "width", "wide_kernel")),
        Theme("skip", "2.1", "A skip in the stack", ("skip",)),
        Theme("gate", "2.6", "Gates: a gate, squeeze-excite, FiLM",
              ("gate", "excite", "excite_end", "squeeze", "film")),
        Theme("state", "2.5", "A state over the positions", ("state",)),
        Theme("shape", "2.8", "The shape as a choice: a fold, parallel kernels", ("fold", "parallel")),
        Theme("context", "2.7", "What one beat lacks: the rhythm and the beats around it",
              ("rhythm", "neighbours", "context", "k", "scale", "rhythm_jitter", "rhythm_scale",
               "likeness", "p_wave", "centered_beat", "ecg_features", "previous", "timing", "spike",
               "twostep", "live")),
        Theme("rare", "", "The rare class in the loss and in the data", ("class_weight", "n_train")),
        Theme("regularise", "", "Against overfitting: dropout, noise, norm, longer training",
              ("dropout", "sigma", "norm", "epochs")),
        Theme("head", "", "The head after the kernels", ("head", "pool_head", "hidden", "head_hidden")),
    ),
}  # fmt: skip
# Axes nearly every study tunes along the way, which make no theme of their own.
ALONG_THE_WAY = {"lr", "dataset", "seed", "n_train"}
OTHER = Theme("other", "", "Ideas that changed nothing the goals above name", ())


def themes_of(lesson: int, ids: pd.DataFrame) -> tuple[Theme, ...]:
    """The themes of `lesson`: its entry in `THEMES`, or one per axis some idea
    searched."""
    if lesson in THEMES:
        return THEMES[lesson]
    axes = sorted({a for r in rows(ids) for a in r.axes if a not in ALONG_THE_WAY})
    return tuple(Theme(a, "", PAIR_NAMES.get(a, a), (a,)) for a in axes)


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


def ideas_by_theme(
    df: pd.DataFrame, ids: pd.DataFrame, themes: tuple[Theme, ...]
) -> dict[str, list[SimpleNamespace]]:
    """The students' ideas under every theme whose axes they investigated
    (`idea_axes`); an idea under none stands under `OTHER`."""
    out: dict[str, list[SimpleNamespace]] = {t.key: [] for t in (*themes, OTHER)}
    for r in rows(ids[ids.author != COURSE]):
        axes = set(idea_axes(df, r))
        hit = [t.key for t in themes if axes & set(t.axes)]
        for key in hit or [OTHER.key]:
            out[key].append(r)
    for items in out.values():
        items.sort(key=lambda r: number(r.start))
    return out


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


def gain_of(trials: pd.DataFrame, noise: Noise) -> pd.Series:
    """Scores as points above the handed-out baseline."""
    return 100 * (trials.score - noise.center)


def head_form(row: SimpleNamespace) -> str:
    """The shape of a trial's head, in words: a linear head, hidden layers, hidden
    layers with a skip, a gate or both, or two encoders fused."""
    enc = str(row.p_encoder) if isinstance(getattr(row, "p_encoder", None), str) else ""
    if "+" in enc or str(getattr(row, "p_head", "")).startswith("concat"):
        return "two encoders fused"
    layers = number(getattr(row, "p_n_hidden_layers", math.nan))
    if layers == 0 or getattr(row, "p_head", None) == "linear":
        return "linear"
    skip = getattr(row, "p_skip", None) in ON
    gate = getattr(row, "p_gate", None) in ON
    return "+ skip + gate" if skip and gate else (
        "+ skip" if skip else "+ gate" if gate else "hidden layers")  # fmt: skip


HEAD_FORMS = [
    "linear",
    "hidden layers",
    "+ skip",
    "+ gate",
    "+ skip + gate",
    "two encoders fused",
]
DROPOUT_BINS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.51)]


def main_encoders(trials: pd.DataFrame) -> list[str]:
    """The encoders with enough finished trials for a column of their own, smallest
    first."""
    counts = (
        trials.p_encoder.value_counts()
        if "p_encoder" in trials
        else pd.Series(dtype=int)
    )
    return [e for e in encoder_order(counts.index) if counts[e] >= MIN_FACET]


def band_shape(
    fig: go.Figure,
    noise: Noise,
    row: int | None = None,
    col: int | None = None,
    accuracy: bool = False,
) -> None:
    """The handed-out baseline with the spread of its reruns as a band: at zero on an
    axis of points above it, at its score on an axis of scores (`accuracy`)."""
    kw = {} if row is None else {"row": row, "col": col}
    at, half = (noise.center, noise.spread) if accuracy else (0.0, 100 * noise.spread)
    fig.add_hrect(y0=at - half, y1=at + half, fillcolor=BLUE_WASH, opacity=0.5,
                  line_width=0, layer="below", **kw)  # fmt: skip
    fig.add_hline(y=at, line_color=BLUE, line_width=1.2, line_dash="dot", **kw)


def box(name: str, y: pd.Series, color: str = INK) -> go.Box:
    """A box with every trial as a point beside it; the page dims it while it lights up
    one student's trials."""
    return go.Box(
        y=y, name=name, boxpoints="all", jitter=0.45, pointpos=0, marker={"size": 4, "color": "rgba(90,84,77,0.35)"},
        line={"color": color, "width": 1.6}, fillcolor="rgba(0,0,0,0)", showlegend=False,
        hovertemplate="%{y:.3f}<extra></extra>", meta={"base": True},
    )  # fmt: skip


# A student's own trials, when the page lights them up.
PICK_MARKER = {"size": 10, "color": ORANGE, "line": {"color": "#ffffff", "width": 1.2}}


def class_trials(runs: pd.DataFrame) -> pd.DataFrame:
    """The trials among `runs`, the class's evidence; the finals ride along only to be
    lit up with their student."""
    return runs[runs.role != "final"] if "role" in runs else runs


def own_trials(
    trials: pd.DataFrame, student: str, names: Iterable[str]
) -> pd.DataFrame:
    """The runs of `student`'s ideas `names` among `trials`: trials and finals."""
    if trials.empty or "idea_name" not in trials:
        return trials.iloc[:0]
    return trials[(trials.student == student) & trials.idea_name.isin(list(names))]


def listed(values: Iterable[object]) -> list[float | None]:
    """Numbers for a picture's data, a missing one as None."""
    return [None if math.isnan(number(v)) else float(number(v)) for v in values]


def pick_trace(
    student: str, part: pd.DataFrame, x: Iterable[object], y: Iterable[object], **meta
) -> go.Scatter:
    """`student`'s own runs as orange points, a final as a star, hidden until the page
    lights that student up."""
    finals = (part.role == "final").tolist() if "role" in part else [False] * len(part)
    marker = {
        **PICK_MARKER,
        "symbol": ["star" if f else "circle" for f in finals],
        "size": [15 if f else PICK_MARKER["size"] for f in finals],
    }
    return go.Scatter(
        x=list(x), y=list(y), mode="markers", visible=False, showlegend=False, marker=marker,
        meta={"student": student, **meta}, text=[plain(f"{student} · {n}") for n in part.idea_name],
        hovertemplate="%{text}<br>%{y:.3f}<extra></extra>",
    )  # fmt: skip


def encoder_runs(df: pd.DataFrame) -> pd.DataFrame:
    """The runs of the handed-out notebook that swap the encoder under one head (named
    `encoder-<name>`)."""
    if df.empty or "name" not in df:
        return df.iloc[:0]
    names = df.name.astype(str)
    return df[
        (df.role == "control") & names.str.startswith("encoder-") & df.score.notna()
    ]


Picks = Mapping[str, Iterable[str]]


def fig_encoder(
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    extra: pd.DataFrame | None = None,
    picks: Picks | None = None,
    metric: str = METRIC,
) -> go.Figure:
    """1.5: the score of every finished trial and of every run of the handed-out
    notebook that swapped the encoder (`extra`), per encoder, smallest first. The width
    of a box is what the head choices did with that encoder; the distance between the
    boxes is what the encoder did."""
    fig = go.Figure()
    runs, trials = trials, class_trials(trials)
    # a final on two encoders fused stands as its own encoder: no trial searched it
    fused = runs[(runs.role == "final") & runs.p_encoder.astype(str).str.contains("+", regex=False)] if (
        "role" in runs and "p_encoder" in runs) else runs.iloc[:0]  # fmt: skip
    both = (
        pd.concat([f for f in (trials, extra, fused) if f is not None and len(f)])
        if len(trials)
        else trials
    )
    done = both[both.p_encoder.notna()] if "p_encoder" in both else both.iloc[:0]
    if done.empty:
        empty_note(fig, "no finished trial names its encoder")
        return style(fig, 200)
    names = {}
    for e in encoder_order(done.p_encoder.astype(str)):
        part = done[done.p_encoder == e]
        names[e] = f"{e}<br><span style='font-size:11px'>{len(part)} runs</span>"
        fig.add_trace(box(names[e], part.score))
    for s, idea_names in (picks or {}).items():
        part = own_trials(runs, s, idea_names)
        part = (
            part[part.p_encoder.isin(list(names))]
            if "p_encoder" in part
            else part.iloc[:0]
        )
        if len(part):
            fig.add_trace(pick_trace(s, part, part.p_encoder.map(names), part.score))
    band_shape(fig, noise, accuracy=True)
    fig.update_yaxes(title=metric, zeroline=False)
    fit_range(fig, [done.score])
    return style(fig, height, margin={"l": 64, "r": 16, "t": 16, "b": 64})


def fit_range(
    fig: go.Figure, columns: list[pd.Series], best: bool = True, **where
) -> None:
    """A y axis that holds the bulk of `columns`: from a little under their 2nd
    percentile to their best (`best`), or to their 98th percentile, so a handful of
    runs far out does not squash the rest. How many lie outside is said in the
    picture, above it on the right."""
    values = pd.concat(columns).dropna() if columns else pd.Series(dtype=float)
    if len(values) < 10:
        return
    low = float(values.quantile(0.02))
    high = float(values.max() if best else values.quantile(0.98))
    pad = (high - low) * 0.06 or 1.0
    low, high = low - pad, high + pad
    out = int(((values < low) | (values > high)).sum())
    fig.update_yaxes(range=[low, high], **where)
    if out and not where:
        fig.add_annotation(text=f"{out} outside the axis", xref="paper", yref="paper", x=1, y=1,
                           xanchor="right", yanchor="bottom", showarrow=False,
                           font={"family": FONT, "size": 12, "color": MUTED})  # fmt: skip


def head_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """`trials` of one encoder's head, with its depth (a linear head has none), its
    width (only where there is a hidden layer) and its form; fused encoders left out."""
    t = trials.copy()
    t["form"] = [head_form(r) for r in rows(t)] if len(t) else []
    t = t[t.form != "two encoders fused"].copy()
    depth = column(t, "p_n_hidden_layers")
    t["depth"] = depth.where(t.form != "linear", 0.0)
    t["width"] = column(t, "p_hidden_dim").where(t.depth > 0)
    t["dropout_rate"] = column(t, "p_dropout").where(t.depth > 0)
    return t[t.depth.notna()]


def decade_ticks(values: pd.Series) -> tuple[list[float], list[str]]:
    """Tick values and words for a log axis of FLOPs: every power of ten it spans."""
    v = values.dropna()
    v = v[v > 0]
    if v.empty:
        return [], []
    low, high = math.floor(math.log10(v.min())), math.ceil(math.log10(v.max()))
    ticks = [10.0**e for e in range(low, high + 1)]
    return ticks, [flops_text(t) for t in ticks]


def capacity_axes(t: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    """What the capacity picture can put along x (depth, width, FLOPs) and in colour
    (width, depth, FLOPs, dropout): per choice the values of `t` and how its axis or
    colour bar reads them."""
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(t))
    xs = {"depth": t.depth + jitter, "width": t.width, "flops": t.flops}
    depths = sorted({int(v) for v in t.depth.dropna()})
    widths = [w for w in (16, 32, 64, 128, 256, 512, 1024, 2048)
              if not t.width.dropna().empty and t.width.min() / 2 <= w <= t.width.max() * 2]  # fmt: skip
    ft, fw = decade_ticks(t.flops)
    x_axes = {
        "depth": {"type": "linear", "title": "hidden layers", "tickvals": depths, "ticktext": [str(d) for d in depths]},
        "width": {"type": "log", "title": "hidden width", "tickvals": widths,
                  "ticktext": [str(w) for w in widths]},
        "flops": {"type": "log", "title": "FLOPs of training the head", "tickvals": ft, "ticktext": fw},
    }  # fmt: skip
    cs = {
        "width": np.log2(t.width),
        "depth": t.depth,
        "flops": np.log10(t.flops.where(t.flops > 0)),
        "dropout": t.dropout_rate,
    }
    colours: dict[str, dict[str, object]] = {
        "width": {"title": "width", "tickvals": [math.log2(w) for w in widths], "ticktext": [str(w) for w in widths]},
        "depth": {"title": "layers", "tickvals": depths, "ticktext": [str(d) for d in depths]},
        "flops": {"title": "FLOPs", "tickvals": [math.log10(v) for v in ft], "ticktext": fw},
        "dropout": {"title": "dropout", "tickvals": [0, 0.1, 0.2, 0.3, 0.4, 0.5],
                    "ticktext": ["0", "0.1", "0.2", "0.3", "0.4", "0.5"]},
    }  # fmt: skip
    for k, c in colours.items():
        vals = cs[k].dropna()
        low = float(vals.min()) if len(vals) else 0.0
        c["cmin"] = low
        c["cmax"] = float(vals.max()) if len(vals) and vals.max() > low else low + 1
    return xs, x_axes, cs, colours


CAPACITY_X = ("depth", "width", "flops")
CAPACITY_COLOUR = ("width", "depth", "flops", "dropout")


def fig_capacity(
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    picks: Picks | None = None,
    metric: str = METRIC,
) -> go.Figure:
    """1.6: every finished trial's score against the depth of its head, coloured by its
    width, one column per encoder. The page switches what lies along x (depth, width,
    FLOPs) and what the colour says (width, depth, FLOPs, dropout) from the lists this
    figure carries."""
    encoders = main_encoders(class_trials(trials))
    t = (
        head_trials(trials[trials.p_encoder.isin(encoders)])
        if encoders
        else trials.iloc[:0]
    )
    trial = (
        (t.role != "final").to_numpy() if "role" in t else np.ones(len(t), dtype=bool)
    )
    fig = make_subplots(rows=1, cols=max(len(encoders), 1), horizontal_spacing=0.05,
                        subplot_titles=encoders or None)  # fmt: skip
    if t.empty:
        empty_note(fig, "no finished trial with a known head")
        return style(fig, 200)
    xs, x_axes, cs, colours = capacity_axes(t)
    for c, e in enumerate(encoders, start=1):
        cell = (t.p_encoder == e).to_numpy()
        mask = cell & trial
        part = t[mask]
        fig.add_trace(go.Scatter(
            x=listed(xs["depth"][mask]), y=part.score, mode="markers", showlegend=False,
            marker={"size": 7, "color": cs["width"][mask].to_numpy(dtype=float), "coloraxis": "coloraxis", "opacity": 0.8,
                    "line": {"color": PAPER, "width": 0.4}},
            meta={"base": True, "xs": {k: listed(v[mask]) for k, v in xs.items()},
                  "cs": {k: listed(v[mask]) for k, v in cs.items()}},
            text=[plain(f"{r.student} · {r.idea_name or 'handed-out search'} · {int(r.depth)} layers"
                        + (f" × {int(r.width)}" if not math.isnan(number(r.width)) else "")) for r in rows(part)],
            hovertemplate="%{text}<br>%{y:.3f}<extra></extra>",
        ), row=1, col=c)  # fmt: skip
        for s, idea_names in (picks or {}).items():
            mine = own_trials(t[cell], s, idea_names)
            if mine.empty:
                continue
            sub = t.index.isin(mine.index)
            fig.add_trace(pick_trace(s, mine, listed(xs["depth"][sub]), mine.score,
                                     xs={k: listed(v[sub]) for k, v in xs.items()}), row=1, col=c)  # fmt: skip
        band_shape(fig, noise, 1, c, accuracy=True)
        fit_range(fig, [part.score], row=1, col=c)
    first = colours["width"]
    fig.update_layout(
        coloraxis={"colorscale": "Viridis", "cmin": first["cmin"], "cmax": first["cmax"],
                   "colorbar": {"title": {"text": first["title"]}, "tickvals": first["tickvals"],
                                "ticktext": first["ticktext"], "thickness": 12, "len": 0.8}},
        meta={"x": x_axes, "colour": colours},
    )  # fmt: skip
    a = x_axes["depth"]
    fig.update_xaxes(
        type=a["type"],
        tickvals=a["tickvals"],
        ticktext=a["ticktext"],
        title_text=a["title"],
        matches="x",
    )
    fig.update_yaxes(title_text=metric, row=1, col=1)
    fig.update_annotations(font={"family": MONO, "size": 13, "color": MUTED})
    return style(fig, height, margin={"l": 64, "r": 16, "t": 36, "b": 56})


def capacity_switch(fig_id: str) -> str:
    """The buttons that set what the capacity picture puts along x and in colour."""

    def group(kind: str, words: str, keys: Iterable[str], on: str) -> str:
        return f"<span>{words}</span>" + "".join(
            f"<button type='button' data-kind='{kind}' data-key='{k}' aria-pressed='{str(k == on).lower()}'>"
            f"{'FLOPs' if k == 'flops' else k}</button>" for k in keys
        )  # fmt: skip

    return (
        f"<div class='switch axis-switch' data-fig='{fig_id}' role='group' aria-label='What the picture shows'>"
        + group("x", "along x", CAPACITY_X, "depth")
        + "<span class='gap'></span>"
        + group("colour", "colour", CAPACITY_COLOUR, "width")
        + "</div>"
    )


# The size of a head in parameters, for the curves of overfitting.
HEAD_SIZES = (
    (0, 1e5, "under 100k params"),
    (1e5, 4e5, "100k–400k params"),
    (4e5, math.inf, "over 400k params"),
)
# Dropout in three groups, each its own hue from Okabe and Ito.
DROPOUT_GROUPS = (
    (0.0, 0.05, "no dropout", "#0072B2"),
    (0.05, 0.25, "dropout 0.05–0.25", "#009E73"),
    (0.25, 1.01, "dropout 0.25 and more", "#CC79A7"),
)
MIN_CURVES = 5  # curves that reach an epoch before its median is drawn


def median_curve(curves: list[list[float]]) -> list[float]:
    """The median of `curves` after every epoch, as far as `MIN_CURVES` of them reach."""
    out = []
    for e in range(max((len(c) for c in curves), default=0)):
        values = [c[e] for c in curves if len(c) > e]
        if len(values) < MIN_CURVES:
            break
        out.append(float(np.median(values)))
    return out


def size_title(lo: float, hi: float, words: str, rows: int | None) -> str:
    """A head size in parameters, and, with the training rows known, in parameters per
    training image and in FLOPs per epoch (6 × parameters × rows): FLOPs are parameters
    times the data seen, so within one epoch the two order heads alike."""
    if not rows:
        return words

    def per_image(v: float) -> str:
        return f"{v / rows:.0f}"

    def per_epoch(v: float) -> str:
        return flops_text(float(f"{6 * v * rows:.2g}"))

    if lo <= 0:
        image, epoch = f"under {per_image(hi)}", f"under {per_epoch(hi)}"
    elif not math.isfinite(hi):
        image, epoch = f"over {per_image(lo)}", f"over {per_epoch(lo)}"
    else:
        image = f"{per_image(lo)}–{per_image(hi)}"
        epoch = f"{per_epoch(lo).removesuffix(' G')}–{per_epoch(hi)}"
    return f"{words}<br>{image} per training image<br>{epoch} FLOPs per epoch"


def fig_overfitting(
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    picks: Picks | None = None,
    metric: str = METRIC,
) -> go.Figure:
    """1.9: the median train loss (dashed) and test loss (solid) after every epoch, per
    dropout group, one row per encoder and one column per size of the head; a test
    loss that turns up while the train loss keeps falling is the head learning its
    training images by heart."""
    has = (
        trials[trials.losses.map(lambda v: isinstance(v, (list, tuple)))]
        if "losses" in trials
        else trials.iloc[:0]
    )
    encoders = main_encoders(class_trials(has))
    if not encoders:
        fig = go.Figure()
        empty_note(fig, "no encoder has enough trials that logged their losses")
        return style(fig, 200)
    sizes = column(has, "n_params")
    drop = column(has, "p_dropout").fillna(0.0)
    titles = [
        size_title(lo, hi, words, TRAIN_ROWS.get(noise.dataset))
        for lo, hi, words in HEAD_SIZES
    ]
    titles += [""] * (len(HEAD_SIZES) * (len(encoders) - 1))
    fig = make_subplots(rows=len(encoders), cols=len(HEAD_SIZES), shared_xaxes=True, shared_yaxes="rows",
                        horizontal_spacing=0.04, vertical_spacing=0.1, subplot_titles=titles)  # fmt: skip
    shown = set()
    for r_, e in enumerate(encoders, start=1):
        top = 0.0
        for c, (lo, hi, _) in enumerate(HEAD_SIZES, start=1):
            cell = has[(has.p_encoder == e) & (sizes >= lo) & (sizes < hi)]
            for dlo, dhi, words, colour in DROPOUT_GROUPS:
                part = class_trials(
                    cell[(drop[cell.index] >= dlo) & (drop[cell.index] < dhi)]
                )
                test = median_curve([list(v[1]) for v in part.losses])
                train = median_curve([list(v[0]) for v in part.losses])
                if not test:
                    continue
                top = max(top, max(test))
                epochs = list(range(1, len(test) + 1))
                fig.add_scatter(x=epochs, y=test, mode="lines", name=words, legendgroup=words,
                                showlegend=words not in shown, line={"color": colour, "width": 2.4},
                                meta={"base": True}, row=r_, col=c,
                                hovertemplate=f"{words} · {len(part)} trials<br>epoch %{{x}}: test loss %{{y:.2f}}<extra></extra>")  # fmt: skip
                fig.add_scatter(x=list(range(1, len(train) + 1)), y=train, mode="lines", legendgroup=words,
                                showlegend=False, line={"color": colour, "width": 1.4, "dash": "dash"},
                                meta={"base": True}, row=r_, col=c,
                                hovertemplate=f"{words}<br>epoch %{{x}}: train loss %{{y:.2f}}<extra></extra>")  # fmt: skip
                shown.add(words)
            for s, idea_names in (picks or {}).items():
                mine = own_trials(cell, s, idea_names)
                xs: list[float | None] = []
                ys: list[float | None] = []
                for v in mine.losses:
                    xs += [*range(1, len(v[1]) + 1), None]
                    ys += [*v[1], None]
                if xs:
                    fig.add_scatter(x=xs, y=ys, mode="lines", visible=False, showlegend=False,
                                    line={"color": ORANGE, "width": 1.3}, meta={"student": s},
                                    hovertemplate=f"{plain(s)}<br>epoch %{{x}}: test loss %{{y:.2f}}<extra></extra>",
                                    row=r_, col=c)  # fmt: skip
        fig.update_yaxes(range=[0, max(top * 1.15, 0.5)], row=r_)
        fig.update_yaxes(title_text=f"{plain(e)}<br>loss", row=r_, col=1)
    fig.add_scatter(x=[None], y=[None], mode="lines", name="train loss (dashed)",
                    line={"color": MUTED, "width": 1.4, "dash": "dash"}, meta={"base": True})  # fmt: skip
    fig.update_xaxes(title_text="epoch", row=len(encoders))
    fig.update_annotations(font={"family": MONO, "size": 12, "color": MUTED})
    return style(fig, height, margin={"l": 84, "r": 16, "t": 112, "b": 48},
                 legend={"orientation": "h", "y": 1.0, "yanchor": "top", "x": 0, "yref": "container"})  # fmt: skip


# A colour per shape of the head, from Okabe and Ito.
HEAD_COLOURS = {
    "linear": "#000000",
    "hidden layers": "#0072B2",
    "+ skip": "#009E73",
    "+ gate": "#E69F00",
    "+ skip + gate": "#CC79A7",
    "two encoders fused": "#D55E00",
}


def fig_simpler(
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    picks: Picks | None = None,
    metric: str = METRIC,
) -> go.Figure:
    """1.10: every finished trial's score against the FLOPs of training its head,
    coloured by the shape of the head, one column per encoder: what a more complex head
    costs, and whether the score pays for it."""
    encoders = main_encoders(class_trials(trials))
    t = (
        trials[trials.p_encoder.isin(encoders) & trials.flops.notna()].copy()
        if encoders
        else trials.iloc[:0]
    )
    fig = make_subplots(rows=1, cols=max(len(encoders), 1), horizontal_spacing=0.05,
                        subplot_titles=encoders or None)  # fmt: skip
    if t.empty:
        empty_note(fig, "no finished trial with known FLOPs")
        return style(fig, 200)
    t["form"] = [head_form(r) for r in rows(t)]
    shown = set()
    for c, e in enumerate(encoders, start=1):
        part = t[t.p_encoder == e]
        for form, colour in HEAD_COLOURS.items():
            p = class_trials(part[part.form == form])
            if p.empty:
                continue
            fig.add_scatter(
                x=p.flops, y=p.score, mode="markers", name=form, legendgroup=form, showlegend=form not in shown,
                marker={"size": 7, "color": colour, "opacity": 0.75, "line": {"color": PAPER, "width": 0.4}},
                meta={"base": True}, text=[plain(f"{r.student} · {r.idea_name or 'handed-out search'}") for r in rows(p)],
                hovertemplate="%{text}<br>%{y:.3f} at %{x:.2s} FLOPs<extra></extra>", row=1, col=c,
            )  # fmt: skip
            shown.add(form)
        for s, idea_names in (picks or {}).items():
            mine = own_trials(part, s, idea_names)
            if len(mine):
                fig.add_trace(pick_trace(s, mine, mine.flops, mine.score), row=1, col=c)
        band_shape(fig, noise, 1, c, accuracy=True)
        fit_range(fig, [part.score], row=1, col=c)
    ticks, words = decade_ticks(t.flops)
    fig.update_xaxes(
        type="log",
        tickvals=ticks,
        ticktext=words,
        title_text="FLOPs of training the head",
        matches="x",
    )
    fig.update_yaxes(title_text=metric, row=1, col=1)
    fig.update_annotations(font={"family": MONO, "size": 13, "color": MUTED})
    return style(fig, height, margin={"l": 64, "r": 16, "t": 76, "b": 56},
                 legend={"orientation": "h", "y": 1.0, "yanchor": "top", "x": 0, "yref": "container"})  # fmt: skip


MAX_CONTRAST_COLS = 4  # axes of a theme beside each other before a new row starts
MAX_HELD = 8  # axes a search held fixed that its row of the context table names
METRIC_DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot", "solid"]
METRIC_SYMBOLS = ["circle", "diamond", "square", "triangle-up", "cross", "x", "star"]


class Contrast(NamedTuple):
    """One search that varied an axis: who ran it and its idea; per value of the axis
    (`_value`) the median score (`median`), the number of finished trials (`size`), the
    median on every metric read beside the page's and the median parameters (`params`);
    the other axes the search varied; and the value of each axis it held fixed."""

    who: str
    idea: str
    cells: pd.DataFrame
    varied: tuple[str, ...] = ()
    held: Mapping[str, str] = {}


def beside(
    runs: pd.DataFrame, metric: str, family: Iterable[str]
) -> dict[str, pd.Series]:
    """Every run's score on each metric of `family` (`metric_family`): the page's own
    `metric` is `score`, a class is read from `by_class` and the macro mean from
    `macro`."""
    out: dict[str, pd.Series] = {}
    none = pd.Series(np.nan, index=runs.index)
    for m in family:
        if m == metric:
            out[m] = runs.score
        elif "/" in m and "by_class" in runs:
            name = m.split("/", 1)[1]
            out[m] = pd.to_numeric(
                runs.by_class.map(
                    lambda f, name=name: (
                        f["values"].get(name) if isinstance(f, dict) else None
                    )
                ),
                errors="coerce",
            )
        else:
            out[m] = column(runs, "macro") if "/" not in m else none
    return out


def held_text(value: object) -> str:
    """A fixed value as the context table writes it."""
    if isinstance(value, bool | np.bool_):
        return "on" if value else "off"
    if isinstance(value, int | float | np.number):
        return f"{float(value):.3g}"
    return str(value)


def contrasts(
    runs: pd.DataFrame,
    axis: str,
    metric: str = METRIC,
    family: Iterable[str] = (),
) -> tuple[list[Contrast], pd.Series]:
    """Per search that varied `axis` (the handed-out search pooled over the class, or one
    student's study) a `Contrast`: the trials of that search per value of the axis,
    everything else as that search had it. Also every run's value of the axis as the
    pictures name it: a number with many values is read in ranges (`grid_bins`) shared
    by every search."""
    col = f"p_{axis}"
    if col not in runs or "experiment" not in runs:
        return [], pd.Series(dtype=str)
    values = grid_bins(runs[col].dropna())
    done = finished(class_trials(runs))
    done = done[done[col].notna()]
    varied = (
        done.groupby("experiment")[col].transform(lambda v: v.astype(str).nunique()) > 1
    )
    done = done[varied]
    family = [m for m in family if m != metric]
    scores = beside(done, metric, family)
    done = done.assign(
        _value=values.reindex(done.index).values,
        _params=column(done, "n_params"),
        **{f"_m{i}": scores[m] for i, m in enumerate(family)},
    )
    params = [c for c in done.columns if c.startswith("p_") and c != col]
    out = []
    for _, g in done.groupby("experiment", sort=False):
        handed = g.origin.iloc[0] == "notebook"
        who = "handed-out search" if handed else plain(g.student.iloc[0])
        idea = "" if handed else str(g.idea_name.iloc[0] or "")
        by = g.groupby("_value")
        cells = by.score.agg(["median", "size"])
        for i, m in enumerate(family):
            cells[m] = by[f"_m{i}"].median()
        cells["params"] = by["_params"].median()
        cells = cells.reset_index().sort_values(
            "_value", key=lambda v: v.map(lambda x: order_key(x, axis))
        )
        if len(cells) < 2:
            continue
        kinds = {c.removeprefix("p_"): g[c].dropna() for c in params}
        also = tuple(
            a for a, v in kinds.items() if v.astype(str).nunique() > 1 and a != "seed"
        )
        held = {
            a: held_text(v.iloc[0])
            for a, v in kinds.items()
            if len(v) == len(g) and v.astype(str).nunique() == 1
        }
        out.append(Contrast(who, idea, cells, also, held))
    return out, values


def fig_contrasts(
    theme: Theme,
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    picks: Picks | None = None,
    metric: str = METRIC,
    family: Iterable[str] = (),
) -> go.Figure:
    """What the class found on a theme: per axis of the theme that some search varied,
    one line per search (`contrasts`) through the median score of its trials at each
    value, a colour per student and the handed-out search in black. A line compares
    trials of one search, so what differs along it is that axis and what the search
    varied with it; two lines differ in everything their studies fixed otherwise.
    Every metric of `family` beside the page's has the same lines in a dash of its own,
    hidden until the page shows them. `picks` names, per student, the ideas whose trials
    the page can light up."""
    family = [metric, *[m for m in family if m != metric]]
    found = [
        (a, *c) for a in theme.axes if (c := contrasts(trials, a, metric, family))[0]
    ]
    fig = go.Figure()
    if not found:
        empty_note(fig, "no search varied this")
        return style(fig, 200)
    cols = min(MAX_CONTRAST_COLS, len(found))
    n_rows = math.ceil(len(found) / cols)
    fig = make_subplots(rows=n_rows, cols=cols, shared_yaxes=True, horizontal_spacing=0.03,
                        vertical_spacing=0.3 / n_rows if n_rows > 1 else 0.1)  # fmt: skip
    students = sorted({c.who for _, cs, _ in found for c in cs} - {"handed-out search"})
    colour = {
        w: ENCODER_COLOURS[i % len(ENCODER_COLOURS)] for i, w in enumerate(students)
    }
    colour["handed-out search"] = INK
    for who in [w for w in ("handed-out search", *students) if w in colour]:
        if any(c.who == who for _, cs, _ in found for c in cs):
            # the key: one entry per search, whatever metrics are drawn
            fig.add_scatter(x=[None], y=[None], mode="lines+markers", name=who,
                            line={"color": colour[who], "width": 3 if who == "handed-out search" else 2},
                            marker={"size": 8, "color": colour[who]}, hoverinfo="skip")  # fmt: skip
    medians = []
    for k, (axis, searches, values) in enumerate(found):
        at = {"row": k // cols + 1, "col": k % cols + 1}
        order = sorted(
            {v for c in searches for v in c.cells._value},
            key=lambda v, a=axis: order_key(v, a),
        )
        for c in searches:
            medians.append(c.cells["median"])
            for i, m in enumerate(family):
                y = c.cells["median"] if m == metric else c.cells[m]
                if not y.notna().any():
                    continue
                fig.add_scatter(
                    x=c.cells._value, y=y, mode="lines+markers", name=c.who,
                    showlegend=False, visible=m == metric, meta={"base": True, "metric": m},
                    line={"color": colour[c.who], "dash": METRIC_DASHES[i % len(METRIC_DASHES)],
                          "width": 3 if c.who == "handed-out search" else 2},
                    marker={"size": 8, "color": colour[c.who],
                            "symbol": METRIC_SYMBOLS[i % len(METRIC_SYMBOLS)]},
                    customdata=c.cells["size"],
                    text=[plain(f"{c.who} · {c.idea}" if c.idea else c.who)] * len(c.cells),
                    hovertemplate=f"%{{text}}<br>{axis} %{{x}}: median {m} %{{y:.3f}} of %{{customdata}} trials<extra></extra>",
                    **at,
                )  # fmt: skip
        for s_, idea_names in (picks or {}).items():
            mine = own_trials(trials, s_, idea_names)
            mine = mine[mine.index.isin(values.index[values.isin(order)])]
            if len(mine):
                fig.add_trace(
                    pick_trace(s_, mine, values[mine.index], mine.score, metric=metric),
                    **at,
                )
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=order,
                         title_text=axis, title_font={"family": MONO, "size": 14}, **at)  # fmt: skip
        band_shape(fig, noise, at["row"], at["col"], accuracy=True)
    every = pd.concat(medians)
    low, high = float(every.min()), float(every.max())
    pad = (high - low) * 0.12 or 0.01
    fig.update_yaxes(range=[low - pad, high + pad])
    for r in range(1, n_rows + 1):
        fig.update_yaxes(title_text=metric, row=r, col=1)
    fig.update_layout(meta={"metric": metric, "family": family})
    style(fig, max(height, 380 * n_rows), margin={"l": 64, "r": 16, "t": 36, "b": 60})
    fig.update_layout(legend={"itemclick": False, "itemdoubleclick": False})
    return fig


def number_text(v: object, digits: int = 3) -> str:
    """A score in a table: `.599`, a dash when there is none."""
    x = number(v)
    return "–" if math.isnan(x) else f"{x:.{digits}f}".removeprefix("0")


def count_text(v: object) -> str:
    """A count of parameters in a table: `5.9k`."""
    x = number(v)
    return "–" if math.isnan(x) else flops_text(float(f"{x:.2g}")).replace(" ", "")


def contrast_table(
    theme: Theme,
    trials: pd.DataFrame,
    metric: str = METRIC,
    family: Iterable[str] = (),
) -> str:
    """Under a theme's lines, what each of them stands on: per axis and per search that
    varied it, the median of its trials at each value on every metric of `family`, with
    the parameters there, the other axes that search varied in the same trials, and the
    axes it held fixed. Two searches that disagree on an axis differ in these."""
    family = [metric, *[m for m in family if m != metric]]
    done = finished(class_trials(trials))
    searched = varied_axes(done, most=99)
    # the axes some search varied first, then those that only differ between searches
    frame = searched + sorted(
        c.removeprefix("p_")
        for c in done.columns
        if c.startswith("p_")
        and c.removeprefix("p_") not in searched
        and done[c].nunique() + int(done[c].isna().any()) > 1
    )
    blocks = []
    for axis in theme.axes:
        searches, _ = contrasts(trials, axis, metric, family)
        if not searches:
            continue
        rows_ = []
        for c in searches:
            name = (
                f"<a href='#{esc(c.idea)}'>{esc(c.who)} · <span class='idea-name'>{esc(c.idea)}</span></a>"
                if c.idea
                else esc(c.who)
            )
            held = [a for a in frame if a in c.held][:MAX_HELD]
            fixed = " · ".join(f"{esc(a)} {esc(c.held[a])}" for a in held)
            also = ", ".join(esc(a) for a in c.varied)
            rows_.append(
                f"<tr class='search'><th colspan='{len(family) + 3}'>{name}"
                f"<span class='ctx'>{'varied with it: ' + also if also else 'varied nothing else'}"
                f"{' · held: ' + fixed if fixed else ''}</span></th></tr>"
            )
            for cell in rows(c.cells):
                scores = "".join(
                    f"<td>{number_text(cell.median if m == metric else getattr(cell, m, None))}</td>"
                    for m in family
                )
                rows_.append(
                    f"<tr><th scope='row'>{esc(axis)} {esc(cell._value)}</th><td>{int(cell.size)}</td>"
                    f"{scores}<td>{count_text(cell.params)}</td></tr>"
                )
        head = "".join(
            f"<th scope='col'>{esc(m.replace('/', ' '))}</th>" for m in family
        )
        blocks.append(
            f"<table class='ctx-table'><thead><tr><th scope='col'>{esc(axis)}</th><th scope='col'>trials</th>"
            f"{head}<th scope='col'>params</th></tr></thead><tbody>{''.join(rows_)}</tbody></table>"
        )
    if not blocks:
        return ""
    return (
        "<details class='ctx-wrap' open><summary>What each line stands on: the median of a "
        "search’s trials at each value, what it varied in the same trials and what it "
        f"held fixed</summary>{''.join(blocks)}</details>"
    )


THEME_FIGURES = {
    "capacity": fig_capacity,
    "overfitting": fig_overfitting,
    "simpler": fig_simpler,
}


def theme_figure(
    theme: Theme,
    trials: pd.DataFrame,
    noise: Noise,
    height: int,
    df: pd.DataFrame,
    picks: Picks | None = None,
    metric: str = METRIC,
    family: Iterable[str] = (),
) -> go.Figure:
    """The class's evidence on a theme: its own picture, or, for a theme without one,
    the score against each of its axes (`fig_contrasts`, on every metric of `family`).
    `picks` names, per student, the ideas whose trials the page can light up."""
    if theme.key == "encoder":
        return fig_encoder(trials, noise, height, encoder_runs(df), picks, metric)
    if theme.key in THEME_FIGURES:
        return THEME_FIGURES[theme.key](trials, noise, height, picks, metric)
    return fig_contrasts(theme, trials, noise, height, picks, metric, family)


def has_own_picture(theme: Theme) -> bool:
    """Whether a theme has a picture of its own, and not the lines of `fig_contrasts`."""
    return theme.key == "encoder" or theme.key in THEME_FIGURES


def metric_switch(fig_id: str, metric: str, family: list[str]) -> str:
    """The metrics a theme's lines are drawn on, each a button in the dash of its lines
    (`METRIC_DASHES`), and a button that holds the score axis where it stands."""
    drawn = [metric, *[m for m in family if m != metric]]
    buttons = "".join(
        f"<button type='button' data-metric='{esc(m)}' aria-pressed='{str(m == metric).lower()}'>"
        f"<i class='dash d{i % len(METRIC_DASHES)}'></i>{esc(m.replace('/', ' '))}</button>"
        for i, m in enumerate(drawn)
    )
    return (
        f"<div class='switch metric-pick' data-fig='{esc(fig_id)}' role='group' aria-label='The metrics drawn'>"
        f"<span>draw</span>{buttons}<span class='gap'></span>"
        "<button type='button' class='fix-y' aria-pressed='false'>hold the score axis</button></div>"
    )


def tag_chips(tags: Iterable[str]) -> str:
    """An idea's tags as chips."""
    return "".join(f"<span class='chip'>{esc(t)}</span>" for t in tags)


def theme_students(items: list[SimpleNamespace], tags: Mapping[str, list[str]]) -> str:
    """The students with an idea under a theme, in the order their first one ran: a
    button that lights up their runs in the picture, and each idea as its name, its
    tags and its final score, a link that opens it."""
    order: dict[str, list[SimpleNamespace]] = {}
    for r in items:
        order.setdefault(lane_of(r), []).append(r)
    out = []
    for s, mine in order.items():
        ideas_ = "".join(
            f"<li><a href='#{esc(r.name)}' title='{esc(r.idea)}'><span class='idea-name'>{esc(r.name)}</span>"
            f"<span class='chips'>{tag_chips(tags.get(r.name, []))}</span>"
            f"<span class='num'>{'' if math.isnan(number(r.final)) else f'{r.final:.3f}'}</span></a></li>"
            for r in mine
        )  # fmt: skip
        who = (f"<button type='button' class='pick' data-student='{esc(s)}' aria-pressed='false'>"
               f"<b>{esc(s)}</b><span>{plural(len(mine), 'idea')}</span></button>")  # fmt: skip
        out.append(f"<div class='tstudent'>{who}<ul>{ideas_}</ul></div>")
    return "".join(out)


def themes_view(
    df: pd.DataFrame,
    ids: pd.DataFrame,
    noise: Noise | None,
    trials: pd.DataFrame,
    lesson: int,
    tags: Mapping[str, list[str]],
    metric: str = METRIC,
    family: Iterable[str] = (),
) -> str:
    """Per learning goal: the class's evidence as one picture, beside the students who
    investigated it, whose own trials the picture lights up. A rail lists the goals. A
    goal drawn as lines per search (`fig_contrasts`) has them on every metric of
    `family`, picked with `metric_switch`, and under them what each line stands on
    (`contrast_table`)."""
    family = list(family)
    themes = themes_of(lesson, ids)
    grouped = ideas_by_theme(df, ids, themes)
    shown = [t for t in themes if noise is not None] + (
        [OTHER] if grouped[OTHER.key] else []
    )
    if not shown:
        return missing("No idea of a student submitted yet." if ids[ids.author != COURSE].empty
                       else "Too few runs of the handed-out baseline to read the evidence against.")  # fmt: skip
    finals = finished(df[df.role == "final"])
    done = with_cost(pd.concat([finished(trials), finals], ignore_index=True))
    rail, panels = [], []
    for i, t in enumerate(shown):
        mine = grouped[t.key]
        picks: dict[str, list[str]] = {}
        for r in mine:
            picks.setdefault(lane_of(r), []).append(r.name)
        fig_id = f"theme-fig-{t.key}"
        picture, lit, table = "", None, ""
        if t.key != OTHER.key and noise is not None:
            lines_ = not has_own_picture(t)
            fig = theme_figure(t, done, noise, 600, df, picks, metric, family)
            lit = {
                tr.meta["student"]
                for tr in fig.data
                if isinstance(tr.meta, dict) and "student" in tr.meta
            }
            picture = (capacity_switch(fig_id) if t.key == "capacity" else "") + figure(fig, div_id=fig_id)  # fmt: skip
            if lines_ and len(fig.data):
                table = contrast_table(t, done, metric, family)
                if len(family) > 1:
                    picture = metric_switch(fig_id, metric, family) + picture
            # a student the picture holds no run of is left off its list
            mine = [r for r in mine if lane_of(r) in lit]
        rail.append(
            f"<button type='button' class='theme-tab' data-theme='{t.key}' aria-selected='{str(i == 0).lower()}'>"
            f"<span class='goal num'>{esc(t.goal)}</span><span class='ttl'>{esc(t.title)}</span>"
            f"<span class='cnt'>{plural(len(mine), 'idea')}</span></button>"
        )
        people_ = theme_students(mine, tags) or missing(
            "No idea of a student investigated this."
        )
        panels.append(
            f"<div class='theme-panel' data-theme='{t.key}'{'' if i == 0 else ' hidden'}>"
            f"<div class='theme-evidence{' scroll' if table else ''}'>{picture}{table}</div>"
            f"<div class='theme-ideas'>{people_}</div></div>"
        )
    return (
        f"<div class='themes'><nav class='theme-rail' aria-label='Learning goals'>{''.join(rail)}</nav>"
        f"{''.join(panels)}</div>"
    )


def lane_of(r: SimpleNamespace) -> str:
    """The student whose lane an idea stands in: the one whose study stands for it."""
    return (
        r.student
        if isinstance(r.student, str)
        else (r.students[0] if r.students else r.author)
    )


def found_line(
    r: SimpleNamespace,
    noise: Noise | None,
    by: Mapping[str, SimpleNamespace],
    eds: pd.DataFrame,
    brief: bool = False,
) -> list[tuple[str, str]]:
    """What an idea found, as lines of (class, html): its final with its seeds, then its
    final against the final of each idea of a student it builds on, with the spread of
    that difference, then its score against the handed-out baseline with the spread of
    its reruns. For an idea that builds on a student's idea the baseline line is
    context, grey, and `brief` (a card) leaves it out."""
    if math.isnan(number(r.final)):
        return [("none", "no final submitted yet")]
    seeds = ""
    if not math.isnan(number(r.final_std)) and number(r.final_n) > 1:
        seeds = f" <span class='pm'>± {100 * r.final_std:.1f} pt · {int(r.final_n)} seeds</span>"
    out = [("final", f"<b class='num'>{r.final:.3f}</b>{seeds}")]
    on_parent = False
    for e in rows(eds[eds.child == r.name]):
        if e.parent_author == COURSE:
            continue
        on_parent = True
        parent = by.get(e.parent)
        who = esc(e.parent) if parent is None or parent.author == r.author else (
            f"{esc(lane_of(parent))}’s {esc(e.parent)}")  # fmt: skip
        if e.number:
            out.append(
                (
                    "diff",
                    f"<span class='num'>{signed(e.diff_pt)}{pm(e.spread_pt)} pt</span> on {who}",
                )
            )
        else:
            out.append(("none", f"on {who}: {esc(e.why)}"))
    if noise is not None and noise.dataset == r.dataset and not (brief and on_parent):
        gain = 100 * (r.final - noise.center)
        text = f"<span class='num'>{signed(gain)}{pm(100 * noise.spread)} pt</span>"
        out.append(
            ("base" if on_parent else "diff", f"{text} on the handed-out baseline")
        )
    return out


def pm(spread_pt: float) -> str:
    """` ± spread` in points, nothing when there is no spread."""
    return "" if math.isnan(number(spread_pt)) else f" ± {spread_pt:.1f}"


def card_found(r: SimpleNamespace, noise: Noise | None, eds: pd.DataFrame) -> str:
    """An idea's result on one line: its final, then how far it lies from the final of
    each student's idea it builds on, or, building on the handed-out idea alone, from
    the handed-out baseline, each with its spread."""
    if math.isnan(number(r.final)):
        return "<span class='none'>no final yet</span>"
    out = [f"<b class='num'>{r.final:.3f}</b>"]
    on_parent = False
    for e in rows(eds[eds.child == r.name]):
        if e.parent_author == COURSE:
            continue
        on_parent = True
        if e.number:
            out.append(f"<span class='d' title='on {esc(e.parent)}'>"
                       f"<span class='num'>{signed(e.diff_pt)}{pm(e.spread_pt)}</span> pt on its parent</span>")  # fmt: skip
    if not on_parent and noise is not None and noise.dataset == r.dataset:
        gain = 100 * (r.final - noise.center)
        out.append(
            f"<span class='d'><span class='num'>{signed(gain)}{pm(100 * noise.spread)}</span> pt on the baseline</span>"
        )
    return " ".join(out)


def card(
    r: SimpleNamespace,
    noise: Noise | None,
    by: Mapping[str, SimpleNamespace],
    eds: pd.DataFrame,
    elsewhere: Mapping[str, int],
    metric: str,
    tags: Mapping[str, list[str]],
    colour: str = "",
    place: str = "",
) -> str:
    """One idea as a card: its name and time, what it investigated as tags, and what
    it found; the question is the card's title, and in full in the drawer. With a
    `colour`, the card stands among other students' ideas (`lineage`): it names its
    student in that colour, sits at `place` in the grid, and its id says it is the
    tree's card."""
    when = moment(r.start)
    who = (f"<span class='idea-who'><i style='background:{colour}'></i>{esc(lane_of(r))}</span>"
           if colour else "")  # fmt: skip
    key = "node" if colour else "card"
    notes = []
    for p in r.parents:
        parent = by.get(p)
        if parent is None:
            lesson = elsewhere.get(p)
            notes.append(f"<span class='tag'>on {esc(p)}"
                         f"{f' (lesson {lesson})' if lesson is not None else ', not submitted'}</span>")  # fmt: skip
        elif parent.author != COURSE and lane_of(parent) != lane_of(r):
            notes.append(
                f"<span class='tag cross'>on {esc(lane_of(parent))}’s idea</span>"
            )
    if isinstance(r.objective, str) and r.objective != metric:
        notes.append(f"<span class='tag'>searched on {esc(r.objective)}</span>")
    return (
        f"<a class='idea' href='#{esc(r.name)}' id='{key}-{esc(r.name)}' data-student='{esc(lane_of(r))}' "
        f"data-name='{esc(r.name)}' "
        f"data-parents='{esc(json.dumps([p for p in r.parents if p in by and by[p].author != COURSE]))}' "
        f"title='{esc(r.idea)}'"
        + (f" style='{place};--who:{colour}'" if colour else "")
        + f">{who}<span class='idea-head'><span class='idea-name'>{esc(r.name)}</span>"
        f"<span class='idea-time'>{when.strftime('%a %H:%M') if when is not None else ''}</span></span>"
        f"<span class='chips'>{tag_chips(tags.get(r.name, []))}{''.join(notes)}</span>"
        f"<span class='res'>{card_found(r, noise, eds)}</span>"
        f"{classes_line(getattr(r, 'final_classes', None))}</a>"
    )


def lanes(
    ids: pd.DataFrame,
    eds: pd.DataFrame,
    noise: Noise | None,
    elsewhere: Mapping[str, int],
    metric: str = METRIC,
    tags: Mapping[str, list[str]] | None = None,
) -> str:
    """The ideas of the class: one lane per student, in the order their first idea ran,
    and in a lane the student's ideas in the order they ran, each card naming its day.
    The links between cards are drawn by the page's script from `data-parents`. Above
    the lanes stands the name of the handed-out idea, which a student's first idea
    builds on by that name."""
    handed = "".join(
        f"<p class='handed-out'>The handed-out idea is <b>{esc(r.name)}</b>: an idea "
        "that builds on it names it.</p>"
        for r in rows(ids[ids.author == COURSE])
    )
    own = ids[ids.author != COURSE]
    if own.empty:
        return handed + missing("No submitted run carries an idea of a student yet.")
    by = {r.name: r for r in rows(ids)}

    def start(r: SimpleNamespace) -> float:
        return number(r.start) if not math.isnan(number(r.start)) else math.inf

    first: dict[str, float] = {}
    for r in rows(own):
        first[lane_of(r)] = min(first.get(lane_of(r), math.inf), start(r))
    body = []
    for lane in sorted(first, key=lambda s: (first[s], s)):
        mine = sorted((r for r in rows(own) if lane_of(r) == lane), key=start)
        cards = "".join(
            card(r, noise, by, eds, elsewhere, metric, tags or {}) for r in mine
        )
        body.append(
            f"<div class='lane-label'><b>{esc(lane)}</b><span>{plural(len(mine), 'idea')}</span></div>"
            f"<div class='cell'>{cards}</div>"
        )
    return handed + (
        "<div class='lanes-wrap'><div class='lanes'>"
        f"<svg class='links' aria-hidden='true'></svg>{''.join(body)}</div></div>"
    )


def tree_places(own: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Where every idea of a student stands in the tree of ideas, as (row, column) from
    1: an idea stands one column right of the idea it builds on (of the deepest, when it
    builds on more than one), on that idea's row when it is the first to build on it
    (the same student's next idea before a classmate's), else on a row of its own under
    it. So a line of ideas that each build on the last
    reads left to right, whoever ran them, and ideas that start from the handed-out idea
    alone begin in the first column, in the order they ran."""
    by = {r.name: r for r in rows(own)}
    depth = idea_depths(own)

    def start(name: str) -> float:
        at = number(by[name].start)
        return at if not math.isnan(at) else math.inf

    main: dict[str, str | None] = {}
    for name, r in by.items():
        known = [p for p in r.parents if p in by and p != name]
        main[name] = max(known, key=lambda p: (depth[p], -start(p))) if known else None
    kids: dict[str | None, list[str]] = {}
    for name in sorted(by, key=start):
        kids.setdefault(main[name], []).append(name)
    for parent, mine in kids.items():
        if parent is not None:  # a student's own next idea stays on the row
            mine.sort(key=lambda n: lane_of(by[n]) != lane_of(by[parent]))
    place: dict[str, tuple[int, int]] = {}
    row = 0

    def put(name: str, col: int) -> None:
        nonlocal row
        if name in place:
            return
        place[name] = (0, col)  # holds its place while its children are put
        mine = kids.get(name, [])
        if not mine:
            row += 1
            place[name] = (row, col)
            return
        for child in mine:
            put(child, col + 1)
        place[name] = (place[mine[0]][0], col)

    for root in kids.get(None, []):
        put(root, 1)
    for name in by:  # an idea in a ring of ideas that name each other
        put(name, 1)
    return place


def lineage(
    ids: pd.DataFrame,
    eds: pd.DataFrame,
    noise: Noise | None,
    elsewhere: Mapping[str, int],
    metric: str = METRIC,
    tags: Mapping[str, list[str]] | None = None,
) -> str:
    """The ideas of the class as a tree: an idea stands right of the idea it builds on
    (`tree_places`), each card in its student's colour. The links between cards are
    drawn by the page's script from `data-parents`. Above the tree stands a key of the
    students."""
    own = ids[ids.author != COURSE]
    if own.empty:
        return missing("No submitted run carries an idea of a student yet.")
    by = {r.name: r for r in rows(ids)}
    place = tree_places(own)
    students = sorted({lane_of(r) for r in rows(own)})
    colour = {
        s: ENCODER_COLOURS[i % len(ENCODER_COLOURS)] for i, s in enumerate(students)
    }
    cards = "".join(
        card(r, noise, by, eds, elsewhere, metric, tags or {}, colour[lane_of(r)],
             f"grid-row:{place[r.name][0]};grid-column:{place[r.name][1]}")
        for r in sorted(rows(own), key=lambda r: place[r.name])
    )  # fmt: skip
    key = "".join(
        f"<li><button type='button' class='who' data-student='{esc(s)}' aria-pressed='false'>"
        f"<i style='background:{colour[s]}'></i>{esc(s)}</button></li>"
        for s in students
    )
    return (
        f"<ul class='key who-key'>{key}</ul>"
        "<div class='tree-wrap'><div class='tree'>"
        f"<svg class='links' aria-hidden='true'></svg>{cards}"
        "<svg class='links over' aria-hidden='true'></svg></div></div>"
    )


def built_view(
    ids: pd.DataFrame,
    eds: pd.DataFrame,
    noise: Noise | None,
    elsewhere: Mapping[str, int],
    metric: str = METRIC,
    tags: Mapping[str, list[str]] | None = None,
) -> str:
    """Who built on whom, arranged by idea (`lineage`) or by student (`lanes`), with a
    switch between the two."""
    handed = "".join(
        f"<p class='handed-out'>The handed-out idea is <b>{esc(r.name)}</b>: an idea "
        "in the first column builds on it alone.</p>"
        for r in rows(ids[ids.author == COURSE])
    )
    if ids[ids.author != COURSE].empty:
        return lanes(ids, eds, noise, elsewhere, metric, tags)
    return (
        "<div class='switch arrange' role='group' aria-label='Arrange the ideas'><span>arrange by</span>"
        "<button type='button' data-arrange='idea' aria-pressed='true'>idea</button>"
        "<button type='button' data-arrange='student' aria-pressed='false'>student</button></div>"
        f"<div class='arranged' data-arrange='idea'>{handed}{lineage(ids, eds, noise, elsewhere, metric, tags)}</div>"
        f"<div class='arranged' data-arrange='student' hidden>{lanes(ids, eds, noise, elsewhere, metric, tags)}</div>"
    )


def ideas_list(
    ids: pd.DataFrame, eds: pd.DataFrame, noise: Noise | None, metric: str = METRIC
) -> str:
    """Every student's idea in their own words: what they asked, what they expected,
    and what they found, lane by lane."""
    own = ids[ids.author != COURSE]
    if own.empty:
        return ""
    by = {r.name: r for r in rows(ids)}
    first: dict[str, float] = {}
    for r in rows(own):
        first[lane_of(r)] = min(first.get(lane_of(r), math.inf), number(r.start))
    items = sorted(
        rows(own), key=lambda r: (first[lane_of(r)], lane_of(r), number(r.start))
    )
    out = []
    for r in items:
        when = moment(r.start)
        found = "".join(
            f"<li class='{k}'>{v}</li>" for k, v in found_line(r, noise, by, eds)
        )
        out.append(
            f"<article class='said' id='said-{esc(r.name)}'><header><a href='#{esc(r.name)}'>{esc(r.name)}</a>"
            f"<span>{esc(lane_of(r))}{f' · {when:%a} {when.day} {when:%b}' if when is not None else ''}</span></header>"
            f"<dl><dt>Asked</dt><dd>{esc(r.idea) or '<i>not written</i>'}</dd>"
            f"<dt>Expected</dt><dd>{esc(r.expects) or '<i>not said</i>'}</dd>"
            f"<dt>Found</dt><dd><ul class='found'>{found}</ul></dd></dl></article>"
        )
    return f"<div class='said-list'>{''.join(out)}</div>"


def effort_table(df: pd.DataFrame, ids: pd.DataFrame) -> str:
    """Per student: ideas, finished trials, trials the pruner stopped, runs of the
    handed-out notebook, and minutes of training on their own machine."""
    rows_ = []
    own = ids[ids.author != COURSE]
    lanes_ = Counter(lane_of(r) for r in rows(own))
    for student, g in df.groupby("student"):
        trials = g[g.role == "trial"]
        rows_.append((
            str(student), lanes_.get(student, 0),
            int(((trials.status == "COMPLETE") & (trials.origin == "study")).sum()),
            int(((trials.status == "PRUNED") & (trials.origin == "study")).sum()),
            int((g.origin == "notebook").sum()),
            float(g.train_seconds.fillna(0).sum()) / 60,
        ))  # fmt: skip
    rows_.sort(key=lambda x: (is_teacher(x[0]), -x[1], -x[2], x[0]))
    body = "".join(
        f"<tr{' class=teacher' if is_teacher(s) else ''}><th scope='row'>{esc(s)}"
        f"{', for reference' if is_teacher(s) else ''}</th>"
        f"<td>{i}</td><td>{f}</td><td>{p}</td><td>{n}</td><td>{m:.0f}</td></tr>"
        for s, i, f, p, n, m in rows_
    )
    return (
        "<div class='table-wrap'><table class='effort'><thead><tr><th scope='col'>student</th>"
        "<th scope='col'>ideas</th><th scope='col'>trials finished</th>"
        "<th scope='col'>stopped early by the pruner</th><th scope='col'>runs of the handed-out notebook</th>"
        f"<th scope='col'>minutes of training</th></tr></thead><tbody>{body}</tbody></table></div>"
    )


# ---- a model's architecture, read from its design ---------------------------------------


class Stage(NamedTuple):
    """One stage of a design, in the model one config builds."""

    name: str
    on: (
        bool | None
    )  # None where the config does not settle the condition it stands under
    shape: str  # what the stage gives, as its signature states it
    when: str  # the condition it stands under, in the design's words; empty for none


class Loop(NamedTuple):
    """The stages a design runs more than once."""

    times: str  # how often, or what it runs over where the config does not say
    over: str  # the field of the config that sets how often
    body: list[Stage | Loop]


UNKNOWN = object()  # an expression of a design whose value the config does not give
COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}  # fmt: skip
SHAPE_NAME = re.compile(r"\{(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\}")


def config_value(value: object) -> object:
    """A param of a run as its design's config holds it: a switch as a bool, a whole
    number as an int."""
    if isinstance(value, (bool, np.bool_)) or value in ("True", "False"):
        return str(value) == "True"
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def config_field(node: ast.AST) -> str | None:
    """The field of the config an expression reads (`self.config.depth`, `config.depth`)."""
    if not isinstance(node, ast.Attribute):
        return None
    of = node.value
    named = isinstance(of, ast.Name) and of.id == "config"
    kept = isinstance(of, ast.Attribute) and of.attr == "config"
    return node.attr if named or kept else None


def read(node: ast.AST, config: Mapping[str, object]) -> object:
    """The value of an expression of a design under `config`: a constant, a field of the
    config, and `not`, `and`, `or` and one comparison of those. `UNKNOWN` for anything
    else."""
    if isinstance(node, ast.Constant):
        return node.value
    if (name := config_field(node)) is not None:
        return config.get(name, UNKNOWN)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = read(node.operand, config)
        return UNKNOWN if value is UNKNOWN else not value
    if isinstance(node, ast.BoolOp):
        values = [read(v, config) for v in node.values]
        settles = (lambda v: not v) if isinstance(node.op, ast.And) else bool
        if any(v is not UNKNOWN and settles(v) for v in values):
            return isinstance(node.op, ast.Or)
        return UNKNOWN if any(v is UNKNOWN for v in values) else isinstance(node.op, ast.And)  # fmt: skip
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [read(v, config) for v in node.elts]
        return UNKNOWN if any(v is UNKNOWN for v in values) else tuple(values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = read(node.left, config), read(node.comparators[0], config)
        if a is UNKNOWN or b is UNKNOWN:
            return UNKNOWN
        try:
            return COMPARE[type(node.ops[0])](a, b)
        except (KeyError, TypeError):
            return UNKNOWN
    return UNKNOWN


def design_words(node: ast.AST) -> str:
    """An expression of a design as the page says it: without `self` and `config`."""
    return ast.unparse(node).replace("self.config.", "").replace("self.", "")


def methods_of(cls: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    return {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}


def design_parts(
    script: str,
) -> tuple[ast.ClassDef, dict[str, object], dict[str, object]] | None:
    """The model of a design script, the defaults of its config, and the constants of
    the module. The model and the config are the two classes `Design(...)` names; in a
    script without that line, the class with a `forward` and the most methods, and the
    class `Config`. None for a script that does not parse or has no model."""
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return None
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    named = next(
        (
            [a.id for a in n.args if isinstance(a, ast.Name)]
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "Design"
        ),
        [],
    )  # fmt: skip
    with_forward = [c for c in classes.values() if "forward" in methods_of(c)]
    model = classes.get(named[0]) if named else None
    model = model or max(with_forward, key=lambda c: len(methods_of(c)), default=None)
    if model is None:
        return None

    def literals(body: list[ast.stmt]) -> dict[str, object]:
        out = {}
        for node in body:
            if isinstance(node, ast.AnnAssign):
                target, value = node.target, node.value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            else:
                continue
            if isinstance(target, ast.Name) and value is not None:
                try:
                    out[target.id] = ast.literal_eval(value)
                except ValueError:
                    continue
        return out

    config = classes.get(named[1] if len(named) > 1 else "Config")
    return model, literals(config.body) if config else {}, literals(tree.body)


def model_widths(
    model: ast.ClassDef, config: Mapping[str, object], consts: Mapping[str, object]
) -> dict[str, object]:
    """What a model keeps under a name of its own (`self.width = config.width`,
    `self.steps = STEPS`): the names its signatures state their shapes in."""
    init = methods_of(model).get("__init__")
    out = {}
    for node in ast.walk(init) if init else []:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        if not (
            isinstance(target, ast.Attribute) and design_words(target.value) == "self"
        ):
            continue  # fmt: skip
        value = (
            consts.get(node.value.id, UNKNOWN)
            if isinstance(node.value, ast.Name)
            else read(node.value, config)
        )
        if isinstance(value, (int, float, str)):
            out[target.attr] = value
    return out


def stage_shape(stage: ast.FunctionDef, widths: Mapping[str, object]) -> str:
    """What a stage gives, from the shape its signature states, in the widths of this
    model: `(batch, 187, 32)`. Empty for a stage that states none."""
    said = [
        n.value
        for n in ast.walk(stage.returns) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ] if stage.returns is not None else []  # fmt: skip
    if not said:
        return ""
    dims = SHAPE_NAME.sub(lambda m: str(widths.get(m.group(1), m.group(1))), said[-1])
    return f"({', '.join(dims.replace('self.', '').split())})"


def design_flow(script: str, params: Mapping[str, object]) -> list[Stage | Loop]:
    """The stages of a design in the order its `forward` calls them, for the model that
    `params` builds: a stage under a condition of the config (`if self.config.skip:`) is
    on or off by it, and a loop (`for i in range(self.config.depth)`) says how often its
    stages run. A param the run does not log has the default of the design's config.
    Empty for a script that is not a model of stages."""
    parts = design_parts(script)
    if parts is None:
        return []
    model, defaults, consts = parts
    config = {**defaults, **{k: config_value(v) for k, v in params.items()}}
    stages = {k: f for k, f in methods_of(model).items() if k not in ("__init__", "forward")}  # fmt: skip
    forward = methods_of(model).get("forward")
    if forward is None or not stages:
        return []
    widths = model_widths(model, config, consts)
    Under = list[
        tuple[ast.AST, bool]
    ]  # the conditions a stage stands under, each as wanted

    def stage(name: str, under: Under) -> Stage:
        on: bool | None = True
        for test, wanted in under:
            value = read(test, config)
            if value is UNKNOWN:
                on = None if on else on
            elif bool(value) != wanted:
                on = False
        when = " and ".join(
            design_words(t) if w else f"not ({design_words(t)})" for t, w in under
        )
        return Stage(name, on, stage_shape(stages[name], widths), when)

    def called(node: ast.AST, under: Under) -> list[Stage | Loop]:
        if isinstance(node, ast.IfExp):
            return [
                *called(node.test, under),
                *called(node.body, [*under, (node.test, True)]),
                *called(node.orelse, [*under, (node.test, False)]),
            ]
        out = [s for child in ast.iter_child_nodes(node) for s in called(child, under)]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and design_words(node.func.value) == "self"
            and node.func.attr in stages
        ):
            out.append(stage(node.func.attr, under))
        return out

    def loop(stmt: ast.For | ast.While, body: list[Stage | Loop]) -> Loop:
        over = stmt.iter if isinstance(stmt, ast.For) else stmt.test
        if (
            isinstance(over, ast.Call)
            and design_words(over.func) == "range"
            and len(over.args) == 1
            and isinstance(n := read(over.args[0], config), int)
        ):
            return Loop(str(n), config_field(over.args[0]) or "", body)
        return Loop(design_words(over), "", body)

    def walk(body: list[ast.stmt], under: Under) -> list[Stage | Loop]:
        out: list[Stage | Loop] = []
        for stmt in body:
            if isinstance(stmt, ast.If):
                out += called(stmt.test, under)
                out += walk(stmt.body, [*under, (stmt.test, True)])
                out += walk(stmt.orelse, [*under, (stmt.test, False)])
            elif isinstance(stmt, (ast.For, ast.While)):
                if inner := walk(stmt.body, under):
                    out.append(loop(stmt, inner))
            elif isinstance(stmt, (ast.With, ast.Try)):
                out += walk(stmt.body, under)
            elif not isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                out += called(stmt, under)
        return out

    return walk(forward.body, [])


def flow_html(flow: list[Stage | Loop]) -> str:
    """A design's flow (`design_flow`) as a row of stages with what each gives: a stage
    under a condition lit when this model has it, struck when it leaves it out; a loop as
    a bracket with how often it runs."""
    out = ""
    for part in flow:
        if isinstance(part, Loop):
            over = f"<i>{esc(part.over)}</i>" if part.over else ""
            times = f"{esc(part.times)} ×" if part.over or part.times.isdigit() else f"for {esc(part.times)}"  # fmt: skip
            out += f"<li class='loop'><span class='times'>{times}{over}</span><ol>{flow_html(part.body)}</ol></li>"
            continue
        kind = "" if not part.when else {True: "on", False: "off"}.get(part.on, "maybe")
        said = {"on": "on: ", "off": "left out: ", "maybe": "the config does not say: "}.get(kind, "")  # fmt: skip
        title = f" title='{esc(said + part.when)}'" if part.when else ""
        out += (
            f"<li class='stage {kind}'{title}><b>{esc(part.name)}</b>"
            f"<span>{esc(part.shape)}</span></li>"
        )
    return out


def lesson_design(lesson: int) -> str | None:
    """The design the lesson hands out: `exercises/designs.py` of its notebooks."""
    found = sorted(COURSE_ROOT.glob(f"notebooks/{lesson}_*/exercises/designs.py"))
    return found[0].read_text(encoding="utf-8") if found else None


# ---- the front page: what the class found ----------------------------------------------

# Per lesson, what its front page reads the class's runs by: the axes the lesson is
# about, and the pairs of them drawn together, the first as lines over the second. A
# lesson without an entry gets the axes most studies varied and no pairs.
HIGHLIGHT_AXES: dict[int, tuple[str, ...]] = {
    2: ("kernel_size", "depth", "width", "skip", "state", "gate"),
}
HIGHLIGHT_PAIRS: dict[int, list[tuple[str, str]]] = {
    2: [("kernel_size", "depth"), ("skip", "depth"), ("gate", "depth")],
}
OFF_WORDS = ("False", "none", "off", "no", "0")
MAX_FRONT = 12  # models of the front that its table lists, the best last


def lesson_axes(lesson: int, trials: pd.DataFrame) -> list[str]:
    """The axes the front page names a model by (`HIGHLIGHT_AXES`), those of them the
    class's trials have."""
    axes = HIGHLIGHT_AXES.get(lesson) or [a for a in varied_axes(trials, most=7) if a != "lr"]  # fmt: skip
    return [a for a in axes if f"p_{a}" in trials and trials[f"p_{a}"].notna().any()]


def setting(axis: str, value: object) -> str:
    """One value of an axis as a model is named by it: `skip on`, `depth 3`."""
    return f"{axis} {held_text(value)}"


def is_set(value: object) -> bool:
    """Whether a run has a value of a param."""
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def own_additions(run: Mapping[str, object], trials: pd.DataFrame) -> list[str]:
    """What `run` has that the handed-out design lacks: its params that no trial of the
    handed-out search has, and that are not switched off."""
    handed = trials[trials.origin == "notebook"] if "origin" in trials else trials.iloc[:0]  # fmt: skip
    out = []
    for c in sorted(c for c in trials.columns if c.startswith("p_")):
        name, value = c.removeprefix("p_"), run.get(c)
        if name in ALONG_THE_WAY or not is_set(value):
            continue
        if str(value) in OFF_WORDS or held_text(value) in ("off", "0"):
            continue
        if c in handed and handed[c].notna().any():
            continue
        out.append(name if value is True or str(value) == "True" else setting(name, value))  # fmt: skip
    return out


def lineage_to(ids: pd.DataFrame, name: str) -> list[SimpleNamespace]:
    """The ideas that lead to idea `name`, the first first: from an idea to the parent
    among the submitted ideas, the one with the best final where it has more."""
    by_name = {r.name: r for r in rows(ids)}
    chain, seen = [], set()
    while name in by_name and name not in seen:
        seen.add(name)
        chain.append(by_name[name])
        known = [p for p in by_name[name].parents if p in by_name and p not in seen]
        if not known:
            break
        name = max(known, key=lambda p: (number(by_name[p].final), p))
    return chain[::-1]


def class_cells(found: object, classes: list[str]) -> str:
    """A score per class (`by_class`) as cells of a table, in the order of `classes`."""
    values = found.get("values", {}) if isinstance(found, dict) else {}
    return "".join(f"<td>{number_text(values.get(c), 2)}</td>" for c in classes)


def class_names(frame: pd.DataFrame, column_: str = "by_class") -> list[str]:
    """The classes the runs of `frame` log a score of."""
    if column_ not in frame:
        return []
    found = [f for f in frame[column_] if isinstance(f, dict) and f.get("values")]
    return list(found[0]["values"]) if found else []


def best_idea(
    ids: pd.DataFrame, runs: pd.DataFrame
) -> tuple[SimpleNamespace, SimpleNamespace | None] | None:
    """The student's idea with the best final of the class, and the run of that final
    (the best of its seeds) among `runs`; None when no student handed in a final."""
    own = ids[(ids.author != COURSE) & ids.final.notna()]
    if own.empty:
        return None
    best = rows(own.sort_values("final").iloc[[-1]])[0]
    finals = runs[(runs.role == "final") & (runs.idea_name == best.name)]
    return best, (rows(finals.sort_values("score").iloc[[-1]])[0] if len(finals) else None)  # fmt: skip


def cost_words(run: Mapping[str, object], score: float, noise: Noise) -> str:
    """A model's distance to the baseline and what it costs, on one line."""
    return " · ".join(
        text
        for text in (
            f"{signed(100 * (score - noise.center))} pt above the baseline",
            f"{count_text(run.get('n_params'))} parameters" if is_set(run.get("n_params")) else "",
            f"{flops_text(float(f'{run['flops']:.2g}'))} FLOPs" if is_set(run.get("flops")) else "",
        )
        if text
    )  # fmt: skip


def made_chips(run: Mapping[str, object], runs: pd.DataFrame, axes: list[str]) -> str:
    """What a model is, as chips: its value on each of the lesson's `axes`, then what its
    student added to the handed-out design (`own_additions` among `runs`), lit."""
    made = [setting(a, run[f"p_{a}"]) for a in axes if is_set(run.get(f"p_{a}"))]
    return (
        f"<p class='chips'>{''.join(f'<span>{esc(m)}</span>' for m in made)}"
        f"{''.join(f"<span class='on'>{esc(a)}</span>" for a in own_additions(run, runs))}</p>"
    )


def best_model(
    best: SimpleNamespace,
    run: SimpleNamespace | None,
    runs: pd.DataFrame,
    noise: Noise,
    metric: str,
    axes: list[str],
) -> str:
    """The idea with the best final of the class (`best_idea`): who, its score with the
    spread over its seeds and per class, what it costs, and what the model is by the
    lesson's `axes` and by what its student added to the handed-out design."""
    found = vars(run) if run is not None else {}
    spread = (
        f" <span class='of'>± {number_text(best.final_std)} over {int(best.final_n)} seeds</span>"
        if not math.isnan(number(best.final_std)) and number(best.final_n) > 1
        else ""
    )
    return (
        f"<p class='hl-score'><span class='num'>{best.final:.3f}</span> {esc(metric)}{spread}</p>"
        f"<p class='hl-who'><b>{esc(lane_of(best))}</b> · <a href='#{esc(best.name)}'>{esc(best.name)}</a></p>"
        f"{classes_line(getattr(best, 'final_classes', None))}"
        f"<p class='note'>{cost_words(found, best.final, noise)}</p>"
        + (made_chips(found, runs, axes) if found else "")
    )


def ran_by(r: SimpleNamespace, link: bool = False) -> str:
    """Who ran a trial and under which idea; a trial of the handed-out search is named
    as that. With `link`, as HTML whose idea opens."""
    who = plain(r.student)
    if getattr(r, "origin", "") == "notebook" or not r.idea_name:
        return f"{esc(who) if link else who} · handed-out search"
    if link:
        return f"{esc(who)} · <a href='#{esc(r.idea_name)}'>{esc(r.idea_name)}</a>"
    return f"{who} · {r.idea_name}"


def front_of(trials: pd.DataFrame, noise: Noise) -> pd.DataFrame:
    """The cheapest way the class found to each score (`pareto`), among the finished
    trials above the baseline with a known cost."""
    has = trials[trials.flops.notna() & (trials.flops > 0) & (trials.score > noise.center)]  # fmt: skip
    return pareto(has) if len(has) else has


BEST = "best"  # the key of the best final among the models the front page opens
STAR = "★"  # its mark


class Shown(NamedTuple):
    """A model the front page opens: the key it is picked by, the mark it carries in the
    picture and the list, and its run."""

    key: str
    mark: str
    run: SimpleNamespace


def front_models(
    trials: pd.DataFrame, noise: Noise, best: SimpleNamespace | None = None
) -> list[Shown]:
    """The models the front page opens: those of the front (`front_of`, the last
    `MAX_FRONT`) numbered from the cheapest, then the run of the best final."""
    front = rows(front_of(trials, noise).iloc[-MAX_FRONT:])
    shown = [Shown(str(i + 1), str(i + 1), r) for i, r in enumerate(front)]
    return shown + ([Shown(BEST, STAR, best)] if best is not None else [])


LABEL_STEPS = [(r, a) for r in (30, 48, 66, 86, 110) for a in (135, 100, 170, 70, 200, 45)]  # fmt: skip


def label_places(
    points: list[tuple[float, float]],
    size: tuple[float, float],
    apart: float = 30.0,
) -> list[tuple[float, float]]:
    """Where the label of each point stands so that no label covers another: points and
    places in pixels of a picture of `size`, y upward. A label stands up and to the
    left of its point, the nearest place (`LABEL_STEPS`: a distance and an angle) inside
    the picture that is `apart` pixels from every label placed before it and clear of
    the other points."""
    placed: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(points):
        others = [p for k, p in enumerate(points) if k != i]
        spot = (x, y)
        for radius, angle in LABEL_STEPS:
            spot = (
                x + radius * math.cos(math.radians(angle)),
                y + radius * math.sin(math.radians(angle)),
            )
            inside = 12 <= spot[0] <= size[0] - 12 and 12 <= spot[1] <= size[1] - 12
            free = all(math.dist(spot, p) >= apart for p in placed)
            clear = all(math.dist(spot, p) >= 0.6 * apart for p in others)
            if inside and free and clear:
                break
        placed.append(spot)
    return placed


FRONT_SIZE = (
    600.0,
    330.0,
)  # the plot of `fig_front` in pixels, as its labels are placed


def fig_front(
    trials: pd.DataFrame, noise: Noise, metric: str, shown: list[Shown] | None = None
) -> go.Figure:
    """Score against cost with the front lit up: every trial above the baseline in grey,
    the cheapest way to each score (`front_of`) as a line, and each of the models the
    page opens (`shown`) as a dot with its mark on a label beside it. The labels stand
    apart (`label_places`), so two models that score and cost nearly the same can each
    be clicked. Dots and labels carry the key of their model; the last trace is the
    ring the page puts on the model that is open."""
    has = trials[trials.flops.notna() & (trials.flops > 0) & (trials.score > noise.center)]  # fmt: skip
    fig = go.Figure()
    if has.empty:
        empty_note(fig, "no trial with a known cost beat the baseline")
        return style(fig, 200)
    front = front_of(trials, noise)
    shown = front_models(trials, noise) if shown is None else shown
    shown = [m for m in shown if number(getattr(m.run, "flops", None)) > 0]
    fig.add_scatter(
        x=has.flops, y=has.score, mode="markers", name="a trial of the class",
        marker={"size": 6, "color": MUTED, "opacity": 0.28}, hoverinfo="skip",
    )  # fmt: skip
    fig.add_scatter(
        x=front.flops, y=front.score, mode="lines", name="cheapest way to each score",
        line={"color": ORANGE, "width": 2, "shape": "hv"}, hoverinfo="skip",
    )  # fmt: skip
    ticks, words = decade_ticks(has.flops)
    costs = [*has.flops, *(m.run.flops for m in shown)]
    lo, hi = math.log10(min(costs)), math.log10(max(costs))
    xr = [lo - 0.06 * (hi - lo or 1), hi + 0.06 * (hi - lo or 1)]
    fit_range(fig, [has.score])
    yr = list(fig.layout.yaxis.range or (has.score.min(), has.score.max()))
    yr = [yr[0], yr[1] + 0.1 * (yr[1] - yr[0] or 1)]  # room for the labels of the best
    w, h = FRONT_SIZE

    def pixel(flops: float, score: float) -> tuple[float, float]:
        return (
            (math.log10(flops) - xr[0]) / (xr[1] - xr[0]) * w,
            (score - yr[0]) / (yr[1] - yr[0]) * h,
        )

    at = [pixel(m.run.flops, m.run.score) for m in shown]
    labels = [
        (10 ** (xr[0] + px / w * (xr[1] - xr[0])), yr[0] + py / h * (yr[1] - yr[0]))
        for px, py in label_places(at, FRONT_SIZE)
    ]
    tints = [INK if m.key == BEST else ORANGE for m in shown]
    keys = [m.key for m in shown]
    hover = [
        plain(f"{ran_by(m.run)}<br>{m.run.score:.3f} at {flops_text(float(f'{m.run.flops:.2g}'))} FLOPs")
        for m in shown
    ]  # fmt: skip
    leads_x, leads_y = [], []
    for m, (lx, ly) in zip(shown, labels, strict=True):
        leads_x += [m.run.flops, lx, None]
        leads_y += [m.run.score, ly, None]
    fig.add_scatter(
        x=leads_x, y=leads_y, mode="lines", showlegend=False, hoverinfo="skip",
        line={"color": MUTED, "width": 1},
    )  # fmt: skip
    fig.add_scatter(
        x=[m.run.flops for m in shown], y=[m.run.score for m in shown], mode="markers",
        showlegend=False, meta="models", customdata=keys, hovertext=hover, hoverinfo="text",
        marker={"size": 10, "color": tints, "line": {"color": PAPER, "width": 1.5}},
    )  # fmt: skip
    fig.add_scatter(
        x=[x for x, _ in labels], y=[y for _, y in labels], mode="markers+text",
        showlegend=False, meta="labels", customdata=keys, hovertext=hover, hoverinfo="text",
        marker={"size": 23, "color": tints, "line": {"color": PAPER, "width": 1.5}},
        text=[m.mark for m in shown], textposition="middle center",
        textfont={"family": MONO, "size": 12, "color": "#ffffff"},
    )  # fmt: skip
    fig.add_scatter(
        x=[None], y=[None], mode="markers", showlegend=False, meta="picked", hoverinfo="skip",
        marker={"size": 33, "color": "rgba(0,0,0,0)", "line": {"color": INK, "width": 2.5}},
    )  # fmt: skip
    fig.update_xaxes(
        type="log", tickvals=ticks, ticktext=words, range=xr,
        title="compute of training the head (FLOPs)" if cost_kind(has) == TRAINING
        else "FLOPs of one forward pass",
    )  # fmt: skip
    fig.update_yaxes(title=metric, range=yr)
    return style(fig, 420)


def who_and_idea(run: SimpleNamespace) -> tuple[str, str]:
    """Who ran a model, and the idea it ran under; a trial of the handed-out search is
    named as that."""
    handed = getattr(run, "origin", "") == "notebook" or not run.idea_name
    return plain(run.student), "handed-out search" if handed else str(run.idea_name)


def mark_of(m: Shown, button: bool = False) -> str:
    """A model's mark as the dot it carries everywhere on the front page; as a button,
    it opens the model."""
    star = " star" if m.key == BEST else ""
    if not button:
        return f"<span class='dot{star}'>{esc(m.mark)}</span>"
    who, idea = who_and_idea(m.run)
    return (
        f"<button type='button' class='dot{star}' data-model='{esc(m.key)}' "
        f"title='{esc(who)} · {esc(idea)}'>{esc(m.mark)}</button>"
    )


def front_list(shown: list[Shown]) -> str:
    """The models the front page opens as a list, one row each: its mark, what it scores,
    per class too, what it costs and who ran it under which idea. A row opens its
    model."""
    classes = class_names(pd.DataFrame([vars(m.run) for m in shown]))
    body = ""
    for m in sorted(shown, key=lambda m: m.key != BEST):
        r = m.run
        who, idea = who_and_idea(r)
        cost = flops_text(float(f"{r.flops:.2g}")) if is_set(getattr(r, "flops", None)) else "–"  # fmt: skip
        body += (
            f"<tr data-model='{esc(m.key)}' tabindex='0' role='button'><td>{mark_of(m)}</td>"
            f"<td><b>{number_text(r.score)}</b></td>{class_cells(getattr(r, 'by_class', None), classes)}"
            f"<td>{cost}</td><th scope='row'>{esc(who)}<span class='ctx'>{esc(idea)}"
            f"{' · its best final' if m.key == BEST else ''}</span></th></tr>"
        )
    head = "".join(f"<th scope='col'>{esc(c)}</th>" for c in classes)
    return (
        "<table class='hl-table models'><thead><tr><th scope='col'></th><th scope='col'>score</th>"
        f"{head}<th scope='col'>FLOPs</th><th scope='col'>who · idea</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def is_switch(values: pd.Series) -> bool:
    """Whether an axis is a switch: on or off and nothing else."""
    return set(values.dropna().astype(str)) <= {"True", "False"}


def front_made(
    shown: list[Shown], trials: pd.DataFrame, runs: pd.DataFrame, axes: list[str]
) -> str:
    """What the models of the front are made of: a row per axis of the lesson, a column
    per model. A switch is a dot where the model has it on, and its row ends with how
    many models of the front have it on beside its share of all the class's trials; a
    number is its value, and its row ends with the median on the front beside the
    class's. The last row marks the models whose student added something to the
    handed-out design, read against `runs` (`own_additions`). The best final stands
    beside the front and is not counted."""
    front = [m for m in shown if m.key != BEST]
    if not front:
        return ""
    body = ""
    for a in axes:
        column_ = trials[f"p_{a}"]
        switch = is_switch(column_)
        values = [getattr(m.run, f"p_{a}", None) for m in shown]
        on_front = [v for m, v in zip(shown, values, strict=True) if m.key != BEST and is_set(v)]  # fmt: skip
        if switch:
            cells = "".join(
                f"<td class='sw{' on' if str(v) == 'True' else ''}'>{'●' if str(v) == 'True' else '·'}</td>"
                for v in values
            )  # fmt: skip
            n = sum(str(v) == "True" for v in on_front)
            share = (column_.dropna().astype(str) == "True").mean()
            end = (
                f"<b>on in {n} of {len(front)}</b> on the front · in "
                f"{100 * share:.0f}% of the class’s trials"
            )
        else:
            cells = "".join(
                f"<td>{esc(held_text(v)) if is_set(v) else '–'}</td>" for v in values
            )
            numbers = pd.to_numeric(pd.Series(on_front), errors="coerce").dropna()
            end = (
                f"<b>median {held_text(numbers.median())}</b> on the front · "
                f"{held_text(pd.to_numeric(column_, errors='coerce').median())} over the class’s trials"
                if len(numbers) and is_number_axis(column_)
                else ""
            )
        body += (
            f"<tr><th scope='row'>{esc(a)}</th>{cells}<td class='end'>{end}</td></tr>"
        )
    added = [own_additions(vars(m.run), runs) for m in shown]
    if any(added):
        n = sum(bool(a) for m, a in zip(shown, added, strict=True) if m.key != BEST)
        cells = "".join(
            f"<td class='sw{' on' if a else ''}' title='{esc(', '.join(a))}'>{'●' if a else '·'}</td>"
            for a in added
        )
        body += (
            f"<tr class='adds'><th scope='row'>adds its own</th>{cells}<td class='end'>"
            f"<b>{n} of {len(front)}</b> on the front add to the handed-out design</td></tr>"
        )
    head = "".join(f"<th scope='col'>{mark_of(m, button=True)}</th>" for m in shown)
    return (
        "<div class='table-wrap'><table class='hl-made'><thead><tr><th scope='col'></th>"
        f"{head}<th scope='col'></th></tr></thead><tbody>{body}</tbody></table></div>"
    )


def fig_run(run: SimpleNamespace, noise: Noise, metric: str) -> go.Figure | None:
    """One run epoch by epoch: its train and test loss, and beside them the metric with
    the baseline as a dotted line. None for a run that logged neither."""
    losses = run.losses if isinstance(getattr(run, "losses", None), tuple) else None
    curve = run.curve if isinstance(getattr(run, "curve", None), list) else None
    if not losses and not curve:
        return None
    titles = [t for t, has in (("loss", losses), (metric, curve)) if has]
    epochs = len(curve) if curve else len(losses[0]) if losses else 0
    fig = make_subplots(rows=1, cols=len(titles), horizontal_spacing=0.14)
    col = 1
    if losses:
        for name, values, tint, dash in (("train", losses[0], MUTED, "dot"), ("test", losses[1], BLUE, "solid")):  # fmt: skip
            fig.add_scatter(
                x=list(range(1, len(values) + 1)), y=values, mode="lines", name=f"{name} loss",
                line={"color": tint, "width": 2.2, "dash": dash}, row=1, col=col,
                hovertemplate=f"epoch %{{x}}: {name} loss %{{y:.3f}}<extra></extra>",
            )  # fmt: skip
        fig.update_yaxes(title_text="loss", row=1, col=col)
        col += 1
    if curve:
        fig.add_scatter(
            x=list(range(1, len(curve) + 1)), y=curve, mode="lines", name=metric,
            line={"color": INK, "width": 2.2}, row=1, col=col,
            hovertemplate="epoch %{x}: %{y:.3f}<extra></extra>",
        )  # fmt: skip
        fig.add_hline(y=noise.center, line_color=BLUE, line_dash="dot", line_width=1.2, row=1, col=col)  # fmt: skip
        fig.update_yaxes(title_text=metric, row=1, col=col)
    fig.update_xaxes(title_text="epoch", dtick=max(1, epochs // 8))
    return style(fig, 250, margin={"l": 60, "r": 12, "t": 34, "b": 46})


def model_card(
    m: Shown,
    ids: pd.DataFrame,
    runs: pd.DataFrame,
    noise: Noise,
    metric: str,
    axes: list[str],
    handed_out: str | None,
) -> str:
    """One model in full: who ran it under which idea and what it scores and costs, what
    its idea asked and expected, the ideas that lead to it (`lineage_to`), and its
    architecture: the stages of its design with this model's options on or off
    (`design_flow`, on the student's own `designs.py`, or on the `handed_out` design for
    a trial of the handed-out search), the layers it logged, and its whole config. The
    run's curves are drawn into `.hl-curves` by the page."""
    r, run = m.run, vars(m.run)
    by = {i.name: i for i in rows(ids)}
    who, idea_name = who_and_idea(r)
    idea = by.get(idea_name)
    name = f"<a href='#{esc(idea_name)}'>{esc(idea_name)}</a>" if idea is not None else esc(idea_name)  # fmt: skip
    if r.role == "final" and idea is not None and number(idea.final_n) > 1:
        kind = f"the best of the {int(idea.final_n)} seeds of its final"
    else:
        kind = (
            "the final of its idea" if r.role == "final" else "one trial of its search"
        )
    words = ""
    if idea is not None:
        final = (
            f"<b class='num'>{idea.final:.3f}</b> {classes_line(getattr(idea, 'final_classes', None))}"
            if not math.isnan(number(idea.final))
            else "<i>no final yet</i>"
        )
        words = (
            f"<dl class='words'><dt>Asked</dt><dd>{esc(idea.idea) or '<i>not written</i>'}</dd>"
            f"<dt>Expected</dt><dd>{esc(idea.expects) or '<i>not said</i>'}</dd>"
            f"<dt>Its final</dt><dd>{final}</dd></dl>"
        )
    else:
        words = (
            "<p class='note'>A trial of the search every student ran as handed out: the design "
            "of the lesson, its options drawn by the search.</p>"
        )
    chain = lineage_to(ids, idea_name) if idea is not None else []
    classes = class_names(ids, "final_classes") if "final_classes" in ids else []
    steps = "".join(
        f"<tr><th scope='row'><a href='#{esc(i.name)}'>{esc(i.name)}</a>"
        f"<span class='ctx'>{esc('handed out' if i.author == COURSE else lane_of(i))} · {esc(i.idea)}</span></th>"
        f"<td>{number_text(i.final)}</td>{class_cells(getattr(i, 'final_classes', None), classes)}</tr>"
        for i in chain
    )  # fmt: skip
    lead = (
        "<table class='hl-table chain'><thead><tr><th scope='col'>the ideas that lead to it</th>"
        f"<th scope='col'>final</th>{''.join(f"<th scope='col'>{esc(c)}</th>" for c in classes)}"
        f"</tr></thead><tbody>{steps}</tbody></table>"
        if len(chain) > 1
        else ""
    )
    params = {k[2:]: v for k, v in run.items() if k.startswith("p_") and is_set(v)}
    own = isinstance(run.get("design_script"), str)
    script = run["design_script"] if own else handed_out
    flow = design_flow(script, params) if script else []
    layers = run.get("architecture")
    order = [a for a in axes if a in params] + sorted(
        a for a in params if a not in axes
    )
    config = "".join(
        f"<span{' class=on' if a in axes else ''}>{esc(a)} = {esc(chip_value(params[a]))}</span>"
        for a in order
    )
    arch = (
        f"<ol class='arch'>{flow_html(flow)}</ol><p class='note'>The stages of "
        f"{'its own' if own else 'the handed-out'} <code>designs.py</code>, in the order a beat "
        "passes them, with what each gives. <span class='arch-key'>lit</span> an option this model "
        "has on · <span class='arch-key off'>struck</span> an option it leaves out.</p>"
        if flow
        else ""
    )
    return (
        "<div class='hl-model'><div>"
        f"<h3>{mark_of(m)} {esc(who)} · {name}</h3>"
        f"<p class='hl-score'><span class='num'>{r.score:.3f}</span> {esc(metric)} "
        f"<span class='of'>{kind}</span></p>{classes_line(run.get('by_class'))}"
        f"<p class='note'>{cost_words(run, r.score, noise)}</p>{made_chips(run, runs, axes)}"
        f"{words}{lead}</div><div><h4>Its architecture</h4>{arch}"
        + (f"<p class='layers'>{esc(layers)}</p>" if isinstance(layers, str) else "")
        + f"<details><summary>its whole config · {len(params)} params</summary><p class='chips'>{config}</p></details>"
        "<h4>Its run, epoch by epoch</h4><div class='hl-curves'></div></div></div>"
    )


def models_data(
    shown: list[Shown],
    ids: pd.DataFrame,
    runs: pd.DataFrame,
    noise: Noise,
    metric: str,
    axes: list[str],
    lesson: int,
) -> str:
    """Per model the front page opens, its card as HTML (`model_card`) and its curves as
    plotly JSON (`fig_run`); safe inside a script tag."""
    handed_out = lesson_design(lesson)
    parts = {}
    for m in shown:
        fig = fig_run(m.run, noise, metric)
        parts[m.key] = {
            "html": model_card(m, ids, runs, noise, metric, axes, handed_out),
            "fig": json.loads(fig.to_json()) if fig is not None else None,
        }
    return json.dumps(parts).replace("</", "<\\/")


def together(
    trials: pd.DataFrame, a: str, b: str
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The handed-out search read on two of its axes together: per value of `a` (rows)
    and of `b` (columns, a number in ranges: `grid_bins`) the median score of the
    finished trials, and their number. None when the search did not vary both."""
    handed = (
        finished(trials[trials.origin == "notebook"])
        if "origin" in trials
        else trials.iloc[:0]
    )
    if len(handed) < MIN_FACET or not {a, b} <= set(varied_axes(handed, most=99)):
        return None
    cells = handed.assign(
        _a=grid_bins(handed[f"p_{a}"]).values, _b=grid_bins(handed[f"p_{b}"]).values
    ).groupby(["_a", "_b"]).score  # fmt: skip
    med, cnt = cells.median().unstack(), cells.size().unstack().fillna(0)
    ys = sorted(med.index, key=lambda v: order_key(v, a))
    xs = sorted(med.columns, key=lambda v: order_key(v, b))
    return med.reindex(index=ys, columns=xs), cnt.reindex(index=ys, columns=xs)


def value_word(axis: str, value: str) -> str:
    """A value of an axis as a line is named by it: `skip on`, `kernel_size 9`."""
    words = {"True": "on", "False": "off"}
    return f"{axis} {words.get(value, value)}"


def fig_together(
    trials: pd.DataFrame, noise: Noise, metric: str, pairs: list[tuple[str, str]]
) -> tuple[go.Figure | None, list[str]]:
    """Per pair of axes of the handed-out search (`together`) one picture: the second
    axis along x, one line per value of the first through the median score of its
    trials, named at its end. Lines that run side by side say the first axis does the
    same at every value of the second; a corner of the picture names them. A point of
    fewer than `MIN_CELL` trials is left out. Also, per picture, the gap between the last and the first line at every value
    of the second axis, in points."""
    found = [(a, b, *t) for a, b in pairs if (t := together(trials, a, b)) is not None]
    if not found:
        return None, []
    fig = make_subplots(rows=1, cols=len(found), shared_yaxes=True, horizontal_spacing=0.04)  # fmt: skip
    gaps = []
    for k, (a, b, med, cnt) in enumerate(found):
        med = med.where(cnt >= MIN_CELL)
        ref = "" if k == 0 else str(k + 1)
        for i, value in enumerate(med.index):
            tint = ENCODER_COLOURS[i % len(ENCODER_COLOURS)]
            fig.add_scatter(
                x=list(med.columns), y=med.loc[value], mode="lines+markers", showlegend=False,
                line={"color": tint, "width": 2.5}, marker={"size": 8}, customdata=cnt.loc[value],
                hovertemplate=f"{value_word(a, value)}, {b} %{{x}}: median %{{y:.3f}} of %{{customdata}} trials<extra></extra>",
                row=1, col=k + 1,
            )  # fmt: skip
            fig.add_annotation(
                x=0.03, y=0.98 - 0.085 * (len(med.index) - 1 - i), xref=f"x{ref} domain",
                yref=f"y{ref} domain", xanchor="left", yanchor="top", showarrow=False,
                text=f"━ {plain(value_word(a, value))}", font={"family": MONO, "size": 13, "color": tint},
            )  # fmt: skip
        fig.update_xaxes(type="category", title_text=b, title_font={"family": MONO, "size": 14},
                         row=1, col=k + 1)  # fmt: skip
        diff = 100 * (med.iloc[-1] - med.iloc[0])
        gaps.append(
            f"<b>{esc(value_word(a, med.index[-1]))}</b> against {esc(value_word(a, med.index[0]))}, "
            f"per {esc(b)}: <span class='num'>"
            + " · ".join("–" if math.isnan(d) else signed(d) for d in diff)
            + "</span> pt"
        )
    fig.update_yaxes(title_text=metric, row=1, col=1)
    return style(fig, 360, margin={"l": 64, "r": 16, "t": 16, "b": 56}), gaps


def effects(
    runs: pd.DataFrame, axis: str, metric: str = METRIC
) -> list[tuple[Contrast, str, str, float, bool]]:
    """What changing `axis` moved, per search that varied it (`contrasts`): the search,
    the value it is read from, the value it is read to, the difference between their
    medians in points, and whether both stand on at least `MIN_CELL` trials. A number is
    read from its lowest to its highest value in that search; a choice from the value
    that switches it off (`OFF_WORDS`), or else its first, to each other value."""
    searches, _ = contrasts(runs, axis, metric)
    numeric = f"p_{axis}" in runs and is_number_axis(runs[f"p_{axis}"])
    out = []
    for c in searches:
        cells = c.cells.set_index("_value")
        values = list(cells.index)
        off = next((v for v in values if v in OFF_WORDS), values[0])
        targets = [values[-1]] if numeric else [v for v in values if v != off]
        start = values[0] if numeric else off
        for t in targets:
            moved = 100 * (cells.loc[t, "median"] - cells.loc[start, "median"])
            enough = min(cells.loc[t, "size"], cells.loc[start, "size"]) >= MIN_CELL
            out.append((c, start, t, float(moved), bool(enough)))
    return out


def fig_effects(
    themes: Iterable[Theme], runs: pd.DataFrame, noise: Noise, metric: str
) -> go.Figure | None:
    """What each choice of the lesson moved: a row per axis of the `themes`, a dot per
    search that varied it at the difference `effects` reads, in the colour of its
    student and the handed-out search as a black diamond. An open dot stands on fewer
    than `MIN_CELL` trials at one of its two values. The band is how far one run of the
    handed-out model moves when run again. None when no search varied an axis."""
    found = []
    for t in themes:
        for axis in t.axes:
            moved = effects(runs, axis, metric)
            if moved:
                found.append((t, axis, moved))
    if not found:
        return None
    students = sorted({c.who for _, _, m in found for c, *_ in m} - {"handed-out search"})  # fmt: skip
    hues = [
        c for c in ENCODER_COLOURS if c.lower() not in ("#000000", INK)
    ]  # black is the handed-out search's
    colour = {w: hues[i % len(hues)] for i, w in enumerate(students)}
    colour["handed-out search"] = INK
    labels = [axis for _, axis, _ in found]
    fig = go.Figure()
    for who in ["handed-out search", *students]:
        xs, ys, text, hover, symbols = [], [], [], [], []
        for _, axis, moved in found:
            choice = not is_number_axis(runs[f"p_{axis}"]) and len({t for _, _, t, _, _ in moved}) > 1  # fmt: skip
            for c, start, to, value, enough in moved:
                if c.who != who:
                    continue
                shape = "diamond" if who == "handed-out search" else "circle"
                xs.append(value)
                ys.append(axis)
                text.append(to if choice else "")
                symbols.append(shape if enough else f"{shape}-open")
                hover.append(plain(
                    f"{who}{' · ' + c.idea if c.idea else ''}<br>{axis} {start} → {to}: {signed(value)} pt"
                ))  # fmt: skip
        if xs:
            fig.add_scatter(
                x=xs, y=ys, mode="markers+text", name=who, text=text, textposition="top center",
                textfont={"family": MONO, "size": 11, "color": MUTED},
                marker={"size": 13 if who == "handed-out search" else 11, "color": colour[who],
                        "symbol": symbols, "line": {"color": colour[who], "width": 1.5}},
                customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            )  # fmt: skip
    half = 100 * noise.spread
    fig.add_vrect(x0=-half, x1=half, fillcolor=BLUE_WASH, opacity=0.5, line_width=0, layer="below")  # fmt: skip
    fig.add_vline(x=0, line_color=BLUE, line_width=1.2, line_dash="dot")
    first: dict[str, str] = {}
    for t, axis, _ in found:
        first.setdefault(t.key, axis)
    for t in {t.key: t for t, _, _ in found}.values():
        fig.add_annotation(
            x=1.01, xref="paper", xanchor="left", y=first[t.key], yanchor="middle", showarrow=False,
            text=plain(f"{t.goal} {t.title.split(':')[0]}".strip()),
            font={"size": 12, "color": MUTED},
        )  # fmt: skip
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=labels[::-1],
                     tickfont={"family": MONO, "size": 13})  # fmt: skip
    fig.update_xaxes(title=f"points of {metric} the change moved the median of a search’s trials",
                     ticksuffix=" pt")  # fmt: skip
    return style(fig, 120 + 34 * len(labels), margin={"l": 130, "r": 250, "t": 36, "b": 52})  # fmt: skip


def highlights_view(
    df: pd.DataFrame,
    ids: pd.DataFrame,
    noise: Noise,
    trials: pd.DataFrame,
    lesson: int,
    metric: str,
) -> str:
    """The front page: the best model of the class (`best_model`) above the list of the
    models on the front (`front_list`), the cheapest way to each score with what its
    models are made of (`fig_front`, `front_made`), the model that is open
    (`models_data`: a click on a row of the list, on a model in the picture or on a
    mark opens it), the lesson's pairs of axes read together (`fig_together`), and what
    each choice of the lesson moved (`fig_effects`). Empty when no student handed in an
    idea with a final."""
    finals = finished(df[df.role == "final"])
    done = with_cost(pd.concat([finished(trials), finals], ignore_index=True))
    axes = lesson_axes(lesson, trials)
    found = best_idea(ids, done)
    if found is None:
        return ""
    best, run = found
    shown = front_models(trials, noise, run)
    front = [m for m in shown if m.key != BEST]
    has = trials[trials.flops.notna() & (trials.score > noise.center)]
    costly = has[has.flops >= has.flops.quantile(0.9)] if len(has) else has
    words = (
        f"The best model of the front costs <b class='num'>{flops_text(float(f'{front[-1].run.flops:.2g}'))}</b> "
        f"FLOPs; the costliest tenth of the class’s trials, from "
        f"<span class='num'>{flops_text(float(f'{costly.flops.min():.2g}'))}</span> FLOPs up, reaches at most "
        f"<span class='num'>{number_text(costly.score.max())}</span>."
        if front and len(costly)
        else ""
    )  # fmt: skip
    lines_, gaps = fig_together(trials, noise, metric, HIGHLIGHT_PAIRS.get(lesson, []))
    moved = fig_effects(themes_of(lesson, ids), done, noise, metric)
    star = f"; {STAR} is the best final" if run is not None else ""
    parts = [
        (
            "<section class='hl-best'><h3>The best model of the class</h3>"
            f"{best_model(best, run, done, noise, metric, axes)}"
            "<h3>The models on the front</h3><p class='note'>The cheapest way the class found to "
            f"each score, numbered from the cheapest{star}. Click a model, here or in the picture, to "
            f"open it.</p>{front_list(shown)}</section>"
        ),
        (
            "<section class='hl-front'><h3>The cheapest way to each score</h3>"
            f"{figure(fig_front(trials, noise, metric, shown), div_id='front-fig')}<p class='note'>{words}</p>"
            f"<h3>What the front is made of</h3>{front_made(shown, trials, done, axes)}</section>"
        ),
        (
            "<section class='hl-wide hl-detail' id='hl-detail'><div class='hl-pick'><span>The model "
            f"that is open</span>{''.join(mark_of(m, button=True) for m in shown)}</div>"
            "<div id='hl-model' aria-live='polite'></div><script type='application/json' id='hl-models'>"
            f"{models_data(shown, ids, done, noise, metric, axes, lesson)}</script></section>"
        ),
    ]
    if lines_ is not None:
        seconds = {b for _, b in HIGHLIGHT_PAIRS.get(lesson, [])}
        title = f"Does it depend on {next(iter(seconds))}?" if len(seconds) == 1 else "Two axes together"  # fmt: skip
        parts.append(
            f"<section class='hl-wide'><h3>{esc(title)}</h3><p class='note'>The handed-out search, "
            "pooled over the class: the median of its trials. Lines side by side: the choice does the "
            f"same at every value. One run of the handed-out design moves ± {100 * noise.spread:.1f} pt "
            f"when run again.</p>{figure(lines_)}"
            f"<ul class='gaps' style='grid-template-columns:repeat({len(gaps)},1fr)'>"
            f"{''.join(f'<li>{g}</li>' for g in gaps)}</ul></section>"
        )
    if moved is not None:
        parts.append(
            "<section class='hl-wide'><h3>What each choice moved</h3><p class='note'>A dot is one "
            "search that varied the axis: the median of its trials with the choice on against off, at "
            "its highest value against its lowest for a number, or at the named value against its first "
            "for a choice. Everything else is as that search had it, so two dots of a row differ in their "
            "models too. An open dot stands on fewer than "
            f"{MIN_CELL} trials at one of the two values; the band is ± {100 * noise.spread:.1f} pt, how "
            f"far one run moves when run again.</p>{figure(moved)}</section>"
        )
    return f"<div class='hl'>{''.join(parts)}</div>"


def missing(text: str) -> str:
    """A section's line in place of a picture that has nothing to draw."""
    return f'<p class="missing">{html.escape(text)}</p>'


def figure(fig: go.Figure | None, div_id: str | None = None) -> str:
    if fig is None:
        return ""
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"displaylogo": False, "displayModeBar": False, "responsive": True})  # fmt: skip


def section(sid: str, title: str, lead: str, body: str) -> str:
    return (
        f"<section id='{sid}'><h2>{esc(title)}</h2>"
        f"<p class='lead'>{lead}</p>{body}</section>"
    )


def study_details(df: pd.DataFrame, r: SimpleNamespace) -> str:
    """An idea's study: the space it searched, the winner's config (the searched axes
    marked), the options of the design on or off in the winner, its budget and its
    design script."""
    group = df[(df.student == r.student) & (df.study == r.study)]
    finals = group[group.role == "final"].sort_values("start")
    if finals.empty:
        return ""
    final = finals.iloc[-1]
    params = {
        k[2:]: v for k, v in final.items()
        if k.startswith("p_") and v is not None and not (isinstance(v, float) and math.isnan(v))
    }  # fmt: skip
    space = first_of(group.search_space, str)
    axes = str(first_of(group.searched_axes, str) or "").split(",")
    order = [a for a in axes if a in params] + [a for a in params if a not in axes]
    winner = "".join(
        f"<span{' class=on' if a in axes else ''}>{esc(a)} = {esc(chip_value(params[a]))}</span>"
        for a in order
    )
    script = final.design_script or first_of(group.design_script, str)
    options = list(dict.fromkeys(OPTION.findall(str(script or ""))))
    chips = []
    for o in options:
        v = params.get(o)
        state = "on" if v in ON else ("off" if v in OFF else "")
        chips.append(f"<span class='{state}'>{esc(o)} {state}</span>" if state
                     else f"<span>{esc(o)}: not in the winner’s config</span>")  # fmt: skip
    budget = first_of(group.budget, dict)
    spent = budget_text(budget, int((group.role == "trial").sum()))
    design = (
        f"<details><summary>design.py · {len(str(script).splitlines())} lines</summary>"
        f"<pre>{esc(script)}</pre></details>"
        if script
        else "<i>not submitted</i>"
    )
    return (
        "<dl class='kv'>"
        f"<dt>space</dt><dd><code>{esc(space or 'not submitted')}</code></dd>"
        f"<dt>winner</dt><dd class='chips'>{winner or '—'}</dd>"
        + (f"<dt>options</dt><dd class='chips'>{''.join(chips)}</dd>" if chips else "")
        + f"<dt>budget</dt><dd>{esc(spent)}</dd><dt>design</dt><dd>{design}</dd></dl>"
    )


def drawer_data(
    df: pd.DataFrame,
    ids: pd.DataFrame,
    eds: pd.DataFrame,
    noise: Noise | None,
    metric: str,
) -> str:
    """Per student's idea, what the drawer shows: its words and result as HTML, and its
    pictures (trials in order, parallel coordinates, learning curves) as plotly JSON;
    safe inside a script tag."""
    by = {r.name: r for r in rows(ids)}
    children: dict[str, list[str]] = {}
    for e in rows(eds):
        children.setdefault(e.parent, []).append(e.child)
    parts = {}
    for r in rows(ids[ids.author != COURSE]):
        trials = idea_trials(df, ids, r.name)
        parent = next(
            (by[p] for p in r.parents if p in by and by[p].author != COURSE), None
        )
        lines, below = fig_lines(trials, r.axes or None, noise, metric, height=340)
        when = moment(r.start)
        links = [
            f"<a href='#{esc(p)}'>{esc(p)}</a>" if p in by and by[p].author != COURSE
            else ("the handed-out baseline" if p in by else esc(p))
            for p in r.parents
        ]  # fmt: skip
        kids = [
            f"<a href='#{esc(c)}'>{esc(c)}</a> ({esc(lane_of(by[c]))})"
            for c in children.get(r.name, [])
        ]
        found = "".join(
            f"<li class='{k}'>{v}</li>" for k, v in found_line(r, noise, by, eds)
        )
        n_done = int((trials.status == "COMPLETE").sum())
        studies = ""
        if len(r.studies) > 1:
            rest = "; ".join(
                f"{esc(st)} ({plural(n, 'trial')})" for _, st, n in r.studies[1:]
            )
            studies = (
                f"<p class='note'>{len(r.studies)} studies of this idea: shown "
                f"{esc(r.studies[0][1])} ({plural(r.studies[0][2], 'trial')}); also {rest}</p>"
            )
        head = (
            f"<h2 id='drawer-title'>{esc(r.name)}</h2>"
            f"<p class='meta'>{esc(lane_of(r))}{f' · {when:%a} {when.day} {when:%b, %H:%M}' if when is not None else ''}"
            f" · {plural(len(trials), 'trial')}, {n_done} finished</p>{studies}"
            f"<dl class='words'><dt>Asked</dt><dd>{esc(r.idea) or '<i>not written</i>'}</dd>"
            f"<dt>Expected</dt><dd>{esc(r.expects) or '<i>not said</i>'}</dd>"
            f"<dt>Found</dt><dd><ul class='found'>{found}</ul></dd>"
            + (
                f"<dt>Per class</dt><dd>{per}</dd>"
                if (per := classes_line(getattr(r, "final_classes", None)))
                else ""
            )
            + f"<dt>Builds on</dt><dd>{', '.join(links) or 'nothing named'}</dd>"
            + (f"<dt>Built on by</dt><dd>{', '.join(kids)}</dd>" if kids else "")
            + "</dl>"
        )
        lines_note = (f"{plural(below, 'finished trial')} under the baseline left out"
                      if below and noise is not None else "")  # fmt: skip
        parts[r.name] = {
            "head": head,
            "details": study_details(df, r) if isinstance(r.study, str) else "",
            "lines_note": lines_note,
            "figs": {
                "trials": json.loads(
                    fig_trials(trials, r, parent, noise, metric).to_json()
                ),
                "lines": json.loads(lines.to_json()),
                "curves": json.loads(fig_curves(trials, noise, metric).to_json()),
            },
        }
    return json.dumps(parts).replace("</", "<\\/")


DRAWER = """
<aside class="drawer" id="drawer" aria-labelledby="drawer-title" tabindex="-1" hidden>
<div class="drawer-bar"><a class="close" href="#" id="drawer-close">Close</a></div>
<div class="drawer-body"><div id="drawer-head"></div>
<h3>Trials in the order they ran</h3><div id="fig-trials"></div>
<h3>What its trials above the baseline tried</h3><p class="note" id="lines-note"></p><div id="fig-lines"></div>
<h3>Learning curves of its five best trials</h3><div id="fig-curves"></div>
<h3>The study</h3><div id="drawer-details"></div></div></aside>
"""

SCRIPT = r"""
(function () {
  const data = document.getElementById('drawer-data');
  const D = data ? JSON.parse(data.textContent) : {};
  const CONFIG = {displaylogo: false, displayModeBar: false, responsive: true};
  const lanes = document.querySelector('.lanes');
  const svg = lanes ? lanes.querySelector('svg.links') : null;
  const drawer = document.getElementById('drawer');
  const NS = 'http://www.w3.org/2000/svg';

  function drawLinks() {
    if (!svg) return;
    const box = lanes.getBoundingClientRect();
    svg.setAttribute('width', lanes.scrollWidth);
    svg.setAttribute('height', lanes.scrollHeight);
    while (svg.lastChild) svg.removeChild(svg.lastChild);
    svg.insertAdjacentHTML('afterbegin',
      '<defs><marker id="head-own" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" class="head-own"/></marker>' +
      '<marker id="head-cross" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" class="head-cross"/></marker></defs>');
    const used = {};
    lanes.querySelectorAll('a.idea').forEach(function (child) {
      const parents = JSON.parse(child.dataset.parents || '[]');
      parents.forEach(function (p) {
        const parent = document.getElementById('card-' + p);
        if (!parent) return;
        const a = parent.getBoundingClientRect(), b = child.getBoundingClientRect();
        if (!a.width || !b.width) return;
        const cross = parent.dataset.student !== child.dataset.student;
        let d;
        if (b.left > a.right - 4) {
          // out of the parent's right edge, down the gutter beside its column, into the child
          const x1 = a.right - box.left, y1 = a.top + 30 - box.top;
          const x2 = b.left - box.left - 2, y2 = b.top + 30 - box.top;
          const k = used[p] = (used[p] || 0) + 1;
          if (cross) {
            // down the parent's gutter to its lane's lower edge, along that edge (the cell's
            // padding, where no card stands) to the gutter left of the child, down into it
            const ga = x1 + 9, gb = x2 - 9 - ((k - 1) % 2) * 5;
            const edge = parent.closest('.cell').getBoundingClientRect().bottom - box.top - 6;
            d = orth([[x1, y1], [ga, y1], [ga, edge], [gb, edge], [gb, y2], [x2, y2]]);
          } else {
            const gx = x1 + 12 + ((k - 1) % 3) * 5;
            d = Math.abs(y2 - y1) < 2 ? 'M' + x1 + ' ' + y1 + ' H' + x2 :
              orth([[x1, y1], [gx, y1], [gx, y2], [x2, y2]]);
          }
        } else {
          const x1 = a.left - box.left, y1 = a.top + 28 - box.top;
          const x2 = b.left - box.left - 2, y2 = b.top + 28 - box.top;
          const bend = x1 - 22;
          d = 'M' + x1 + ' ' + y1 + ' C' + bend + ' ' + y1 + ' ' + bend + ' ' + y2 + ' ' + x2 + ' ' + y2;
        }
        const path = document.createElementNS(NS, 'path');
        path.setAttribute('d', d);
        path.setAttribute('class', cross ? 'cross' : 'own');
        path.setAttribute('marker-end', cross ? 'url(#head-cross)' : 'url(#head-own)');
        path.dataset.parent = p; path.dataset.child = child.dataset.name;
        svg.appendChild(path);
      });
    });
  }
  // a path through `pts`, running across or down, its corners rounded
  function orth(pts) {
    let d = 'M' + pts[0][0] + ' ' + pts[0][1];
    for (let i = 1; i < pts.length - 1; i++) {
      const [px, py] = pts[i - 1], [x, y] = pts[i], [nx, ny] = pts[i + 1];
      const r = Math.min(9, Math.hypot(x - px, y - py) / 2, Math.hypot(nx - x, ny - y) / 2);
      const ax = x - Math.sign(x - px) * r, ay = y - Math.sign(y - py) * r;
      const bx = x + Math.sign(nx - x) * r, by = y + Math.sign(ny - y) * r;
      d += ' L' + ax + ' ' + ay + ' Q' + x + ' ' + y + ' ' + bx + ' ' + by;
    }
    const last = pts[pts.length - 1];
    return d + ' L' + last[0] + ' ' + last[1];
  }
  // the tree: a link from an idea's right side to the idea that builds on it; the link to
  // an idea's first parent (the one a column to its left) lies under the cards, a link to
  // another parent over them, dashed
  const tree = document.querySelector('.tree');
  const HEADS = '<defs><marker id="K-own" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" class="head-own"/></marker>' +
    '<marker id="K-cross" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" class="head-cross"/></marker></defs>';
  function node(name) { return document.getElementById('node-' + name); }
  function drawTree() {
    if (!tree || !tree.offsetParent) return;
    const box = tree.getBoundingClientRect();
    const layers = tree.querySelectorAll('svg.links');
    layers.forEach(function (g, k) {
      g.setAttribute('width', tree.scrollWidth); g.setAttribute('height', tree.scrollHeight);
      while (g.lastChild) g.removeChild(g.lastChild);
      g.insertAdjacentHTML('afterbegin', HEADS.replace(/K-/g, 'tree' + k + '-'));
    });
    tree.querySelectorAll('a.idea').forEach(function (child) {
      const b = child.getBoundingClientRect();
      const parents = JSON.parse(child.dataset.parents || '[]').map(node).filter(Boolean);
      // the first parent is the one nearest on the left
      parents.sort(function (p, q) { return q.getBoundingClientRect().right - p.getBoundingClientRect().right; });
      parents.forEach(function (parent, k) {
        const a = parent.getBoundingClientRect();
        const cross = parent.dataset.student !== child.dataset.student;
        const x1 = a.right - box.left, y1 = a.top + 30 - box.top;
        const x2 = b.left - box.left - 3, y2 = b.top + 30 - box.top;
        const bend = Math.max(24, (x2 - x1) / 2);
        const path = document.createElementNS(NS, 'path');
        path.setAttribute('d', 'M' + x1 + ' ' + y1 + ' C' + (x1 + bend) + ' ' + y1 + ' ' + (x2 - bend) + ' ' + y2 + ' ' + x2 + ' ' + y2);
        path.setAttribute('class', (cross ? 'cross' : 'own') + (k ? ' second' : ''));
        path.setAttribute('marker-end', 'url(#tree' + (k ? 1 : 0) + '-' + (cross ? 'cross' : 'own') + ')');
        path.dataset.parent = parent.dataset.name; path.dataset.child = child.dataset.name;
        layers[k ? 1 : 0].appendChild(path);
      });
    });
  }
  // an idea with everything it builds on and everything built on it
  function lineOf(name) {
    const up = {}, down = {};
    tree.querySelectorAll('a.idea').forEach(function (c) {
      JSON.parse(c.dataset.parents || '[]').forEach(function (p) {
        (up[c.dataset.name] = up[c.dataset.name] || []).push(p);
        (down[p] = down[p] || []).push(c.dataset.name);
      });
    });
    const seen = {};
    function walk(n, edges) { (edges[n] || []).forEach(function (m) { if (!seen[m]) { seen[m] = true; walk(m, edges); } }); }
    seen[name] = true; walk(name, up); walk(name, down);
    return seen;
  }
  function light(seen) {
    if (!tree) return;
    tree.classList.toggle('lit', !!seen);
    tree.querySelectorAll('a.idea').forEach(function (c) { c.classList.toggle('lit', !!seen && !!seen[c.dataset.name]); });
    tree.querySelectorAll('svg.links path').forEach(function (l) {
      l.classList.toggle('on', !!seen && !!seen[l.dataset.parent] && !!seen[l.dataset.child]);
    });
  }
  let kept = null;  // the student whose ideas stay lit
  function keptSeen() {
    if (!kept) return null;
    const seen = {};
    tree.querySelectorAll('a.idea').forEach(function (c) { if (c.dataset.student === kept) seen[c.dataset.name] = true; });
    return seen;
  }
  if (tree) {
    tree.querySelectorAll('a.idea').forEach(function (c) {
      c.addEventListener('mouseenter', function () { light(lineOf(c.dataset.name)); });
      c.addEventListener('focus', function () { light(lineOf(c.dataset.name)); });
      c.addEventListener('mouseleave', function () { light(keptSeen()); });
      c.addEventListener('blur', function () { light(keptSeen()); });
    });
    document.querySelectorAll('.who-key button.who').forEach(function (b) {
      b.addEventListener('click', function () {
        kept = kept === b.dataset.student ? null : b.dataset.student;
        document.querySelectorAll('.who-key button.who').forEach(function (x) {
          x.setAttribute('aria-pressed', String(x.dataset.student === kept));
        });
        light(keptSeen());
      });
    });
  }
  document.querySelectorAll('.arrange button').forEach(function (b) {
    b.addEventListener('click', function () {
      b.parentElement.querySelectorAll('button').forEach(function (x) { x.setAttribute('aria-pressed', String(x === b)); });
      document.querySelectorAll('.arranged').forEach(function (v) { v.hidden = v.dataset.arrange !== b.dataset.arrange; });
      drawLinks(); drawTree();
    });
  });

  let opener = null;
  function show(name) {
    document.querySelectorAll('a.idea.on').forEach(function (c) { c.classList.remove('on'); });
    document.querySelectorAll('svg.links path.on').forEach(function (c) { c.classList.remove('on'); });
    if (!drawer) return;
    if (!(name in D)) {
      const was = !drawer.hidden;
      drawer.hidden = true; document.body.classList.remove('drawer-open');
      if (was && opener && document.contains(opener)) opener.focus({preventScroll: true});
      return;
    }
    if (drawer.hidden) opener = document.activeElement;
    const p = D[name];
    document.getElementById('drawer-head').innerHTML = p.head;
    document.getElementById('drawer-details').innerHTML = p.details || '<p class="note">The handed-out search: no study of its own.</p>';
    document.getElementById('lines-note').textContent = p.lines_note;
    drawer.hidden = false;
    document.body.classList.add('drawer-open');
    // each figure gets its height before it is drawn, starts from an empty div, and is
    // sized again once the open drawer has its width
    ['trials', 'lines', 'curves'].forEach(function (k) {
      const f = p.figs[k], div = document.getElementById('fig-' + k);
      Plotly.purge(div);
      div.style.height = (f.layout.height || 320) + 'px';
      Plotly.newPlot(div, f.data, Object.assign({}, f.layout, {autosize: true, width: null}), CONFIG);
    });
    requestAnimationFrame(function () {
      ['trials', 'lines', 'curves'].forEach(function (k) {
        Plotly.Plots.resize(document.getElementById('fig-' + k));
      });
    });
    drawer.querySelector('.drawer-body').scrollTop = 0;
    drawer.focus({preventScroll: true});
    ['node-', 'card-'].forEach(function (k) {
      const card = document.getElementById(k + name);
      if (!card) return;
      card.classList.add('on');
      if (card.offsetParent) card.scrollIntoView({block: 'nearest', inline: 'nearest'});
    });
    document.querySelectorAll('svg.links path').forEach(function (l) {
      if (l.dataset.parent === name || l.dataset.child === name) l.classList.add('on');
    });
  }
  function fromHash() {
    let name = '';
    try { name = decodeURIComponent(location.hash.slice(1)); } catch (e) { name = ''; }
    show(name);
  }
  // views: one tab open at a time; its figures are sized once they can be seen
  // a figure that stands alone in a view fills the height left under it
  function resizeIn(el) {
    if (!window.Plotly) return;
    el.querySelectorAll('.js-plotly-plot').forEach(function (g) {
      if (g.offsetParent === null) return;
      const box = g.closest('.theme-evidence, .panel-body');
      const size = {width: Math.floor(g.parentElement.clientWidth)};
      if (box && !box.classList.contains('scroll')) {
        const h = Math.floor(box.getBoundingClientRect().bottom - g.getBoundingClientRect().top - 12);
        if (h > 240) size.height = h;
      }
      if (size.width > 0) Plotly.relayout(g, size);
    });
  }
  function openTab(id) {
    document.querySelectorAll('.tab').forEach(function (t) {
      const on = t.id === 'tab-' + id;
      t.setAttribute('aria-selected', String(on));
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
    const panel = document.getElementById('panel-' + id);
    if (panel) { resizeIn(panel); if (id === 'built') { drawLinks(); drawTree(); } }
    try {
      const q = new URLSearchParams(location.search);
      q.set('tab', id);
      history.replaceState(null, '', location.pathname + '?' + q.toString() + location.hash);
    } catch (e) {}
  }
  document.querySelectorAll('.tab').forEach(function (t) {
    t.addEventListener('click', function () { openTab(t.id.slice(4)); });
    t.addEventListener('keydown', function (e) {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const all = Array.from(document.querySelectorAll('.tab'));
      const next = all[(all.indexOf(t) + (e.key === 'ArrowRight' ? 1 : all.length - 1)) % all.length];
      next.focus(); openTab(next.id.slice(4));
    });
  });
  document.querySelectorAll('.theme-tab').forEach(function (b) {
    b.addEventListener('click', function () {
      try { localStorage.setItem('class-theme', b.dataset.theme); } catch (e) {}
      document.querySelectorAll('.theme-tab').forEach(function (x) {
        x.setAttribute('aria-selected', String(x === b));
      });
      document.querySelectorAll('.theme-panel').forEach(function (p) {
        p.hidden = p.dataset.theme !== b.dataset.theme;
        if (!p.hidden) resizeIn(p);
      });
    });
  });
    const lines = document.getElementById('lines-fig');
  function press(b, sel) {
    b.parentElement.querySelectorAll(sel).forEach(function (x) { x.setAttribute('aria-pressed', String(x === b)); });
  }
  // what the lines show: colour by score or by encoder, every encoder or one; a picked
  // encoder's lines alone are drawn
  const view = {colour: 'score', code: -1, floor: null};
  let whole = null;
  function snapshot() {
    const d = lines.data[0], f = lines._fullData[0];
    whole = d.dimensions.map(function (dim, k) {
      const values = Array.from(f.dimensions[k].values);
      const real = values.filter(function (v) { return typeof v === 'number' && isFinite(v); });
      const range = dim.range || [Math.min.apply(null, real), Math.max.apply(null, real)];
      return Object.assign({}, dim, {values: values, range: range});
    });
  }
  function draw() {
    if (!lines || !lines.layout || !lines.layout.meta) return;
    if (!whole) snapshot();
    const m = lines.layout.meta, by = view.colour === 'encoder' ? m.by_encoder : m.by_score;
    const codes = Array.from(m.by_encoder.color);
    const keep = codes.map(function (c, k) { return (view.code < 0 || c === view.code) && overFloor(k) ? k : -1; })
                      .filter(function (k) { return k >= 0; });
    if (!keep.length) { summarise(); return; }
    const dims = whole.map(function (dim) {
      const out = Object.assign({}, dim, {values: keep.map(function (r) { return dim.values[r]; })});
      delete out.constraintrange;
      return out;
    });

    const colours = Array.from(by.color);
    Plotly.restyle(lines, {dimensions: [dims], 'line.color': [keep.map(function (r) { return colours[r]; })],
                           'line.colorscale': [by.colorscale], 'line.cmin': by.cmin, 'line.cmax': by.cmax}, [0])
      .then(function () { resizeIn(lines.parentElement); });
  }
  document.querySelectorAll('.switch button[data-colour]').forEach(function (b) {
    b.addEventListener('click', function () {
      view.colour = b.dataset.colour; draw(); press(b, 'button[data-colour]');
    });
  });
  document.querySelectorAll('.switch button.enc').forEach(function (b) {
    b.addEventListener('click', function () {
      view.code = Number(b.dataset.code); draw(); press(b, 'button.enc');
    });
  });
  // the floor: a line stays when its trial lies that many points above the baseline
  function overFloor(r) {
    const R = lines.layout.meta.rows;
    return view.floor === null || !R || R.gain[r] >= view.floor;
  }
  const floorIn = document.getElementById('lines-floor');
  if (floorIn && lines) {
    floorIn.addEventListener('input', function () {
      const v = parseFloat(floorIn.value);
      view.floor = isFinite(v) && v > 0 ? v : null;
      draw();
    });
  }
  // the lines kept: those of the picked group that lie in every range dragged on an axis
  function inRanges(v, cr) {
    if (!cr) return true;
    const rs = Array.isArray(cr[0]) ? cr : [cr];
    return rs.some(function (r) { return v >= r[0] && v <= r[1]; });
  }
  function keptLines() {
    if (!whole) snapshot();
    const now = lines.data[0].dimensions, codes = Array.from(lines.layout.meta.by_encoder.color);
    return codes.map(function (c, r) { return r; }).filter(function (r) {
      return (view.code < 0 || codes[r] === view.code) && overFloor(r) && whole.every(function (dim, k) {
        return inRanges(dim.values[r], now[k] && now[k].constraintrange);
      });
    });
  }
  const common = document.getElementById('lines-common');
  function share(n, of) { return of ? Math.round(100 * n / of) + '%' : '–'; }
  function summarise() {
    if (!common || !lines || !lines.layout || !lines.layout.meta || !lines.layout.meta.rows) return;
    const R = lines.layout.meta.rows, all = R.gain.length, rows = keptLines();
    if (rows.length === all) {
      common.innerHTML = '<p class="note">Every trial is kept. Set a floor, pick a ' + esc(lines.layout.meta.group) +
        ' or drag along an axis: what the kept trials have in common then stands here.</p>';
      return;
    }
    if (!rows.length) { common.innerHTML = '<p class="note">No trial is kept.</p>'; return; }
    const gains = rows.map(function (r) { return R.gain[r]; });
    let html = '<h3>The ' + rows.length + ' kept trials of ' + all + '</h3><p class="me">median ' +
      (R.unit ? '+' + median(gains).toFixed(1) + ' ' + esc(R.unit) : median(gains).toFixed(3));
    Object.keys(R.classes).forEach(function (m) {
      const v = rows.map(function (r) { return R.classes[m][r]; }).filter(function (x) { return x !== null; });
      const a = R.classes[m].filter(function (x) { return x !== null; });
      if (v.length) html += ' · ' + esc(m) + ' <b class="num">' + median(v).toFixed(2) + '</b> <span class="of">(all ' +
        median(a).toFixed(2) + ')</span>';
    });
    html += '</p>';
    // who ran them
    const by = {}, total = {};
    R.who.forEach(function (w, r) { const k = w + '\u0000' + R.idea[r]; total[k] = (total[k] || 0) + 1; });
    rows.forEach(function (r) { const k = R.who[r] + '\u0000' + R.idea[r]; (by[k] = by[k] || []).push(r); });
    const keys = Object.keys(by).sort(function (a, b) { return by[b].length - by[a].length; });
    html += '<div class="common-grid"><table><thead><tr><th>who · idea</th><th>kept</th><th>of its trials</th><th>best</th>';
    Object.keys(R.classes).forEach(function (m) { html += '<th>' + esc(m) + '</th>'; });
    html += '</tr></thead><tbody>';
    keys.forEach(function (k) {
      const parts = k.split('\u0000'), mine = by[k];
      const best = Math.max.apply(null, mine.map(function (r) { return R.gain[r]; }));
      html += '<tr><th>' + esc(parts[0]) + ' · ' + (parts[1] ? '<a href="#' + esc(parts[1]) + '">' + esc(parts[1]) + '</a>'
        : 'handed-out search') + '</th><td>' + mine.length + '</td><td>' + total[k] + '</td><td>' +
        (R.unit ? '+' + best.toFixed(1) : best.toFixed(3)) + '</td>';
      Object.keys(R.classes).forEach(function (m) {
        const v = mine.map(function (r) { return R.classes[m][r]; }).filter(function (x) { return x !== null; });
        html += '<td>' + (v.length ? median(v).toFixed(2) : '–') + '</td>';
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
    // per param: the share of the kept trials at each value, beside the share of all
    const found = R.axes.map(function (a) {
      const k = a.values.map(function () { return 0; }), t = k.slice();
      a.codes.forEach(function (c) { t[c] += 1; });
      rows.forEach(function (r) { k[a.codes[r]] += 1; });
      let d = 0;
      a.values.forEach(function (_, i) { d += Math.abs(k[i] / rows.length - t[i] / all); });
      return {name: a.name, values: a.values, kept: k, total: t, apart: d / 2};
    }).sort(function (a, b) { return b.apart - a.apart; });
    const out = found.filter(function (a) { return a.apart >= 0.15; });
    const same = found.filter(function (a) { return a.apart < 0.15; });
    html += '<table><thead><tr><th>param</th><th class="vals">share of the kept trials at a value (of all trials)</th></tr></thead><tbody>';
    out.forEach(function (a) {
      const order = a.values.map(function (_, i) { return i; }).filter(function (i) { return a.kept[i] > 0; })
        .sort(function (x, y) { return a.kept[y] - a.kept[x]; }).slice(0, 4);
      html += '<tr><th>' + esc(a.name) + '</th><td class="vals">' + order.map(function (i) {
        return '<span class="val"><b>' + esc(a.values[i]) + '</b> ' + share(a.kept[i], rows.length) +
          ' <span class="of">(' + share(a.total[i], all) + ')</span></span>';
      }).join('') + '</td></tr>';
    });
    html += '</tbody></table></div>';
    if (!out.length) html += '<p class="note">No param sets the kept trials apart from all trials.</p>';
    if (same.length) html += '<p class="note">About the same shares as among all trials: ' +
      same.map(function (a) { return esc(a.name); }).join(', ') + '.</p>';
    common.innerHTML = html;
  }
  if (lines && lines.on) { lines.on('plotly_restyle', summarise); summarise(); }

  // a goal's picture: one student's own trials lit up, the rest of the class dimmed
  // also the metrics its lines are drawn on, with the score axis fitted to them or held
  const drawn = new WeakMap();
  function stateOf(g) {
    if (!drawn.has(g)) drawn.set(g, {who: null, metrics: null, held: false});
    return drawn.get(g);
  }
  function refresh(g) {
    if (!g || !g.data) return;
    const s = stateOf(g), idx = [], vis = [], op = [], ys = [];
    g.data.forEach(function (t, i) {
      const m = t.meta || {};
      const on = !s.metrics || m.metric === undefined || s.metrics.indexOf(m.metric) >= 0;
      if (m.student !== undefined) { idx.push(i); vis.push(on && m.student === s.who); op.push(1); }
      else if (m.base) {
        idx.push(i); vis.push(on); op.push(s.who ? 0.22 : 1);
        if (on && s.metrics) Array.from(g._fullData[i].y || []).forEach(function (y) {
          if (typeof y === 'number' && isFinite(y)) ys.push(y);
        });
      }
    });
    if (idx.length) Plotly.restyle(g, {visible: vis, opacity: op}, idx);
    if (!s.metrics) return;
    const M = g.layout.meta || {}, lay = {}, own = s.metrics.indexOf(M.metric) >= 0;
    (g.layout.shapes || []).forEach(function (_, i) { lay['shapes[' + i + '].visible'] = own; });
    const names = s.metrics.map(function (m) { return m.replace('/', ' '); }).join(', ');
    Object.keys(g.layout).filter(function (k) { return /^yaxis\d*$/.test(k); }).forEach(function (k) {
      if (g.layout[k].title && g.layout[k].title.text) lay[k + '.title.text'] = names || ' ';
      if (!s.held && ys.length) {
        const lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), pad = (hi - lo) * 0.12 || 0.01;
        lay[k + '.range'] = [lo - pad, hi + pad];
      }
    });
    Plotly.relayout(g, lay);
  }
  function pick(g, who) {
    if (!g || !g.data) return;
    stateOf(g).who = who; refresh(g);
  }
  document.querySelectorAll('.metric-pick').forEach(function (sw) {
    const g = document.getElementById(sw.dataset.fig);
    const on = function () {
      return Array.from(sw.querySelectorAll('button[data-metric][aria-pressed=true]'))
        .map(function (b) { return b.dataset.metric; });
    };
    sw.querySelectorAll('button[data-metric]').forEach(function (b) {
      b.addEventListener('click', function () {
        b.setAttribute('aria-pressed', String(b.getAttribute('aria-pressed') !== 'true'));
        if (!g || !g.data) return;
        stateOf(g).metrics = on(); refresh(g);
      });
    });
    sw.querySelector('.fix-y').addEventListener('click', function (e) {
      const b = e.currentTarget, held = b.getAttribute('aria-pressed') !== 'true';
      b.setAttribute('aria-pressed', String(held));
      if (!g || !g.data) return;
      const s = stateOf(g);
      s.held = held;
      if (!s.metrics) s.metrics = on();
      if (!held) refresh(g);
    });
  });
  document.querySelectorAll('.theme-panel').forEach(function (p) {
    const g = p.querySelector('.theme-evidence .js-plotly-plot');
    p.querySelectorAll('button.pick').forEach(function (b) {
      b.addEventListener('click', function () {
        const on = b.getAttribute('aria-pressed') !== 'true';
        p.querySelectorAll('button.pick').forEach(function (x) {
          x.setAttribute('aria-pressed', String(on && x === b));
          x.parentElement.classList.toggle('on', on && x === b);
        });
        pick(g, on ? b.dataset.student : null);
      });
    });
  });
  // the capacity picture: what lies along x, and what the colour says
  document.querySelectorAll('.axis-switch').forEach(function (sw) {
    const g = document.getElementById(sw.dataset.fig);
    sw.querySelectorAll('button').forEach(function (b) {
      b.addEventListener('click', function () {
        if (!g || !g.data || !g.layout.meta) return;
        const M = g.layout.meta, key = b.dataset.key, idx = [], vals = [], lay = {};
        press(b, 'button[data-kind="' + b.dataset.kind + '"]');
        if (b.dataset.kind === 'x') {
          g.data.forEach(function (t, i) { if (t.meta && t.meta.xs) { idx.push(i); vals.push(t.meta.xs[key]); } });
          Plotly.restyle(g, {x: vals}, idx);
          const a = M.x[key];
          Object.keys(g.layout).filter(function (k) { return /^xaxis\d*$/.test(k); }).forEach(function (k) {
            lay[k + '.type'] = a.type; lay[k + '.tickvals'] = a.tickvals; lay[k + '.ticktext'] = a.ticktext;
            lay[k + '.title.text'] = a.title; lay[k + '.autorange'] = true;
          });
        } else {
          g.data.forEach(function (t, i) { if (t.meta && t.meta.cs) { idx.push(i); vals.push(t.meta.cs[key]); } });
          Plotly.restyle(g, {'marker.color': vals}, idx);
          const c = M.colour[key];
          Object.assign(lay, {'coloraxis.cmin': c.cmin, 'coloraxis.cmax': c.cmax,
            'coloraxis.colorbar.tickvals': c.tickvals, 'coloraxis.colorbar.ticktext': c.ticktext,
            'coloraxis.colorbar.title.text': c.title});
        }
        Plotly.relayout(g, lay);
      });
    });
  });
  window.addEventListener('resize', function () {
    const open = document.querySelector('.tab-panel:not([hidden])');
    if (open) resizeIn(open);
  });

  document.addEventListener('keydown', function (e) {
    if (!drawer) return;
    if (e.key === 'Escape' && !drawer.hidden) {
      try { history.replaceState(null, '', location.pathname + location.search); } catch (err) {}
      show('');
    }
  });
  if (drawer) document.getElementById('drawer-close').addEventListener('click', function (e) {
    e.preventDefault();
    try { history.replaceState(null, '', location.pathname + location.search); } catch (err) {}
    show('');
  });
  // cost: a clicked trial beside the trials of about the same compute
  const costFig = document.getElementById('cost-fig');
  const same = document.getElementById('same-flops');
  function median(v) {
    const s = v.slice().sort(function (a, b) { return a - b; }), n = s.length;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }
  function esc(t) {
    return String(t).replace(/[&<>"']/g, function (c) {
      return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
    });
  }
  function groupBy(items, k) {
    const out = {};
    items.forEach(function (q) { (out[q[k]] = out[q[k]] || []).push(q); });
    return Object.keys(out).map(function (key) {
      const sc = out[key].map(function (q) { return q[1]; });
      return {key: key, n: sc.length, med: median(sc), best: Math.max.apply(null, sc), items: out[key]};
    }).sort(function (a, b) { return b.med - a.med; });
  }
  function fl(v) {
    const u = [[1e15, 'P'], [1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k']];
    for (const [d, s] of u) if (v >= d) return (v / d).toPrecision(2).replace(/\.0$/, '') + ' ' + s;
    return String(v);
  }
  let costShapes = null;
  function showSame(i) {
    const M = costFig.layout.meta, P = M.points, me = P[i];
    if (!me) return;
    const lo = me[0] / M.near, hi = me[0] * M.near;
    const near = P.filter(function (q) { return q[0] >= lo && q[0] <= hi; });
    if (costShapes === null) costShapes = (costFig.layout.shapes || []).slice();
    Plotly.relayout(costFig, {shapes: costShapes.concat([{type: 'rect', xref: 'x', yref: 'paper', x0: lo, x1: hi,
      y0: 0, y1: 1, fillcolor: 'rgba(196,58,20,0.08)', line: {width: 0}, layer: 'below'}]),
      annotations: (costFig.layout.annotations || []).filter(function (a) { return !a.name; }).concat([{
        name: 'me', x: Math.log10(me[0]), y: me[1], xref: 'x', yref: 'y', text: '', showarrow: true,
        arrowhead: 0, arrowcolor: '#c43a14', arrowwidth: 2, ax: 0, ay: -28}])});
    const rowsOf = groupBy(near, 2).map(function (g) {
      const subs = groupBy(g.items, 5).slice(0, 6).map(function (t) {
        return '<tr class="sub"><th>' + esc(t.key) + '</th><td>' + t.n + '</td><td>' + t.med.toFixed(3) +
          '</td><td>' + t.best.toFixed(3) + '</td></tr>';
      }).join('');
      return '<tr class="enc' + (g.key === me[2] ? ' mine' : '') + '"><th>' + esc(g.key) + '</th><td>' + g.n +
        '</td><td>' + g.med.toFixed(3) + '</td><td>' + g.best.toFixed(3) + '</td></tr>' + subs;
    }).join('');
    const link = me[4] in D ? '<a href="#' + encodeURIComponent(me[4]) + '">' + esc(me[4]) + '</a>' : esc(me[4] || 'handed-out search');
    same.innerHTML = '<p class="me"><b>' + esc(me[3]) + '</b> · ' + link + '<br><span class="num">' +
      me[1].toFixed(3) + '</span> at <span class="num">' + fl(me[0]) + '</span> FLOPs · ' + esc(me[2]) +
      ' · ' + esc(me[6]) + '<br><span class="chip">' + esc(me[5]).split(', ').join('</span><span class="chip">') +
      '</span></p><h4>' + near.length + ' trials of about the same compute (' + fl(lo) + '–' + fl(hi) + ')</h4>' +
      '<table><thead><tr><th>' + esc(M.group || 'encoder') + ', then what the ideas investigated</th><th>n</th><th>median</th><th>best</th>' +
      '</tr></thead><tbody>' + rowsOf + '</tbody></table>';
  }
  if (costFig && costFig.on && same) {
    costFig.on('plotly_click', function (ev) {
      const p = ev.points && ev.points[0];
      if (p && typeof p.customdata === 'number') showSame(p.customdata);
    });
  }
  // the front page: a model picked in the list, in the picture or by its mark opens below
  const modelData = document.getElementById('hl-models');
  if (modelData) {
    const models = JSON.parse(modelData.textContent);
    const frontFig = document.getElementById('front-fig');
    const detail = document.getElementById('hl-detail');
    const pickModel = function (key, reveal) {
      const m = models[key];
      if (!m) return;
      document.getElementById('hl-model').innerHTML = m.html;
      document.querySelectorAll('[data-model]').forEach(function (el) {
        el.classList.toggle('picked', el.dataset.model === key);
      });
      const div = detail.querySelector('.hl-curves');
      if (div && m.fig && window.Plotly) {
        div.style.height = (m.fig.layout.height || 250) + 'px';
        Plotly.newPlot(div, m.fig.data, Object.assign({}, m.fig.layout, {autosize: true, width: null}), CONFIG);
      } else if (div) {
        div.innerHTML = '<p class="note">This run logged no curve.</p>';
      }
      if (frontFig && frontFig.data && window.Plotly) {
        const labels = frontFig.data.findIndex(function (t) { return t.meta === 'labels'; });
        const ring = frontFig.data.findIndex(function (t) { return t.meta === 'picked'; });
        const i = labels < 0 ? -1 : frontFig.data[labels].customdata.indexOf(key);
        if (ring >= 0) Plotly.restyle(frontFig, {
          x: [[i < 0 ? null : frontFig.data[labels].x[i]]], y: [[i < 0 ? null : frontFig.data[labels].y[i]]]
        }, [ring]);
      }
      if (reveal && detail.getBoundingClientRect().top > window.innerHeight - 260) {
        detail.scrollIntoView({behavior: 'smooth', block: 'start'});
      }
    };
    document.querySelectorAll('[data-model]').forEach(function (el) {
      const outside = !detail.contains(el);
      el.addEventListener('click', function () { pickModel(el.dataset.model, outside); });
      el.addEventListener('keydown', function (e) {
        if (el.tagName === 'BUTTON' || (e.key !== 'Enter' && e.key !== ' ')) return;
        e.preventDefault(); pickModel(el.dataset.model, outside);
      });
    });
    if (frontFig && frontFig.on) frontFig.on('plotly_click', function (ev) {
      const p = ev.points && ev.points.find(function (q) { return typeof q.customdata === 'string' && q.customdata in models; });
      if (p) pickModel(p.customdata, true);
    });
    pickModel('best' in models ? 'best' : Object.keys(models)[0], false);
  }
  window.addEventListener('hashchange', fromHash);
  window.addEventListener('resize', function () { drawLinks(); drawTree(); });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { drawLinks(); drawTree(); });
  // the page of another metric opens on the tab and the goal this one stands on
  const asked = new URLSearchParams(location.search);
  function standsOn() {
    const tab = document.querySelector('.tab[aria-selected=true]');
    const theme = document.querySelector('.theme-tab[aria-selected=true]');
    return {tab: tab ? tab.id.slice(4) : '', theme: theme ? theme.dataset.theme : ''};
  }
  document.querySelectorAll('.switch.metrics a').forEach(function (a) {
    a.addEventListener('click', function () {
      const at = standsOn(), q = new URLSearchParams();
      if (at.tab) q.set('tab', at.tab);
      if (at.theme) q.set('theme', at.theme);
      a.href = a.getAttribute('href').split('?')[0] + '?' + q.toString();
    });
  });
  const opening = document.querySelector('.tab').id.slice(4);
  let start = asked.get('tab') || opening, theme = '';
  try { theme = localStorage.getItem('class-theme') || ''; } catch (e) {}
  theme = asked.get('theme') || theme;
  if (!document.getElementById('tab-' + start)) start = opening;
  openTab(start);
  const goal = Array.from(document.querySelectorAll('.theme-tab')).find(function (b) { return b.dataset.theme === theme; });
  if (goal) goal.click();
  drawLinks(); drawTree();
  fromHash();
})();
"""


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


CSS = """
:root{--paper:#f2f3ef;--ink:#111;--muted:#5a544d;--rule:#d6d9d1;--surface:#e8eae3;
--blue:#1d5a73;--blue-wash:#c9dde4;--orange:#c43a14;--orange-wash:#f3cdbf;--green:#1c6b48;
--sans:Outfit,'Segoe UI',Helvetica,Arial,sans-serif;--mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
color-scheme:light}
*{box-sizing:border-box}
html{scroll-padding-top:24px}
body{margin:0;background:var(--paper);color:var(--ink);font:400 17px/1.5 var(--sans);
-webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums}
::selection{background:var(--blue-wash);color:var(--ink)}
a{color:var(--blue);text-underline-offset:3px}
a:focus-visible,button:focus-visible,summary:focus-visible{outline:2px solid var(--blue);outline-offset:3px;border-radius:4px}
html,body{height:100%}
body{display:flex;flex-direction:column;overflow:hidden}
header.top{flex:none;padding:16px 28px 0;border-bottom:1px solid var(--rule)}
.title-row{display:flex;align-items:baseline;justify-content:space-between;gap:24px;flex-wrap:wrap}
h1{font-weight:500;font-size:30px;line-height:1.15;letter-spacing:-0.015em;margin:0;text-wrap:balance}
.yardstick{margin:0;font-size:16px;color:var(--muted);max-width:62ch}
.yardstick b{color:var(--ink);font-weight:500}
nav.tabs{display:flex;gap:4px;margin-top:10px;overflow-x:auto;scrollbar-width:thin}
.tab{font:500 16px/1.2 var(--sans);color:var(--muted);background:none;border:0;border-bottom:3px solid transparent;
padding:10px 14px 9px;cursor:pointer;white-space:nowrap;display:flex;gap:8px;align-items:baseline}
.tab .goal{font:400 13px var(--mono);color:var(--muted)}
.tab:hover{color:var(--ink)}
.tab[aria-selected=true]{color:var(--ink);border-bottom-color:var(--blue)}
main{flex:1;min-height:0;display:flex;flex-direction:column}
.tab-panel{flex:1;min-height:0;display:flex;flex-direction:column;padding:14px 28px 0}
.tab-panel[hidden]{display:none}
.panel-head{flex:none;display:flex;align-items:baseline;gap:24px;flex-wrap:wrap;margin-bottom:8px}
.caption{margin:0;font-size:17px;max-width:96ch}
.caption b{font-weight:500}
details.how{font-size:15px;color:var(--muted)}
details.how[open]{flex-basis:100%}
details.how p{max-width:96ch;margin:6px 0 0}
.panel-body{flex:1;min-height:0;position:relative}
.panel-body.scroll{overflow:auto;padding-bottom:24px}
footer{flex:none;border-top:1px solid var(--rule);padding:6px 28px;font-size:14px;color:var(--muted)}
footer summary{color:var(--muted)}
footer .source{margin:6px 0 4px}

/* what the class investigated: a rail of goals, the evidence, the ideas */
.themes{display:grid;grid-template-columns:250px minmax(0,1fr) minmax(320px,30%);gap:0 24px;height:100%}
.theme-rail{display:flex;flex-direction:column;gap:2px;overflow-y:auto;border-right:1px solid var(--rule);padding-right:12px}
.theme-tab{all:unset;cursor:pointer;display:grid;grid-template-columns:42px 1fr;gap:2px 8px;padding:12px 10px;border-radius:6px}
.theme-tab .goal{grid-row:span 2;font-size:15px;color:var(--blue);padding-top:2px}
.theme-tab .ttl{font-size:16px;line-height:1.3}
.theme-tab .cnt{font-size:14px;color:var(--muted)}
.theme-tab:hover{background:var(--surface)}
.theme-tab[aria-selected=true]{background:var(--blue-wash)}
.theme-tab:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.theme-panel{display:contents}
.theme-panel[hidden]{display:none}
.theme-evidence{min-width:0;min-height:0}
.theme-ideas{overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding:0 4px 24px 0}
.tstudent{border:1px solid var(--rule);border-radius:8px;background:#fbfbf8;transition:border-color .15s,box-shadow .15s}
.tstudent.on{border-color:var(--orange);box-shadow:inset 4px 0 0 var(--orange)}
.tstudent .pick{all:unset;box-sizing:border-box;cursor:pointer;display:flex;justify-content:space-between;align-items:baseline;
gap:10px;width:100%;padding:9px 12px 4px}
.tstudent .pick b{font-weight:500;font-size:16px}
.tstudent .pick span{font-size:14px;color:var(--muted)}
.tstudent .pick:hover b{color:var(--orange)}
.tstudent .pick:focus-visible{outline:2px solid var(--blue);outline-offset:-2px;border-radius:8px}
.tstudent ul{list-style:none;margin:0;padding:0 6px 6px}
.tstudent li a{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px;align-items:baseline;padding:5px 6px;
border-radius:6px;color:var(--ink);text-decoration:none}
.tstudent li a:hover{background:var(--surface)}
.tstudent li .idea-name{font-size:13px}
.tstudent li .num{grid-row:span 2;font-size:15px}
.tstudent li .chips{grid-column:1}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{display:inline-block;font-size:13px;line-height:1.5;border-radius:4px;padding:0 7px;background:var(--blue-wash);color:#0c3445}
.switch{display:flex;align-items:center;flex-wrap:wrap;gap:6px;font-size:15px;color:var(--muted);margin:0 0 4px}
.switch button{font:15px var(--sans);border:1px solid var(--rule);background:#fbfbf8;color:var(--ink);border-radius:6px;
padding:3px 10px;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.switch button[aria-pressed=true]{background:var(--blue-wash);border-color:var(--blue)}
.switch.metrics{margin:8px 0 2px}
.switch.metrics a{font:15px var(--sans);border:1px solid var(--rule);background:#fbfbf8;color:var(--ink);
border-radius:6px;padding:2px 10px;text-decoration:none}
.switch.metrics a[aria-current=page]{background:var(--blue-wash);border-color:var(--blue)}
.by-class{display:flex;flex-wrap:wrap;gap:0 10px;font-size:13px;color:var(--muted);align-items:baseline}
.by-class i{font-style:normal;font-weight:500;color:var(--ink)}
.switch button i{width:14px;height:4px;border-radius:2px;display:inline-block}
.switch .gap{width:18px}
.switch .floor{display:inline-flex;align-items:center;gap:6px;color:var(--ink)}
.switch .floor input{font:15px var(--mono);width:64px;padding:3px 6px;border:1px solid var(--rule);border-radius:6px;background:#fbfbf8}
.switch i.dash{width:26px;height:0;border-radius:0;border-top:3px solid var(--ink)}
.switch i.dash.d1{border-top-style:dashed}.switch i.dash.d2{border-top-style:dotted}
.switch i.dash.d3{border:0;height:3px;width:30px;background:linear-gradient(90deg,var(--ink) 0 11px,transparent 11px 15px,var(--ink) 15px 18px,transparent 18px 22px,var(--ink) 22px)}
.switch i.dash.d4{border-top-style:dashed;width:34px}.switch i.dash.d5{border-top-style:double}
.theme-evidence.scroll{overflow-y:auto;padding-right:6px}
.ctx-wrap{margin:14px 0 28px;font-size:15px}
.ctx-table{border-collapse:collapse;margin:14px 0 6px;font-size:14px;width:min(100%,780px)}
.ctx-table th,.ctx-table td{text-align:right;padding:4px 0 4px 16px;border-bottom:1px solid var(--rule);font-weight:400}
.ctx-table thead th{color:var(--muted);font-size:13px}
.ctx-table thead th:first-child{text-align:left;padding-left:0;font:500 15px var(--mono);color:var(--ink)}
.ctx-table tbody th{text-align:left;padding-left:14px;font-family:var(--mono);font-size:13px}
.ctx-table td{font-family:var(--mono)}
.ctx-table tr.search th{padding:12px 0 4px;font-family:var(--sans);font-size:15px;font-weight:500;border-bottom:0}
.ctx-table tr.search a{color:var(--ink)}
.ctx-table .idea-name{font-family:var(--mono);font-size:13px;font-weight:400}
.ctx-table .ctx{display:block;font-weight:400;font-size:13px;color:var(--muted);line-height:1.45;max-width:78ch}
.hl{display:grid;grid-template-columns:minmax(320px,2fr) minmax(0,3fr);gap:8px 44px;align-items:start;padding-bottom:28px}
.hl h3{margin:10px 0 6px}
.hl .note{color:var(--muted);font-size:14px;margin:4px 0 8px;max-width:110ch}
.hl section{min-width:0}
.hl-wide{grid-column:1/-1}
.hl-score{font-size:17px;margin:6px 0 0}
.hl-score .num{font-size:44px;font-weight:500;letter-spacing:-0.02em;margin-right:6px}
.hl-score .of,.hl .of{color:var(--muted)}
.hl-who{margin:2px 0 6px;font-size:16px}
.hl-who a,.hl-table a{font-family:var(--mono);font-size:14px}
.hl .chips{margin:8px 0 0}
.hl-table{border-collapse:collapse;font-size:14px;margin:14px 0 0;width:100%}
.hl-table th,.hl-table td{text-align:right;padding:5px 0 5px 14px;border-bottom:1px solid var(--rule);font-weight:400;vertical-align:top}
.hl-table thead th{color:var(--muted);font-size:13px;vertical-align:bottom}
.hl-table td{font-family:var(--mono)}
.hl-table td b{font-weight:500}
.hl-table th[scope=row],.hl-table thead th:first-child,.hl-table.front thead th:last-child{text-align:left}
.hl-table.chain th[scope=row]{padding-left:0}
.hl-table .ctx{display:block;font-size:13px;color:var(--muted);line-height:1.4;max-width:64ch}
.hl .gaps{list-style:none;margin:0;padding:0 16px 0 64px;display:grid;gap:0 24px;font-size:14px;color:var(--muted)}
.hl .gaps b{font-weight:500;color:var(--ink)}
.hl-table.models tbody tr{cursor:pointer}
.hl-table.models tbody tr:hover{background:var(--surface)}
.hl-table.models tbody tr.picked{background:var(--blue-wash)}
.hl-table.models td:first-child{padding-left:6px;text-align:left}
.hl .dot{display:inline-block;min-width:22px;line-height:22px;border-radius:11px;background:var(--orange);color:#fff;text-align:center;font:12px var(--mono);padding:0}
.hl .dot.star{background:var(--ink)}
.hl button.dot{border:0;cursor:pointer}
.hl button.dot.picked{outline:2.5px solid var(--ink);outline-offset:2px}
.hl-made{border-collapse:collapse;font-size:14px;margin:6px 0 0}
.hl-made th,.hl-made td{padding:4px 5px;text-align:center;font-weight:400;border-bottom:1px solid var(--rule)}
.hl-made thead th{border-bottom:0;padding-bottom:6px}
.hl-made th[scope=row]{text-align:left;font-family:var(--mono);font-size:13px;padding-right:12px;white-space:nowrap}
.hl-made td{font-family:var(--mono);font-size:13px}
.hl-made td.sw{color:var(--rule);font-size:16px;line-height:1}
.hl-made td.sw.on{color:var(--blue)}
.hl-made td.end{text-align:left;font-family:var(--sans);color:var(--muted);padding-left:14px;white-space:nowrap}
.hl-made td.end b{font-weight:500;color:var(--ink)}
.hl-made tr.adds th{font-family:var(--sans)}
.hl-detail{border-top:2px solid var(--ink);margin-top:22px;padding-top:12px;scroll-margin-top:8px}
.hl-pick{display:flex;flex-wrap:wrap;align-items:center;gap:7px}
.hl-pick span{color:var(--muted);font-size:14px;margin-right:6px}
.hl-model{display:grid;grid-template-columns:minmax(320px,2fr) minmax(0,3fr);gap:8px 44px;align-items:start;margin-top:6px}
.hl-model>div{min-width:0}
.hl-model h3{font-size:19px;font-weight:500}
.hl-model h3 a{font-family:var(--mono);font-size:17px;font-weight:400}
.hl-model h4{margin:10px 0 4px;font-size:15px;font-weight:500}
.hl-model dl.words{display:grid;grid-template-columns:84px minmax(0,1fr);gap:6px 14px;margin:14px 0 0;font-size:15px}
.hl-model dl.words dt{color:var(--muted);font-size:14px;padding-top:2px}
.hl-model dl.words dd{margin:0;max-width:68ch}
.hl-model .layers{font:12px/1.5 var(--mono);color:var(--muted);margin:6px 0;overflow-wrap:anywhere}
.hl-model details summary{cursor:pointer;color:var(--muted);font-size:14px}
.hl-model .arch-key{font:13px var(--mono);border-radius:4px;padding:0 6px;border:1.5px solid var(--blue);background:var(--blue-wash);color:#0c3445}
.hl-model .arch-key.off{border:1.5px dashed var(--muted);background:none;color:var(--muted);text-decoration:line-through}
ol.arch{list-style:none;display:flex;flex-wrap:wrap;align-items:stretch;gap:12px 24px;margin:8px 0 8px 20px;padding:0}
ol.arch li{position:relative}
ol.arch li+li::before{content:'→';position:absolute;left:-20px;top:50%;transform:translateY(-50%);color:var(--muted);font-size:15px}
ol.arch li.stage{display:flex;flex-direction:column;justify-content:center;border:1.5px solid var(--ink);border-radius:6px;padding:5px 10px;background:var(--paper)}
ol.arch li.stage b{font:500 14px var(--mono)}
ol.arch li.stage span{font:12px var(--mono);color:var(--muted)}
ol.arch li.stage.on{background:var(--blue-wash);border-color:var(--blue)}
ol.arch li.stage.off{border:1.5px dashed var(--muted);opacity:.62}
ol.arch li.stage.off b{font-weight:400;text-decoration:line-through}
ol.arch li.stage.maybe{border-style:dotted}
ol.arch li.loop{flex:0 0 calc(100% - 24px);border:1.5px solid var(--muted);border-radius:9px;padding:16px 10px 9px 12px;margin:4px 0}
ol.arch li.loop>.times{position:absolute;top:-11px;left:10px;background:var(--paper);padding:0 6px;font:500 13px var(--mono)}
ol.arch li.loop>.times i{font-style:normal;font-weight:400;color:var(--muted);margin-left:6px}
ol.arch li.loop>ol{list-style:none;display:flex;flex-wrap:wrap;align-items:stretch;gap:12px 24px;margin:0;padding:0}
ol.arch li.loop>ol>li.loop{flex-basis:auto}
@media (max-width:1100px){.hl,.hl-model{grid-template-columns:1fr}.hl .gaps{grid-template-columns:1fr!important;padding-left:0}}
.common{font-size:15px;padding:4px 0 28px}
.common h3{margin:14px 0 4px}
.common .me{margin:0 0 10px}
.common .of{color:var(--muted)}
.common-grid{display:grid;grid-template-columns:minmax(0,auto) minmax(0,1fr);gap:8px 40px;align-items:start}
.common table{border-collapse:collapse;font-size:14px}
.common th,.common td{text-align:right;padding:4px 0 4px 14px;border-bottom:1px solid var(--rule);font-weight:400}
.common thead th{color:var(--muted);font-size:13px;vertical-align:bottom}
.common th:first-child,.common .vals{text-align:left}
.common th:first-child{padding-left:0}
.common td{font-family:var(--mono)}
.common tbody th{font-family:var(--mono);font-size:13px}
.common .val{display:inline-block;margin:0 18px 0 0;white-space:nowrap}
.common .val b{font-weight:500}
@media (max-width:1100px){.common-grid{grid-template-columns:1fr}}
.theme-evidence{display:flex;flex-direction:column}
.theme-evidence .js-plotly-plot{flex:none}
h2{font-weight:500;font-size:28px;line-height:1.2;letter-spacing:-0.01em;margin:0 0 8px;text-wrap:balance}
h3{font-weight:500;font-size:17px;margin:28px 0 6px}
.lede{font-size:17px;line-height:1.4;margin:4px 0 0;color:var(--muted)}
.lede b{font-weight:500}
.source{color:var(--muted);font-size:15px;max-width:80ch;margin:0}
.source code,.lead code,.note code{font-family:var(--mono);font-size:.86em;color:var(--blue)}
.lead{color:var(--muted);max-width:76ch;margin:0 0 20px}
.lead b{color:var(--ink);font-weight:500}
.missing{color:var(--muted);background:var(--surface);border-radius:6px;padding:12px 16px;margin:8px 0}
.num,.idea-name,.pm{font-family:var(--mono)}
.key{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:15px;color:var(--muted);margin:0 0 16px;padding:0;list-style:none}
.key li{display:flex;align-items:center;gap:8px}
.key svg{flex:none}

/* lanes: one row per student, one column per day */
.lanes-wrap{padding:4px 0 12px;overflow-x:auto}
.lanes{position:relative;display:grid;grid-template-columns:max-content max-content;column-gap:32px;
width:max-content;min-width:100%}
.lanes svg.links{position:absolute;inset:0;pointer-events:none;overflow:visible;z-index:2}
.lane-label{padding:10px 0;border-bottom:1px solid var(--rule);display:flex;flex-direction:column;gap:2px}
.lane-label b{font-weight:500;font-size:16px;white-space:nowrap}
.lane-label span{color:var(--muted);font-size:14px}
.cell{padding:8px 0;border-bottom:1px solid var(--rule);display:flex;gap:8px 40px;align-items:flex-start}
.cell a.idea{width:250px;flex:none}
/* the tree: an idea right of the idea it builds on */
.tree-wrap{padding:4px 0 16px;overflow-x:auto}
.tree{position:relative;display:grid;grid-auto-columns:238px;column-gap:48px;row-gap:12px;
width:max-content;align-items:start;padding:2px 24px 2px 2px}
.tree svg.links{position:absolute;inset:0;pointer-events:none;overflow:visible;z-index:2}
.tree svg.links.over{z-index:4}
.tree a.idea{border-left:5px solid var(--who);transition:opacity .15s,border-color .15s,box-shadow .15s}
.tree.lit a.idea:not(.lit){opacity:.28}
.tree.lit svg.links path:not(.on){opacity:.15}
.idea-who{display:flex;align-items:center;gap:6px;font-size:14px;font-weight:500}
.idea-who i,.who-key i{width:10px;height:10px;border-radius:50%;flex:none;display:inline-block}
.who-key{margin-bottom:12px}
.who-key button{display:flex;align-items:center;gap:6px;font:inherit;font-size:14px;color:var(--ink);
background:none;border:1px solid var(--rule);border-radius:999px;padding:2px 10px;cursor:pointer}
.who-key button[aria-pressed=true]{background:var(--surface);border-color:var(--ink)}
.arrange{margin:0 0 12px}
.arranged[hidden]{display:none}

a.idea{position:relative;z-index:3;display:flex;flex-direction:column;gap:4px;background:#fbfbf8;
border:1px solid var(--rule);border-radius:8px;padding:7px 10px;color:var(--ink);text-decoration:none;
box-shadow:0 1px 2px rgba(17,17,17,.05);transition:border-color .15s,box-shadow .15s}
a.idea:hover{border-color:var(--blue);box-shadow:0 4px 14px rgba(17,17,17,.08)}
a.idea.on{border-color:var(--blue);box-shadow:0 0 0 2px var(--blue)}
.idea-head{display:flex;justify-content:space-between;gap:10px;align-items:baseline}
.idea-name{font-size:13px;color:var(--muted)}
.idea-time{font-size:13px;color:var(--muted);white-space:nowrap}
.res{font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;gap:0 8px;align-items:baseline}
.res b.num{font-size:16px;font-weight:500;color:var(--ink)}
.q{font-size:16px;line-height:1.35}
.tag{align-self:flex-start;font-size:12px;line-height:1.5;border-radius:4px;padding:1px 7px;background:var(--surface);color:var(--muted)}
.tag.cross{background:var(--orange-wash);color:#7a2410;font-weight:500}
ul.found{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:2px;font-size:15px;line-height:1.35;color:var(--muted)}
ul.found li.final{color:var(--ink);font-size:15px}
ul.found li.final b{font-weight:500;font-size:20px}
ul.found .pm{font-size:14px;color:var(--muted)}
ul.found li.diff{color:var(--ink)}
ul.found li.diff .num{font-weight:500}
svg.links path{fill:none;stroke-linecap:round}
svg.links path.own{stroke:#9a958d;stroke-width:1.6}
svg.links path.cross{stroke:var(--orange);stroke-width:3}
svg.links path.second{stroke-dasharray:6 5;opacity:.85}
svg.links path.on{stroke-width:3.4}
svg.links path.own.on{stroke:var(--blue)}
.head-own{fill:#9a958d}.head-cross{fill:var(--orange)}

.drawer dl.words{display:grid;grid-template-columns:84px minmax(0,1fr);gap:6px 14px;margin:0}
.drawer dl.words dt{color:var(--muted);font-size:14px;padding-top:2px}
.drawer dl.words dd{margin:0;max-width:68ch}

.figure-note{color:var(--muted);font-size:14px;margin:4px 0 0}
.table-wrap{overflow-x:auto}
table.effort{border-collapse:collapse;font-size:16px;min-width:640px}
table.effort th,table.effort td{padding:9px 18px 9px 0;border-bottom:1px solid var(--rule);text-align:right}
table.effort thead th{font-weight:500;color:var(--muted);font-size:14px;vertical-align:bottom}
table.effort th[scope=row],table.effort thead th:first-child{text-align:left;font-weight:500}
table.effort td{font-family:var(--mono);font-size:15px}
table.effort tr.teacher th,table.effort tr.teacher td{color:var(--muted);font-weight:400;border-top:1px dashed var(--rule);padding-top:14px}
.cost-wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(300px,26%);gap:0 24px;height:100%}
.cost-plot{min-width:0;min-height:0}
.same{overflow-y:auto;font-size:15px;padding:0 4px 24px 0}
.same .me{margin:0 0 10px;line-height:1.6}
.same .me b{font-weight:500}
.same h4{font-weight:500;font-size:15px;margin:12px 0 6px}
.same table{border-collapse:collapse;width:100%;font-size:14px}
.same th,.same td{text-align:right;padding:4px 0 4px 10px;border-bottom:1px solid var(--rule);font-weight:400}
.same thead th{color:var(--muted);font-size:13px;vertical-align:bottom}
.same th:first-child{text-align:left;padding-left:0}
.same td{font-family:var(--mono)}
.same tr.enc th{font-weight:500;padding-top:10px}
.same tr.mine th{color:var(--orange)}
.same tr.sub th{padding-left:14px;color:var(--muted)}
p,li,dd,.caption{text-wrap:pretty}

/* the drawer: one idea */
.drawer{position:fixed;top:0;right:0;bottom:0;width:min(640px,100vw);background:var(--paper);
border-left:1px solid var(--rule);box-shadow:-12px 0 32px rgba(17,17,17,.12);z-index:10;display:flex;flex-direction:column}
.drawer[hidden]{display:none}
#fig-trials,#fig-lines,#fig-curves{position:relative;width:100%;overflow:hidden}
.drawer-bar{display:flex;justify-content:flex-end;padding:12px 20px 0}
.close{font-size:15px;color:var(--ink);border:1px solid var(--rule);border-radius:6px;padding:4px 12px;text-decoration:none;background:#fbfbf8}
.close:hover{border-color:var(--ink)}
.drawer-body{overflow-y:auto;padding:4px 28px 40px}
.drawer h2{font-family:var(--mono);font-size:22px;font-weight:400;margin:0}
.drawer .meta{color:var(--muted);margin:2px 0 16px;font-size:15px}
.drawer .note{color:var(--muted);font-size:14px;margin:0}
dl.kv{display:grid;grid-template-columns:84px minmax(0,1fr);gap:8px 14px;font-size:15px;margin:0}
dl.kv dt{color:var(--muted);font-size:14px}
dl.kv dd{margin:0;min-width:0}
dl.kv code{font-family:var(--mono);font-size:13px;overflow-wrap:anywhere;color:var(--blue)}
.chips span{display:inline-block;background:var(--surface);border-radius:4px;padding:1px 7px;margin:2px 4px 2px 0;font:13px var(--mono)}
.chips .on{background:var(--blue-wash);color:#0c3445}
.chips .off{color:var(--muted);text-decoration:line-through}
details pre{background:var(--surface);border-radius:6px;padding:10px 12px;font:12px/1.5 var(--mono);overflow:auto;max-height:360px}
summary{cursor:pointer;color:var(--blue)}
@media (max-width:1100px){
 .cost-wrap{grid-template-columns:1fr;grid-template-rows:minmax(0,1fr) auto}.same{max-height:36vh}
 .themes{grid-template-columns:200px minmax(0,1fr);grid-template-rows:minmax(0,1fr) auto}
 .theme-ideas{grid-column:1/-1;max-height:40vh}
}
@media (max-width:760px){
 body{overflow:auto;display:block}html,body{height:auto}
 header.top,.tab-panel,footer{padding-left:16px;padding-right:16px}h1{font-size:24px}
 .tab-panel{min-height:80vh}
 .themes{display:flex;flex-direction:column}.theme-rail{flex-direction:row;overflow-x:auto;border:0}
 .theme-evidence{height:460px}
 .lanes{grid-template-columns:1fr}.lane-label{border-bottom:0;padding-bottom:0}
 .drawer-body{padding:4px 16px 32px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
"""


def key_line(second: bool = False) -> str:
    """What the links between cards mean; with `second`, also the link to the second
    idea an idea builds on."""
    own = ("<svg width='34' height='10' aria-hidden='true'><path d='M1 5H31' stroke='#9a958d' stroke-width='1.6'/>"
           "<path d='M27 1L33 5L27 9z' fill='#9a958d'/></svg>")  # fmt: skip
    cross = ("<svg width='34' height='10' aria-hidden='true'><path d='M1 5H31' stroke='#c43a14' stroke-width='3'/>"
             "<path d='M27 1L33 5L27 9z' fill='#c43a14'/></svg>")  # fmt: skip
    return (
        "<ul class='key'>"
        f"<li>{own}a student builds on their own idea</li>"
        f"<li>{cross}a student builds on a classmate’s idea</li>"
        + (
            "<li><svg width='34' height='10' aria-hidden='true'><path d='M1 5H33' stroke='#9a958d' "
            "stroke-width='2.4' stroke-dasharray='6 5'/></svg>dashed: the second idea it builds on</li>"
            if second
            else ""
        )
        + "</ul>"
    )


def class_summary(df: pd.DataFrame, ids: pd.DataFrame, eds: pd.DataFrame) -> str:
    """The page's opening sentence: students, ideas, days, building on a classmate,
    and trials."""
    own = ids[ids.author != COURSE]
    by = {r.name: r for r in rows(ids)}
    on_classmate = sum(
        1 for e in rows(eds)
        if e.parent in by and by[e.parent].author != COURSE and not is_teacher(by[e.parent].author)
        and lane_of(by[e.parent]) != lane_of(by[e.child])
    )  # fmt: skip
    days = {w.date() for w in (moment(r.start) for r in rows(own)) if w is not None}
    trials = df[df.role == "trial"]
    n_students = len(students(df))
    text = (
        f"<b>{plural(n_students, 'student')}</b> handed in <b>{plural(len(own), 'idea')}</b>"
        + (f" over {plural(len(days), 'day')}" if days else "")
        + f"; <b>{on_classmate}</b> {'builds' if on_classmate == 1 else 'build'} on a classmate’s idea."
        f" They ran {plural(len(trials), 'trial')}, {int((trials.status == 'COMPLETE').sum())} to the end."
    )
    return f"<p class='lede'>{text}</p>"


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
) -> str:
    """The page of `lesson` from `df` (`runs_frame`). `family` names the metrics this
    page stands among (`metric_family`): with more than one, the header links the page
    of each (`metric_file`). `source` names where the runs came
    from, `submitted` how many submission files `df` was read from: `runs_frame` keeps
    every one but a handed-out notebook's earlier executions, so the difference is
    named as those. The `teacher`'s runs are drawn as the teacher's (`as_teacher`).
    `plotly` is `inline` (plotly.js inside the page, which then opens from disk with no
    network) or `cdn` (`plotly_script`). `course`, when given, is the address of the
    course's start page, linked above the title (`course_link`)."""
    elsewhere = elsewhere or {}
    df = as_teacher(df, teacher)
    cmp = comparisons(df)
    noise = class_noise(df)
    ids = ideas(df, cmp)
    if "final_classes" in cmp:  # the final of every idea, per class
        per = {(c.student, c.study): c.final_classes for c in rows(cmp)}
        ids["final_classes"] = [per.get((r.student, r.study)) for r in rows(ids)]
    eds = edges(ids, noise)
    pooled = all_trials(df)
    family = list(family)
    reads_on = ""
    if len(family) > 1:
        reads_on = (
            "<nav class='switch metrics' aria-label='The metric the page reads'><span>read on</span>"
            + "".join(
                f"<a href='{esc(metric_file(m, family))}'"
                f"{" aria-current='page'" if m == metric else ''}>{esc(m.replace('/', ' '))}</a>"
                for m in family
            )
            + "</nav>"
        )
    tags = {r.name: idea_tags(df, r) for r in rows(ids)}

    other = [m for m in others if m != metric and "/" not in m]
    per_class: dict[str, int] = {}
    for m in others:
        head, _, _ = m.partition("/")
        if "/" in m:
            per_class[head] = per_class.get(head, 0) + 1
    other += [
        f"{head} per class ({n} classes, as {head}/<class>)"
        for head, n in per_class.items()
    ]
    reads = (
        f" The runs also log {esc(', '.join(other))}; read one with "
        f"<code>make dashboard LESSON={lesson} METRIC=&lt;name&gt;</code>."
        if other
        else ""
    )
    tabs: list[tuple[str, str, str, str]] = []  # (id, label, goal, html)
    front_page = highlights_view(df, ids, noise, pooled, lesson, metric) if noise is not None else ""  # fmt: skip
    if front_page:
        tabs.append((
            "highlights", "Highlights", "",
            panel("What the class found, before the evidence per goal: the best model, what a better "
                  "score costs, and what the choices of the lesson moved. Click a model to open it; click an "
                  "idea to open its study.",
                  front_page, scroll=True),
        ))  # fmt: skip
    tabs.append((
        "investigated", "What they investigated", "",
        panel("The class’s evidence per learning goal. Click a student to light up the runs of "
              "their ideas on that goal, a final as a star; click an idea to open it. The dotted line is the handed-out "
              "baseline, its band the spread of its reruns.",
              themes_view(df, ids, noise, pooled, lesson, tags, metric, family)),
    ))  # fmt: skip
    tabs.append((
        "built", "Built on", "1.15" if lesson == 1 else "",
        panel("An idea stands right of the idea it builds on, in its student’s colour and tagged with "
              "what it investigated; an orange link builds on a classmate’s idea. Point at a card to "
              "light up the line of ideas it stands in, click it to open the idea.",
              key_line(second=bool((eds[eds.parent_author != COURSE].child.value_counts() > 1).any()))
              + built_view(ids, eds, noise, elsewhere, metric, tags), scroll=True),
    ))  # fmt: skip
    if noise is not None:
        finals = df[(df.role == "final") & (df.dataset == noise.dataset)].score
        best = float(finals.max()) if finals.notna().any() else None
        noise_body = figure(fig_reruns(repeated(df), noise, metric, best))
        noise_how = (
            f"A row is one model that everyone ran with the same config; a dot is one run, the mean "
            f"of its own seeds on its own machine. What is left between the dots of a row is noise. "
            f"The page reads it from the {esc(noise.of)}: <b>{noise.n} runs</b> "
            f"with a spread of <b class='num'>{100 * noise.spread:.2f} pt</b> (one standard deviation), "
            f"the band. A model that trains nothing scores the same on the same data. The axis runs on to "
            f"the class’s best final, so the spread stands beside the differences the class found. A "
            f"bar is one run’s spread over its seeds."
        )
    else:
        noise_body = missing(
            "Fewer than three runs of the handed-out baseline were submitted."
        )
        noise_how = ""
    tabs.append((
        "noise", "Run again", "1.10" if lesson == 1 else "",
        panel("The handed-out models, run again by everyone: how far one model’s score moves.",
              noise_body, how=noise_how),
    ))  # fmt: skip
    lines, below = fig_lines(pooled, LINE_AXES.get(lesson), noise, metric)
    searched = (
        f"Every finished trial above the handed-out baseline, <b>{len(pooled) - below}</b> of {len(pooled)}"
        + (f"; the {below} under it are left out" if below and noise else "")
        + f". Pick {'an encoder' if lines.layout.meta and lines.layout.meta.get('group') == 'encoder' else 'a student'} "
        "to draw only their trials, or set a floor to draw only the best. The darker a line, the "
        "higher its score. Under the picture: what the kept trials have in common."
    )
    tabs.append((
        "searched", "Search space", "1.14" if lesson == 1 else "",
        panel(searched, (colour_switch(lines.layout.meta) if len(pooled) and noise is not None else "")
              + (figure(lines, div_id="lines-fig") if len(pooled) else missing("No finished trial submitted."))
              + "<div id='lines-common' class='common' aria-live='polite'></div>",
              how="One line is one trial. Drag along an axis to keep a range; click the axis outside the "
                  "range to clear it. The table under the picture counts the kept trials: who ran them, "
                  "and per param the share of the kept trials at a value beside the share of all trials "
                  "there. A param stands at the top when the two differ most. It counts every param that "
                  "differs among the trials, also those the picture has no axis for.", scroll=True),
    ))  # fmt: skip
    inter = fig_interactions(pooled, noise, metric) if noise is not None else None
    grids = (
        fig_search_grids(pooled, noise, metric, GRID_PAIRS.get(lesson))
        if noise is not None and inter is None
        else None
    )
    if grids is not None:
        n_handed = int((pooled.origin == "notebook").sum())
        tops = pooled.groupby(pooled.origin == "notebook").score.max()
        reach = f" The best trial of this search scores <span class='num'>{tops.get(True, math.nan):.3f}</span>"
        if False in tops.index:
            reach += f", the best of a student’s own study <span class='num'>{tops[False]:.3f}</span>"
        tabs.append((
            "interactions", "Heatmaps", "",
            panel(f"Each grid crosses two axes of the handed-out search, over the {n_handed} finished "
                  "trials the class ran of it together; a cell is the median of its trials in points "
                  f"above the baseline, the bold number the best cell.{reach}.",
                  figure(grids),
                  how=f"Grey: fewer than {MIN_CELL} trials. Every student searched the same space with "
                      "other seeds, so the class together ran one search many times the size. The colour "
                      "runs from the weakest coloured cell to the best. A student’s own study changed "
                      "more than two things at once and is not in these grids; its contrasts stand under "
                      "What they investigated.", scroll=True),
        ))  # fmt: skip
    else:
        tabs.append((
            "interactions", "Heatmaps", "",
            panel("Each grid crosses two choices of the head; a cell is the median of its trials in points "
                  "above the baseline, a bold number its row’s best."
                  + (f" No grid for {esc('; '.join(left))}." if (left := facets_left_out(pooled)) else ""),
                  figure(inter) if inter is not None else missing(
                      "Not enough finished trials over hidden layers, width and dropout for a grid."),
                  how=f"Grey: under the baseline, or fewer than {MIN_CELL} trials. One row per encoder, "
                      "because a larger encoder lifts every cell and would hide the head; each row has its own "
                      "colour scale, from its weakest coloured cell to its best. The trials come from "
                      "different studies with their own learning rates and epochs, so read a cell as what the "
                      "class happened to find there.", scroll=True),
        ))  # fmt: skip
    if noise is not None:
        cost, below_c = fig_cost(pooled, noise, metric, tags)
        measured = cost_kind(pooled) == MEASURED
        n_predicted = int((pooled.flops_kind == FROM_PARAMS).sum())
        tabs.append((
            "cost", "Cost", "1.4" if lesson == 1 else "",
            panel(("Score against the FLOPs of one forward pass through the model" if measured else
                   "Score against the compute of training the head") + ", the same on every machine; the line "
                  "is the cheapest way the class found to each score. Click a point to set it beside the "
                  "trials of about the same compute."
                  + (f" {plural(below_c, 'trial')} under the baseline left out." if below_c else ""),
                  "<div class='cost-wrap'><div class='cost-plot'>" + figure(cost, div_id="cost-fig")
                  + "</div><aside class='same' id='same-flops' aria-live='polite'><p class='note'>Click a "
                  f"point: the trials within ×1.6 of its compute stand here, by {group_of(pooled)[0]} and by what their "
                  "ideas investigated.</p></aside></div>",
                  how=(f"A filled marker is a trial that logged the FLOPs of one forward pass, counted on "
                       f"its model. An open marker is one of the {n_predicted} trials that logged none: it "
                       f"stands at the FLOPs its parameters predict, by the line through the trials that "
                       f"logged both, within about a third of the count."
                       if measured else
                       "Compute is about 6 FLOPs per parameter per training row per epoch, from the "
                       "parameters and epochs every trial logs. The encoder ran once, when the cache was "
                       "made, and is not in it.")),
        ))  # fmt: skip
    tabs.append((
        "students", "Effort", "",
        panel("Ideas and trials of their own studies, the runs of the handed-out notebook, and the "
              "minutes their machine spent training.", effort_table(df, ids), scroll=True),
    ))  # fmt: skip
    drawer = ""
    if (ids.author != COURSE).any():
        drawer = (
            DRAWER
            + f"<script type='application/json' id='drawer-data'>{drawer_data(df, ids, eds, noise, metric)}</script>"
        )
    bar = "".join(
        f"<button type='button' role='tab' class='tab' id='tab-{t}' aria-controls='panel-{t}' "
        f"aria-selected='{str(i == 0).lower()}'>{esc(label)}"
        f"{f'<span class=goal>{esc(goal)}</span>' if goal else ''}</button>"
        for i, (t, label, goal, _) in enumerate(tabs)
    )
    panels = "".join(
        f"<section role='tabpanel' class='tab-panel' id='panel-{t}' aria-labelledby='tab-{t}'"
        f"{'' if i == 0 else ' hidden'}>{body}</section>"
        for i, (t, _, _, body) in enumerate(tabs)
    )
    yardstick = (
        f"<p class='yardstick'>The handed-out baseline scores <span class='num'>{noise.center:.3f}</span>"
        + (" and moves " if noise.of == "baseline" else f"; the {esc(noise.of)} moves ")
        + f"<b class='num'>± {100 * noise.spread:.1f} pt</b> when run again "
        f"(the standard deviation over {noise.n} runs).</p>"
        if noise is not None
        else "<p class='yardstick'>Too few runs of the handed-out baseline to say how far a score moves.</p>"
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Lesson {lesson}: what the class did</title>"
        f"<style>{font_faces()}{CSS}</style>{plotly_script(plotly)}</head><body>"
        f"<header class='top'>{course_link(course)}<div class='title-row'>"
        f"<h1>Lesson {lesson}: what the class did</h1>{yardstick}</div>"
        f"{class_summary(df, ids, eds)}{reads_on}"
        f"<nav class='tabs' role='tablist' aria-label='Views'>{bar}</nav></header>"
        f"<main>{panels}</main>"
        f"<footer><details><summary>Where these runs come from</summary>"
        f"<p class='source'>{esc(source_line(source, submitted, len(df)))} Every picture reads "
        f"<b>{esc(metric)}</b>.{reads}</p></details></footer>"
        f"{drawer}<script>{SCRIPT}</script></body></html>"
    )


def panel(caption: str, body: str, how: str = "", scroll: bool = False) -> str:
    """A view of the page: one sentence on what it shows, the view, and the longer
    reading behind a disclosure."""
    more = (
        f"<details class='how'><summary>How to read this</summary><p>{how}</p></details>"
        if how
        else ""
    )
    return (
        f"<div class='panel-head'><p class='caption'>{caption}</p>{more}</div>"
        f"<div class='panel-body{' scroll' if scroll else ''}'>{body}</div>"
    )


def colour_switch(meta: Mapping[str, object] | None = None) -> str:
    """The switch between colouring the lines by score and by their group (the encoder,
    or the student: `group_of`), and, when the lines have more than one group, buttons
    that keep one group's lines and leave out the rest. With a baseline, also a floor:
    the points above the baseline a trial needs to stay coloured."""
    keep = ""
    listed = (meta or {}).get("encoders")
    encoders = list(listed) if isinstance(listed, list) else []
    group = str((meta or {}).get("group") or "encoder")
    by_student = group == "student"
    if ((meta or {}).get("encoder_axis") is not None or by_student) and len(
        encoders
    ) > 1:
        keep = (
            "<span class='gap'></span><span>keep</span>"
            f"<button type='button' class='enc' data-code='-1' aria-pressed='true'>every {group}</button>"
            + "".join(
                f"<button type='button' class='enc' data-code='{i}' aria-pressed='false'>"
                f"<i style='background:{c}'></i>{esc(e)}</button>"
                for i, (e, c) in enumerate(encoders)
            )
        )
    floor = (meta or {}).get("floor")
    best = ""
    if isinstance(floor, list):
        top = math.floor(100 * (floor[1] - floor[0]))
        best = (
            "<span class='gap'></span><label class='floor'>keep trials at least "
            f"<input type='number' id='lines-floor' min='0' max='{top}' step='1' placeholder='0' "
            f"inputmode='numeric'> pt above the baseline</label><span class='num'>(best +{top})</span>"
        )
    return (
        "<div class='switch' role='group' aria-label='Colour and keep the lines'>"
        "<span>colour by</span>"
        "<button type='button' data-colour='score' aria-pressed='true'>score</button>"
        f"<button type='button' data-colour='encoder' aria-pressed='false'>{group}</button>"
        f"{keep}{best}</div>"
    )


# ---- reading the class's runs ----------------------------------------------------------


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


def read_class(
    repo: Path, lesson: int, fetch: bool
) -> tuple[list[Submission], str, dict[str, int]]:
    """The valid submissions of `lesson` on the class repository's main, where they came
    from (`owner/name at main`), and the ideas of the other lessons
    (`ideas_elsewhere`); invalid files are reported and skipped."""
    from collect_runs import class_ref, read_submission, submission_files

    ref = class_ref(repo, fetch=fetch)
    subs, others = [], []
    for rel, mode in submission_files(repo, ref, None):
        try:
            sub = read_submission(repo, ref, rel, mode)
        except ValueError as e:
            if rel.startswith(f"lesson{lesson}/"):
                print(f"skipped {rel}: " + "; ".join(explain(e)))
            continue
        (subs if sub.lesson == lesson else others).append(sub)
    slug = class_repository(repo)
    branch = ref.rsplit("/", 1)[-1]
    where = f"{slug[0]}/{slug[1]}" if slug else repo.name
    return subs, f"{where} at {branch}", ideas_elsewhere(others, lesson)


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
        "metric per class, as recall/F (default: the objective most studies search)",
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
    else:
        repo = args.runs_repo.resolve()
        subs, source, elsewhere = read_class(repo, args.lesson, fetch=not args.no_pull)
        owner = class_repository(repo)
        teacher = owner[0] if owner else None
    teacher = args.teacher or teacher
    source = args.source or source
    if not subs:
        sys.exit(f"no runs of lesson {args.lesson} to show")
    metric = args.metric or page_metric(subs)
    known = metric_names(subs)
    if metric not in known:
        sys.exit(f"no run logs the metric {metric!r}; the runs log {known}")
    df = runs_frame(subs, metric)
    folder = COURSE_ROOT / "artefacts" / "class-analysis" / f"lesson{args.lesson}"
    # one page per metric of the family, linked to each other; a page asked for at
    # `--out` stands alone
    family = [metric] if args.out else metric_family(metric, known)
    out = args.out or folder / metric_file(metric, family)
    out.parent.mkdir(parents=True, exist_ok=True)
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
        )
        (out if m == metric else folder / metric_file(m, family)).write_text(
            page, encoding="utf-8"
        )
    who = people(as_teacher(df, teacher).student)
    trials, studies = int((df.role == "trial").sum()), int((df.origin == "study").sum())
    print(
        f"{len(df)} of {len(subs)} runs, of {who}: {trials} trials, {studies} runs of own studies"
    )
    print(f"page: {out}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()

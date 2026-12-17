"""What 05_exercise.ipynb uses: its runs with what one image costs, the stored full run
of Part 1, and the Pareto front of accuracy against FLOPs per image."""

import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import optuna
import pandas as pd
from matplotlib.axis import Axis
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from pandas.io.formats.style import Styler

from hpo.exercise import NotebookRuns
from hpo.exercise.notebook import Make, Row
from hpo.record import StudyLog
from hpo.record.runs import Role
from hpo.search import Config, Space

from .harness import HARNESS

# Okabe-Ito, one hue per group, told apart without colour vision
HUES = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
# the rows of one full run of Part 1, written by part1_stored.py, for QUICK
STORED = Path(__file__).resolve().parents[1] / "part1_stored.json"

RUNS = NotebookRuns(HARNESS, objective="accuracy", seed=0)


def latencies(log: StudyLog) -> dict[str, float]:
    """The latency per image of every finished run of `log`, by its name; a later run
    of a name counts."""
    return {
        str(t.user_attrs.get("name", f"trial {t.number}")): t.user_attrs["latency_us"]
        for t in log.trials(optuna.trial.TrialState.COMPLETE)
    }


def run(name: str, config: Config, role: Role, experiment: str, make: Make) -> Row:
    """One run of `config` from the seed of `RUNS` (`RUNS.run`), its row with the latency per image
    beside the FLOPs, and its minutes."""
    row = RUNS.run(name, config, role, experiment, make)
    row["latency_us"] = latencies(RUNS.runs)[name]
    row["minutes"] = row["seconds"] / 60
    RUNS.keep([row])
    return row


def search(space: Space, n_trials: int, make: Make, experiment: str) -> list[Row]:
    """`n_trials` trials drawn at random from `space` (`RUNS.search`), each row with
    the latency per image beside the FLOPs."""
    rows = RUNS.search(space, n_trials, make, experiment)
    latency = latencies(StudyLog.load(RUNS.name, RUNS.store))
    for row in rows:
        row["latency_us"] = latency[row["name"]]
    RUNS.keep(rows)
    return rows


def stored_rows(experiment: str, per_class: int | None = None) -> list[Row]:
    """The rows of `experiment` in the stored full run of Part 1, each named with
    "(stored)"; only those of the cap `per_class` when it is given. They are read, not
    trained, and not logged. A stored row that does not say its cap and its train rows
    is refused."""
    rows = [
        r
        for r in json.loads(STORED.read_text(encoding="utf-8"))
        if r["experiment"] == experiment
    ]
    capless = [r["name"] for r in rows if not {"per_class", "n_train"} <= r.keys()]
    if capless:
        raise ValueError(
            f"{STORED.name} holds runs of {experiment} without 'per_class' and "
            f"'n_train' ({', '.join(capless)}): it was not written by a run of Part 1 "
            "with this harness. Run Part 1 in full (QUICK = False), then "
            "part1_stored.py"
        )
    return [
        {**r, "name": f"{r['name']} (stored)"}
        for r in rows
        if per_class is None or r["per_class"] == per_class
    ]


def table(rows: Sequence[Row]) -> Styler:
    """The runs side by side: the cap and the train rows it left, accuracy, what one
    image costs, and how the run settled."""
    columns = [
        "per_class",
        "n_train",
        "accuracy",
        "flops",
        "latency_us",
        "n_params",
        "kept_epoch",
        "epochs_run",
        "minutes",
    ]
    return (
        pd.DataFrame(rows)
        .set_index("name")[columns]
        .style.format(
            {
                "n_train": "{:,.0f}",
                "accuracy": "{:.3f}",
                "flops": "{:,.0f}",
                "latency_us": "{:.2f}",
                "n_params": "{:,.0f}",
                "minutes": "{:.1f}",
            }
        )
    )


def metric_of(rows: Sequence[Row]) -> str:
    """The metric the rows are scored on: their study's objective, or the notebook's."""
    return rows[0].get("objective", RUNS.objective) if rows else RUNS.objective


def front(rows: Sequence[Row]) -> list[Row]:
    """The runs on the Pareto front, from cheap to dear. A run is on the front when no
    other run is at least as accurate at no more FLOPs per image and better on one of
    the two."""
    metric = metric_of(rows)

    def beats(other: Row, row: Row) -> bool:
        as_good = other[metric] >= row[metric] and other["flops"] <= row["flops"]
        return as_good and (
            other[metric] > row[metric] or other["flops"] < row["flops"]
        )

    on = [row for row in rows if not any(beats(other, row) for other in rows)]
    return sorted(on, key=lambda r: r["flops"])


def plain_ticks(axis: Axis) -> None:
    """A log axis named at 1, 2, 3 and 5 times each power of ten, in plain numbers:
    20k, 0.5."""
    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
    axis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    )
    axis.set_minor_formatter(NullFormatter())


def plot_front(rows: Sequence[Row], title: str) -> list[Row]:
    """The score against FLOPs per image, one colour per `experiment` of the rows, the
    front as steps with its runs named. Returns the runs on the front."""
    on = front(rows)
    metric = metric_of(rows)
    _, ax = plt.subplots(figsize=(9, 4.8))
    groups = list(dict.fromkeys(r["experiment"] for r in rows))
    for group, hue in zip(groups, HUES, strict=False):
        mine = [r for r in rows if r["experiment"] == group]
        ax.scatter(
            [r["flops"] for r in mine],
            [r[metric] for r in mine],
            color=hue,
            s=40,
            label=group,
            zorder=3,
        )
    ax.step(
        [r["flops"] for r in on],
        [r[metric] for r in on],
        where="post",
        color="gray",
        lw=1,
        zorder=2,
        label="Pareto front",
    )
    # a ring on every run of the front, its name above and to its left: no run lies
    # there, or it would be more accurate and cheaper
    ax.scatter(
        [r["flops"] for r in on],
        [r[metric] for r in on],
        s=110,
        facecolors="none",
        edgecolors="black",
        linewidths=0.8,
        zorder=4,
    )
    for r in on:
        ax.annotate(
            r["name"],
            (r["flops"], r[metric]),
            xytext=(-7, 5),
            ha="right",
            va="bottom",
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xscale("log")
    plain_ticks(ax.xaxis)
    ax.set_xlabel("FLOPs per image (log scale); better is up and to the left")
    ax.set_ylabel(f"validation {metric.replace('_', ' ')}")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()
    return on


def rows_of(study: str, by: str | None = None) -> list[Row]:
    """The finished runs of a study in the store as rows for `plot_front`, grouped by
    their role (baseline, trial, final), or by the value of the axis `by`. Each row
    holds its score under the study's objective."""
    log = StudyLog.load(study, HARNESS.store)
    rows = []
    for t in log.trials(optuna.trial.TrialState.COMPLETE):
        config = t.user_attrs.get("config") or t.params
        role = t.user_attrs.get("role", "trial")
        rows.append(
            {
                "name": t.user_attrs.get("name", f"{role} {t.number}"),
                "experiment": role if by is None else f"{by}={config.get(by)}",
                "objective": log.objective,
                log.objective: t.value,
                "flops": t.user_attrs["flops_per_image"],
                "latency_us": t.user_attrs["latency_us"],
                **{k: v for k, v in config.items() if k in t.params},
            }
        )
    return rows

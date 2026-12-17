"""What 04_exercise.ipynb uses: its runs, repeated runs side by side, and the table of
the classes."""

import time
from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from torch import nn

from hpo.exercise import Data, FunctionDesign, NotebookRuns
from hpo.exercise.notebook import Make, Row
from hpo.measure import Architecture, Comparison, Repeats, repeat
from hpo.record.runs import Role
from hpo.search import Config, Param, Space

from .data import CLASSES, splits
from .designs import beat
from .harness import HARNESS

RUNS = NotebookRuns(HARNESS, objective="macro_recall", seed=0)


def model_of(config: Config, data: Data) -> nn.Module:
    """The model of `designs.beat` that `config` chooses, at the sizes of `data`."""
    return FunctionDesign(beat).model(config, data)


def class_counts() -> pd.DataFrame:
    """The beats of every class in the train split and in the validation split."""
    train, valid = splits(HARNESS.axes({}).n_train)
    counts = pd.DataFrame(
        {"train": train.counts(), "validation": valid.counts()}, index=CLASSES
    ).T
    return counts.assign(beats=counts.sum(axis=1))


def spread(
    name: str,
    config: Config,
    role: Role,
    experiment: str,
    make: Make,
    attrs: Mapping[str, Param] | None = None,
) -> Repeats:
    """`HARNESS.repeats` runs of the model `make(config, data)` builds, each from other
    random weights (nothing is seeded), logged under `name` to the study
    `lesson2-notebook-runs` and kept as a row: the objective of every repeat, the mean
    scores, the size and the config."""
    data = HARNESS.data(config)
    runs = repeat(
        lambda: make(config, data),
        lambda model: HARNESS.fit(model, data, config),
        HARNESS.repeats,
    )
    architecture = Architecture.of(make(config, data), data.example)
    RUNS.runs.log(
        name=name,
        role=role,
        results=runs,
        dataset=str(config.get("dataset")),
        params=HARNESS.params(config, data),
        architecture=architecture,
        attrs=attrs,
    )
    mean = runs.mean()
    row: Row = {
        **config,
        **data.dims,
        "name": name,
        "experiment": experiment,
        "values": runs.values(RUNS.objective).tolist(),
        "accuracy": mean.accuracy,
        "macro_recall": mean.macro_recall,
        "recall": mean.recall,
        "n_params": architecture.n_params,
        "flops": architecture.flops_per_image,
        "seconds": runs.seconds,
    }
    RUNS.keep([row])
    return runs


def search(space: Space, n_trials: int) -> pd.DataFrame:
    """`n_trials` trials of `space` in the study `lesson2-notebook`, and a table of
    them. The row "E3 search" names the trials of this search."""
    start = time.time()
    rows = RUNS.search(space, n_trials, model_of, "E3")
    names = [str(row["name"]) for row in rows]
    RUNS.keep([{"name": "E3 search", "experiment": "E3", "trials": names}])
    print(f"{n_trials} trials in {time.time() - start:.0f}s; {len(rows)} finished")
    # the objective and the drawn config of every trial
    sizes = ["steps", "channels", "name", "experiment", "flops", "seconds"]
    drawn = pd.DataFrame(rows).drop(columns=sizes)
    return drawn[[RUNS.objective, *drawn.columns.drop(RUNS.objective)]]


def compare_on(ax: plt.Axes, rows: list[Comparison]) -> None:
    """Repeated runs as rows of `ax`, the first on top: the mean ± std and every
    repeat."""
    for y, row in enumerate(rows):
        ax.errorbar(row.mean, y, xerr=row.std, fmt="o", color="tab:blue", capsize=4)
        ax.scatter(row.values, [y] * len(row.values), color="tab:blue", alpha=0.3, s=14)
    ax.set_yticks(range(len(rows)), [row.name for row in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel(RUNS.objective)
    ax.spines[["top", "right"]].set_visible(False)


def compare(runs: Mapping[str, np.ndarray]) -> None:
    """Repeated runs side by side. The first entry is the reference: every other one
    gets its difference with it, in points."""
    names = list(runs)
    rows = [
        Comparison.of(name, runs[name], versus=runs[names[0]] if i else None)
        for i, name in enumerate(names)
    ]
    _, ax = plt.subplots(figsize=(8, 0.5 + 0.55 * len(rows)))
    compare_on(ax, rows)
    plt.show()
    display(
        pd.DataFrame(
            {
                "mean": [r.mean for r in rows],
                "std": [r.std for r in rows],
                "runs": [len(r.values) for r in rows],
                "difference (pt)": [r.points for r in rows],
            },
            index=names,
        ).style.format(
            {"mean": "{:.3f}", "std": "{:.3f}", "difference (pt)": "{:+.2f}"}, na_rep=""
        )
    )

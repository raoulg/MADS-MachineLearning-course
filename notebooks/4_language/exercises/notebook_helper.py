"""What 06_exercise.ipynb uses: its runs, and the tables it reads them in."""

from collections.abc import Sequence

import numpy as np
import optuna
import pandas as pd
from long_documents import AREAS, CLASSES
from pandas.io.formats.style import Styler

from hpo.exercise import NotebookRuns
from hpo.exercise.notebook import Row
from hpo.record import StudyLog

from .data import cut, parts
from .harness import HARNESS

# Okabe-Ito, one hue per group, told apart without colour vision
HUES = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

RUNS = NotebookRuns(HARNESS, objective="macro_f1", seed=0)


def table(rows: Sequence[Row]) -> Styler:
    """The runs side by side: their data, validation macro F1, size, and how they
    settled."""
    columns = [
        "n_train",
        "chunks_read",
        "macro_f1",
        "accuracy",
        "n_params",
        "flops",
        "kept_epoch",
        "epochs_run",
        "seconds",
    ]
    return (
        pd.DataFrame(rows)
        .set_index("name")[columns]
        .style.format(
            {
                "n_train": "{:,.0f}",
                "macro_f1": "{:.3f}",
                "accuracy": "{:.3f}",
                "n_params": "{:,.0f}",
                "flops": "{:,.0f}",
                "seconds": "{:.0f}",
            }
        )
    )


def area_counts(shares: Sequence[float] = (1.0,)) -> pd.DataFrame:
    """Per issue area, from the largest to the smallest: its training opinions under
    every share of `shares`, and its validation opinions."""
    train, valid = parts()
    labels = train.labels.numpy()
    n_areas = len(CLASSES)
    columns = {
        f"train at share {share:g}": np.bincount(labels[cut(share)], minlength=n_areas)
        for share in shares
    }
    columns["validation"] = np.bincount(valid.labels.numpy(), minlength=n_areas)
    frame = pd.DataFrame(columns, index=[f"{c} {AREAS[c]}" for c in CLASSES])
    largest_first = np.argsort(-np.bincount(labels, minlength=n_areas), kind="stable")
    return frame.iloc[largest_first]


def f1_per_area(rows: Sequence[Row]) -> Styler:
    """The validation F1 of every issue area, one column per run, beside the area's
    training opinions under the runs' shares and its validation opinions, from the
    largest area to the smallest."""
    shares = sorted({float(row.get("share", 1.0)) for row in rows}, reverse=True)
    names = [str(row["name"]) for row in rows]
    counts = area_counts(shares)
    for name, row in zip(names, rows, strict=True):
        counts[name] = [row["f1"][label.split()[0]] for label in counts.index]
    styled: Styler = counts.style
    styled.format(dict.fromkeys(names, "{:.2f}"))
    return styled


def rows_of(study: str) -> list[Row]:
    """The finished trials of the Optuna study `study` as rows for `table` and
    `f1_per_area`: every axis of the config beside macro F1, F1 per area, the chunks
    read and the FLOPs."""
    done = StudyLog.load(name=study).trials(optuna.trial.TrialState.COMPLETE)
    return [
        {
            **t.user_attrs["config"],
            "name": f"trial {t.number}",
            "macro_f1": t.value,
            "f1": t.user_attrs["metrics"]["f1"],
            "n_train": t.user_attrs["n_train"],
            "chunks_read": t.user_attrs["chunks_read"],
            "flops": t.user_attrs["flops_per_image"],
            "n_params": t.user_attrs["n_params"],
            "seconds": t.user_attrs.get("train_seconds"),
        }
        for t in done
    ]

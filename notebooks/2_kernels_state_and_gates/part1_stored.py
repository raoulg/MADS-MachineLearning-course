"""The stored results of Part 1 of `04_exercise.ipynb`, for a student who runs it with
`QUICK = True`: three pictures in `img/`, drawn from the rows one full run of Part 1
kept (`RUNS.results()`). Nothing is trained here; from the lesson folder:

    uv run python part1_stored.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from exercises.data import CLASSES
from exercises.notebook_helper import RUNS, compare_on

from hpo.exercise.notebook import Row
from hpo.measure import Comparison

AXES = ["kernel_size", "width", "depth", "downsample", "skip", "lr"]
IMG = Path(__file__).parent / "img"


def labelled(ax: plt.Axes, rows: list[Comparison]) -> None:
    """`compare_on`, with the mean ± std and the difference in points over every row."""
    compare_on(ax, rows)
    for y, row in enumerate(rows):
        label = f"{row.mean:.3f} ± {row.std:.3f}"
        if row.points is not None:
            label += f"   {row.points:+.2f} pt"
        ax.annotate(
            label,
            (row.mean, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )


def values(row: Row) -> np.ndarray:
    """The objective of every repeat of a kept run."""
    return np.array(row["values"])


def main() -> None:
    objective = RUNS.objective
    stored = RUNS.stored()
    missing = {"E3 search", "handed-out design", "winner", "winner, balanced loss"}
    missing -= set(stored)
    if missing:
        raise SystemExit(
            f"{RUNS.results()} holds no {sorted(missing)}: run Part 1 of "
            "04_exercise.ipynb in full first"
        )
    IMG.mkdir(exist_ok=True)
    trials = [stored[name] for name in stored["E3 search"]["trials"]]
    df = pd.DataFrame(trials)
    print(f"{len(df)} trials, runs from {RUNS.results()}")

    # E3: every trial of the search, one panel per axis
    fig, panels = plt.subplots(1, len(AXES), figsize=(18, 3), sharey=True)
    for ax, axis in zip(panels, AXES, strict=True):
        axis_values = df[axis].astype(str) if df[axis].dtype == bool else df[axis]
        ax.scatter(axis_values, df[objective], alpha=0.6)
        ax.set_xlabel(axis)
        if axis in ("width", "lr"):
            ax.set_xscale("log")
    panels[0].set_ylabel(objective)
    plt.suptitle(
        f"stored: the {len(df)} trials of one full run of the search",
        x=0.1,
        ha="left",
    )
    plt.tight_layout()
    fig.savefig(IMG / "part1-search.png", dpi=110)
    plt.close(fig)

    # E4: the winner rerun against the handed-out design
    design = values(stored["handed-out design"])
    winner_row = stored["winner"]
    winner = values(winner_row)
    best = {
        k: winner_row[k]
        for k in AXES
        if k in winner_row and not isinstance(winner_row[k], float)
    } | {"lr": f"{winner_row['lr']:.1e}"}
    fig, ax = plt.subplots(figsize=(8, 2.2))
    labelled(
        ax,
        [
            Comparison.of(f"handed-out design, {len(design)} runs", design),
            Comparison.of(
                f"the winner rerun, {len(winner)} runs", winner, versus=design
            ),
        ],
    )
    ax.set_title(
        f"stored: the winner's one run in the search {df[objective].max():.3f}\n"
        + ", ".join(f"{k} {v}" for k, v in best.items()),
        loc="left",
        fontsize=9,
    )
    plt.tight_layout()
    fig.savefig(IMG / "part1-winner.png", dpi=110)
    plt.close(fig)

    # E5: the same winner on the plain and on the balanced loss
    balanced = stored["winner, balanced loss"]
    fig, (ax, table) = plt.subplots(
        2, 1, figsize=(8, 3.2), gridspec_kw={"height_ratios": [2.2, 1]}
    )
    labelled(
        ax,
        [
            Comparison.of(f"winner, plain loss, {len(winner)} runs", winner),
            Comparison.of(
                f"winner, balanced loss, {len(winner)} runs",
                values(balanced),
                versus=winner,
            ),
        ],
    )
    ax.set_title("stored: the loss steers, the metric judges", loc="left", fontsize=9)
    cells = [
        [name, f"{row['accuracy']:.3f}", f"{row['macro_recall']:.3f}"]
        + [f"{row['recall'][c]:.2f}" for c in CLASSES]
        for name, row in [("plain loss", winner_row), ("balanced loss", balanced)]
    ]
    table.axis("off")
    table.table(
        cellText=cells,
        colLabels=["", "accuracy", "macro recall"] + [f"recall {c}" for c in CLASSES],
        loc="center",
        cellLoc="center",
    )
    plt.tight_layout()
    fig.savefig(IMG / "part1-balanced.png", dpi=110)
    plt.close(fig)
    print(f"written: {', '.join(p.name for p in sorted(IMG.glob('part1-*.png')))}")


if __name__ == "__main__":
    main()

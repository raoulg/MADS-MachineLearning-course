"""Your study of lesson 3: the space you search, and one call. Your answers are in
study.toml; README.md walks through it, and `make study LESSON=3` runs it."""

from pathlib import Path

import optuna

from hpo.exercise import Exercise, Questions, quiet_logs
from hpo.search import Choice, Float, Int, Space

from .data import PER_CLASS_ALL
from .designs import mix
from .harness import HARNESS

# The starter space of Part 1 (E4). Fix every axis your question does not study; an
# option you search needs `width` beside it over a range that holds its control's width.
SPACE = Space(
    {
        "dataset": "mix7",
        "encoder": "dinov2-small",
        "per_class": Int(20, PER_CLASS_ALL, log=True, step=1),
        "drop_domain": "none",
        "form": "flat",
        "input": Choice(["cls", "mean", "both"]),
        "width": Int(16, 256, log=True, step=1),
        "depth": Int(1, 2, log=False, step=1),
        "norm": "none",
        "dropout": Float(0.0, 0.3, log=False, step=None),
        "kernel": False,
        "skip": False,
        "moe": False,
        "lr": 1e-3,
        "epochs": HARNESS.epochs,
    }
)


def main() -> None:
    quiet_logs()
    Exercise(
        HARNESS,
        Questions.read(Path(__file__).with_name("study.toml"), HARNESS.lesson),
        SPACE,
        mix,
        sampler=optuna.samplers.RandomSampler(),  # every trial drawn independently
        pruner=optuna.pruners.NopPruner(),  # a run stops by itself: its early stopping
    ).run()


if __name__ == "__main__":
    main()

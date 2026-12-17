"""Your study of lesson 6: the space you search, and one call. Your answers are in
study.toml; README.md walks through it, and `make study LESSON=6` runs it."""

from pathlib import Path

import optuna

from hpo.exercise import Exercise, Questions, quiet_logs
from hpo.search import Choice, Float, Int, Space

from .designs import forecast
from .harness import HARNESS

# Fix every axis your question does not study. `series` and `epochs` are settings of the
# study: one value each, never drawn.
SPACE = Space(
    {
        "dataset": "electricity",
        "series": "T1",
        "head": Choice(["gaussian", "quantile"]),
        "hidden": Int(8, 64, log=True, step=1),
        "kernels": Choice([False, True]),
        "kernel_size": Choice([3, 5, 9]),
        "depth": Int(0, 2, log=False, step=1),
        "dropout": Float(0.0, 0.3, log=False, step=None),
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
        forecast,
        sampler=optuna.samplers.RandomSampler(),  # every trial drawn independently
        pruner=optuna.pruners.NopPruner(),  # the CRPS of a run is known once it stops
        timed=HARNESS.timed,  # one trial that measures what a trial costs on this machine
    ).run()


if __name__ == "__main__":
    main()

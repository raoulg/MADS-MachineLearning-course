"""Your study of lesson 4: the space you search, and one call. Your answers are in
study.toml; README.md walks through it, and `make study LESSON=4` runs it."""

from pathlib import Path

import optuna

from hpo.exercise import Exercise, Questions, quiet_logs
from hpo.search import Choice, Int, Space

from .data import CHUNKS_ALL
from .designs import opinion
from .harness import HARNESS

# The starter space of Part 1 (E4). Fix every axis your question does not study.
SPACE = Space(
    {
        "dataset": "scotus",
        "share": 1.0,
        "max_chunks": Int(1, CHUNKS_ALL, log=True, step=1),
        "width": 64,
        "heads": 4,
        "attention": Choice([False, True]),
        "aggregate": Choice(["mean", "weighted"]),
        "regex": Choice([False, True]),
        "dense": False,
        "dropout": 0.0,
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
        opinion,
        sampler=optuna.samplers.RandomSampler(),  # every trial drawn independently
        pruner=optuna.pruners.NopPruner(),  # a run stops by itself: early stopping
    ).run()


if __name__ == "__main__":
    main()

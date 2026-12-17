"""Your study of lesson 1: the space you search, and one call. Your answers are in
study.toml; README.md walks through it, and `make study LESSON=1` runs it."""

from pathlib import Path

import datasets
import optuna
from huggingface_hub.utils import disable_progress_bars

from hpo.exercise import Exercise, Questions, quiet_logs
from hpo.search import Choice, Float, Int, Space

from .designs import head
from .harness import HARNESS

# Fix every axis your question does not study to one value.
SPACE = Space(
    {
        "dataset": "dtd",
        "encoder": Choice(["dinov2-small"]),
        "n_hidden_layers": Int(1, 2, log=False, step=1),
        "hidden_dim": Int(32, 1024, log=True, step=1),
        "activation": Choice(["relu", "gelu"]),
        "norm": "none",
        "dropout": Float(0.0, 0.5, log=False, step=None),
        "sigma": 0.0,
        "skip": Choice(["none", "add", "highway"]),
        "lr": Float(1e-4, 1e-2, log=True, step=None),
        "epochs": HARNESS.epochs,
    }
)


def main() -> None:
    quiet_logs()
    datasets.disable_progress_bars()
    disable_progress_bars()  # the downloads of the caches from the hub
    Exercise(
        HARNESS,
        Questions.read(Path(__file__).with_name("study.toml"), HARNESS.lesson),
        SPACE,
        head,
        pruner=optuna.pruners.PercentilePruner(
            75.0, n_startup_trials=5, n_warmup_steps=4
        ),
        sampler=optuna.samplers.RandomSampler(),  # every trial drawn independently
    ).run()


if __name__ == "__main__":
    main()

"""Your study of lesson 2: the space you search, and one call. Your answers are in
study.toml; README.md walks through it, and `make study LESSON=2` runs it."""

from pathlib import Path

import datasets
import optuna
from huggingface_hub.utils import disable_progress_bars as hub_quiet

from hpo.exercise import Exercise, Questions, quiet_logs
from hpo.search import Choice, Float, Int, Space

from .designs import beat
from .harness import HARNESS

# Every option of designs.py (a bool of Config) is an axis here: search it with
# Choice([False, True]), or fix it. Fix every axis your question does not study.
SPACE = Space(
    {
        "dataset": "mitbih",
        "kernel_size": Choice([3, 5, 9]),
        "width": Int(16, 64, log=True, step=1),
        "depth": Int(1, 5, log=False, step=1),
        "downsample": Choice(["pool", "stride"]),
        "norm": "none",
        "sigma": 0.0,
        "dropout": Float(0.0, 0.5, log=False, step=None),
        "parallel": Choice([False, True]),
        "fold": False,
        "state": False,
        "skip": Choice(["none", "add", "highway"]),
        "class_weight": Float(0.0, 1.0, log=False, step=None),
        "lr": Float(3e-4, 3e-3, log=True, step=None),
        "epochs": HARNESS.epochs,
    }
)


def main() -> None:
    quiet_logs()
    datasets.disable_progress_bars()
    hub_quiet()
    Exercise(
        HARNESS,
        Questions.read(Path(__file__).with_name("study.toml"), HARNESS.lesson),
        SPACE,
        beat,
        sampler=optuna.samplers.RandomSampler(),  # every trial drawn independently
        # stops a trial whose macro recall is in the lowest quarter after 3 epochs
        pruner=optuna.pruners.PercentilePruner(
            75.0, n_startup_trials=5, n_warmup_steps=3
        ),
    ).run()


if __name__ == "__main__":
    main()

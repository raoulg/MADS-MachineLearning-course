"""Your study of lesson 4, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of `06_exercise.ipynb` has
run on this machine (it measures what one trial costs here):

    make study LESSON=4

The runs go to the Optuna studies `lesson4-study-<STUDY>` (the search) and
`lesson4-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=4`
hands them in. Every run carries `designs.py` as its design script, its whole confusion
matrix (so the F1 of every issue area), `n_params`, and what one opinion costs the head:
`flops_per_image` (here per opinion), counted on an opinion of `chunks_read` chunks.
The study itself is `hpo.exercise.Exercise`, the same in every lesson; `harness.py` is
what lesson 4 gives it.
"""

import sys
from pathlib import Path

import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import CHUNKS_ALL, EPOCHS, HARNESS  # ty: ignore[import-not-found]
from loguru import logger
from torch import nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Float, Int, Space  # noqa: F401  (Float: a range)

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-attention-on-few-opinions".
STUDY = "name-your-study"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=4` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of("say what your study investigates", builds_on=Idea.handed_out(4).name)

# What do you expect? One line, written before you run. A guess is enough, and so is
# "I do not know yet, I want to see it". It is stored with the study and never checked:
# it is there so the result can surprise you.
EXPECTS = "say what you expect, and why"

# Which metric does the search maximise? "macro_f1", the mean F1 over the 13 issue
# areas, so a small area counts as much as a large one; or "accuracy". Every run logs
# both, and the F1 of every area.
OBJECTIVE = "macro_f1"

# Which axes does your search space search, and over which ranges? The space below is
# the starter space of Part 1 (E4). `share` is the share of the training opinions a run
# trains on, from 0.05 to 1: search it with a range, for example
# Float(0.1, 1.0, log=True). `max_chunks` is the most chunks a run reads of an opinion, its first ones,
# from 1 to CHUNKS_ALL (234, every chunk). Every option of designs.py (@option) needs an
# axis here: search it with Choice([False, True]), or fix it to one value. Fix every
# axis your question does not study, so the trials differ in what you want to read.
# Which axes do the trials you can afford cover well enough to read?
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
        "epochs": EPOCHS,
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 10

logger.remove()
logger.add(sys.stderr, level="WARNING")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    return DESIGN.build(
        config,
        dim=data.dims["dim"],
        n_patterns=data.dims["n_patterns"],
        n_classes=len(data.classes),
    )


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    # No pruner: every run stops by itself once its validation macro F1 settles
    # (harness.py).
    exercise = Exercise(
        HARNESS,
        questions,
        SPACE,
        DESIGN,
        make_model,
        Path(designs.__file__).resolve(),
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
        like="lesson4-notebook",
    )
    exercise.run()


if __name__ == "__main__":
    main()

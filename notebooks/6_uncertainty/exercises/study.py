"""Your study of lesson 6, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline.

Run it from the root of the course repository:

    make study LESSON=6

The first time on a machine it trains one handed-out design (the study
`lesson6-notebook`) to measure what one trial costs here, and turns MINUTES into trials
with it.

The runs go to the Optuna studies `lesson6-study-<STUDY>` (the search) and
`lesson6-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=6`
hands them in. A run trains the design on the train years and is scored on the
validation year; then the correction of 6.2.8 is fitted on the calibration year, and the
test year is read before and after it (`harness.py` lists every measure). The study
itself is `hpo.exercise.Exercise`, the same in every lesson; `harness.py` is what lesson
6 gives it.
"""

import sys
from pathlib import Path

import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import EPOCHS, HARNESS, LR, timed  # ty: ignore[import-not-found]
from loguru import logger
from torch import nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Float, Int, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-kernels-on-crps".
STUDY = "name-your-study"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=6` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of("say what your study investigates", builds_on=Idea.handed_out(6).name)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = "say what you expect, and why"

# Which metric does the search minimise? "crps", the CRPS on the validation year, as
# 6.2.6 searched; or "mae", the error of the middle only. Each part has its own job: the
# weights come from train, the search chooses on validation, the correction is fitted on
# the calibration year, and test is read once, for the winner: every run logs the same
# numbers on test with the prefix test_ (test_crps, test_coverage_90, ...), and after
# the correction test_crps_corrected and test_coverage_90_corrected.
OBJECTIVE = "crps"

# Which axes does your search space search, and over which ranges? The design's axes
# are in designs.py: the head, the size of the trunk, the kernels, the hidden layers.
# The settings of the study, one fixed value each, never drawn:
#
# - series: the state whose demand is forecast, "T1" to "T5". Each has its own scale,
#   so a width in MW reads only against runs on the same series;
# - epochs: the most epochs a run trains; early stopping on the validation loss picks
#   the epoch it keeps.
#
# Things to investigate:
#
# - Which head gives the lower CRPS, and is the winner on CRPS the winner on MAE too?
#   Every run logs both.
# - How far from 0.9 is coverage_90 before the correction, and test_coverage_90_corrected
#   after it? What did the correction cost in width (test_width_90_mw against
#   test_width_90_mw_corrected)?
# - Does a design found on T1 do as well on another state? Fix series to "T3".
#
# Every option of designs.py (@option) needs an axis here: search it with
# Choice([False, True]), or fix it to one value.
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
        "lr": LR,
        "epochs": EPOCHS,
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 10

logger.remove()
logger.add(sys.stderr, level="WARNING")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    return DESIGN.build(config, steps=data.dims["steps"], horizon=data.dims["horizon"])


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    timed(make_model)
    # No pruner: the CRPS of a run is known once it has stopped training.
    exercise = Exercise(
        HARNESS,
        questions,
        SPACE,
        DESIGN,
        make_model,
        Path(designs.__file__).resolve(),
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
        like="lesson6-notebook",
    )
    exercise.run()


if __name__ == "__main__":
    main()

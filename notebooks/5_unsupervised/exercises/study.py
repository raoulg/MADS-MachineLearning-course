"""Your study of lesson 5, over the design in `designs.py`: a baseline, a search, the
winner rerun, and its difference with the baseline in points.

Run it from the root of the course repository, once Part 1 of the lesson's exercise
notebook has run on this machine (it measures what one trial costs here):

    make study LESSON=5

The runs go to the Optuna studies `lesson5-study-<STUDY>` (the search) and
`lesson5-study-<STUDY>-runs` (the baseline and the winner), so `make share LESSON=5`
hands them in. Every run carries `designs.py` as its design script, its whole confusion
matrix, its accuracy after every epoch, and what one image costs it: `flops_per_image`
and `latency_us`, beside `n_params`. The baseline is the linear probe: one linear layer
on the mean of the patch tokens of the frozen encoder, trained on every train row. The
study itself is `hpo.exercise.Exercise`, the same in every lesson; `harness.py` is what
lesson 5 gives it.
"""

import sys
from pathlib import Path

import datasets
import designs  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)
import optuna
from designs import DESIGN  # ty: ignore[import-not-found]
from harness import DEVICE, EPOCHS, HARNESS, tail  # ty: ignore[import-not-found]
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from torch import nn

from hpo.exercise import Data, Exercise, Questions
from hpo.record import Idea
from hpo.search import Choice, Config, Float, Int, Space

# What is your study called? Your first name, a dash, and what it studies, in lowercase
# letters, digits and dashes: "sam-two-blocks-from-scratch".
STUDY = "name-your-study"

# What does your study investigate, in a few words of your own? `builds_on` names the
# idea yours starts from: the exercise as handed out (below), or an idea of the class by
# its name as `make dashboard LESSON=5` shows it: builds_on="blissful-bee-18".
IDEA = Idea.of("say what your study investigates", builds_on=Idea.handed_out(5).name)

# What do you expect to happen, and why? One line, written before you run. It is stored
# with the study and never checked: it is there so the result can surprise you.
EXPECTS = "say what you expect, and why"

# Which metric does the search maximise? "accuracy", or "macro_recall" when every count
# should count as much. Every run logs both, and every metric per class.
OBJECTIVE = "accuracy"

# Which axes does your search space search, and over which ranges? The axes:
#
# - dataset: "clevr-count", the only one;
# - encoder: "dinov2-small" or "dinov2-base";
# - unfrozen: how many of the last blocks of the encoder train, 0 to 3; 0 trains the
#   head only;
# - start: the blocks that train start "pretrained" (DINOv2's weights) or "random";
# - n_labels: how many train rows a run takes, 250 to 4,000 (every train row); a
#   smaller number is a subset of a larger one;
# - lr: the learning rate of the head; lr_blocks: that of the blocks that train;
# - schedule: how the learning rates move within a run, after every step (3.8,
#   "Learning rate schedulers"): "constant", "warmup-cosine" (a linear rise, then
#   cosine decay to zero) or "warmup-linear" (the same rise, then a straight line down
#   to zero);
# - weight_decay: of AdamW;
# - pool: "cls", "mean" (of the patch tokens) or "both" (designs.py);
# - attend: the patch tokens pooled with learned weights instead of the mean;
# - depth, width, dropout: the hidden layers of the head; depth 0 is one linear layer;
# - epochs: the epochs of a run, each the same number of steps whatever n_labels is.
#
# The space below is the starter space: it searches unfrozen, lr_blocks and schedule,
# at 1,000 labels, and fixes the rest. Every option of designs.py (@option) needs an
# axis here: search it with Choice([False, True]), or fix it to one value.
#
# Things to investigate, each one axis to open or one value to move:
#
# - more labels: n_labels up to 4,000 (every train row), or down to 250;
# - the schedule: a constant rate against warmup and decay, and whether the shape of
#   the decay matters, at 1,000 labels and at more;
# - the learning rate of the blocks against the number of blocks that train;
# - blocks that start "random" against "pretrained", at few and at many labels;
# - the pool: "cls", "mean" or "both", and attend over the patches;
# - a head with hidden layers (depth, width, dropout) against more blocks unfrozen;
# - "dinov2-base" against "dinov2-small" at the same budget.
SPACE = Space(
    {
        "dataset": "clevr-count",
        "encoder": "dinov2-small",
        "unfrozen": Int(1, 3, log=False, step=1),
        "start": "pretrained",
        "n_labels": 1000,
        "lr": 1e-3,
        "lr_blocks": Float(1e-5, 3e-4, log=True, step=None),
        "schedule": Choice(["constant", "warmup-cosine", "warmup-linear"]),
        "weight_decay": 0.01,
        "pool": "mean",
        "attend": False,
        "depth": 0,
        "width": 64,
        "dropout": 0.0,
        "epochs": EPOCHS,
    }
)

# How many minutes do you give this study, on this machine?
MINUTES = 30

logger.remove()
logger.add(sys.stderr, level="WARNING")
datasets.disable_progress_bars()
hub_quiet()
optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_model(config: Config, data: Data) -> nn.Module:
    # the blocks after the cache of this config, frozen or trained as it says; the model
    # goes to the device it trains on
    part = tail(config)
    model = DESIGN.build(
        config,
        blocks=part.blocks,
        norm=part.norm,
        n_frozen=part.n_frozen,
        n_classes=len(data.classes),
    )
    return model.to(DEVICE)


def main() -> None:
    questions = Questions(
        study=STUDY, idea=IDEA, expects=EXPECTS, objective=OBJECTIVE, minutes=MINUTES
    )
    # No pruner: every run takes the same number of steps, and a run with a schedule
    # that decays late is behind in its first epochs without being worse at its last.
    exercise = Exercise(
        HARNESS,
        questions,
        SPACE,
        DESIGN,
        make_model,
        Path(designs.__file__).resolve(),
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
        like="lesson5-notebook",
    )
    exercise.run()


if __name__ == "__main__":
    main()

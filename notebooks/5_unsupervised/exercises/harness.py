"""What lesson 5 gives the study of `study.py`: the CLEVR counting data, the last blocks
of DINOv2, the trainer, the linear probe as baseline and the params a run logs. The
study itself (the budget, the search, the winner rerun, the difference with the
baseline in points) is `hpo.exercise.Exercise`, the same in every lesson.

The task is counting: a CLEVR image holds 3 to 10 objects, and a run gives one of 8
classes, "3" to "10". The encoder is DINOv2, the encoder of lesson 1, and a run trains
its last blocks (0 to 3 of 12) with a head on top. The first blocks stay frozen, so
they ran once, over every image, and their output is cached: a run reads the tokens
that enter the blocks it still has to compute, and computes only those.

The data is four caches, one per encoder and per number of blocks still to run after
the cache, which is what `lastN` in a name says:

- `pttrn-io/clevr-count-dinov2-small-last3` (and `-base-`): the 257 tokens of an image
  (the CLS token and 256 patch tokens, 384 numbers each for small, 768 for base) as
  they enter block 10 of 12, so the last three blocks are still to run;
- `pttrn-io/clevr-count-dinov2-small-last1` (and `-base-`): the tokens as they enter
  block 12, so the last block is still to run.

Each has a `train` split of 5,000 images and a `test` split of 1,000. A run is scored on
1,000 rows cut from train once with a fixed seed, the same rows for every run, and
trains on at most the other 4,000. Test is left alone: it is for the end of the course,
not for choosing a design. The tokens stay float16 in memory and become float32 per
batch, as the loader cuts it.

The trainer axes:

- `encoder`: `dinov2-small` or `dinov2-base`;
- `unfrozen`: how many of the last blocks train, 0 to 3. A run with 0 or 1 reads the
  `last1` cache, a run with 2 or 3 the `last3` cache; the blocks between the cache and
  the first block that trains run frozen. With 0 the last block runs frozen and
  only the head trains: the linear probe of 5.9, when the head is one linear layer;
- `start`: the blocks that train start from the DINOv2 weights (`"pretrained"`) or
  from random ones (`"random"`: every Linear from a truncated normal with std 0.02 and
  a zero bias, every LayerNorm at ones and zeros, every layer scale at ones). The
  encoder's final LayerNorm counts with them when at least one block trains. The
  blocks before the cache have the DINOv2 weights in every run, so `"random"` asks what
  the last blocks add when they learn counting from scratch on top of a pretrained
  start;
- `n_labels`: how many train rows a run takes, 250 to 4,000; the rows under a smaller
  number are a subset of those under a larger one. Every run logs it;
- `lr`: the learning rate of the head; `lr_blocks`: that of the blocks that train. A
  pretrained block wants far smaller steps than a fresh head;
- `schedule`: how the learning rates move within one run, stepped after every
  optimizer step (learning goal 3.8, "Learning rate schedulers"): `"constant"`;
  `"warmup-cosine"`, a linear rise over the first fifteenth of the steps, then cosine
  decay to zero; `"warmup-linear"`, the same rise, then a straight line down to zero;
- `weight_decay`: of AdamW, for every parameter that trains.

A run is a fixed number of optimizer steps of `BATCH` rows, whatever `n_labels` is:
`EPOCHS` epochs of `STEPS_PER_EPOCH` steps, with the validation rows scored after every
epoch. So two runs cost the same, and a run with fewer labels passes over them more
often. A run keeps its last epoch, or with `EARLYSTOP` its best one. It trains through
`hpo.measure.Training`, the training of every lesson, with AdamW in two parameter groups
(`groups`) and the schedule stepped after every optimizer step, on the fastest device
there is (CUDA, MPS, else the CPU). `fit` names every setting of that training,
defaults included, so each can be changed there.

The notebook's helpers are at the end: `run` (one run, logged), `search` (the handed-out
search, which measures what one trial costs on this machine) and `from_study` (a setting
of `study.py`).
"""

import ast
import copy
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import optuna
import torch
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from loguru import logger
from notebooktester import param
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset
from transformers import AutoModel
from transformers.utils import logging as transformers_logging
from vectormesh import VectorCache
from vectormesh.components import Serial

from hpo.exercise import Baseline, Data
from hpo.measure import (
    Architecture,
    Fit,
    OnEpoch,
    ScoreMetric,
    Training,
    best_device,
    earlystop_params,
)
from hpo.record import Idea, RunRecord, Store, StudyLog
from hpo.record.runs import Role
from hpo.search import Choice, Config, Float, Int, Param, Space

# the notebook and study.py print what a run found, not the progress of every download
logger.remove()
logger.add(sys.stderr, level="WARNING")
datasets.disable_progress_bars()
hub_quiet()
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()
optuna.logging.set_verbosity(optuna.logging.WARNING)

EPOCHS = param(10, test=1)  # the epochs of a run
STEPS_PER_EPOCH = param(75, test=2)  # the optimizer steps of an epoch
REPEATS = 1  # one seed per run, the course's default
BATCH = 32
DEVICE = best_device()
# Early stopping, the keywords of vectormesh's EarlyStopping. None trains every epoch
# and a run keeps its last one. A dict stops a run once its validation loss has not
# fallen by more than `delta` for `patience` epochs in a row, and keeps the weights of
# its best epoch, for instance
# {"patience": 3, "delta": 0.0, "monitor": "test_loss", "mode": "min", "save": False, "verbose": False}
# `monitor` is the validation loss ("test_loss", mode "min") or a metric of `metrics`
# in `fit` by its name ("accuracy", "macro_recall", "macro_f1", mode "max").
EARLYSTOP: dict[str, Any] | None = None

# The caches, by encoder and by the blocks still to run after them, with the revision
# every run reads.
CACHES = {
    ("dinov2-small", 3): ("pttrn-io/clevr-count-dinov2-small-last3", "23f7f32054b2a091b002a18bc1102338b615db34"),
    ("dinov2-small", 1): ("pttrn-io/clevr-count-dinov2-small-last1", "38a039e89eb540ad38606fcd946dd36eb0c913e6"),
    ("dinov2-base", 3): ("pttrn-io/clevr-count-dinov2-base-last3", "70b2e80572f25dc8447f98f0f8f6c6063c32cdb6"),
    ("dinov2-base", 1): ("pttrn-io/clevr-count-dinov2-base-last1", "b92d44d2cce46136b27fe5e290920f63d1833ccd"),
}  # fmt: skip
# The encoders whose last blocks a run computes, with the revision of their weights.
ENCODERS = {
    "dinov2-small": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    "dinov2-base": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}  # fmt: skip
MAX_UNFROZEN = 3  # the last3 cache leaves three blocks to run
N_VALID = 1000  # validation rows, cut from train once, with a fixed seed
N_LABELS_ALL = 4000  # every train row that is not a validation row
MIN_LABELS = 250

# The values a string param can take, for the runs that are given their params (see
# hpo.record.StudyLog).
CHOICES: dict[str, list[str]] = {
    "dataset": ["clevr-count"],
    "encoder": list(ENCODERS),
    "start": ["pretrained", "random"],
    "schedule": ["constant", "warmup-cosine", "warmup-linear"],
    "pool": ["cls", "mean", "both"],
}

# The baseline's choices, under the names the class view puts on its axes: the linear
# probe, one linear layer on the mean of the patch tokens of the frozen encoder, every
# train row. A linear layer alone on the frozen tokens takes larger steps than a head on
# blocks that train: at 1e-3 it is still far from fitted after one run's steps.
LINEAR: Config = {
    "dataset": "clevr-count",
    "encoder": "dinov2-small",
    "unfrozen": 0,
    "start": "pretrained",
    "n_labels": N_LABELS_ALL,
    "pool": "mean",
    "attend": False,
    "depth": 0,
    "width": 0,
    "dropout": 0.0,
    "lr": 1e-2,
    "lr_blocks": 3e-5,
    "schedule": "warmup-cosine",
    "weight_decay": 0.01,
}


@dataclass(frozen=True)
class Rows:
    """One split of a cache: the tokens `(n, 257, dim)` in float16 and the label of
    every row (0 for three objects, 7 for ten)."""

    tokens: Tensor
    label: Tensor


@cache
def load(encoder: str, left: int, split: str = "train") -> Rows:
    """Every row of one split of the cache of `encoder` with `left` blocks still to run."""
    if (encoder, left) not in CACHES:
        raise KeyError(
            f"no cache for the encoder {encoder!r} with {left} blocks left; CACHES has "
            f"{sorted(CACHES)}"
        )
    repo, revision = CACHES[(encoder, left)]
    rows = VectorCache.from_hub(repo, split=split, revision=revision).dataset
    return columns(rows)


def columns(rows: datasets.Dataset) -> Rows:
    """The tokens and the labels of a split, read a slice at a time so the tokens are
    never held in float32 all at once."""
    rows = rows.with_format("numpy", columns=["tokens", "label"])
    first = rows[0]["tokens"]
    tokens = np.empty((len(rows), *first.shape), dtype=np.float16)
    for i in range(0, len(rows), 500):
        tokens[i : i + 500] = rows[i : i + 500]["tokens"]
    return Rows(
        tokens=torch.from_numpy(tokens),
        label=torch.from_numpy(np.asarray(rows["label"])).long(),
    )


@cache
def classes() -> list[str]:
    """The 8 class names, the counts "3" to "10", in the order of their labels."""
    return [str(n) for n in range(3, 11)]


@cache
def order() -> tuple[np.ndarray, np.ndarray]:
    """The validation rows, and the train rows in the order `n_labels` takes them:
    shuffled once with a fixed seed, so 500 labels are the first 500 and a subset of
    1,000. Every cache holds the same images in the same order, so every run cuts the
    same rows."""
    rows = np.random.default_rng(0).permutation(N_VALID + N_LABELS_ALL)
    return np.sort(rows[:N_VALID]), rows[N_VALID:]


def check_n_labels(n_labels: object) -> int:
    """`n_labels` as it stands, or a `ValueError` that says what it is."""
    whole = isinstance(n_labels, int | np.integer) and not isinstance(n_labels, bool)
    if not whole or not MIN_LABELS <= int(n_labels) <= N_LABELS_ALL:
        raise ValueError(
            "n_labels is the number of train rows a run takes, a whole number from "
            f"{MIN_LABELS} to {N_LABELS_ALL} (every row), not {n_labels!r}"
        )
    return int(n_labels)


def check_unfrozen(unfrozen: object) -> int:
    """`unfrozen` as it stands, or a `ValueError` that says what it is."""
    whole = isinstance(unfrozen, int | np.integer) and not isinstance(unfrozen, bool)
    if not whole or not 0 <= int(unfrozen) <= MAX_UNFROZEN:
        raise ValueError(
            "unfrozen is the number of last blocks of the encoder that train, a whole "
            f"number from 0 to {MAX_UNFROZEN}, not {unfrozen!r}"
        )
    return int(unfrozen)


def blocks_left(unfrozen: int) -> int:
    """The blocks still to run after the cache a run reads: 1 for 0 or 1 blocks that
    train, 3 for 2 or 3."""
    return 1 if unfrozen <= 1 else MAX_UNFROZEN


def as_float(batch: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """A batch of tokens in float32, its labels as they are."""
    tokens, label = batch
    return tokens.float(), label


def loader(rows: TensorDataset, steps: int | None = None) -> DataLoader:
    """Batches of `BATCH` rows in float32: `steps` batches drawn in random order (passing
    over the rows as often as that takes), or every row once, in order. A batch is cut
    from the tensors in one index, not row by row."""
    if steps is None:
        batches = BatchSampler(range(len(rows)), BATCH, drop_last=False)
    else:
        draw = RandomSampler(rows, num_samples=steps * BATCH)
        batches = BatchSampler(draw, BATCH, drop_last=False)
    return DataLoader(rows, sampler=batches, batch_size=None, collate_fn=as_float)


@cache
def pretrained(encoder: str) -> nn.Module:
    """The DINOv2 model of `encoder`, loaded once per process, on the CPU."""
    if encoder not in ENCODERS:
        raise KeyError(f"no encoder {encoder!r}; ENCODERS has {list(ENCODERS)}")
    name, revision = ENCODERS[encoder]
    return AutoModel.from_pretrained(name, revision=revision).eval()


def blocks_of(model: nn.Module) -> nn.ModuleList:
    """The transformer blocks of a DINOv2 model, in order."""
    found = getattr(model, "layers", None)
    if found is None:
        found = getattr(model.get_submodule("encoder"), "layer", None)
    if not isinstance(found, nn.ModuleList):
        raise TypeError(f"{type(model).__name__} has no list of blocks")
    return found


def restart(module: nn.Module) -> None:
    """Random weights for every part of `module`: every Linear from a truncated normal
    with std 0.02 and a zero bias, every LayerNorm at ones and zeros, every layer scale
    at ones."""
    for part in module.modules():
        if isinstance(part, nn.Linear):
            nn.init.trunc_normal_(part.weight, std=0.02)
            if part.bias is not None:
                nn.init.zeros_(part.bias)
        elif isinstance(part, nn.LayerNorm):
            nn.init.ones_(part.weight)
            nn.init.zeros_(part.bias)
    for name, weights in module.named_parameters():
        if "lambda" in name:  # the layer scale of a DINOv2 block
            nn.init.ones_(weights)


class Block(nn.Module):
    """One transformer block of DINOv2 that gives the tokens as one tensor, `(batch,
    tokens, dim)` in and out. Depending on its version, transformers' block gives a
    tensor or a tuple that starts with it."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(self, tokens: Tensor) -> Tensor:
        out = self.block(tokens)
        return out[0] if isinstance(out, tuple) else out


@dataclass(frozen=True)
class Tail:
    """The part of the encoder a run computes: the blocks after the cache, in order, of
    which the first `n_frozen` run frozen, and the encoder's final LayerNorm."""

    blocks: nn.ModuleList
    norm: nn.LayerNorm
    n_frozen: int


def tail(config: Config) -> Tail:
    """A fresh copy of the blocks after the cache of `config` and of the final
    LayerNorm. The blocks that train (and the LayerNorm, when one does) start from the
    DINOv2 weights or from random ones (`start`); the others keep the DINOv2 weights
    and never train."""
    encoder = str(config.get("encoder", "dinov2-small"))
    unfrozen = check_unfrozen(config.get("unfrozen", 0))
    start = str(config.get("start", "pretrained"))
    if start not in CHOICES["start"]:
        raise KeyError(f"start {start!r}: the harness gives {CHOICES['start']}")
    model = pretrained(encoder)
    left = blocks_left(unfrozen)
    blocks = nn.ModuleList(Block(copy.deepcopy(b)) for b in blocks_of(model)[-left:])
    norm = copy.deepcopy(model.get_submodule("layernorm"))
    if not isinstance(norm, nn.LayerNorm):
        raise TypeError(f"{type(model).__name__} has no final LayerNorm")
    n_frozen = len(blocks) - unfrozen
    trained: list[nn.Module] = [*blocks[n_frozen:], norm] if unfrozen else []
    for part in [*blocks, norm]:
        part.requires_grad_(any(part is t for t in trained))
    if start == "random":
        for part in trained:
            restart(part)
    return Tail(blocks=blocks, norm=norm, n_frozen=n_frozen)


def schedule(optimizer: torch.optim.Optimizer, kind: str, total: int) -> LRScheduler:
    """The scheduler of `kind` over `total` optimizer steps (3.8), stepped after every
    one. Each moves every learning rate of the optimizer by the same factor."""
    if kind == "constant":
        return LambdaLR(optimizer, lambda step: 1.0)
    if kind in ("warmup-cosine", "warmup-linear"):
        warmup = max(1, round(total / 15))
        cosine = kind == "warmup-cosine"

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            done = (step - warmup) / max(1, total - warmup)  # 0 to 1 over the decay
            return 0.5 * (1 + math.cos(math.pi * done)) if cosine else 1 - done

        return LambdaLR(optimizer, factor)
    raise KeyError(f"schedule {kind!r}: the harness gives {CHOICES['schedule']}")


def groups(model: nn.Module, config: Config) -> list[dict]:
    """The parameter groups of AdamW: every parameter under `encoder.` that has
    `requires_grad` at `lr_blocks`, every other one that has it at the optimizer's `lr`
    (the head's). Without blocks that train there is one group, the head's."""
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    blocks = [p for n, p in trained if n.startswith("encoder.")]
    head = [p for n, p in trained if not n.startswith("encoder.")]
    if check_unfrozen(config.get("unfrozen", 0)) and not blocks:
        raise ValueError(
            "fit: unfrozen asks for blocks that train, but the model has no "
            "parameter under 'encoder.' that trains; keep the blocks and the norm "
            "of the encoder under self.encoder (designs.py)"
        )
    found: list[dict] = [{"params": head}]
    if blocks:
        found.append({"params": blocks, "lr": float(config.get("lr_blocks", 3e-5))})
    return found


class Probe(nn.Module):
    """The baseline: the frozen tail of the encoder, the mean of its patch tokens, and
    one linear layer."""

    def __init__(self, part: Tail, n_classes: int) -> None:
        super().__init__()
        self.encoder = Serial([*part.blocks, part.norm])
        self.linear = nn.Linear(part.norm.normalized_shape[0], n_classes)

    def forward(self, tokens: Tensor) -> Tensor:
        with torch.no_grad():
            tokens = self.encoder(tokens)
        return self.linear(tokens[:, 1:].mean(1))


@dataclass
class Lesson5:
    """Lesson 5's harness for `hpo.exercise.Exercise`: the last blocks of DINOv2 and a
    head, trained to count."""

    lesson: int = 5
    epochs: int = EPOCHS
    repeats: int = REPEATS
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(
        {
            "dataset",
            "encoder",
            "unfrozen",
            "start",
            "n_labels",
            "lr",
            "lr_blocks",
            "schedule",
            "weight_decay",
            "epochs",
        }
    )
    choices: Mapping[str, Sequence[str]] = field(default_factory=lambda: CHOICES)
    store: Store = field(default_factory=Store.default)

    def data(self, config: Config) -> Data:
        if config.get("dataset", "clevr-count") != "clevr-count":
            raise KeyError(
                f"lesson 5 has one dataset, 'clevr-count', not {config['dataset']!r}"
            )
        encoder = str(config.get("encoder", "dinov2-small"))
        unfrozen = check_unfrozen(config.get("unfrozen", 0))
        n_labels = check_n_labels(config.get("n_labels", N_LABELS_ALL))
        left = blocks_left(unfrozen)
        rows = load(encoder, left)
        valid, train = order()
        train = np.sort(train[:n_labels])
        dim = int(rows.tokens.shape[-1])
        return Data(
            train=loader(
                TensorDataset(rows.tokens[train], rows.label[train]), STEPS_PER_EPOCH
            ),
            test=loader(TensorDataset(rows.tokens[valid], rows.label[valid])),
            classes=classes(),
            example=torch.zeros(2, *rows.tokens.shape[1:]),
            dims={
                "dim": dim,
                "n_tokens": int(rows.tokens.shape[1]),
                "blocks_left": left,
                "n_frozen": left - unfrozen,
                "n_labels": n_labels,
                "steps_per_epoch": STEPS_PER_EPOCH,
                "rows_per_epoch": STEPS_PER_EPOCH * BATCH,
            },
        )

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` for `epochs` epochs of `STEPS_PER_EPOCH` steps and score it on
        the validation rows after every epoch, through `hpo.measure.Training`: AdamW on
        `groups`, the schedule moving every group after every step, and `EARLYSTOP`.
        Every setting is named, defaults included."""
        epochs = int(config.get("epochs", EPOCHS))
        total = epochs * len(data.train)
        kind = str(config.get("schedule", "warmup-cosine"))
        training = Training(
            lr=float(config.get("lr", 1e-3)),
            epochs=epochs,
            logdir=self.store.logdir(),
            optimizer=torch.optim.AdamW,
            optimizer_kwargs={
                "weight_decay": float(config.get("weight_decay", 0.01)),
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "amsgrad": False,
            },
            param_groups=lambda m: groups(m, config),
            scheduler=lambda optimizer: schedule(optimizer, kind, total),
            scheduler_interval="step",
            metrics=[
                ScoreMetric("accuracy", data.classes),
                ScoreMetric("macro_recall", data.classes),
                ScoreMetric("macro_f1", data.classes),
            ],
            earlystop_kwargs=EARLYSTOP,
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
            device=DEVICE,
        )
        return training.fit(model, data.train, data.test, data.classes, on_epoch)

    def baseline(self, dataset: str) -> Baseline:
        """The linear probe: the last block of `dinov2-small` frozen, the mean of the
        patch tokens and one linear layer, every train row."""
        config = {**LINEAR, "dataset": dataset, "epochs": EPOCHS}
        return Baseline(
            config=config,
            make=lambda data: Probe(tail(config), len(data.classes)).to(DEVICE),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the budget, and the size of its data, with
        `n_labels` and the blocks left after its cache whatever the config names."""
        return {"epochs": EPOCHS, **earlystop_params(EARLYSTOP), **config, **data.dims}


HARNESS = Lesson5()


# The notebook's helpers. Part 1 is the same for everyone, so its idea is the course's:
# "lesson 5 as handed out".
SEED = 0
OBJECTIVE = "accuracy"
NOTEBOOK = "lesson5-notebook"
Make = Callable[[Config, Data], nn.Module]


@cache
def notebook_runs() -> StudyLog:
    """The study `lesson5-notebook-runs`: the runs of Part 1 that are not trials."""
    return StudyLog.runs(
        name=f"{NOTEBOOK}-runs",
        idea=Idea.handed_out(lesson=5),
        objective=OBJECTIVE,
        choices=CHOICES,
        store=HARNESS.store,
    )


def run(name: str, config: Config, role: Role, make: Make) -> dict:
    """One run of `config` from `SEED`: trained, its accuracy, FLOPs and latency
    measured, and logged to `lesson5-notebook-runs` with its curves per epoch. Returns
    it as a row."""
    data = HARNESS.data(config)
    torch.manual_seed(SEED)
    model = make(config, data)
    fit = HARNESS.fit(model, data, config)
    architecture = Architecture.of(model, data.example)
    notebook_runs().log(
        name=name,
        role=role,
        results=fit.as_repeats(),
        dataset="clevr-count",
        params=HARNESS.params(config, data),
        architecture=architecture,
        curves=fit.curves,
    )
    return {
        "name": name,
        "accuracy": fit.scores().accuracy,
        "curve": fit.curves.accuracy,
        "seconds": fit.seconds,
        "n_params": architecture.n_params,
        "n_trainable": architecture.n_trainable,
        "flops": architecture.flops_per_image,
        "latency_us": architecture.latency_us,
        **{k: config[k] for k in ("unfrozen", "n_labels", "schedule") if k in config},
    }


def search(space: Space, n_trials: int, make: Make) -> list[dict]:
    """The search of Part 1 in the study `lesson5-notebook`: `n_trials` trials drawn at
    random from `space`, each logged with its FLOPs and latency. The study's trials are
    what `make study` reads the cost of one trial on this machine from. Returns them as
    rows."""
    log = StudyLog.search(
        name=NOTEBOOK,
        space=space,
        idea=Idea.handed_out(lesson=5),
        objective=OBJECTIVE,
        attrs={"origin": "notebook"},
        store=HARNESS.store,
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
    )
    mine: list[int] = []  # the numbers of this search's trials

    def run_trial(trial: optuna.Trial) -> float:
        mine.append(trial.number)
        config = space.draw(trial)
        data = HARNESS.data(config)
        model = make(config, data)
        seen = Fit()

        def to_optuna(epoch: int, fit: Fit) -> None:
            trial.report(fit.scores().get(OBJECTIVE), epoch)

        try:
            seen = HARNESS.fit(model, data, config, to_optuna)
            return seen.scores().get(OBJECTIVE)
        finally:
            log.record(
                trial,
                RunRecord(
                    role="trial",
                    dataset="clevr-count",
                    config=config,
                    fixed=space.fixed(),
                    train_seconds=seen.seconds,
                    curves=seen.curves,
                    scores=seen.confusion.scores() if seen.confusion else None,
                    confusion=seen.confusion,
                    extra={
                        **{
                            k: v
                            for k, v in HARNESS.params(config, data).items()
                            if k not in config
                        },
                        **seen.kept(),
                    },
                ),
                Architecture.of(model, data.example),
            )

    # no progress bar: a saved notebook keeps it at its first frame
    log.study.optimize(run_trial, n_trials=n_trials)
    done = [t for t in log.trials(optuna.trial.TrialState.COMPLETE) if t.number in mine]
    return [
        {
            "name": f"trial {t.number}",
            "accuracy": t.value,
            "flops": t.user_attrs["flops_per_image"],
            "seconds": t.user_attrs.get("train_seconds"),
            **t.params,
        }
        for t in done
    ]


def from_study(name: str) -> Param | Space:
    """The value `study.py` gives `name` (`"SPACE"`, `"MINUTES"`), as it stands. Only that
    assignment is read: the rest of `study.py` asks for your own words first."""
    source = (Path(__file__).resolve().parent / "study.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name:
            names = {"Space": Space, "Choice": Choice, "Float": Float, "Int": Int}
            given = {"EPOCHS": EPOCHS, "N_LABELS_ALL": N_LABELS_ALL}
            return eval(ast.unparse(node.value), {**names, **given})
    raise ValueError(f"study.py gives no value to {name}")

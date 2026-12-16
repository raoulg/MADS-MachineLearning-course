"""How a model is trained: vectormesh's Trainer, timed, and scored with every metric of
`hpo.measure.metrics` on the whole test set after every epoch."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from vectormesh.training import Trainer, TrainerSettings

from hpo.measure.metrics import (
    OBJECTIVES,
    Confusion,
    MetricName,
    Objective,
    Repeats,
    Scorer,
    Scores,
    check_measures,
    labels_of,
)
from hpo.measure.tensors import Batch, Targets
from hpo.search.space import Param


class Curves(BaseModel):
    """Per epoch: the losses, and the scalar metrics under their own names."""

    train_loss: list[float] = Field(default_factory=list)
    test_loss: list[float] = Field(default_factory=list)
    accuracy: list[float] = Field(default_factory=list)
    macro_recall: list[float] = Field(default_factory=list)
    macro_f1: list[float] = Field(default_factory=list)

    def add(self, train_loss: float, test_loss: float, scores: Scores | None) -> None:
        self.train_loss.append(float(train_loss))
        self.test_loss.append(float(test_loss))
        if scores is not None:
            for m in OBJECTIVES:
                getattr(self, m).append(scores.get(m))

    def attrs(self) -> dict[str, list[float]]:
        """Every curve that holds an epoch, as a run logs it."""
        return {
            name: [round(v, 5) for v in values]
            for name, values in self.model_dump().items()
            if values
        }


class Fit(BaseModel):
    """What training a model gave: the confusion of the epoch it kept, the seconds spent
    in training steps, the curves, and the measures a lesson's harness takes of the
    trained model besides its confusion (`hpo.measure.metrics`, empty when it takes
    none). `kept_epoch`, counted from 1, is the epoch whose weights early stopping
    kept; without early stopping it is None and the fit keeps its last epoch."""

    confusion: Confusion | None = None
    seconds: float = 0.0
    curves: Curves = Field(default_factory=Curves)
    measures: dict[str, float] = Field(default_factory=dict)
    kept_epoch: int | None = None

    def kept(self) -> dict[str, Param]:
        """The epoch early stopping kept, as a run logs it; empty without early
        stopping."""
        return {} if self.kept_epoch is None else {"kept_epoch": self.kept_epoch}

    def scores(self) -> Scores:
        if self.confusion is None:
            raise ValueError("this fit ran no epoch, so it has no scores")
        return self.confusion.scores()

    def get(self, name: MetricName) -> float:
        """One metric: a measure by its name, else a metric of the confusion
        (`Scores.get`)."""
        if name in self.measures:
            return self.measures[name]
        return self.scores().get(name)

    def as_repeats(self) -> Repeats:
        """This fit as a run of one repeat."""
        if self.confusion is None and not self.measures:
            raise ValueError("this fit ran no epoch, so it has no scores")
        check_measures(self.measures)
        measures = [dict(self.measures)] if self.measures else []
        runs = [self.confusion] if self.confusion is not None else []
        return Repeats(runs=runs, seconds=self.seconds, measures=measures)


# Called after every epoch with the epoch's number and the fit so far; it may raise
# optuna.TrialPruned to stop the training.
OnEpoch = Callable[[int, Fit], None]


class TimedTrainer(Trainer):
    """A Trainer that adds up the seconds spent in training steps. Evaluation after every
    epoch is not counted: `train_seconds` is the cost of fitting, not of scoring."""

    train_seconds: float = 0.0

    def trainbatches(self) -> float:
        start = time.perf_counter()
        loss = super().trainbatches()
        self.train_seconds += time.perf_counter() - start
        return loss


class ScoreMetric:
    """One metric of `Scores` (`"accuracy"`, `"macro_recall"`, `"macro_f1"`) as a metric
    of vectormesh's Trainer: called once per epoch on the targets and outputs of every
    validation batch, and named by its `str()`, which is what `EarlyStopping`'s
    `monitor` names. It counts as the `Scorer` does, so its value is the one the curves
    log."""

    def __init__(self, name: Objective, classes: Sequence[str]) -> None:
        if name not in OBJECTIVES:
            raise ValueError(f"ScoreMetric: {name!r} is not one of {OBJECTIVES}")
        self.name = name
        self.classes = [str(c) for c in classes]

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"ScoreMetric({self.name!r})"

    def __call__(self, targets: Targets, outputs: torch.Tensor) -> float:
        guess = outputs.argmax(dim=-1).cpu()
        confusion = Confusion.of(labels_of(targets).cpu(), guess, self.classes)
        return confusion.scores().get(self.name)


def earlystop_params(earlystop_kwargs: dict[str, Any] | None) -> dict[str, Param]:
    """Early stopping as the params of a run: `earlystop` False, or True with what it
    watches, its patience and its delta (vectormesh's defaults where a key is left
    out)."""
    if earlystop_kwargs is None:
        return {"earlystop": False}
    return {
        "earlystop": True,
        "earlystop_monitor": str(earlystop_kwargs.get("monitor", "test_loss")),
        "earlystop_patience": int(earlystop_kwargs.get("patience", 7)),
        "earlystop_delta": float(earlystop_kwargs.get("delta", 0.0)),
    }


def best_device() -> str:
    """The fastest device on this machine: cuda, then mps, then cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Training(BaseModel):
    """How a model learns, where its trainer may write, and on which device it trains.

    No field has a default: a lesson's harness states every choice, so a student reads
    each one there and can change it there. The optimizer trains `model.parameters()`
    at `lr`, or the groups `param_groups` builds from the model (a group without its
    own `lr` takes `lr`); `optimizer_kwargs` are the optimizer's other settings for
    every group, such as `weight_decay`. `scheduler` is built on the optimizer and
    stepped once per epoch or, with `scheduler_interval="step"`, after every optimizer
    step; `None` keeps the learning rates where they start. `earlystop_kwargs` are
    those of vectormesh's `EarlyStopping`: `None` trains every epoch and keeps the
    last one; a dict stops after `patience` epochs without a better validation loss
    and keeps the weights of the best epoch, which is the epoch the fit is scored on.
    It watches the validation loss (`"monitor": "test_loss"`, `"mode": "min"`) or one
    of `metrics` by its name (`"monitor": "accuracy"`, `"mode": "max"`). `metrics` are
    what vectormesh's Trainer computes on the validation rows after every epoch, such
    as `ScoreMetric`s; the fit's scores and curves come from the `Scorer`, whatever
    `metrics` holds.
    `device=None` is the fastest device there is. Each goes to vectormesh's `Trainer`
    as it is."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    lr: float
    epochs: int
    logdir: Path
    optimizer: type[torch.optim.Optimizer]
    optimizer_kwargs: dict[str, Any]
    param_groups: Callable[[nn.Module], Iterable] | None
    scheduler: Callable[[torch.optim.Optimizer], LRScheduler] | None
    scheduler_interval: Literal["epoch", "step"]
    metrics: list[Callable]
    earlystop_kwargs: dict[str, Any] | None
    loss_fn: nn.Module
    device: str | None

    def fit(
        self,
        model: nn.Module,
        train: DataLoader[Batch],
        test: DataLoader[Batch],
        classes: Sequence[str],
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` and score it on `test` after every epoch; `on_epoch` sees the
        fit after each one. With early stopping the model ends on its best epoch, and
        the fit's confusion is that epoch's."""
        scorer = Scorer(test, classes)
        fit = Fit()

        def report(
            epoch: int,
            train_loss: float,
            test_loss: float,
            metric_dict: dict[str, float],  # empty: the trainer computes no metric
        ) -> None:
            fit.confusion = scorer(model)
            fit.seconds = trainer.train_seconds
            fit.curves.add(train_loss, test_loss, fit.confusion.scores())
            if on_epoch is not None:
                on_epoch(epoch, fit)

        settings = TrainerSettings(
            epochs=self.epochs,
            metrics=self.metrics,
            logdir=self.logdir,
            train_steps=len(train),
            valid_steps=len(test),
            optimizer_kwargs={**self.optimizer_kwargs, "lr": self.lr},
            scheduler_kwargs={},  # `scheduler` is built on the optimizer alone
            scheduler_interval=self.scheduler_interval,
            earlystop_kwargs=self.earlystop_kwargs,
        )
        device = self.device or best_device()
        trainer = TimedTrainer(
            model=model,
            settings=settings,
            loss_fn=self.loss_fn.to(device),
            optimizer=self.optimizer,
            param_groups=self.param_groups,
            scheduler=self.scheduler,
            traindataloader=train,
            validdataloader=test,
            progress=False,
            reporters=[report],
            device=device,
        )
        result = trainer.loop()
        if trainer.early_stopping is not None:
            # the loop ended on the weights of the best epoch
            fit.confusion = scorer(model)
            fit.kept_epoch = result.epoch + 1
        fit.seconds = trainer.train_seconds
        return fit


def repeat(
    make: Callable[[], nn.Module], fit: Callable[[nn.Module], Fit], n: int
) -> Repeats:
    """`n` runs of the model `make()` builds, each from other random weights (nothing is
    seeded); `fit(model)` trains one."""
    fits = [fit(make()) for _ in range(n)]
    scored = [f for f in fits if f.confusion is not None or f.measures]
    seconds = sum(f.seconds for f in fits) / max(1, len(fits))
    measures = (
        [dict(f.measures) for f in scored] if any(f.measures for f in scored) else []
    )
    return Repeats(
        runs=[f.confusion for f in scored if f.confusion is not None],
        seconds=seconds,
        measures=measures,
    )

"""What a run of lesson 2's study trains with: every setting of the training, the axes
of the trainer, and the baseline. README.md says what each of them is."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
from notebooktester import param
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from hpo.exercise import Baseline, Data
from hpo.measure import Fit, OnEpoch, ScoreMetric, Training, earlystop_params
from hpo.record import Store
from hpo.search import Config, Param

from .data import heartbeats


class Axes(BaseModel):
    """The axes of the trainer: what a config holds besides the choices of the design.
    An axis a config leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True, strict=True)

    dataset: Literal["mitbih"] = "mitbih"
    lr: float = 1e-3
    epochs: int
    # 0 is the plain loss, 1 weighs every class as much as the others
    class_weight: float = 0.0
    # the train beats a run keeps, None for all; the patients scored on are always all six
    n_train: int | None = param(None, test=2000)


def weights(counts: np.ndarray, power: float) -> Tensor:
    """The weight of every class in the loss: `(n / (k * n_class)) ** power`."""
    balanced = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(balanced**power, dtype=torch.float32)


def linear(steps: int, n_classes: int) -> nn.Module:
    """The baseline: one linear layer on the steps of the beat,
    (batch, steps, 1) -> (batch, n_classes)."""
    return nn.Sequential(nn.Flatten(), nn.Linear(steps, n_classes))


@dataclass
class Lesson2:
    """Lesson 2's harness for `hpo.exercise.Exercise`: a model of one heartbeat."""

    lesson: int = 2
    epochs: int = param(8, test=1)  # the epochs every run trains
    batch_size: int = 128  # beats per optimizer step, and per batch of validation
    repeats: int = param(
        3, test=2
    )  # runs of one config, each from other random weights
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(Axes.model_fields)
    # the values a string param can take, for the runs that are given their params
    choices: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "dataset": ["mitbih"],
            "downsample": ["pool", "stride"],
            "norm": ["none", "batch", "layer"],
            "skip": ["none", "add", "highway", "excite"],
        }
    )
    # The keywords of vectormesh's EarlyStopping, or None: every run trains every epoch
    # and keeps its last one. README.md shows the keywords that stop a run early.
    earlystop: dict[str, Any] | None = None
    store: Store = field(default_factory=Store.default)

    def axes(self, config: Config) -> Axes:
        """The trainer's axes in a config; the rest of the config is the design's."""
        return Axes.model_validate(
            {
                "epochs": self.epochs,
                **{k: v for k, v in config.items() if k in Axes.model_fields},
            }
        )

    def data(self, config: Config) -> Data:
        return heartbeats(self.axes(config).n_train, self.batch_size)

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` through `hpo.measure.Training`, with the class weights of
        `class_weight` in the loss, and score it on the validation patients after every
        epoch. Every setting is named, defaults included."""
        axes = self.axes(config)
        labels = data.train.dataset.tensors[1]  # ty: ignore[missing-attribute]  (a TensorDataset)
        counts = np.bincount(labels.numpy(), minlength=len(data.classes))
        loss_fn = nn.CrossEntropyLoss(
            weight=weights(counts, axes.class_weight), label_smoothing=0.0
        )
        training = Training(
            lr=axes.lr,
            epochs=axes.epochs,
            logdir=self.store.logdir(),
            optimizer=torch.optim.Adam,
            optimizer_kwargs={
                "weight_decay": 0.0,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "amsgrad": False,
            },
            param_groups=None,  # every parameter in one group, at `lr`
            scheduler=None,  # `lr` stays where it starts
            scheduler_interval="epoch",
            metrics=[
                ScoreMetric("accuracy", data.classes),
                ScoreMetric("macro_recall", data.classes),
                ScoreMetric("macro_f1", data.classes),
            ],
            earlystop_kwargs=self.earlystop,
            loss_fn=loss_fn,
            device=None,  # the fastest device there is
        )
        return training.fit(model, data.train, data.test, data.classes, on_epoch)

    def baseline(self, dataset: str) -> Baseline:
        """A linear model on the 187 steps of the beat, with the plain loss. Its config
        names its choices as the class view names its axes."""
        return Baseline(
            config={
                "kernel_size": 0,
                "width": 0,
                "depth": 0,
                "downsample": "pool",
                "norm": "none",
                "sigma": 0.0,
                "dropout": 0.0,
                "parallel": False,
                "fold": False,
                "state": False,
                "skip": "none",
                "class_weight": 0.0,
                "lr": 1e-3,
                "dataset": dataset,
                "epochs": self.epochs,
            },
            make=lambda data: linear(data.dims["steps"], len(data.classes)),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the budget, how it stops, the shape of a
        beat."""
        return {
            "epochs": self.epochs,
            **earlystop_params(self.earlystop),
            **config,
            **data.dims,
        }


HARNESS = Lesson2()

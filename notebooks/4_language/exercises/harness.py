"""What a run of lesson 4's study trains with: every setting of the training, the axes
of the trainer, and the baseline. README.md says what each of them is."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from notebooktester import param
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from vectormesh.components import MaskedMeanAggregator, Projection, Serial

from hpo.exercise import Baseline, Data
from hpo.measure import Fit, OnEpoch, ScoreMetric, Training, earlystop_params
from hpo.record import Store
from hpo.search import Config, Param

from .data import CHUNKS_ALL, opinions
from .designs import Stream


class Axes(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    dataset: Literal["scotus"] = "scotus"
    # the share of the training opinions a run trains on, the same share of every area
    share: float = Field(default=1.0, ge=0.05, le=1.0)
    # the most chunks a run reads of an opinion, its first ones
    max_chunks: int = Field(default=CHUNKS_ALL, ge=1, le=CHUNKS_ALL)
    lr: float = 1e-3
    epochs: int  # the most epochs a run trains


def linear(dim: int, n_classes: int) -> nn.Module:
    """The baseline: the masked mean of an opinion's chunk vectors, one linear layer."""
    return Stream(0, Serial([MaskedMeanAggregator(), Projection(dim, n_classes)]))


@dataclass
class Lesson4:
    """Lesson 4's harness for `hpo.exercise.Exercise`: a model over an opinion's chunks."""

    lesson: int = 4
    # the most epochs a run trains; early stopping ends it before that
    epochs: int = param(100, test=1)
    repeats: int = 1  # one seed per run
    batch_size: int = 64  # the opinions of one optimizer step
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(Axes.model_fields)
    # the values a string param can take, for the runs that are given their params
    choices: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "dataset": ["scotus"],
            "aggregate": ["mean", "weighted"],
        }
    )
    # The keywords of vectormesh's EarlyStopping: a run stops once its validation macro
    # F1 has not improved for `patience` epochs in a row, and keeps the weights of its
    # best epoch.
    earlystop: Mapping[str, Any] = field(
        default_factory=lambda: {
            "patience": param(10, test=1),
            "delta": 0.0,
            "monitor": "macro_f1",
            "mode": "max",
            "save": False,
            "verbose": False,
        }
    )
    store: Store = field(default_factory=Store.default)

    def axes(self, config: Config) -> Axes:
        """The trainer's axes in a config; the rest of the config is the design's. A
        config that names no epochs trains for the harness's."""
        named = {k: v for k, v in config.items() if k in Axes.model_fields}
        return Axes.model_validate({"epochs": self.epochs, **named})

    def data(self, config: Config) -> Data:
        axes = self.axes(config)
        return opinions(axes.share, axes.max_chunks, self.batch_size)

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` through `hpo.measure.Training` and score it on the validation
        opinions after every epoch. Every setting is named, defaults included."""
        axes = self.axes(config)
        training = Training(
            lr=axes.lr,
            epochs=axes.epochs,
            logdir=self.store.logdir(),
            optimizer=torch.optim.AdamW,
            optimizer_kwargs={
                "weight_decay": 0.01,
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
            earlystop_kwargs=dict(self.earlystop),
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
            device="cpu",
        )
        return training.fit(model, data.train, data.test, data.classes, on_epoch)

    def baseline(self, dataset: str) -> Baseline:
        """The linear model on every chunk of every training opinion. Its config names
        its choices as the class view names its axes."""
        return Baseline(
            config={
                "dataset": dataset,
                "share": 1.0,
                "max_chunks": CHUNKS_ALL,
                "width": 0,
                "attention": False,
                "aggregate": "mean",
                "regex": False,
                "dense": False,
                "dropout": 0.0,
                "lr": 1e-3,
                "epochs": self.epochs,
            },
            make=lambda data: linear(data.dims["dim"], len(data.classes)),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the budget, how it stops, and the size of
        its data."""
        return {
            "epochs": self.epochs,
            **earlystop_params(dict(self.earlystop)),
            **config,
            **data.dims,
        }


HARNESS = Lesson4()

"""What a run of lesson 1's study trains with: every setting of the training, the axes
of the trainer, and the baseline. README.md says what each of them is."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from notebooktester import param
from pydantic import BaseModel, ConfigDict
from torch import nn

from hpo.exercise import Baseline, Data
from hpo.measure import Fit, OnEpoch, ScoreMetric, Training, earlystop_params
from hpo.record import Store
from hpo.search import Config, Param

from .data import CACHES, vectors


class Axes(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    dataset: str  # a key of CACHES
    encoder: str  # an encoder CACHES has for that dataset
    # the training vectors a run takes, a shuffled subset; None takes them all
    n_train: int | None = None
    lr: float = 1e-3
    epochs: int  # the epochs a run trains


def linear(embed_dim: int, n_classes: int) -> nn.Module:
    """The baseline: one linear layer from the vector to a score per class."""
    return nn.Linear(embed_dim, n_classes)


@dataclass
class Lesson1:
    """Lesson 1's harness for `hpo.exercise.Exercise`: a head over cached vectors."""

    lesson: int = 1
    # the epochs a run trains: as many as in 05_exercises.ipynb, so that Part 1's
    # trials say what one trial costs here
    epochs: int = param(15, test=1)
    # the runs of the baseline and of the winner, each from other random weights
    repeats: int = param(3, test=2)
    batch_size: int = 64  # the vectors of one optimizer step
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(Axes.model_fields)
    # the values a string param can take, for the runs that are given their params
    choices: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "dataset": list(CACHES),
            "encoder": sorted({enc for encs in CACHES.values() for enc in encs}),
            "activation": ["relu", "gelu", "tanh", "sigmoid", "none"],
            "norm": ["none", "batch", "layer"],
            "skip": ["none", "add", "highway"],
        }
    )
    # the keywords of vectormesh's EarlyStopping, or None: a run trains every epoch
    # and keeps its last one. README.md says what a dict of them does.
    earlystop: dict[str, Any] | None = None
    store: Store = field(default_factory=Store.default)

    def axes(self, config: Config) -> Axes:
        """The trainer's axes in a config; the rest of the config is the design's. A
        config that names no epochs trains for the harness's."""
        named = {k: v for k, v in config.items() if k in Axes.model_fields}
        return Axes.model_validate({"epochs": self.epochs, **named})

    def data(self, config: Config) -> Data:
        axes = self.axes(config)
        return vectors(axes.dataset, axes.encoder, axes.n_train, self.batch_size)

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` through `hpo.measure.Training` and score it on the test split
        after every epoch. Every setting is named, defaults included."""
        axes = self.axes(config)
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
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
            device=None,  # the fastest device there is
        )
        return training.fit(model, data.train, data.test, data.classes, on_epoch)

    def baseline(self, dataset: str) -> Baseline:
        """The linear head on dinov2-small. Its config holds the choices of the design
        under the names the class view puts on its axes, all off."""
        return Baseline(
            config={
                "n_hidden_layers": 0,
                "hidden_dim": 0,
                "activation": "none",
                "norm": "none",
                "dropout": 0.0,
                "sigma": 0.0,
                "skip": "none",
                "lr": 1e-3,
                "dataset": dataset,
                "encoder": "dinov2-small",
                "epochs": self.epochs,
            },
            make=lambda data: linear(data.dims["embed_dim"], len(data.classes)),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: the vectors it starts from, its choices, the budget,
        and how it stops."""
        return {
            "epochs": self.epochs,
            **earlystop_params(self.earlystop),
            **config,
            **data.dims,
        }


HARNESS = Lesson1()

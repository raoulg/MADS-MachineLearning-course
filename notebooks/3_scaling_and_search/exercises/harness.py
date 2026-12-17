"""What a run of lesson 3's study trains with: every setting of the training, the axes
of the trainer, and the baseline. README.md says what each of them is."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from notebooktester import param
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from vectormesh.components import Projection, Serial

from hpo.exercise import Baseline, Data
from hpo.measure import Fit, OnEpoch, ScoreMetric, Training, earlystop_params
from hpo.record import Store
from hpo.search import Config, Param

from .data import CACHES, DOMAINS, PER_CLASS_ALL, images
from .designs import Choose


class Axes(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    dataset: Literal["mix7"] = "mix7"
    encoder: Literal["dinov2-small", "dinov2-base"] = "dinov2-small"
    # the most train rows a run takes of every class; a class with fewer stays whole
    per_class: int = Field(default=PER_CLASS_ALL, ge=1, le=PER_CLASS_ALL)
    # one domain left out of train and validation, or "none"
    drop_domain: str = "none"
    # the two vectors as (batch, 2, dim), or each folded into a grid
    form: Literal["flat", "grid"] = "flat"
    lr: float = 1e-3
    epochs: int  # the harness fills in its own when a config names none


def linear(dim: int, n_classes: int) -> Serial:
    """The baseline: one linear layer on the CLS vector, from either form of the
    loader."""
    return Serial(
        [
            Choose([0]),  # row 0 of an image's two vectors: the CLS vector
            nn.Flatten(start_dim=1),  # (batch, dim)
            Projection(dim, n_classes),
        ]
    )


@dataclass
class Lesson3:
    """Lesson 3's harness for `hpo.exercise.Exercise`: a head over the mix's vectors."""

    lesson: int = 3
    epochs: int = param(150, test=1)  # the most epochs a run trains
    repeats: int = 1  # one seed per run
    batch_size: int = 256  # the images of one optimizer step
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(Axes.model_fields)
    # the values a string param can take, for the runs that are given their params
    choices: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "dataset": ["mix7"],
            "encoder": list(CACHES),
            "form": ["flat", "grid"],
            "drop_domain": ["none", *DOMAINS],
            "input": ["cls", "mean", "both"],
            "norm": ["none", "batch", "layer"],
            "pool": ["max", "mean"],
        }
    )
    # the keywords of vectormesh's EarlyStopping: a run stops once its validation
    # accuracy has not improved for `patience` epochs in a row, and keeps the weights of
    # its best epoch
    earlystop: dict[str, Any] = field(
        default_factory=lambda: {
            "patience": param(10, test=1),
            "delta": 0.0,
            "monitor": "accuracy",
            "mode": "max",
            "save": False,
            "verbose": False,
        }
    )
    store: Store = field(default_factory=Store.default)

    def axes(self, config: Config) -> Axes:
        """The trainer's axes in a config, with the harness's epochs when it names
        none; the rest of the config is the design's."""
        return Axes.model_validate(
            {
                "epochs": self.epochs,
                **{k: v for k, v in config.items() if k in Axes.model_fields},
            }
        )

    def data(self, config: Config) -> Data:
        axes = self.axes(config)
        return images(
            axes.encoder,
            axes.per_class,
            axes.drop_domain,
            axes.form,
            self.batch_size,
        )

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` through `hpo.measure.Training` and score it on the validation
        rows after every epoch. Every setting is named, defaults included."""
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
            device="cpu",
        )
        return training.fit(model, data.train, data.test, data.classes, on_epoch)

    def baseline(self, dataset: str) -> Baseline:
        """A linear layer on the CLS vector of `dinov2-small`, every train row."""
        return Baseline(
            # the choices under the names the class view puts on its axes
            config={
                "dataset": dataset,
                "encoder": "dinov2-small",
                "per_class": PER_CLASS_ALL,
                "drop_domain": "none",
                "form": "flat",
                "input": "cls",
                "width": 0,
                "depth": 0,
                "norm": "none",
                "dropout": 0.0,
                "kernel": False,
                "skip": False,
                "moe": False,
                "lr": 1e-3,
                "epochs": self.epochs,
            },
            make=lambda data: linear(data.dims["dim"], len(data.classes)),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the budget, how it stops, and the size of
        its data, with the cap `per_class` and the train rows it left (`n_train`)."""
        return {
            "epochs": self.epochs,
            **earlystop_params(self.earlystop),
            **config,
            **data.dims,
        }


HARNESS = Lesson3()

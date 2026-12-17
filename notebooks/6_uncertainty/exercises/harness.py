"""What a run of lesson 6's study trains with: every setting of the training, the axes
of the trainer, and the baseline. README.md says what each of them is."""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import forecasting
from australian_electricity import ITEM_ID, SERIES
from forecasting import Pair, seasonal_naive
from notebooktester import param
from probabilistic import LOSSES, naive_gaussian
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from hpo.exercise import Baseline, Data
from hpo.measure import Direction, Fit, OnEpoch
from hpo.measure.training import Curves
from hpo.record import Store
from hpo.search import Config, Param

from .data import Parts, demand, parts
from .measures import measured


class Axes(BaseModel):
    """The axes of the trainer: what a config holds besides the choices of the design.
    An axis a config leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True, strict=True)

    dataset: Literal["electricity"] = "electricity"
    series: Literal["T1", "T2", "T3", "T4", "T5"] = ITEM_ID  # the state
    # the head of the design, which decides the loss a run trains on
    head: Literal["gaussian", "quantile"] = "quantile"
    lr: float = 1e-3
    epochs: int  # the most epochs a run trains
    # the train windows a run keeps: all of them, and 256 under notebooktester; the
    # other parts are always whole
    n_train: int | None = param(None, test=256)

    def parts(self) -> Parts:
        """The four parts of the series these axes name."""
        return parts(self.series, self.n_train)


class NaiveDistribution(nn.Module):
    """The baseline: the seasonal naive forecast as a distribution,
    (batch, steps) -> (batch, horizon, 2), with per half hour ahead the standard
    deviation of its errors on the train windows. It has nothing to train."""

    sigma: Tensor

    def __init__(self, train: Pair) -> None:
        super().__init__()
        history, horizon = train
        self.register_buffer("sigma", (horizon - seasonal_naive(history)).std(0))

    def forward(self, history: Tensor) -> Tensor:
        return naive_gaussian(history, self.sigma)


@dataclass
class Lesson6:
    """Lesson 6's harness for `hpo.exercise.Exercise`: a forecast of tomorrow's demand as
    a distribution, scored on its CRPS."""

    lesson: int = 6
    epochs: int = param(30, test=1)  # a ceiling: early stopping picks the epoch
    repeats: int = 1  # one seed per run
    batch_size: int = 64  # the train windows of one optimizer step
    # the keys of a search space that are the harness's; every other key is the
    # design's, `head` too, which the harness reads to pick the loss
    trainer: frozenset[str] = frozenset(Axes.model_fields) - {"head"}
    # the settings the space fixes and the baseline takes from it, so that the baseline
    # and the winner forecast the same series
    settings: frozenset[str] = frozenset({"series", "epochs"})
    # the measures of `measures.measured` that are better lower; a study searches one
    # counted on the validation year
    directions: Mapping[str, Direction] = field(
        default_factory=lambda: dict.fromkeys(
            [
                "crps",
                "mae",
                "width_90_mw",
                "test_crps",
                "test_mae",
                "test_width_90_mw",
                "test_crps_corrected",
                "test_width_90_mw_corrected",
            ],
            "minimize",
        )
    )
    # the values a string param can take, for the runs that are given their params
    choices: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "dataset": ["electricity"],
            "series": list(SERIES),
            "head": ["gaussian", "quantile"],
        }
    )
    # The trial that measures what one trial costs on this machine: the kernel trunk
    # with a quantile head, as 6.2.6 found it, at the size 6.2 starts from.
    timed: Config = field(
        default_factory=lambda: {
            "dataset": "electricity",
            "series": ITEM_ID,
            "head": "quantile",
            "hidden": 16,
            "kernels": True,
            "kernel_size": 5,
            "depth": 0,
            "dropout": 0.0,
            "lr": 1e-3,
        }
    )
    store: Store = field(default_factory=Store.default)

    def axes(self, config: Config) -> Axes:
        """The trainer's axes in a config; the rest of the config is the design's. A
        config that names no epochs trains for the harness's."""
        named = {k: v for k, v in config.items() if k in Axes.model_fields}
        return Axes.model_validate({"epochs": self.epochs, **named})

    def data(self, config: Config) -> Data:
        return demand(self.axes(config).parts(), self.batch_size)

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` with the loss of its head until its validation loss stops
        falling, keep its best epoch, and measure it (`measures.measured`). A model
        with nothing to train, such as the baseline, is measured as it is."""
        axes = self.axes(config)
        four = axes.parts()
        curves = Curves()
        seconds = 0.0
        if any(p.requires_grad for p in model.parameters()):
            start = time.perf_counter()
            got = forecasting.fit(
                model=model,
                loss_fn=LOSSES[axes.head],
                train=four.train,
                valid=four.val,
                max_epochs=axes.epochs,
                patience=5,  # epochs without a lower validation loss before it stops
                lr=axes.lr,
                batch_size=self.batch_size,
            )
            seconds = time.perf_counter() - start
            curves = Curves(train_loss=got.train, test_loss=got.val)
        return Fit(
            seconds=seconds, curves=curves, measures=measured(model, four, axes.head)
        )

    def baseline(self, dataset: str) -> Baseline:
        """The naive distribution, on the train windows of the data it is given.
        Nothing is trained; its config names its choices as the class view names its
        axes."""
        return Baseline(
            config={
                "dataset": dataset,
                "head": "gaussian",
                "hidden": 0,
                "kernels": False,
                "kernel_size": 0,
                "depth": 0,
                "dropout": 0.0,
                "lr": 1e-3,
                "epochs": self.epochs,
            },
            make=lambda data: NaiveDistribution(data.train.dataset.tensors),  # ty: ignore[missing-attribute]  (a TensorDataset)
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the settings, the sizes of the parts and
        the scale of the series (one scaled unit in MW)."""
        return {
            "epochs": self.epochs,
            "series": ITEM_ID,
            **config,
            **data.dims,
            "scale_mw": round(self.axes(config).parts().std, 1),
        }


HARNESS = Lesson6()

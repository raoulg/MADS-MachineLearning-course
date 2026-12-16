"""What lesson 6 gives the study of `study.py`: the electricity demand in four parts, the
training of notebook 6.2, the correction on the calibration year, the naive distribution
as baseline and the params a run logs. The study itself (the budget, the search, the
winner rerun, the difference with the baseline) is `hpo.exercise.Exercise`, the same in
every lesson.

The data is the half-hourly demand of one Australian state (`australian_electricity.py`
in the lesson folder), cut in calendar time into four parts: train (every year before
the last three), then a validation year, a calibration year and a test year. A window
is four days of history and the next day, scaled with the train part's mean and
standard deviation (`forecasting.windows`).

Each part has one job:

- train: the weights, with the loss of the head (`probabilistic.LOSSES`: the negative
  log-likelihood for a Gaussian head, the pinball loss for a quantile head), with Adam
  at `lr`, until the validation loss has not fallen for `PATIENCE` epochs or for at most
  `epochs`; the model keeps its best epoch (`forecasting.fit`, as in 6.1 and 6.2);
- validation: the CRPS the search chooses on, and the other measures without prefix;
- calibration: the correction of 6.2.8, fitted on it without touching the weights: a
  shift that moves the middle onto the truth on average, and per interval (10%, 30%,
  50%, 70%, 90%) a widening of both ends so that it holds its share of the truths
  (`probabilistic.conformal_widths`). A Gaussian head is read as its ten quantiles first;
- test: every measure once more under the prefix `test_`, before and after the
  correction; read once for the winner and never chosen on.

The measures a run logs, on validation, and with the prefix `test_` on test:

    crps          the CRPS of the forecast, averaged over every half hour (scaled units)
    mae           the absolute error of its middle (mu, or the mean of q45 and q55)
    coverage_90   the share of truths inside the 90% interval; 0.9 when it keeps its word
    width_90_mw   the mean width of the 90% interval, in MW of this series

and on test after the correction `test_crps_corrected`, `test_coverage_90_corrected`
and `test_width_90_mw_corrected`. CRPS and MAE are in scaled units, so they read the
same across series; a width in MW reads only against runs on the same series.

The settings of the study, which the space fixes and every run logs as params:

- `series`: the state, `T1` to `T5` (`australian_electricity.SERIES`);
- `epochs`: the most epochs a run trains.

The baseline is the naive distribution of 6.2.5: a bell around the copied day, with per
half hour ahead the standard deviation of the naive forecast's errors on train.
"""

import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import optuna
import torch
from notebooktester import param
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from hpo.exercise import Baseline, Data
from hpo.measure import Architecture, Direction, Fit, OnEpoch
from hpo.measure.training import Curves
from hpo.record import Idea, RunRecord, Store, StudyLog
from hpo.search import Config, Param, Space

# the lesson's modules sit in the lesson folder, one up from this one
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forecasting
from australian_electricity import ITEM_ID, SERIES, load_demand
from forecasting import (
    DAY,
    HISTORY_STEPS,
    HORIZON_STEPS,
    Pair,
    seasonal_naive,
    train_scale,
    windows,
)
from probabilistic import (
    LOSSES,
    QUANTILES,
    STANDARD,
    conformal_widths,
    coverage,
    crps,
    interval,
    middle,
    naive_gaussian,
    widen,
)

EPOCHS = param(30, test=1)  # a ceiling: early stopping picks the epoch
PATIENCE = 5  # the epochs without a lower validation loss after which a run stops
REPEATS = 1  # one seed per run, the course's default
LR = 1e-3
BATCH = 64  # the train windows of one optimizer step
# train windows under notebooktester; the other parts are always whole
TRAIN_WINDOWS = param(None, test=256)
LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]  # the intervals the correction widens
DATASET = "electricity"
# the measures that are better lower; a study searches one counted on validation
MINIMISED = (
    "crps",
    "mae",
    "width_90_mw",
    "test_crps",
    "test_mae",
    "test_width_90_mw",
    "test_crps_corrected",
    "test_width_90_mw_corrected",
)
NOTEBOOK = "lesson6-notebook"  # the study that measures what one trial costs here

# The values a string param can take, for the runs that are given their params (see
# hpo.record.StudyLog).
CHOICES: dict[str, list[str]] = {
    "dataset": [DATASET],
    "series": list(SERIES),
    "head": ["gaussian", "quantile"],
}

# The baseline's choices, under the names the class view puts on its axes: nothing is
# trained.
NAIVE: Config = {
    "dataset": DATASET,
    "head": "gaussian",
    "hidden": 0,
    "kernels": False,
    "kernel_size": 0,
    "depth": 0,
    "dropout": 0.0,
    "lr": LR,
}

# The design whose trial measures what one trial costs on this machine: the kernel
# trunk with a quantile head, as 6.2.6 found it, at the size 6.2 starts from.
TIMED: Config = {
    "dataset": DATASET,
    "series": ITEM_ID,
    "head": "quantile",
    "hidden": 16,
    "kernels": True,
    "kernel_size": 5,
    "depth": 0,
    "dropout": 0.0,
    "lr": LR,
    "epochs": EPOCHS,
}


@dataclass(frozen=True)
class Parts:
    """The windows of the four parts of one series, and the scale of its train part."""

    train: Pair
    val: Pair
    cal: Pair
    test: Pair
    mean: float  # MW
    std: float  # MW: one scaled unit


@cache
def parts(series: str, n_train: int | None) -> Parts:
    """The four parts of `series`, read once per process; `n_train` keeps that many
    train windows, the first ones."""
    demand = load_demand(series)
    mean, std = train_scale(demand)
    x, y = windows(demand, "train", stride=DAY // 2)
    if n_train is not None:
        x, y = x[:n_train], y[:n_train]
    return Parts(
        train=(x, y),
        val=windows(demand, "val", stride=DAY),
        cal=windows(demand, "cal", stride=DAY),
        test=windows(demand, "test", stride=DAY),
        mean=mean,
        std=std,
    )


def series_of(config: Config) -> str:
    series = str(config.get("series", ITEM_ID))
    if series not in SERIES:
        raise KeyError(f"series {series!r}: the harness gives {list(SERIES)}")
    return series


def head_of(config: Config) -> str:
    head = str(config.get("head", "quantile"))
    if head not in LOSSES:
        raise KeyError(f"head {head!r}: the harness gives {list(LOSSES)}")
    return head


def parts_of(config: Config) -> Parts:
    n_train = config.get("n_train", TRAIN_WINDOWS)
    return parts(series_of(config), None if n_train is None else int(n_train))


def loader(pair: Pair, batch_size: int, shuffle: bool = False) -> DataLoader:
    """The windows of a part as batches of history and horizon."""
    return DataLoader(TensorDataset(*pair), batch_size=batch_size, shuffle=shuffle)


def as_quantiles(out: Tensor, head: str) -> Tensor:
    """The forecast as its ten quantiles at `QUANTILES`, `(B, HORIZON_STEPS, 10)`: a quantile head as
    it is, a Gaussian head as `mu + z sigma` at every level."""
    if head == "quantile":
        return out
    z = STANDARD.icdf(QUANTILES)
    return out[..., :1] + z * out[..., 1:2]


def scored(out: Tensor, y: Tensor, head: str, std: float) -> dict[str, float]:
    """The measures of one part, without prefix (the table at the top of this module)."""
    lo, hi = interval(out, 0.9, head)
    return {
        "crps": float(crps(out, y, head).mean()),
        "mae": float((middle(out, head) - y).abs().mean()),
        "coverage_90": coverage(out, y, 0.9, head),
        "width_90_mw": float((hi - lo).mean()) * std,
    }


def measured(model: nn.Module, four: Parts, head: str) -> dict[str, float]:
    """The measures of a trained model: on validation, which the search chooses on; on
    test under the prefix `test_`, before and after the correction fitted on the
    calibration year."""
    model.eval()
    with torch.no_grad():
        val, cal, test = (model(part[0]) for part in (four.val, four.cal, four.test))
    y_cal, y_test = four.cal[1], four.test[1]
    q_cal = as_quantiles(cal, head)
    shift = float((y_cal - middle(q_cal, "quantile")).mean())
    widths = conformal_widths(q_cal + shift, y_cal, LEVELS)
    corrected = widen(as_quantiles(test, head) + shift, widths)
    after = scored(corrected, y_test, "quantile", four.std)
    return {
        **scored(val, four.val[1], head, four.std),
        **{
            f"test_{name}": v
            for name, v in scored(test, y_test, head, four.std).items()
        },
        "test_crps_corrected": after["crps"],
        "test_coverage_90_corrected": after["coverage_90"],
        "test_width_90_mw_corrected": after["width_90_mw"],
    }


class NaiveDistribution(nn.Module):
    """The baseline: seasonal naive as a distribution, `(B, HISTORY_STEPS) -> (B, HORIZON_STEPS, 2)`, with the
    standard deviation of its errors on the train windows per half hour ahead. It has
    nothing to train."""

    sigma: Tensor

    def __init__(self, train: Pair) -> None:
        super().__init__()
        x, y = train
        self.register_buffer(
            "sigma", (y - seasonal_naive(x)).std(0)
        )  # (HORIZON_STEPS,)

    def forward(self, x: Tensor) -> Tensor:
        return naive_gaussian(x, self.sigma)


@dataclass
class Lesson6:
    """Lesson 6's harness for `hpo.exercise.Exercise`: a forecast of tomorrow's demand as
    a distribution, scored on its CRPS."""

    lesson: int = 6
    epochs: int = EPOCHS
    repeats: int = REPEATS
    patience: int = PATIENCE
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(
        {"dataset", "series", "epochs", "lr", "n_train"}
    )
    # the settings the space fixes and the baseline takes from it, so that the baseline
    # and the winner forecast the same series
    settings: frozenset[str] = frozenset({"series", "epochs"})
    directions: Mapping[str, Direction] = field(
        default_factory=lambda: dict.fromkeys(MINIMISED, "minimize")
    )
    choices: Mapping[str, Sequence[str]] = field(default_factory=lambda: CHOICES)
    store: Store = field(default_factory=Store.default)

    def data(self, config: Config) -> Data:
        if config.get("dataset", DATASET) != DATASET:
            raise KeyError(
                f"lesson 6 has one dataset, {DATASET!r}, not {config['dataset']!r}"
            )
        four = parts_of(config)
        return Data(
            train=loader(four.train, BATCH, shuffle=True),
            test=loader(four.val, 1024),
            classes=[],
            example=four.train[0][:2],
            dims={
                "steps": HISTORY_STEPS,
                "horizon": HORIZON_STEPS,
                "n_train": len(four.train[0]),
                "n_val": len(four.val[0]),
                "n_cal": len(four.cal[0]),
                "n_test": len(four.test[0]),
            },
        )

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` with the loss of its head until its validation loss stops
        falling, keep its best epoch, and measure it (`measured`). Every argument of
        `forecasting.fit` is named, defaults included. A model with nothing
        to train, such as the baseline, is measured as it is."""
        four = parts_of(config)
        head = head_of(config)
        curves = Curves()
        seconds = 0.0
        if any(p.requires_grad for p in model.parameters()):
            start = time.perf_counter()
            got = forecasting.fit(
                model=model,
                loss_fn=LOSSES[head],
                train=four.train,
                valid=four.val,
                max_epochs=int(config.get("epochs", EPOCHS)),
                patience=self.patience,
                lr=float(config.get("lr", LR)),
                batch_size=BATCH,
            )
            seconds = time.perf_counter() - start
            curves = Curves(train_loss=got.train, test_loss=got.val)
        return Fit(seconds=seconds, curves=curves, measures=measured(model, four, head))

    def baseline(self, dataset: str) -> Baseline:
        """The naive distribution, on the train windows of the data it is given."""
        return Baseline(
            config={**NAIVE, "dataset": dataset, "epochs": EPOCHS},
            make=lambda data: NaiveDistribution(data.train.dataset.tensors),  # ty: ignore[missing-attribute]  (a TensorDataset)
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the settings, the sizes of the parts and
        the scale of the series (one scaled unit in MW)."""
        return {
            "epochs": EPOCHS,
            "series": ITEM_ID,
            **config,
            **data.dims,
            "scale_mw": round(parts_of(config).std, 1),
        }


HARNESS = Lesson6()


def timed(
    make: Callable[[Config, Data], nn.Module], store: Store | None = None
) -> None:
    """Measure once on this machine what one trial costs: one trial of `TIMED`, built
    by `make`, in the study `lesson6-notebook`, which `make study` reads the budget
    from. A store that holds a finished trial of it already is left as it is."""
    store = store or HARNESS.store
    try:
        StudyLog.load(NOTEBOOK, store).seconds_per_trial()
        return
    except ValueError:
        pass
    print(
        "budget   : one trial of the handed-out design measures what a trial costs here"
    )
    space = Space(TIMED)
    log = StudyLog.search(
        NOTEBOOK,
        space,
        Idea.handed_out(lesson=6),
        "crps",
        minimised=MINIMISED,
        attrs={"origin": "notebook"},
        store=store,
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
    )

    def run_trial(trial: optuna.Trial) -> float:
        config = space.draw(trial)
        data = HARNESS.data(config)
        model = make(config, data)
        seen = Fit()
        try:
            seen = HARNESS.fit(model, data, config)
            return seen.get("crps")
        finally:
            log.record(
                trial,
                RunRecord(
                    role="trial",
                    dataset=DATASET,
                    config=config,
                    fixed=space.fixed(),
                    train_seconds=seen.seconds,
                    curves=seen.curves,
                    measures=seen.measures,
                    extra=dict(data.dims),
                ),
                Architecture.of(model, data.example),
            )

    log.study.optimize(run_trial, n_trials=1)

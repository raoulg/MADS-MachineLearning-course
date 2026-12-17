"""The data of lesson 6's exercise: the half-hourly demand of one Australian state, cut
in calendar time into four parts."""

from dataclasses import dataclass
from functools import cache

from australian_electricity import load_demand
from forecasting import DAY, HISTORY_STEPS, HORIZON_STEPS, Pair, train_scale, windows
from torch.utils.data import DataLoader, TensorDataset

from hpo.exercise import Data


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


def loader(pair: Pair, batch_size: int, shuffle: bool) -> DataLoader:
    """The windows of a part as batches of history and horizon."""
    return DataLoader(TensorDataset(*pair), batch_size=batch_size, shuffle=shuffle)


def demand(four: Parts, batch_size: int) -> Data:
    """What a run trains and is scored on while it trains: the train windows, in
    batches of `batch_size`, and the validation year."""
    return Data(
        train=loader(four.train, batch_size=batch_size, shuffle=True),
        test=loader(four.val, batch_size=1024, shuffle=False),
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

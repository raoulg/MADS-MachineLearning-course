"""Half-hourly electricity demand of one Australian state, cut in calendar time into
four parts.

The series is `T1` (or another of `SERIES`) of `australian_electricity_demand` in the
Monash archive
(`Monash-University/monash_tsf`, read from a pinned commit of its parquet-convert
branch, CC-BY-4.0): 230 736 half-hours of demand in MW, 2002-01-01 to 2015-02-28. The
archive's own rows differ by a few hours only, so this module takes the whole series and
cuts it itself:
the last 365 days are test, the 365 days before them calibration, the 365 days before
those validation, and everything earlier train. Each held-out part is a full year, so
each holds every season.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from jaxtyping import Float
from torch import Tensor

REPO = "Monash-University/monash_tsf"
# a fixed commit of refs/convert/parquet, so the data does not change under the course
REVISION = "7bf79ee8270e340b6c5848b7b56d8e1c35305fb6"
CONFIG = "australian_electricity_demand"
ITEM_ID = "T1"
SERIES = ("T1", "T2", "T3", "T4", "T5")  # one per state; every one has its own scale
FREQUENCY = "30min"

STEPS_PER_DAY = 48
YEAR = 365 * STEPS_PER_DAY
PARTS = ("train", "val", "cal", "test")


@dataclass(frozen=True)
class Demand:
    """The whole series and where each part ends.

    values      half-hourly demand, MW
    timestamps  the time of every reading
    ends        the index where train, val, cal and test end
    series      the item of the archive it is
    """

    values: Float[Tensor, " steps"]
    timestamps: pd.DatetimeIndex
    ends: tuple[int, int, int, int]
    series: str = ITEM_ID

    @property
    def parts(self) -> dict[str, slice]:
        """Each part's slice of the series, in time order."""
        starts = (0, *self.ends[:-1])
        return {
            name: slice(start, end)
            for name, start, end in zip(PARTS, starts, self.ends, strict=True)
        }

    def part(self, name: str) -> Float[Tensor, " steps"]:
        """The demand of one part, MW."""
        return self.values[self.parts[name]]

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{name} {span.stop - span.start}" for name, span in self.parts.items()
        )
        first, last = self.timestamps[0], self.timestamps[-1]
        period = f"{first:%Y-%m-%d} .. {last:%Y-%m-%d}"
        return f"Demand({self.series}, {period}, half-hours: {sizes})"


def load_demand(series: str = ITEM_ID) -> Demand:
    """The demand series `series` (`ITEM_ID` unless given), cut into train, val, cal
    and test."""
    if series not in SERIES:
        raise KeyError(f"no series {series!r}; the archive holds {list(SERIES)}")
    archive = load_dataset(
        REPO, revision=REVISION, data_files={"test": f"{CONFIG}/test/0000.parquet"}
    )["test"]
    row = archive[archive["item_id"].index(series)]
    values: Float[Tensor, " steps"] = torch.tensor(
        np.asarray(row["target"], dtype="float32")
    )
    timestamps = pd.date_range(start=row["start"], periods=len(values), freq=FREQUENCY)
    steps = len(values)
    return Demand(
        values=values,
        timestamps=timestamps,
        ends=(steps - 3 * YEAR, steps - 2 * YEAR, steps - YEAR, steps),
        series=series,
    )

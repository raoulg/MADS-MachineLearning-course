"""Windowing and calendar helpers, shared by every notebook that cuts a series into windows.

Two functions, both deliberately small. Everything else — splitting, scaling, choosing
`W` and `H` — stays in the notebooks, because that is the lesson rather than the plumbing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def window_index(n: int, size: int, stride: int = 1) -> torch.Tensor:
    """(n_windows, size) index matrix of window positions, built by broadcasting.

    A `(1, size)` row of offsets plus an `(n_windows, 1)` column of start positions
    broadcasts to one row of indices per window (the same function sits in
    `6_uncertainty/windowing.py`).

    `stride` exists because consecutive windows overlap by everything but one step: two
    neighbours at stride 1 share `size - 1` of their `size` steps, so a stride of `s`
    costs little information and makes an epoch about `s` times shorter.
    """
    starts = torch.arange(0, n - size + 1, stride).reshape(-1, 1)
    return torch.arange(size).reshape(1, -1) + starts


def calendar_features(timestamps: pd.DatetimeIndex) -> torch.Tensor:
    """(T, 4) — hour, day-of-week, day-of-month and day-of-year, each scaled to [-0.5, 0.5].

    The four time features the transformers-library forecasters expect in
    `past_time_features` / `future_time_features`. Scaling rather than one-hot keeps the
    tensor narrow; a *cyclical* encoding (sin/cos of the same quantities) is a design
    choice you get to make yourself.
    """
    t = pd.Series(timestamps)
    return torch.tensor(
        np.stack(
            [
                t.dt.hour / 23.0 - 0.5,
                t.dt.dayofweek / 6.0 - 0.5,
                (t.dt.day - 1) / 30.0 - 0.5,
                (t.dt.dayofyear - 1) / 365.0 - 0.5,
            ],
            axis=-1,
        ),
        dtype=torch.float32,
    )

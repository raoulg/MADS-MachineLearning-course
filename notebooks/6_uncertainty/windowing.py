"""Cutting a series into windows."""

from __future__ import annotations

import torch


def window_index(n: int, size: int, stride: int = 1) -> torch.Tensor:
    """The indices of every window of `size` steps in a series of `n` steps,
    `(n_windows, size)`: one row per window, the starts `stride` steps apart.

    The matrix is one broadcast. A row of offsets inside a window, `[0, 1, ..., size-1]`
    of shape `(1, size)`, plus a column of start positions `[0, stride, 2*stride, ...]`
    of shape `(n_windows, 1)`, gives `(n_windows, size)`: row `i` is `start_i + offsets`.
    Indexing the series with it, `series[window_index(...)]`, returns all windows at once.
    """
    starts = torch.arange(0, n - size + 1, stride).reshape(-1, 1)
    return torch.arange(size).reshape(1, -1) + starts

"""A forecast that is a distribution, as notebook 6.2 builds it: two heads on the
trunks of 6.1, their losses, their CRPS, the probability of exceeding a limit and the
coverage of an interval.

Both heads start from the seasonal naive forecast, as the point model of 6.1 does: the
Gaussian head predicts a mean `predicted_mean = seasonal_naive(history) + correction`
and a standard deviation per half-hour; the quantile head predicts every quantile as
`seasonal_naive(history) + offset`. A head returns one tensor, so `forecasting.fit`
trains it with a loss on that tensor.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from beartype import beartype
from forecasting import (
    HISTORY_STEPS,
    HORIZON_STEPS,
    GRUTrunk,
    LossFunction,
    seasonal_naive,
)
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from torch.distributions import Normal
from vectormesh.components import Conv1D, Pool1D

# Ten levels, each in the middle of a tenth of the probability: 0.05, 0.15, ..., 0.95.
QUANTILES: Float[Tensor, " quantiles"] = (torch.arange(10) + 0.5) / 10
STANDARD: Normal = Normal(0.0, 1.0)

# a Gaussian forecast: per window and half-hour its mean (`[..., 0]`) and its standard
# deviation (`[..., 1]`)
GaussianForecast = Float[Tensor, "windows horizon 2"]
# a quantile forecast: per window and half-hour one value per level in `QUANTILES`
QuantileForecast = Float[Tensor, "windows horizon quantiles"]
# the forecast of either head: two numbers or ten quantiles per window and half-hour
Forecast = Float[Tensor, "windows horizon outputs"]
# one number per window and half-hour: a truth, a middle, a CRPS, a probability
PerStep = Float[Tensor, "windows horizon"]


class GaussianForecaster(nn.Module):
    """A trunk and a Gaussian head: per half-hour a mean `predicted_mean` (`[..., 0]`)
    and a standard deviation `predicted_std` (`[..., 1]`)."""

    def __init__(self, trunk: nn.Module, hidden: int) -> None:
        super().__init__()
        self.trunk = trunk
        self.head = nn.Linear(hidden, HORIZON_STEPS * 2)

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch horizon 2"]:
        head_output: Float[Tensor, "batch horizon 2"] = self.head(
            self.trunk(history)
        ).reshape(-1, HORIZON_STEPS, 2)
        # the naive day plus a correction
        predicted_mean = seasonal_naive(history) + head_output[..., 0]
        # positive, whatever the raw number
        predicted_std = F.softplus(head_output[..., 1]) + 1e-3
        return torch.stack([predicted_mean, predicted_std], dim=-1)


class QuantileForecaster(nn.Module):
    """A trunk and a quantile head: per half-hour one value for each level in
    `QUANTILES`."""

    def __init__(self, trunk: nn.Module, hidden: int) -> None:
        super().__init__()
        self.trunk = trunk
        self.head = nn.Linear(hidden, HORIZON_STEPS * len(QUANTILES))

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch horizon quantiles"]:
        offsets: Float[Tensor, "batch horizon quantiles"] = self.head(
            self.trunk(history)
        ).reshape(-1, HORIZON_STEPS, len(QUANTILES))
        return seasonal_naive(history).unsqueeze(-1) + offsets


@jaxtyped(typechecker=beartype)
def gaussian_nll(forecast: GaussianForecast, truth: PerStep) -> Float[Tensor, ""]:
    """The negative log-likelihood of the truth under the predicted bells, without the
    constant log(2 pi) / 2."""
    predicted_mean, predicted_std = forecast[..., 0], forecast[..., 1]
    return (
        torch.log(predicted_std) + 0.5 * ((truth - predicted_mean) / predicted_std) ** 2
    ).mean()


@jaxtyped(typechecker=beartype)
def pinball(quantiles: QuantileForecast, truth: PerStep) -> Float[Tensor, ""]:
    """The pinball loss of the predicted quantiles against the truth, averaged over
    every level, step and window."""
    # positive where the truth lies above the quantile
    miss = truth.unsqueeze(-1) - quantiles
    return torch.maximum(QUANTILES * miss, (QUANTILES - 1) * miss).mean()


@jaxtyped(typechecker=beartype)
def crps_gaussian(forecast: GaussianForecast, truth: PerStep) -> PerStep:
    """The CRPS of a normal distribution per point, in its closed form."""
    predicted_mean, predicted_std = forecast[..., 0], forecast[..., 1]
    standardised_miss = (truth - predicted_mean) / predicted_std
    pdf = STANDARD.log_prob(standardised_miss).exp()
    cdf = STANDARD.cdf(standardised_miss)
    return predicted_std * (
        standardised_miss * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)
    )


@jaxtyped(typechecker=beartype)
def crps_quantiles(quantiles: QuantileForecast, truth: PerStep) -> PerStep:
    """The CRPS of a quantile forecast per point: twice the pinball loss averaged over
    the levels."""
    miss = truth.unsqueeze(-1) - quantiles
    return 2 * torch.maximum(QUANTILES * miss, (QUANTILES - 1) * miss).mean(-1)


@jaxtyped(typechecker=beartype)
def middle(forecast: Forecast, head: str) -> PerStep:
    """The middle of the forecast: `predicted_mean` of a Gaussian head, the mean of the
    two central quantiles (0.45 and 0.55) of a quantile head."""
    if head == "gaussian":
        return forecast[..., 0]
    centre = len(QUANTILES) // 2
    return forecast[..., centre - 1 : centre + 1].mean(-1)


@jaxtyped(typechecker=beartype)
def crps(forecast: Forecast, truth: PerStep, head: str) -> PerStep:
    """The CRPS per point of either head."""
    if head == "gaussian":
        return crps_gaussian(forecast, truth)
    return crps_quantiles(forecast, truth)


@jaxtyped(typechecker=beartype)
def exceed(forecast: GaussianForecast, limit: float) -> PerStep:
    """The probability that the truth lies above `limit`, per point of a Gaussian
    forecast: the share of the bell above the line."""
    predicted_mean, predicted_std = forecast[..., 0], forecast[..., 1]
    return 1 - STANDARD.cdf((limit - predicted_mean) / predicted_std)


class Interval(NamedTuple):
    """The two ends of a central interval, per window and half-hour."""

    lower: PerStep
    upper: PerStep


@jaxtyped(typechecker=beartype)
def interval(forecast: Forecast, level: float, head: str) -> Interval:
    """The central interval that should hold the truth with probability `level`:
    `predicted_mean -/+ half_width_in_stds * predicted_std` for a Gaussian head; for a
    quantile head the pair of levels `(1 - level) / 2` and `(1 + level) / 2`, which
    must be in `QUANTILES`."""
    if head == "gaussian":
        predicted_mean, predicted_std = forecast[..., 0], forecast[..., 1]
        half_width_in_stds = float(STANDARD.icdf(torch.tensor(0.5 + level / 2)))
        return Interval(
            predicted_mean - half_width_in_stds * predicted_std,
            predicted_mean + half_width_in_stds * predicted_std,
        )
    lower_index = int(torch.isclose(QUANTILES, torch.tensor((1 - level) / 2)).nonzero())
    return Interval(
        forecast[..., lower_index], forecast[..., len(QUANTILES) - 1 - lower_index]
    )


@jaxtyped(typechecker=beartype)
def coverage(forecast: Forecast, truth: PerStep, level: float, head: str) -> float:
    """The share of points whose truth lies inside the interval of `level`."""
    lower, upper = interval(forecast, level, head)
    return float(((truth >= lower) & (truth <= upper)).float().mean())


@jaxtyped(typechecker=beartype)
def naive_gaussian(
    history: Float[Tensor, "windows window"], std_per_step: Float[Tensor, " horizon"]
) -> GaussianForecast:
    """Seasonal naive as a distribution: a bell around the copied day with one standard
    deviation per step of the horizon."""
    predicted_mean = seasonal_naive(history)
    return torch.stack([predicted_mean, std_per_step.expand_as(predicted_mean)], dim=-1)


class LinearTrunk(nn.Module):
    """One linear layer over the whole history."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.linear = nn.Linear(HISTORY_STEPS, hidden)

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch hidden"]:
        return self.linear(history)


class KernelTrunk(nn.Module):
    """Two kernels of 5 steps as in lesson 2, each followed by a GELU and a max pool
    of 4, then a linear layer over what is left,
    `(B, 192) -> (B, 192, 1) -> (B, 48, hidden) -> (B, 12, hidden) -> (B, hidden)`."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.kernels = nn.Sequential(
            Conv1D(1, hidden, 5, padding=2, stride=1, dilation=1),
            nn.GELU(),
            Pool1D(4, kind="max"),  # 192 -> 48 steps, two hours each
            Conv1D(hidden, hidden, 5, padding=2, stride=1, dilation=1),
            nn.GELU(),
            Pool1D(4, kind="max"),  # 48 -> 12 steps, eight hours each
        )
        self.linear = nn.Linear(HISTORY_STEPS // 16 * hidden, hidden)

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch hidden"]:
        return self.linear(self.kernels(history.unsqueeze(-1)).flatten(1))


TRUNKS: dict[str, type[nn.Module]] = {
    "linear": LinearTrunk,
    "kernel": KernelTrunk,
    "gru": GRUTrunk,
}
HEADS: dict[str, type[nn.Module]] = {
    "gaussian": GaussianForecaster,
    "quantile": QuantileForecaster,
}
LOSSES: dict[str, LossFunction] = {"gaussian": gaussian_nll, "quantile": pinball}


def build(trunk: str, hidden: int, head: str) -> nn.Module:
    """A design of the search in 6.2.6: a trunk of `hidden` units and a head."""
    return HEADS[head](TRUNKS[trunk](hidden), hidden)


@jaxtyped(typechecker=beartype)
def conformal_widths(
    quantiles: QuantileForecast, truth: PerStep, levels: list[float]
) -> dict[float, float]:
    """Per level, how far both ends of its interval move outward so that it holds that
    share of the truths: the quantile at `level` of the misses outside it."""
    widths = {}
    for level in levels:
        lower, upper = interval(quantiles, level, "quantile")
        # > 0 outside the interval, < 0 inside
        misses = torch.maximum(lower - truth, truth - upper)
        widths[level] = float(torch.quantile(misses.flatten(), level))
    return widths


@jaxtyped(typechecker=beartype)
def widen(quantiles: QuantileForecast, widths: dict[float, float]) -> QuantileForecast:
    """The quantiles with the two ends of every interval in `widths` moved out."""
    widened = quantiles.clone()
    for level, width in widths.items():
        lower_index = int(
            torch.isclose(QUANTILES, torch.tensor((1 - level) / 2)).nonzero()
        )
        widened[..., lower_index] -= width
        widened[..., len(QUANTILES) - 1 - lower_index] += width
    return widened

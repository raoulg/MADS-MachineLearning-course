"""The design of your study: tomorrow's demand as a distribution, the seasonal naive
forecast plus what the model learns. README.md says what every choice is and how to add
a model of your own."""

from typing import Literal

import torch
import torch.nn.functional as F
from beartype import beartype
from forecasting import HISTORY_STEPS, HORIZON_STEPS, seasonal_naive
from jaxtyping import Float, jaxtyped
from probabilistic import QUANTILES
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from vectormesh.components import Conv1D, Dense, Pool1D, Projection, Serial

from hpo.exercise import FunctionDesign


class Config(BaseModel):
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True)

    head: Literal["gaussian", "quantile"] = "quantile"
    hidden: int = 16  # units of the trunk, and channels of the kernels
    kernels: bool = False  # two kernels over the history before the trunk
    kernel_size: int = 5  # steps of half an hour
    pool: int = 4  # the max pool after each kernel: 192 -> 48 -> 12 steps
    depth: int = 0  # hidden layers after the trunk
    dropout: float = 0.0  # in the hidden layers

    @model_validator(mode="after")
    def kernel_has_a_middle(self) -> "Config":
        if self.kernels and self.kernel_size % 2 == 0:
            raise ValueError("kernel_size is odd, so a kernel has a middle")
        return self


def hidden_layers(config: Config) -> list[nn.Module]:
    """`depth` hidden layers of `hidden` units, each a Linear, a GELU and Dropout."""
    return [
        Dense(
            config.hidden,
            config.hidden,
            dropout=config.dropout,
            norm="none",
            activation="gelu",
        )
        for _ in range(config.depth)
    ]


def linear_trunk(config: Config, steps: int) -> Serial:
    """The history as it is: (batch, steps) -> (batch, hidden)."""
    return Serial([Projection(steps, config.hidden), *hidden_layers(config)])


def kernel_trunk(config: Config, steps: int) -> Serial:
    """Two kernels over the history, each with a GELU and a max pool:
    (batch, steps) -> (batch, hidden)."""
    hidden, size, pool = config.hidden, config.kernel_size, config.pool
    pad = size // 2  # every step keeps its place
    return Serial(
        [
            nn.Unflatten(1, (steps, 1)),  # (batch, 192, 1)
            Conv1D(1, hidden, size, padding=pad, stride=1, dilation=1),
            nn.GELU(),
            Pool1D(pool, kind="max"),  # (batch, 48, hidden)
            Conv1D(hidden, hidden, size, padding=pad, stride=1, dilation=1),
            nn.GELU(),
            Pool1D(pool, kind="max"),  # (batch, 12, hidden)
            nn.Flatten(start_dim=1),  # (batch, 12 * hidden)
            Projection(steps // pool**2 * hidden, hidden),
            *hidden_layers(config),
        ]
    )


class GaussianHead(nn.Module):
    """A mean and a standard deviation per half hour: the mean is the naive day plus a
    correction, the standard deviation is positive whatever the raw number."""

    def __init__(self, hidden: int, horizon: int) -> None:
        super().__init__()
        self.horizon = horizon
        self.out = Projection(hidden, horizon * 2)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        features: Float[Tensor, "batch hidden"],
        naive: Float[Tensor, "batch horizon"],
    ) -> Float[Tensor, "batch horizon 2"]:
        raw = self.out(features).reshape(-1, self.horizon, 2)
        mu = naive + raw[..., 0]
        sigma = F.softplus(raw[..., 1]) + 1e-3
        return torch.stack([mu, sigma], dim=-1)


class QuantileHead(nn.Module):
    """`n_quantiles` quantiles per half hour, each the naive day plus an offset."""

    def __init__(self, hidden: int, horizon: int, n_quantiles: int) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.out = Projection(hidden, horizon * n_quantiles)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        features: Float[Tensor, "batch hidden"],
        naive: Float[Tensor, "batch horizon"],
    ) -> Float[Tensor, "batch horizon quantiles"]:
        offsets = self.out(features).reshape(-1, self.horizon, self.n_quantiles)
        return naive.unsqueeze(-1) + offsets


class Forecast(nn.Module):
    """Tomorrow is today, plus a correction: the trunk reads the history, and the head
    adds what it learns to the seasonal naive forecast."""

    def __init__(self, trunk: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.trunk = trunk
        self.head = head

    @jaxtyped(typechecker=beartype)
    def forward(
        self, history: Float[Tensor, "batch steps"]
    ) -> Float[Tensor, "batch horizon out"]:
        return self.head(self.trunk(history), seasonal_naive(history))


def forecast(
    config: Config, steps: int = HISTORY_STEPS, horizon: int = HORIZON_STEPS
) -> Forecast:
    """The model a config chooses: `kernels` picks the trunk, `head` the distribution."""
    trunk = (
        kernel_trunk(config, steps) if config.kernels else linear_trunk(config, steps)
    )
    if config.head == "gaussian":
        return Forecast(trunk, GaussianHead(config.hidden, horizon))
    return Forecast(trunk, QuantileHead(config.hidden, horizon, len(QUANTILES)))


def main() -> None:
    """Build both trunks under both heads, with one hidden layer, on two histories of
    four days, and print the shape after every block."""
    history = torch.randn(2, HISTORY_STEPS)
    for head in ("gaussian", "quantile"):
        FunctionDesign(forecast).show(history, choices={"head": head, "depth": 1})


if __name__ == "__main__":
    main()

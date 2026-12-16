"""The design of your study: a forecast of tomorrow's demand as a distribution, as
notebook 6.2 builds it, written as a supergraph with one typed stage per operation.

A forecast comes in as the history, four days of half-hourly demand scaled with the
train part's mean and standard deviation, `(batch, 192)`, and goes out as a
distribution over each of the 48 half hours of the next day. Like every model of 6.1
and 6.2 it starts from the seasonal naive forecast (tomorrow is today) and learns a
correction on it.

The stages, from history to forecast:

- `naive`: the last day of the history, `(batch, 48)`: the forecast the model corrects;
- `kernels` (option): two kernels of `kernel_size` steps over the history, each with a
  GELU and a max pool of 4, as lesson 2's kernels and the kernel trunk of 6.2.6:
  `192 -> 48 -> 12` steps of `hidden` channels, flattened. Left out, the trunk reads the
  192 steps directly, as the linear trunk of 6.2.6;
- `trunk`: one linear layer to `hidden` units;
- `hidden`: `depth` hidden layers of `hidden` units with a GELU and `dropout`; with
  `depth=0` the trunk goes straight to the head;
- the head, `head`: `"gaussian"` gives a mean and a standard deviation per half hour,
  `(batch, 48, 2)`; `"quantile"` gives ten quantiles per half hour, at the levels 0.05,
  0.15, ..., 0.95, `(batch, 48, 10)`. Both add the naive day to what they learn. The
  harness trains a Gaussian head on the negative log-likelihood and a quantile head on
  the pinball loss, as 6.2.2 and 6.2.4 do.

Every block the search may leave out is a choice in `forward` (`if self.config.kernels:`),
and `@option("kernels")` on its stage names the axis of the search space that decides
it. The config a trial draws picks the subgraph that is built. `option` and `Design` are
in `vectormesh.design`, the same for every lesson.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/6_uncertainty/exercises

Run it from the root of the course repository to build every combination of the options
and both heads, and see the shape after every stage:

    uv run notebooks/6_uncertainty/exercises/designs.py

To design your own:

1. Add a stage: a method of `Forecast` whose signature says the shape it takes and the
   shape it gives, under `@jaxtyped(typechecker=beartype)`. Build its layers in
   `__init__`, only when the config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import Conv1D, Dense, Pool1D, Projection, Serial
from vectormesh.design import Design, option

# forecasting.py and probabilistic.py sit in the lesson folder, one up from this one
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting import HISTORY_STEPS, HORIZON_STEPS, seasonal_naive
from probabilistic import QUANTILES

POOL = 4  # the max pool after each kernel: 192 -> 48 -> 12 steps


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    head: Literal["gaussian", "quantile"] = "quantile"
    hidden: int = 16  # units of the trunk, and channels of the kernels
    kernels: bool = False
    kernel_size: int = 5  # steps of half an hour; odd, so a kernel has a middle
    depth: int = 0  # hidden layers after the trunk
    dropout: float = 0.0


class Forecast(nn.Module):
    """Four days of history in, a distribution over the next day out. Each stage is a
    method whose signature states the shape it takes and the shape it gives, in the
    sizes this model was built with, and `@jaxtyped` checks that statement on every
    call."""

    convolutions: Serial
    layers: Serial

    def __init__(
        self, config: Config, steps: int = HISTORY_STEPS, horizon: int = HORIZON_STEPS
    ) -> None:
        super().__init__()
        self.config = config
        self.steps = steps
        self.horizon = horizon
        self.hidden_size = config.hidden
        self.n_out = 2 if config.head == "gaussian" else len(QUANTILES)
        if config.kernels:
            if config.kernel_size % 2 == 0:
                raise ValueError(
                    "Forecast: kernel_size is odd, so a kernel has a middle"
                )
            pad = config.kernel_size // 2  # every step keeps its place
            self.convolutions = Serial(
                [
                    Conv1D(
                        1,
                        config.hidden,
                        config.kernel_size,
                        padding=pad,
                        stride=1,
                        dilation=1,
                    ),
                    nn.GELU(),
                    Pool1D(POOL, kind="max"),
                    Conv1D(
                        config.hidden,
                        config.hidden,
                        config.kernel_size,
                        padding=pad,
                        stride=1,
                        dilation=1,
                    ),
                    nn.GELU(),
                    Pool1D(POOL, kind="max"),
                ]
            )
            self.d_features = steps // POOL**2 * config.hidden
        else:
            self.d_features = steps
        self.linear = Projection(self.d_features, config.hidden)
        if config.depth > 0:
            # a Dense is Linear, GELU and Dropout here
            self.layers = Serial(
                [
                    Dense(
                        config.hidden,
                        config.hidden,
                        dropout=config.dropout,
                        norm="none",
                        activation="gelu",
                    )
                    for _ in range(config.depth)
                ]
            )
        self.out = Projection(config.hidden, horizon * self.n_out)

    @jaxtyped(typechecker=beartype)
    def naive(
        self, history: Float[Tensor, "batch {self.steps}"]
    ) -> Float[Tensor, "batch {self.horizon}"]:
        return seasonal_naive(history)  # tomorrow is today

    @option("kernels")
    @jaxtyped(typechecker=beartype)
    def kernels(
        self, history: Float[Tensor, "batch {self.steps}"]
    ) -> Float[Tensor, "batch {self.d_features}"]:
        # (batch, 192, 1) -> (batch, 48, hidden) -> (batch, 12, hidden), flattened
        return self.convolutions(history.unsqueeze(-1)).flatten(1)

    @jaxtyped(typechecker=beartype)
    def trunk(
        self, features: Float[Tensor, "batch {self.d_features}"]
    ) -> Float[Tensor, "batch {self.hidden_size}"]:
        return self.linear(features)

    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.hidden_size}"]
    ) -> Float[Tensor, "batch {self.hidden_size}"]:
        return self.layers(features)

    @jaxtyped(typechecker=beartype)
    def gaussian(
        self,
        features: Float[Tensor, "batch {self.hidden_size}"],
        naive: Float[Tensor, "batch {self.horizon}"],
    ) -> Float[Tensor, "batch {self.horizon} 2"]:
        raw = self.out(features).reshape(-1, self.horizon, 2)
        mu = naive + raw[..., 0]  # the naive day plus a correction
        sigma = F.softplus(raw[..., 1]) + 1e-3  # positive, whatever the raw number
        return torch.stack([mu, sigma], dim=-1)

    @jaxtyped(typechecker=beartype)
    def quantile(
        self,
        features: Float[Tensor, "batch {self.hidden_size}"],
        naive: Float[Tensor, "batch {self.horizon}"],
    ) -> Float[Tensor, "batch {self.horizon} {self.n_out}"]:
        offsets = self.out(features).reshape(-1, self.horizon, self.n_out)
        return (
            naive.unsqueeze(-1) + offsets
        )  # every quantile: the naive day plus an offset

    @jaxtyped(typechecker=beartype)
    def forward(
        self, history: Float[Tensor, "batch {self.steps}"]
    ) -> Float[Tensor, "batch {self.horizon} {self.n_out}"]:
        naive = self.naive(history)
        features = self.kernels(history) if self.config.kernels else history
        features = self.trunk(features)
        if self.config.depth > 0:
            features = self.hidden(features)
        if self.config.head == "gaussian":
            return self.gaussian(features, naive)
        return self.quantile(features, naive)


# The model and the config that switches its options, as the study reads them.
DESIGN = Design(Forecast, Config)


if __name__ == "__main__":
    # two histories of four days are enough to trace every shape
    history = torch.randn(2, HISTORY_STEPS)
    for head in ("gaussian", "quantile"):
        for chosen in DESIGN.combinations():
            config = Config(head=head, depth=1, **chosen)
            model = Forecast(config)
            n_params = sum(p.numel() for p in model.parameters())
            on = "  ".join(f"{axis}={value}" for axis, value in chosen.items())
            print(f"head={head}  depth=1  {on}   ({n_params:,} params)")
            for step in DESIGN.trace(model, history):
                print(f"  {step.stage:<12} {step.shape}")
            print()

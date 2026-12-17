"""The design of your study: a model of one heartbeat, read by kernels, shortened block by
block and classified as N, S or V. README.md says what every choice is and how to add a
model of your own."""

from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from vectormesh.components import (
    Concatenate3D,
    Conv1D,
    Conv2D,
    GaussianNoise,
    Norm,
    Parallel,
    Pool1D,
    Recurrent,
    Serial,
)
from vectormesh.components.contracts import Connector

from hpo.exercise import FunctionDesign


class Config(BaseModel):
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True)

    kernel_size: int = 5
    width: int = 32  # channels after the first kernel
    depth: int = 3  # blocks, each followed by a downsample of 2
    downsample: Literal["pool", "stride"] = "pool"
    norm: Literal["none", "batch", "layer"] = "none"
    sigma: float = 0.0  # Gaussian noise on the beat, relative to its spread
    dropout: float = 0.0  # before the head
    wide_kernel: int = 15  # the second kernel of `parallel`
    parallel: bool = False  # a second, wider kernel beside the first
    fold: bool = False  # the beat folded to a grid and read by a 2D kernel as well
    state: bool = False  # a GRU over the shortened beat
    # the route around every block: none, the block's input added to its output, a gate
    # that chooses between the two, or squeeze-excite on the block before the add
    skip: Literal["none", "add", "highway", "excite"] = "none"

    @model_validator(mode="after")
    def has_a_block(self) -> "Config":
        if self.depth < 1:
            raise ValueError(
                "depth must be at least 1; without a block the model is the linear "
                "baseline, which the study measures by itself"
            )
        return self


class Copies(nn.Module):
    """The same input once per branch of the `Parallel` after it."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(self, tensors: Tensor) -> tuple[Tensor, ...]:
        return (tensors,) * self.n


class Sum(Connector):
    """The branches of a `Parallel` added up: they share their shape."""

    @jaxtyped(typechecker=beartype)
    def connect(
        self, *tensors: Float[Tensor, "batch steps width"]
    ) -> Float[Tensor, "batch steps width"]:
        total = tensors[0]
        for branch in tensors[1:]:
            total = total + branch
        return total


class Grid(nn.Module):
    """The beat folded to a grid of 11 rows of 17 steps (11 * 17 = 187), read by a 2D kernel of 3 by 3, and unfolded
    back into a sequence."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.kernel = Conv2D(1, width, 3, padding=1, stride=1, dilation=1)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, beat: Float[Tensor, "batch steps 1"]
    ) -> Float[Tensor, "batch steps width"]:
        grid = beat.reshape(-1, 1, 11, 17)  # (batch, 1, 11, 17)
        seen = self.kernel(grid)  # (batch, width, 11, 17)
        return seen.flatten(2).transpose(1, 2)  # (batch, 187, width)


class Residual(nn.Module):
    """A skip around `block`: its input added to its output."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block

    @jaxtyped(typechecker=beartype)
    def forward(
        self, features: Float[Tensor, "batch steps width"]
    ) -> Float[Tensor, "batch steps width"]:
        return features + self.block(features)


class Highway(nn.Module):
    """A gate between two routes around `block`: `gate * block(x) + (1 - gate) * x`. For
    every channel at every position a multiplier between 0 and 1, computed from the
    input, says how much comes from the block and how much from its input."""

    def __init__(self, block: nn.Module, width: int) -> None:
        super().__init__()
        self.block = block
        self.gate = nn.Linear(width, width)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, features: Float[Tensor, "batch steps width"]
    ) -> Float[Tensor, "batch steps width"]:
        gate = torch.sigmoid(self.gate(features))  # (batch, steps, width), 0 to 1
        return gate * self.block(features) + (1 - gate) * features


class SqueezeExcite(nn.Module):
    """A gate on whole channels, computed in a side route: squeeze the sequence axis
    away, then a narrow network and a sigmoid give every channel one multiplier between
    0 and 1."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        narrow = max(channels // reduction, 1)
        self.excite = nn.Sequential(
            nn.Linear(channels, narrow),
            nn.GELU(),
            nn.Linear(narrow, channels),
            nn.Sigmoid(),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self, features: Float[Tensor, "batch steps channels"]
    ) -> Float[Tensor, "batch steps channels"]:
        return features * self.excite(features.mean(dim=1)).unsqueeze(1)


def shortened(steps: int, depth: int, downsample: str) -> int:
    """The length of the sequence after `depth` downsamples of 2."""
    for _ in range(depth):
        steps = steps // 2 if downsample == "pool" else (steps + 1) // 2
    return steps


def kernel(config: Config, size: int) -> Conv1D:
    """A kernel of `size` steps over the beat: (batch, steps, 1) -> (batch, steps, width)."""
    return Conv1D(1, config.width, size, padding=size // 2, stride=1, dilation=1)


def one_kernel(config: Config) -> Conv1D:
    """The beat read by one kernel: (batch, 187, 1) -> (batch, 187, width)."""
    return kernel(config, config.kernel_size)


def two_kernels(config: Config) -> Serial:
    """The beat read by two kernels side by side, `kernel_size` and `wide_kernel`, their
    channels concatenated and joined back to `width`:
    (batch, 187, 1) -> (batch, 187, width)."""
    width = config.width
    return Serial(
        [
            Copies(2),
            Parallel(
                [kernel(config, config.kernel_size), kernel(config, config.wide_kernel)]
            ),
            Concatenate3D(),  # (batch, 187, 2 width)
            Conv1D(2 * width, width, 1, stride=1, padding=0, dilation=1),
        ]
    )


def with_grid(config: Config, reader: nn.Module) -> Serial:
    """`reader` and the beat read as a grid, added up: (batch, 187, 1) -> (batch, 187,
    width)."""
    return Serial([Copies(2), Parallel([reader, Grid(config.width)]), Sum()])


def reader(config: Config) -> nn.Module:
    """How the beat is read first: `parallel` picks two kernels side by side over one,
    and `fold` adds the beat read as a grid."""
    kernels = two_kernels(config) if config.parallel else one_kernel(config)
    return with_grid(config, kernels) if config.fold else kernels


def kernel_block(config: Config) -> Serial:
    """A kernel, a norm and a GELU: (batch, steps, width) -> (batch, steps, width)."""
    width, size = config.width, config.kernel_size
    return Serial(
        [
            Conv1D(width, width, size, padding=size // 2, stride=1, dilation=1),
            Norm(width, kind=config.norm) if config.norm != "none" else nn.Identity(),
            nn.GELU(),
        ]
    )


def routed(config: Config, block: nn.Module) -> nn.Module:
    """`block` with the route around it that `skip` chooses."""
    match config.skip:
        case "none":
            return block
        case "add":
            return Residual(block)
        case "highway":
            return Highway(block, config.width)
        case "excite":
            return Residual(Serial([block, SqueezeExcite(config.width)]))


def halved(config: Config) -> nn.Module:
    """A downsample of 2: (batch, steps, width) -> (batch, steps / 2, width)."""
    if config.downsample == "pool":
        return Pool1D(2, kind="max")
    width = config.width
    return Conv1D(width, width, 3, stride=2, padding=1, dilation=1)


def blocks(config: Config) -> list[nn.Module]:
    """`depth` blocks, each a kernel block with its route around it and a downsample
    of 2: (batch, steps, width) -> (batch, steps / 2 ** depth, width)."""
    return [
        Serial([routed(config, kernel_block(config)), halved(config)])
        for _ in range(config.depth)
    ]


def head(config: Config, short: int, n_classes: int) -> Serial:
    """The shortened beat to a score per class: (batch, short, width) -> (batch,
    n_classes)."""
    return Serial(
        [
            nn.Flatten(1),  # (batch, short * width)
            nn.Dropout(config.dropout),
            nn.Linear(short * config.width, n_classes),
        ]
    )


def beat(config: Config, steps: int, n_classes: int) -> Serial:
    """The model a config chooses: a beat (batch, 187, 1) in, a score per class
    (batch, n_classes) out."""
    width = config.width
    short = shortened(steps, config.depth, config.downsample)
    return Serial(
        [
            GaussianNoise(sigma=config.sigma, relative=True),
            reader(config),  # (batch, 187, width)
            *blocks(config),  # (batch, short, width)
            Recurrent(width, width, kind="gru", n_layers=1)
            if config.state
            else nn.Identity(),
            head(config, short, n_classes),  # (batch, n_classes)
        ]
    )


def main() -> None:
    """Build every combination of the options, for every route around a block, on two
    beats and print the shape after every block."""
    for skip in ("none", "add", "highway", "excite"):
        FunctionDesign(beat).show(
            torch.randn(2, 187, 1), {"skip": skip}, steps=187, n_classes=3
        )


if __name__ == "__main__":
    main()

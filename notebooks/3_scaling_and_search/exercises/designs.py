"""The design of your study: a head over the two DINOv2 vectors of an image. README.md
says what every choice is and how to add a block or a model of your own."""

from itertools import pairwise
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from vectormesh.components import (
    Activation,
    Conv2D,
    Dense,
    NormKind,
    Pool2D,
    Projection,
    Serial,
    SparseMoE,
)

from hpo.exercise import FunctionDesign


class Config(BaseModel):
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True)

    input: Literal["cls", "mean", "both"] = "cls"
    width: int = 64  # of every hidden layer
    depth: int = 1  # hidden layers
    norm: NormKind = "none"
    dropout: float = 0.0
    channels: int = 8  # filters of the kernel
    kernel_size: int = 3
    pool: Literal["max", "mean"] = "max"
    n_experts: int = 8
    kernel: bool = False  # a 2D kernel and a pool over the grid of the vectors
    skip: bool = False  # a projected skip around the hidden layers
    moe: bool = False  # n_experts heads behind a router that runs one per image

    @model_validator(mode="after")
    def has_a_hidden_layer(self) -> "Config":
        if self.depth < 1:
            raise ValueError(
                "depth must be at least 1; without a hidden layer the head is the "
                "linear baseline, which study.py measures by itself"
            )
        return self

    @property
    def rows(self) -> list[int]:
        """The rows of an image's two vectors that `input` reads: 0 is the CLS token,
        1 the patch mean."""
        return {"cls": [0], "mean": [1], "both": [0, 1]}[self.input]


class Choose(nn.Module):
    """The rows of an image's two vectors that `rows` names, each a vector or a grid."""

    def __init__(self, rows: list[int]) -> None:
        super().__init__()
        self.rows = rows

    @jaxtyped(typechecker=beartype)
    def forward(
        self, image: Float[Tensor, "batch 2 *form"]
    ) -> Float[Tensor, "batch chosen *form"]:
        return image[:, self.rows]


class Grid(nn.Module):
    """Lets a grid through, and refuses the flat vectors by name: the kernel reads the
    grid the loader gives with form="grid"."""

    @jaxtyped(typechecker=beartype)
    def forward(
        self, chosen: Float[Tensor, "batch chosen *form"]
    ) -> Float[Tensor, "batch chosen height breadth"]:
        if chosen.ndim != 4:
            raise ValueError(
                "the kernel reads the grid the loader gives with form='grid'; this "
                f"batch is {tuple(chosen.shape)}, put form='grid' in SPACE"
            )
        return chosen


class ProjectedSkip(nn.Module):
    """`hidden(features) + projection(features)`: a skip around the hidden layers,
    projected to their width (lesson 1)."""

    def __init__(self, hidden: nn.Module, projection: nn.Module) -> None:
        super().__init__()
        self.hidden = hidden
        self.projection = projection

    @jaxtyped(typechecker=beartype)
    def forward(
        self, features: Float[Tensor, "batch d_in"]
    ) -> Float[Tensor, "batch width"]:
        return self.hidden(features) + self.projection(features)


def hidden_layers(config: Config, d_in: int) -> Serial:
    """`depth` hidden layers of `width`, each a Linear, a norm, a GELU and dropout:
    (batch, d_in) -> (batch, width)."""
    widths = [d_in] + [config.width] * config.depth
    return Serial(
        [
            Dense(a, b, norm=config.norm, dropout=config.dropout, activation="gelu")
            for a, b in pairwise(widths)
        ]
    )


def head(config: Config, d_in: int, n_classes: int) -> Serial:
    """Features in, a score per class out (lesson 1's head):
    (batch, d_in) -> (batch, n_classes)."""
    width = config.width
    hidden = hidden_layers(config, d_in)
    return Serial(
        [
            # (batch, width)
            ProjectedSkip(hidden, Projection(d_in, width)) if config.skip else hidden,
            Projection(width, n_classes),  # (batch, n_classes)
        ]
    )


def experts(config: Config, d_in: int, n_classes: int) -> SparseMoE:
    """`n_experts` heads; a router reads the features and runs one head per image
    (3.2): (batch, d_in) -> (batch, n_classes)."""
    heads = [head(config, d_in, n_classes) for _ in range(config.n_experts)]
    return SparseMoE(heads, d_in, n_classes, k=1, normalize=False)


def kernel(config: Config, n_in: int) -> Serial:
    """Each chosen vector as one channel of a grid, read by a 2D kernel and a pool that
    halves both sides: (batch, n_in, height, breadth) -> (batch, channels * h/2 * b/2)."""
    size = config.kernel_size
    return Serial(
        [
            Grid(),
            Conv2D(
                n_in, config.channels, size, padding=size // 2, stride=1, dilation=1
            ),
            Activation("gelu"),
            Pool2D(2, kind=config.pool),  # (batch, channels, height/2, breadth/2)
            nn.Flatten(start_dim=1),
        ]
    )


def n_features(config: Config, dim: int, height: int, breadth: int) -> int:
    """The numbers per image the head reads: the chosen vectors flattened, or what the
    kernel and its pool leave of their grid."""
    if config.kernel:
        return config.channels * (height // 2) * (breadth // 2)
    return len(config.rows) * dim


def mix(config: Config, dim: int, height: int, breadth: int, n_classes: int) -> Serial:
    """The model a config chooses: an image's two vectors in, a score per class out."""
    if height * breadth != dim:
        raise ValueError(f"mix: a grid of {height} x {breadth} does not hold {dim}")
    rows = config.rows
    d_in = n_features(config, dim, height, breadth)
    read = kernel(config, len(rows)) if config.kernel else nn.Flatten(start_dim=1)
    classify = experts if config.moe else head
    return Serial(
        [
            Choose(rows),  # (batch, n_in, *form)
            read,  # (batch, d_in)
            classify(config, d_in, n_classes),  # (batch, n_classes)
        ]
    )


def control_width(flops: int, d_in: int, n_classes: int) -> int:
    """The width of the plain head (one hidden layer, every option off) that does `flops`
    FLOPs per image: the control of equal compute of a design that does `flops`. Such a
    head does `2 * (d_in * w + w * n_classes)` FLOPs per image."""
    return max(1, round(flops / (2 * (d_in + n_classes))))


def main() -> None:
    """Build every combination of the options on two images of dinov2-small as the
    loader gives them with form="grid" (two vectors of 384 numbers, each folded 16 x 24),
    and print the shape after every block. The plain head flattens the grid."""
    FunctionDesign(mix).show(
        torch.randn(2, 2, 16, 24), dim=384, height=16, breadth=24, n_classes=321
    )


if __name__ == "__main__":
    main()

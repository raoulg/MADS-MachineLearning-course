"""The design of your study: a head over a cached image vector. README.md says what every
choice is and how to add a block or a model of your own."""

from itertools import pairwise
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from vectormesh.components import (
    ActivationKind,
    Dense,
    GaussianNoise,
    NormKind,
    Projection,
    Serial,
)

from hpo.exercise import FunctionDesign


class Config(BaseModel):
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True)

    n_hidden_layers: int = 1
    hidden_dim: int = 256
    activation: ActivationKind = "gelu"
    norm: NormKind = "none"
    dropout: float = 0.0
    sigma: float = 0.0  # Gaussian noise on the input vectors, relative to their spread
    # the route around the hidden block: none, the input added to the block's output,
    # or a gate that chooses between the two
    skip: Literal["none", "add", "highway"] = "none"

    @model_validator(mode="after")
    def has_a_hidden_block(self) -> "Config":
        if self.n_hidden_layers < 1:
            raise ValueError(
                "Head: n_hidden_layers must be at least 1; without a hidden block the "
                "head is the linear baseline, which study.py measures by itself"
            )
        return self


class Residual(nn.Module):
    """`block(x) + projection(x)`: the input, projected to the block's width, added to
    what the block makes of it."""

    def __init__(self, block: nn.Module, projection: nn.Module) -> None:
        super().__init__()
        self.block = block
        self.projection = projection

    @jaxtyped(typechecker=beartype)
    def forward(
        self, vectors: Float[Tensor, "batch dim"]
    ) -> Float[Tensor, "batch hidden"]:
        return self.block(vectors) + self.projection(vectors)


class Highway(nn.Module):
    """`gate * block(x) + (1 - gate) * projection(x)`: a gate between two routes. For
    every hidden unit a multiplier between 0 and 1, computed from the input, says how
    much comes from the block and how much from the projected input."""

    def __init__(
        self, block: nn.Module, projection: nn.Module, in_dim: int, hidden: int
    ) -> None:
        super().__init__()
        self.block = block
        self.projection = projection
        self.gate = nn.Linear(in_dim, hidden)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, vectors: Float[Tensor, "batch dim"]
    ) -> Float[Tensor, "batch hidden"]:
        gate = torch.sigmoid(self.gate(vectors))  # (batch, hidden), between 0 and 1
        return gate * self.block(vectors) + (1 - gate) * self.projection(vectors)


def hidden_block(config: Config, embed_dim: int) -> Serial:
    """`n_hidden_layers` Dense layers of `hidden_dim` units, each a Linear, a norm, an
    activation and dropout: (batch, embed_dim) -> (batch, hidden_dim)."""
    widths = [embed_dim] + [config.hidden_dim] * config.n_hidden_layers
    return Serial(
        [
            Dense(
                width_in,
                width_out,
                norm=config.norm,
                activation=config.activation,
                dropout=config.dropout,
            )
            for width_in, width_out in pairwise(widths)
        ]
    )


def routed(config: Config, embed_dim: int) -> nn.Module:
    """The hidden block with the route around it that `skip` chooses:
    (batch, embed_dim) -> (batch, hidden_dim)."""
    hidden = config.hidden_dim
    block = hidden_block(config, embed_dim)
    match config.skip:
        case "none":
            return block
        case "add":
            return Residual(block, Projection(embed_dim, hidden))
        case "highway":
            return Highway(block, Projection(embed_dim, hidden), embed_dim, hidden)


def head(config: Config, embed_dim: int, n_classes: int) -> Serial:
    """Noise on the vector, the hidden block with the route around it, and the
    classifier."""
    return Serial(
        [
            GaussianNoise(sigma=config.sigma, relative=True),  # (batch, embed_dim)
            routed(config, embed_dim),  # (batch, hidden_dim)
            nn.Linear(config.hidden_dim, n_classes),  # (batch, n_classes)
        ]
    )


def main() -> None:
    """Build the head for every route around the hidden block, on two vectors of
    dinov2-small (384 wide) for the 47 textures of DTD, and print the shape after every
    block."""
    for skip in ("none", "add", "highway"):
        FunctionDesign(head).show(
            torch.randn(2, 384), {"skip": skip}, embed_dim=384, n_classes=47
        )


if __name__ == "__main__":
    main()

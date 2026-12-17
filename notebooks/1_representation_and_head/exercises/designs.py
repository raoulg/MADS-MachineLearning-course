"""The design of your study: a head over a cached image vector. README.md says what every
choice is and how to add a block or a model of your own."""

from itertools import pairwise
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import nn
from vectormesh.components import (
    ActivationKind,
    Dense,
    GaussianNoise,
    Highway,
    NormKind,
    Projection,
    Serial,
    Skip,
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
    # the route around the hidden block: none, a skip that adds the block's input to its
    # output, or a highway, whose gate chooses between the two
    skip: Literal["none", "add", "highway"] = "none"

    @model_validator(mode="after")
    def has_a_hidden_block(self) -> "Config":
        if self.n_hidden_layers < 1:
            raise ValueError(
                "Head: n_hidden_layers must be at least 1; without a hidden block the "
                "head is the linear baseline, which study.py measures by itself"
            )
        return self


def hidden_block(config: Config, d_in: int) -> Serial:
    """`n_hidden_layers` Dense layers of `hidden_dim` units, each a Linear, a norm, an
    activation and dropout: (batch, d_in) -> (batch, hidden_dim)."""
    widths = [d_in] + [config.hidden_dim] * config.n_hidden_layers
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
    match config.skip:
        case "none":
            return hidden_block(config, embed_dim)
        case "add":
            # the input goes around the block through a projection to its width
            return Skip(
                hidden_block(config, embed_dim),
                embed_dim,
                projection=Projection(embed_dim, hidden),
            )
        case "highway":
            # a highway blends a block with its own input, so the vector is projected
            # to the block's width first
            return Serial(
                [
                    Projection(embed_dim, hidden),
                    Highway(hidden_block(config, hidden), hidden),
                ]
            )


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

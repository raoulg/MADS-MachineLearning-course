"""The design of your study: two models over the chunks of an opinion. README.md says
what every choice is and how to add a model of your own."""

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from vectormesh.components import (
    Attention,
    AttentionAggregator,
    Concatenate2D,
    Dense,
    MaskedMeanAggregator,
    Parallel,
    Projection,
    Serial,
)
from vectormesh.types import Padded

from hpo.exercise import FunctionDesign


class Config(BaseModel):
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    model_config = ConfigDict(frozen=True)

    width: int = 64  # numbers per chunk after the projection
    heads: int = 4  # heads of the attention over chunks
    aggregate: Literal["mean", "weighted"] = "mean"
    dropout: float = 0.0  # in the hidden layer of `dense`
    attention: bool = False  # the chunks of an opinion attend to each other
    regex: bool = False  # the legal patterns as a second stream
    dense: bool = False  # a hidden layer before the classifier

    @model_validator(mode="after")
    def width_splits_over_heads(self) -> "Config":
        if self.width < 1:
            raise ValueError("width must be at least 1")
        if self.attention and self.width % self.heads:
            raise ValueError(
                f"width {self.width} does not split over {self.heads} heads; pick a "
                "width that divides by heads"
            )
        return self


class Stream(nn.Module):
    """One stream of an opinion's streams, by its place, through `model`."""

    def __init__(self, index: int, model: nn.Module) -> None:
        super().__init__()
        self.index = index
        self.model = model

    def forward(self, streams: tuple[Padded, ...]) -> Tensor:
        return self.model(streams[self.index])


def encoder(config: Config, dim: int) -> Serial:
    """The chunks of an opinion to one vector: (batch, chunks, dim) -> (batch, width)."""
    width = config.width
    return Serial(
        [
            Projection(dim, width),  # (batch, chunks, width)
            Attention(width, num_heads=config.heads, dropout=0.1)
            if config.attention
            else nn.Identity(),
            AttentionAggregator(width)
            if config.aggregate == "weighted"
            else MaskedMeanAggregator(),  # (batch, width)
        ]
    )


def head(config: Config, n_features: int, n_classes: int) -> Serial:
    """The features of an opinion to a score per issue area:
    (batch, n_features) -> (batch, n_classes)."""
    if not config.dense:
        return Serial([Projection(n_features, n_classes)])
    return Serial(
        [
            Dense(
                n_features,
                config.width,
                dropout=config.dropout,
                norm="none",
                activation="gelu",
            ),
            Projection(config.width, n_classes),
        ]
    )


def one_stream(config: Config, dim: int, n_classes: int) -> Serial:
    """The embedding stream alone."""
    return Serial(
        [
            Stream(0, encoder(config, dim)),  # (batch, chunks, dim) -> (batch, width)
            head(config, config.width, n_classes),  # (batch, n_classes)
        ]
    )


def two_streams(config: Config, dim: int, n_patterns: int, n_classes: int) -> Serial:
    """The embedding stream and the regex stream, side by side."""
    return Serial(
        [
            Parallel(
                [
                    encoder(config, dim),  # (batch, chunks, dim) -> (batch, width)
                    MaskedMeanAggregator(),  # (batch, chunks, 58) -> (batch, 58)
                ]
            ),
            Concatenate2D(),  # (batch, width + 58)
            head(config, config.width + n_patterns, n_classes),  # (batch, n_classes)
        ]
    )


def opinion(config: Config, dim: int, n_patterns: int, n_classes: int) -> Serial:
    """The model a config chooses: `regex` picks the one with two streams."""
    if config.regex:
        return two_streams(config, dim, n_patterns, n_classes)
    return one_stream(config, dim, n_classes)


def main() -> None:
    """Build every combination of the options on two opinions of 5 chunks, the second
    with 2 chunks of padding, and print the shape after every block."""
    dim, n_patterns, n_classes = 1024, 58, 13  # the sizes of the lesson's data
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    streams = (
        Padded(torch.randn(2, 5, dim), mask),
        Padded(torch.randn(2, 5, n_patterns), mask),
    )
    FunctionDesign(opinion).show(
        streams, dim=dim, n_patterns=n_patterns, n_classes=n_classes
    )


if __name__ == "__main__":
    main()

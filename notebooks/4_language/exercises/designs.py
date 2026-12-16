"""The design of your study: a model over the chunks of a Supreme Court opinion, as a
supergraph, one typed stage per operation.

An opinion comes as two streams of the same chunks, each a `Padded` batch (lesson 4.3):
`embed`, one bge vector of 1024 numbers per chunk, and `regex`, the 58 legal patterns of
4.5 per chunk, standardised. The mask of a `Padded` batch is True where a chunk is real
and False where it is padding; every stage that looks across chunks takes it.

The design projects every chunk, optionally lets the chunks attend to each other,
aggregates them to one vector, optionally adds the regex stream beside it, optionally
passes it through a hidden layer, and scores the 13 issue areas.

Every block the search may leave out is a choice in `forward` (`if self.config.regex:`),
and `@option("regex")` on its stage names the axis of the search space that decides it.
The config a trial draws picks the subgraph that is built. `option` and `Design` are in
`vectormesh.design`, the same for every lesson.

The choices of this design:

- `width`: the numbers per chunk after the projection (4.3: 64);
- `attention`: attention over the chunks of an opinion before the aggregation, with
  `heads` heads (4.3's attention head; vectormesh's `Attention` drops 10% of the
  attention weights while it trains). It adds no position vectors, so it does not see
  the order of the chunks (4.2.3). Within a chunk bge already attended; across
  chunks this stage adds parameters the training opinions must train. The mean right
  after it makes the pair a weighted mean of the chunks whose weights depend on the
  other chunks of the opinion; a stage between them (the feed-forward layer of a
  `TransformerBlock`, 4.2) would let the mixed chunks change before they are averaged;
- `aggregate`: the mean of the real chunks (`"mean"`, 4.3), or a mean weighted by a
  learned score per chunk (`"weighted"`): attention with one learned query of `width`
  numbers, the same for every opinion, and the chunks as keys and values;
- `regex`: the legal patterns as a second stream, their masked mean concatenated beside
  the opinion's vector (4.5);
- `dense`: a hidden layer of `width` numbers with GELU and `dropout` before the
  classifier; without it the model is linear after the projection, up to the attention.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/4_language/exercises

Run it from the root of the course repository to build every combination of the options
and see the shape after every stage:

    uv run notebooks/4_language/exercises/designs.py

To design your own:

1. Add a stage: a method of `Opinion` whose signature says the shape it takes and the
   shape it gives, under `@jaxtyped(typechecker=beartype)`. Build its layers in
   `__init__`, only when the config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import (
    Attention,
    AttentionAggregator,
    Dense,
    MaskedMeanAggregator,
    Projection,
)
from vectormesh.design import Design, option
from vectormesh.types import Padded


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    width: int = 64  # numbers per chunk after the projection
    heads: int = 4  # heads of the attention over chunks; `width` must divide by it
    aggregate: Literal["mean", "weighted"] = "mean"
    dropout: float = 0.0  # in the hidden layer of `dense`
    attention: bool = False
    regex: bool = False
    dense: bool = False


class Opinion(nn.Module):
    """An opinion's two streams in, a score per issue area out. Each stage is a method
    whose signature states the shape it takes and the shape it gives, in the widths this
    model was built with, and `@jaxtyped` checks that statement on every call."""

    mixing: Attention
    hidden_layer: Dense

    def __init__(
        self, config: Config, dim: int, n_patterns: int, n_classes: int
    ) -> None:
        super().__init__()
        if config.width < 1:
            raise ValueError(
                "Opinion: width must be at least 1; the masked mean with one linear "
                "layer and no projection is the baseline, which study.py measures by "
                "itself"
            )
        if config.attention and config.width % config.heads:
            raise ValueError(
                f"Opinion: width {config.width} does not split over {config.heads} "
                "heads; pick a width that divides by heads"
            )
        self.config = config
        self.dim, self.n_patterns, self.n_classes = dim, n_patterns, n_classes
        self.width = config.width
        self.projection = Projection(dim, config.width)
        # an optional stage's layers exist only in the subgraph that uses them, so
        # n_params counts what the trial trained
        if config.attention:
            self.mixing = Attention(config.width, num_heads=config.heads, dropout=0.1)
        self.pooling = (
            AttentionAggregator(config.width)
            if config.aggregate == "weighted"
            else MaskedMeanAggregator()
        )
        self.mean = MaskedMeanAggregator()
        self.d_fused = config.width + (n_patterns if config.regex else 0)
        if config.dense:
            self.hidden_layer = Dense(
                self.d_fused,
                config.width,
                dropout=config.dropout,
                norm="none",
                activation="gelu",
            )
        self.d_head = config.width if config.dense else self.d_fused
        self.classifier = Projection(self.d_head, n_classes)

    @jaxtyped(typechecker=beartype)
    def project(
        self, chunks: Float[Tensor, "batch chunks {self.dim}"]
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        return self.projection(chunks)

    @option("attention")
    @jaxtyped(typechecker=beartype)
    def attend(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch chunks {self.width}"]:
        return self.mixing(Padded(chunks, mask)).values  # padding is never attended to

    @jaxtyped(typechecker=beartype)
    def aggregate(
        self,
        chunks: Float[Tensor, "batch chunks {self.width}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.pooling(Padded(chunks, mask))

    @option("regex")
    @jaxtyped(typechecker=beartype)
    def patterns(
        self,
        regex: Float[Tensor, "batch chunks {self.n_patterns}"],
        mask: Bool[Tensor, "batch chunks"],
    ) -> Float[Tensor, "batch {self.n_patterns}"]:
        return self.mean(Padded(regex, mask))  # the standardised share per pattern

    @jaxtyped(typechecker=beartype)
    def fuse(
        self,
        opinion: Float[Tensor, "batch {self.width}"],
        shares: Float[Tensor, "batch {self.n_patterns}"],
    ) -> Float[Tensor, "batch {self.d_fused}"]:
        return torch.cat([opinion, shares], dim=-1)

    @option("dense")
    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.d_fused}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        return self.hidden_layer(features)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, features: Float[Tensor, "batch {self.d_head}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.classifier(features)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, streams: tuple[Padded, Padded]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        embed, regex = streams
        chunks = self.project(embed.values)
        if self.config.attention:
            chunks = self.attend(chunks, embed.mask)
        features = self.aggregate(chunks, embed.mask)
        if self.config.regex:
            features = self.fuse(features, self.patterns(regex.values, regex.mask))
        if self.config.dense:
            features = self.hidden(features)
        return self.classify(features)


# The model and the config that switches its options, as the study reads them.
DESIGN = Design(Opinion, Config)


if __name__ == "__main__":
    # Two opinions of 5 chunks, the second with 2 chunks of padding, as the loader gives
    # them: enough to trace every shape.
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    streams = (
        Padded(torch.randn(2, 5, 1024), mask),
        Padded(torch.randn(2, 5, 58), mask),
    )
    DESIGN.show(streams, dim=1024, n_patterns=58, n_classes=13)

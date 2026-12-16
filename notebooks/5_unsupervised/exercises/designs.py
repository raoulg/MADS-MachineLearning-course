"""The design of your study: the last blocks of DINOv2 and a head that counts the objects
in a CLEVR image, as a supergraph, one typed stage per operation.

An image comes in as the 257 tokens that leave the frozen first blocks of the encoder,
`(batch, 257, dim)`: the CLS token and the 256 patch tokens, one per patch of 14 x 14
pixels (`dim` is 384 for `dinov2-small`, 768 for `dinov2-base`). The harness gives the
design the blocks that still have to run, in order, and the encoder's final LayerNorm:
how many there are and how many of them train are the trainer axes `unfrozen` and
`start` (`harness.py`). The design runs them, pools the 257 tokens into one vector, and
gives a score per class (3 to 10 objects) from a head.

The stages, from tokens to scores:

- `frozen`: the blocks between the cache and the first block that trains, without
  gradient; left out when every block after the cache trains;
- `unfrozen`: the blocks that train; left out with `unfrozen=0`;
- `normalise`: the encoder's final LayerNorm;
- the pool, `pool`: the CLS token (`"cls"`), the mean of the patch tokens (`"mean"`), or
  both side by side (`"both"`). A global pool keeps what is in the image and drops where
  it is (5.7); counting asks for the parts of the image, so it is worth seeing which
  pool keeps enough of them;
- `attend` (option): the patch tokens pooled with a weight per token that the model
  learns (lesson 4's attention, here over the patches), in place of the plain mean;
  with `pool="cls"` no patch token is pooled, so it changes nothing;
- `hidden`: `depth` hidden layers of `width` with `dropout`; with `depth=0` the head is
  one linear layer;
- `classify`: a score per class.

The harness trains every parameter under `self.encoder` that has `requires_grad` at
`lr_blocks` and every other one at `lr`, so the blocks and the LayerNorm of the encoder
stay under `self.encoder`.

Every block the search may leave out is a choice in `forward` (`if self.config.attend:`),
and `@option("attend")` on its stage names the axis of the search space that decides
it. The config a trial draws picks the subgraph that is built. `option` and `Design` are
in `vectormesh.design`, the same for every lesson.

Read it in atlas before you train anything: the shape on every arrow, and where a choice
leaves a stage out.

    atlas-code-nightly view notebooks/5_unsupervised/exercises

Run it from the root of the course repository to build every combination of the options
and see the shape after every stage (it loads the blocks of `dinov2-small`, not the
cache):

    uv run notebooks/5_unsupervised/exercises/designs.py

To design your own:

1. Add a stage: a method of `Count` whose signature says the shape it takes and the
   shape it gives, under `@jaxtyped(typechecker=beartype)`. Build its layers in
   `__init__`, only when the config chooses it.
2. If the search may leave it out, mark it `@option("<axis>")`, give `Config` a field
   `<axis>: bool = False`, and call it in `forward` under `if self.config.<axis>:`.
3. Add the axis to `SPACE` in `study.py`: `"<axis>": Choice([False, True])`.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from vectormesh.components import (
    AttentionAggregator,
    Dense,
    MeanAggregator,
    Projection,
    Serial,
)
from vectormesh.design import Design, option


@dataclass(frozen=True)
class Config:
    """The choices of the design. The search space draws them (`SPACE` in `study.py`);
    a field the space leaves out keeps its default here."""

    pool: Literal["cls", "mean", "both"] = "mean"
    depth: int = 0  # hidden layers of the head
    width: int = 64  # of every hidden layer
    dropout: float = 0.0
    attend: bool = False


class Count(nn.Module):
    """The tokens after the cache in, a score per class out. Each stage is a method
    whose signature states the shape it takes and the shape it gives, in the widths
    this model was built with, and `@jaxtyped` checks that statement on every call."""

    attention: AttentionAggregator
    head: Serial

    def __init__(
        self,
        config: Config,
        blocks: nn.ModuleList,
        norm: nn.LayerNorm,
        n_frozen: int,
        n_classes: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.dim = int(norm.normalized_shape[0])
        self.n_classes = n_classes
        self.n_frozen = n_frozen
        self.n_trained = len(blocks) - n_frozen
        # the encoder's part: the harness trains what in it has requires_grad at
        # lr_blocks
        self.encoder = nn.ModuleDict(
            {
                "frozen": Serial(list(blocks[:n_frozen])),
                "unfrozen": Serial(list(blocks[n_frozen:])),
                "norm": norm,
            }
        )
        self.average = MeanAggregator()
        if config.attend and config.pool != "cls":
            self.attention = AttentionAggregator(self.dim)
        self.d_pool = 2 * self.dim if config.pool == "both" else self.dim
        if config.depth > 0:
            if config.width < 1:
                raise ValueError("Count: with depth > 0, width must be at least 1")
            widths = [self.d_pool] + [config.width] * config.depth
            # a Dense is Linear, Norm, GELU, Dropout; norm "none" leaves its part in as
            # the identity
            self.head = Serial(
                [
                    Dense(a, b, dropout=config.dropout, norm="none", activation="gelu")
                    for a, b in pairwise(widths)
                ]
            )
            self.d_hidden = config.width
        else:
            self.d_hidden = self.d_pool
        self.classifier = Projection(self.d_hidden, n_classes)

    @jaxtyped(typechecker=beartype)
    def frozen(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch tokens {self.dim}"]:
        with torch.no_grad():  # these blocks never train
            return self.encoder["frozen"](tokens)

    @jaxtyped(typechecker=beartype)
    def unfrozen(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch tokens {self.dim}"]:
        return self.encoder["unfrozen"](tokens)

    @jaxtyped(typechecker=beartype)
    def normalise(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch tokens {self.dim}"]:
        return self.encoder["norm"](tokens)

    @jaxtyped(typechecker=beartype)
    def patches(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch {self.dim}"]:
        return self.average(tokens[:, 1:])  # every patch token weighs the same

    @option("attend")
    @jaxtyped(typechecker=beartype)
    def attend(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch {self.dim}"]:
        return self.attention(tokens[:, 1:])  # a learned weight per patch token

    @jaxtyped(typechecker=beartype)
    def pool(
        self,
        tokens: Float[Tensor, "batch tokens {self.dim}"],
        patches: Float[Tensor, "batch {self.dim}"] | None,
    ) -> Float[Tensor, "batch {self.d_pool}"]:
        if patches is None:
            return tokens[:, 0]  # the CLS token
        if self.config.pool == "both":
            return torch.cat([tokens[:, 0], patches], dim=-1)
        return patches

    @jaxtyped(typechecker=beartype)
    def hidden(
        self, features: Float[Tensor, "batch {self.d_pool}"]
    ) -> Float[Tensor, "batch {self.d_hidden}"]:
        return self.head(features)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, features: Float[Tensor, "batch {self.d_hidden}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        return self.classifier(features)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, tokens: Float[Tensor, "batch tokens {self.dim}"]
    ) -> Float[Tensor, "batch {self.n_classes}"]:
        if self.n_frozen:
            tokens = self.frozen(tokens)
        if self.n_trained:
            tokens = self.unfrozen(tokens)
        tokens = self.normalise(tokens)
        patches = None
        if self.config.pool != "cls":
            if self.config.attend:
                patches = self.attend(tokens)
            else:
                patches = self.patches(tokens)
        features = self.pool(tokens, patches)
        if self.config.depth > 0:
            features = self.hidden(features)
        return self.classify(features)


# The model and the config that switches its options, as the study reads them.
DESIGN = Design(Count, Config)


if __name__ == "__main__":
    # the last three blocks of dinov2-small, after the last3 cache, as a run with
    # unfrozen=2 gets them: one block frozen, two that train. Two images of 257 tokens
    # are enough to trace every shape.
    from harness import tail  # ty: ignore[import-not-found]  (a script's own folder is on sys.path)

    part = tail({"encoder": "dinov2-small", "unfrozen": 2})
    sizes = {"blocks": part.blocks, "norm": part.norm, "n_frozen": part.n_frozen}
    tokens = torch.randn(2, 257, 384)
    DESIGN.show(tokens, **sizes, n_classes=8)
    # the pools and a head with a hidden layer, each with and without attend
    for pool in ("cls", "both"):
        for chosen in DESIGN.combinations():
            config = Config(pool=pool, depth=1, **chosen)
            model = Count(config, **sizes, n_classes=8)
            print(f"pool={pool}  depth=1  attend={config.attend}")
            for step in DESIGN.trace(model, tokens):
                print(f"  {step.stage:<12} {step.shape}")
            print()

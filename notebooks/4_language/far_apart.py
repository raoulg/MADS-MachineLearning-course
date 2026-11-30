"""Two positions far apart: the task of notebook 4.2 and the design that reads it.

A row is a sequence of `LENGTH` tokens drawn from a vocabulary of `VOCAB`. Its label says
whether the token at position `FIRST` equals the token at position `SECOND`; half the
rows are made equal on purpose, so the label does not depend on chance alone. Every other
position is noise.

The design, `FarApart`, reads a row in typed stages:

- `embed`: every token id becomes a vector of `width` numbers, `(batch, length)` to
  `(batch, length, width)`;
- `position`: a learned vector per position is added, so a later stage can tell where a
  token sits; an option, so the search may leave it out;
- `kernels` or `attend`: the stage that combines positions, chosen by `mixer`. A stack of
  1D kernels sees only neighbours; one transformer block lets every position take a
  weighted sum of all positions. Both keep the shape `(batch, length, width)`;
- `pool`: the mean over the positions, `(batch, width)`;
- `classify`: two scores, equal or not.

Read it in atlas, with the shape on every arrow:

    atlas-code-nightly view notebooks/4_language

Run it from the root of the course repository to print the shape after every stage:

    uv run notebooks/4_language/far_apart.py
"""

from dataclasses import dataclass
from typing import Literal

import torch
from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor, nn
from torch.nn import functional as F
from vectormesh.components import (
    Activation,
    Conv1D,
    Projection,
    Serial,
    TransformerBlock,
)
from vectormesh.design import Design, option

LENGTH = 48
VOCAB = 8
FIRST, SECOND = 2, LENGTH - 3  # positions 2 and 45


def task(n: int, seed: int) -> tuple[Tensor, Tensor]:
    """`n` rows of the task and their labels (1: the tokens at FIRST and SECOND are
    equal). Half the rows are forced equal; the other half are equal by chance, 1 in
    VOCAB."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (n, LENGTH), generator=g)
    forced = torch.rand(n, generator=g) < 0.5
    x[forced, SECOND] = x[forced, FIRST]
    return x, (x[:, FIRST] == x[:, SECOND]).long()


@dataclass(frozen=True)
class Config:
    """The choices of the design."""

    mixer: Literal["kernel", "attention"] = "attention"
    width: int = 16  # numbers per position
    heads: int = 2  # of the attention block
    kernel_size: int = 3
    n_kernels: int = 2  # layers of kernels
    position: bool = True


class FarApart(nn.Module):
    """Token ids in, two scores out. Each stage states the shape it takes and gives."""

    positions: nn.Embedding
    kernel_stack: Serial
    block: TransformerBlock

    def __init__(
        self, config: Config, length: int = LENGTH, vocab: int = VOCAB
    ) -> None:
        super().__init__()
        self.config = config
        self.length, self.width = length, config.width
        self.tokens = nn.Embedding(vocab, config.width)
        if config.position:
            self.positions = nn.Embedding(length, config.width)
        if config.mixer == "kernel":
            k = config.kernel_size
            layers: list[nn.Module] = []
            for _ in range(config.n_kernels):
                layers += [
                    Conv1D(config.width, config.width, k, padding=k // 2),
                    Activation("gelu"),
                ]
            self.kernel_stack = Serial(layers)
        else:
            self.block = TransformerBlock(
                config.width, num_heads=config.heads, dropout=0.0
            )
        self.classifier = Projection(config.width, 2)

    @jaxtyped(typechecker=beartype)
    def embed(
        self, ids: Int[Tensor, "batch {self.length}"]
    ) -> Float[Tensor, "batch {self.length} {self.width}"]:
        return self.tokens(ids)

    @option("position")
    @jaxtyped(typechecker=beartype)
    def position(
        self, x: Float[Tensor, "batch {self.length} {self.width}"]
    ) -> Float[Tensor, "batch {self.length} {self.width}"]:
        return x + self.positions(torch.arange(self.length, device=x.device))

    @jaxtyped(typechecker=beartype)
    def kernels(
        self, x: Float[Tensor, "batch {self.length} {self.width}"]
    ) -> Float[Tensor, "batch {self.length} {self.width}"]:
        return self.kernel_stack(x)

    @jaxtyped(typechecker=beartype)
    def attend(
        self, x: Float[Tensor, "batch {self.length} {self.width}"]
    ) -> Float[Tensor, "batch {self.length} {self.width}"]:
        return self.block(x)

    @jaxtyped(typechecker=beartype)
    def pool(
        self, x: Float[Tensor, "batch {self.length} {self.width}"]
    ) -> Float[Tensor, "batch {self.width}"]:
        return x.mean(dim=1)

    @jaxtyped(typechecker=beartype)
    def classify(
        self, x: Float[Tensor, "batch {self.width}"]
    ) -> Float[Tensor, "batch 2"]:
        return self.classifier(x)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, ids: Int[Tensor, "batch {self.length}"]
    ) -> Float[Tensor, "batch 2"]:
        x = self.embed(ids)
        if self.config.position:
            x = self.position(x)
        x = self.kernels(x) if self.config.mixer == "kernel" else self.attend(x)
        return self.classify(self.pool(x))


DESIGN = Design(FarApart, Config)


def train(
    config: Config,
    data: tuple[Tensor, Tensor, Tensor, Tensor],
    epochs: int,
    seed: int = 0,
) -> tuple[FarApart, list[float]]:
    """Train the design `config` chooses on (x_train, y_train, x_valid, y_valid) and
    return the model with its validation accuracy after every epoch. AdamW at 3e-3,
    batches of 64."""
    x_tr, y_tr, x_va, y_va = data
    torch.manual_seed(seed)
    model = DESIGN.build(config)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    accuracy = []
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(x_tr)).split(64):
            loss = F.cross_entropy(model(x_tr[batch]), y_tr[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            accuracy.append((model(x_va).argmax(-1) == y_va).float().mean().item())
    return model, accuracy


if __name__ == "__main__":
    example = task(2, seed=0)[0]
    for mixer in ("kernel", "attention"):
        print(f"--- mixer={mixer}")
        for position in (False, True):
            model = DESIGN.build(Config(mixer=mixer, position=position))
            n = sum(p.numel() for p in model.parameters())
            print(f"position={position}   ({n:,} params)")
            for step in DESIGN.trace(model, example):
                print(f"  {step.stage:<10} {step.shape}")
            print()

"""The SCOTUS opinions as chunk vectors, the heads of notebook 4.3 and how they train.

Notebook 4.3 and `search_long_documents.py` share this module. A document is a matrix
`(chunks, 1024)`: one `bge-large-en-v1.5` vector per chunk of 512 tokens, from a
published cache. A head projects every chunk to `WIDTH` numbers, aggregates the chunks to
one vector and scores the 13 issue areas with one linear layer.

- `open_cache`, `load`: one split of a cache, as vectormesh reads it and as a list of
  `(chunks, 1024)` tensors with their labels; `CACHES` names every cache by its chunk
  setting, a repository and a revision.
- `period`: the opinions of one period of lex_glue, from its train, validation or test
  split, which cover 1946–1982, 1982–1991 and 1991–2016.
- `carve`: train, validation and test, 10% of every class in each held part, the
  same every time.
- `head`: the head for one aggregation, a name in `AGGREGATORS`.
- `train`: AdamW, batches of `BATCH` documents, until the validation macro F1 has not
  improved for `PATIENCE` epochs; the head keeps the parameters of its best epoch.
- `score`: accuracy and macro F1 of a head on a set of documents.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub.utils import disable_progress_bars
from loguru import logger
from notebooktester import param
from torch import Tensor, nn
from transformers.utils import logging as transformers_logging

# On macOS torch notes that it cannot redirect output, a feature nothing here uses. The
# note comes when vectormesh imports transformers' models, so it is quieted first.
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(
    logging.ERROR
)

from vectormesh import VectorCache
from vectormesh.components import (
    Attention,
    DynamicPadding,
    MaskedMeanAggregator,
    MeanAggregator,
    Projection,
    Serial,
)
from vectormesh.types import Padded

from hpo.measure import Confusion

# a run prints what it found, not the progress of every download
logger.remove()
datasets.disable_progress_bars()
disable_progress_bars()
transformers_logging.disable_progress_bar()

# The cache of each chunk setting (tokens per chunk / tokens shared by neighbouring
# chunks): its repository and the revision it is read at. The cache keeps about the
# first 12 chunks of every opinion.
CACHES = {
    "512/51": ("pttrn-io/scotus-bge-large-en-v1.5", "b3cb6e5c391c687a615d30fd3a99bc7bb5ad2998"),
}  # fmt: skip
CHUNKS = "512/51"
CLASSES = [str(k) for k in range(1, 14)]  # the 13 issue areas, as lex_glue numbers them
# The issue areas of the Supreme Court Database, in lex_glue's numbering.
AREAS = {
    "1": "Criminal Procedure", "2": "Civil Rights", "3": "First Amendment",
    "4": "Due Process", "5": "Privacy", "6": "Attorneys", "7": "Unions",
    "8": "Economic Activity", "9": "Judicial Power", "10": "Federalism",
    "11": "Interstate Relations", "12": "Federal Taxation", "13": "Miscellaneous",
}  # fmt: skip
DIM = 1024  # numbers per chunk vector of bge-large
WIDTH = 64  # numbers per chunk after the projection
HEADS = 4  # attention heads in the attention over chunks
BATCH = 64
LR = 1e-3
EPOCHS = param(200, test=2)  # a ceiling; patience ends a run long before it
PATIENCE = param(10, test=1)
HELD_SHARE = 0.1
SEED = 0

Stages = Callable[[int], list[nn.Module]]
# Every aggregation by name: the stages that take `(B, C, width)` to `(B, width)`, built
# for a given width. Attention over the chunks is followed by a masked mean.
AGGREGATORS: dict[str, Stages] = {
    "mean": lambda width: [MeanAggregator()],
    "masked_mean": lambda width: [MaskedMeanAggregator()],
    "attention": lambda width: [
        Attention(width, num_heads=HEADS),
        MaskedMeanAggregator(),
    ],
}


@dataclass(frozen=True)
class Documents:
    """Documents as chunk vectors: `chunks[i]` is `(chunks_i, DIM)`, `labels[i]` its
    issue area, from 0 to 12."""

    chunks: list[Tensor]
    labels: Tensor

    def __len__(self) -> int:
        return len(self.chunks)

    def take(self, rows: Sequence[int] | np.ndarray) -> "Documents":
        return Documents([self.chunks[i] for i in rows], self.labels[list(rows)])

    def counts(self) -> np.ndarray:
        """The number of chunks of every document."""
        return np.array([len(c) for c in self.chunks])


def open_cache(split: str, chunks: str = CHUNKS) -> VectorCache:
    """One split (`train` or `test`) of the cache of `chunks`, as vectormesh reads it."""
    if chunks not in CACHES:
        raise KeyError(
            f"no cache for the chunk setting {chunks!r}; CACHES has {list(CACHES)}"
        )
    repo, revision = CACHES[chunks]
    return VectorCache.from_hub(repo, split=split, revision=revision)


@cache
def load(split: str, chunks: str = CHUNKS) -> Documents:
    """Every document of one split (`train` or `test`) of the cache of `chunks`."""
    data = open_cache(split, chunks).dataset.with_format("numpy")
    vectors = [torch.from_numpy(np.asarray(e, dtype=np.float32)) for e in data["embed"]]
    return Documents(vectors, torch.from_numpy(np.asarray(data["label"])).long())


PERIODS = (
    "train",
    "validation",
    "test",
)  # lex_glue's splits, in the order of their years


@cache
def period(name: str, chunks: str = CHUNKS) -> Documents:
    """The opinions of lex_glue's split `name`. The cache's train split holds lex_glue's
    train and validation; its column `source_split` tells them apart."""
    if name not in PERIODS:
        raise KeyError(f"period {name!r}: the periods are {PERIODS}")
    if name == "test":
        return load("test", chunks)
    source = np.asarray(open_cache("train", chunks).dataset["source_split"])
    return load("train", chunks).take(np.flatnonzero(source == name))


def carve(docs: Documents) -> tuple[Documents, Documents, Documents]:
    """Train, validation and test of the same documents: `HELD_SHARE` of every class to
    validation (it chooses: early stopping and a search), as much again to test (nothing
    trains or chooses on it), at least one document each, drawn once with `SEED`."""
    labels = docs.labels.numpy()
    rng = np.random.default_rng(SEED)
    part = np.zeros(len(docs), dtype=int)  # 0 train, 1 validation, 2 test
    for c in range(len(CLASSES)):
        rows = rng.permutation(np.flatnonzero(labels == c))
        k = max(1, round(HELD_SHARE * len(rows)))
        part[rows[:k]], part[rows[k : 2 * k]] = 1, 2
    train, valid, test = (docs.take(np.flatnonzero(part == p)) for p in range(3))
    return train, valid, test


Padder = Callable[[list[Tensor]], Padded]
DYNAMIC: Padder = DynamicPadding()  # pads every batch to its longest document


def batches(
    docs: Documents, padder: Padder, size: int = BATCH, order: Tensor | None = None
) -> list[tuple[Padded, Tensor]]:
    """`docs` as padded batches of `size` documents, in `order` (every document once,
    in its own order when `order` is None)."""
    order = torch.arange(len(docs)) if order is None else order
    return [
        (padder([docs.chunks[i] for i in idx]), docs.labels[idx])
        for idx in order.split(size)
    ]


def head(
    aggregation: str,
    width: int = WIDTH,
    seed: int = SEED,
    aggregators: dict[str, Stages] = AGGREGATORS,
) -> Serial:
    """Project every chunk `DIM -> width`, aggregate the chunks, score 13 classes:
    `(B, C, DIM) -> (B, C, width) -> (B, width) -> (B, 13)`. The aggregation is a name
    in `aggregators`. The weights start from `seed`, so a head is the same every time it
    is built."""
    if aggregation not in aggregators:
        raise KeyError(
            f"aggregation {aggregation!r}: the heads are {list(aggregators)}"
        )
    torch.manual_seed(seed)
    project = Projection(DIM, width)
    aggregate = aggregators[aggregation](width)
    return Serial([project, *aggregate, Projection(width, len(CLASSES))])


@dataclass
class Scores:
    accuracy: float
    macro_f1: float
    f1: dict[str, float]


def score(model: nn.Module, docs: Documents, padder: Padder = DYNAMIC) -> Scores:
    """Accuracy, macro F1 and the F1 of every class of `model` on `docs`."""
    model.eval()
    with torch.no_grad():
        guess = torch.cat([model(x).argmax(-1) for x, _ in batches(docs, padder, 256)])
    scores = Confusion.of(docs.labels, guess, CLASSES).scores()
    return Scores(scores.accuracy, float(np.mean(list(scores.f1.values()))), scores.f1)


@dataclass
class Run:
    """A trained head and how it got there: per epoch the mean training loss and the
    validation macro F1, the epoch it kept (counted from 1) and the seconds spent."""

    model: nn.Module
    train_loss: list[float] = field(default_factory=list)
    valid_f1: list[float] = field(default_factory=list)
    kept_epoch: int = 0
    seconds: float = 0.0

    @property
    def best(self) -> float:
        return self.valid_f1[self.kept_epoch - 1]


def train(
    model: nn.Module,
    train_docs: Documents,
    valid_docs: Documents,
    padder: Padder = DYNAMIC,
    epochs: int = EPOCHS,
    patience: int = PATIENCE,
    seed: int = SEED,
) -> Run:
    """Train `model` with AdamW until its validation macro F1 has not improved for
    `patience` epochs, and keep the parameters of its best epoch. `seed` sets the order
    of the batches and the dropout of attention."""
    torch.manual_seed(seed)
    draw = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    run, state, waited = Run(model), {}, 0
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_docs), generator=draw)
        losses = []
        for x, y in batches(train_docs, padder, BATCH, order):
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        run.train_loss.append(float(np.mean(losses)))
        run.valid_f1.append(score(model, valid_docs, padder).macro_f1)
        if run.kept_epoch == 0 or run.valid_f1[-1] > run.best:
            run.kept_epoch, waited = epoch + 1, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    run.seconds = time.perf_counter() - start
    model.load_state_dict(state)
    return run

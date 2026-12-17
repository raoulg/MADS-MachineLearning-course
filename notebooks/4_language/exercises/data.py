"""The data of lesson 4's exercise: the SCOTUS opinions of notebooks 4.3 and 4.5, as two
streams of chunks."""

from functools import cache

import numpy as np
import torch
from long_documents import CLASSES, DIM, Streams, carve, period_streams
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler
from vectormesh.components import DynamicPadding
from vectormesh.types import Padded

from hpo.exercise import Data

# The chunks of the longest opinion of the training years: the bound of the axis
# `max_chunks`, which the trainer and a search space need before any opinion is loaded.
CHUNKS_ALL = 234


@cache
def parts() -> tuple[Streams, Streams]:
    """The training and the validation opinions of the carve of 4.3."""
    train, valid, _ = carve(period_streams("train"))
    return train, valid


@cache
def order() -> list[np.ndarray]:
    """Per issue area its training opinions in the order a share takes them: shuffled
    once, so a share of 0.25 is a subset of a share of 0.5."""
    labels = parts()[0].labels.numpy()
    rng = np.random.default_rng(0)  # the same order every run: a share is nested
    return [rng.permutation(np.flatnonzero(labels == c)) for c in range(len(CLASSES))]


def cut(share: float) -> np.ndarray:
    """The rows of the training opinions a run trains on: `share` of every issue area,
    at least one opinion each."""
    taken = [rows[: max(1, round(share * len(rows)))] for rows in order()]
    return np.sort(np.concatenate(taken))


def standardise(train: Streams, docs: Streams) -> Streams:
    """`docs` with every pattern of its regex stream minus its mean share over the
    opinions of `train`, divided by its standard deviation there. The masked mean of
    the standardised chunks is then the standardised share of an opinion, as in 4.5."""
    shares = torch.stack([m.mean(0) for m in train.streams["regex"]])
    mean, std = shares.mean(0), shares.std(0) + 1e-6
    regex = [(m - mean) / std for m in docs.streams["regex"]]
    return Streams({"embed": docs.streams["embed"], "regex": regex}, docs.labels)


class Opinions(Dataset):
    """Opinions as batches: the item of a list of rows is the two streams of those
    opinions as `Padded` batches, the first `max_chunks` chunks of each, and their
    labels."""

    def __init__(self, docs: Streams, max_chunks: int) -> None:
        self.docs = docs
        self.max_chunks = max_chunks
        self.pad = DynamicPadding()  # every batch to its longest opinion

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, index: list[int]) -> tuple[tuple[Padded, Padded], Tensor]:
        embed, regex = (
            self.pad([stream[row][: self.max_chunks] for row in index])
            for stream in self.docs.streams.values()
        )
        return (embed, regex), self.docs.labels[index]

    def chunks_read(self) -> float:
        """The chunks a run reads of an opinion, on average."""
        lengths = [len(chunks) for chunks in self.docs.streams["embed"]]
        return float(np.mean([min(n, self.max_chunks) for n in lengths]))


def loader(docs: Opinions, batch_size: int, steps: int | None = None) -> DataLoader:
    """Batches of `batch_size` opinions: `steps` batches drawn in random order (passing
    over the opinions as often as that takes), or every opinion once, in order."""
    if steps is None:
        batches = BatchSampler(range(len(docs)), batch_size, drop_last=False)
    else:
        draw = RandomSampler(range(len(docs)), num_samples=steps * batch_size)
        batches = BatchSampler(draw, batch_size, drop_last=False)
    return DataLoader(docs, sampler=batches, batch_size=None, collate_fn=lambda b: b)


def example(chunks: int, n_patterns: int) -> tuple[Padded, Padded]:
    """Two opinions of `chunks` chunks each, as a batch: what the FLOPs and the latency
    of a model are measured on."""
    full = torch.ones(2, chunks, dtype=torch.bool)
    return (
        Padded(torch.zeros(2, chunks, DIM), full),
        Padded(torch.zeros(2, chunks, n_patterns), full),
    )


def opinions(share: float, max_chunks: int, batch_size: int) -> Data:
    """What a run trains and is scored on: `share` of the training opinions and every
    validation opinion, the first `max_chunks` chunks of each. An epoch is as many
    optimizer steps as one pass over all training opinions takes, whatever the share."""
    all_train, valid = parts()
    train = all_train.take(cut(share))
    train_docs = Opinions(standardise(train, train), max_chunks)
    valid_docs = Opinions(standardise(train, valid), max_chunks)
    steps = -(-len(all_train.labels) // batch_size)
    read = round(train_docs.chunks_read())
    n_patterns = all_train.streams["regex"][0].shape[-1]  # the legal patterns
    return Data(
        train=loader(train_docs, batch_size, steps),
        test=loader(valid_docs, batch_size),
        classes=CLASSES,
        example=example(max(1, read), n_patterns),
        dims={
            "dim": DIM,
            "n_patterns": n_patterns,
            "max_chunks": max_chunks,
            "chunks_read": read,
            "n_train": len(train),
            "steps_per_epoch": steps,
        },
    )

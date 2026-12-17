"""The data of lesson 2's exercise: single heartbeats of MIT-BIH, split by patient, as
the train split and the validation split."""

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
from vectormesh import VectorCache

from hpo.exercise import Data

# the names of the labels 0, 1 and 2, which the published dataset holds as numbers
CLASSES = ["N", "S", "V"]


@dataclass(frozen=True)
class Split:
    """One split as tensors: beats `(n, 187, 1)`, labels `(n,)`."""

    beats: Tensor
    labels: Tensor

    def counts(self) -> np.ndarray:
        return np.bincount(self.labels.numpy(), minlength=len(CLASSES))

    def loader(self, shuffle: bool, batch_size: int) -> DataLoader:
        return DataLoader(
            TensorDataset(self.beats, self.labels),
            batch_size=batch_size,
            shuffle=shuffle,
        )


@cache
def splits(max_rows: int | None) -> tuple[Split, Split]:
    """The train split and the validation split, both from the hub's split "train":
    train without six patients, and those six patients. The hub's split "test" is left
    for the class problem. `max_rows` keeps that many train beats, drawn with a fixed
    seed."""
    source = VectorCache.from_hub(
        "pttrn-io/heartbeats-mitbih-raw",
        split="train",
        revision="b03962404ac3081ec1e3679171ea3a108d5e3601",
    )
    columns = source.dataset.with_format("numpy")[:]
    beats, labels, records = columns["beat"], columns["label"], columns["record"]
    # six patients of train with N, S and V among their beats
    in_valid = np.isin(records, [118, 124, 201, 207, 215, 223])
    train_rows = np.flatnonzero(~in_valid)
    if max_rows is not None and max_rows < len(train_rows):
        train_rows = np.sort(
            np.random.default_rng(0).choice(train_rows, max_rows, False)
        )

    def split(rows: np.ndarray) -> Split:
        return Split(
            torch.from_numpy(beats[rows]), torch.from_numpy(labels[rows]).long()
        )

    return split(train_rows), split(np.flatnonzero(in_valid))


def heartbeats(n_train: int | None, batch_size: int) -> Data:
    """What a run trains and is scored on: `n_train` train beats (all of them for None)
    and every beat of the six validation patients, in batches of `batch_size`."""
    train, valid = splits(n_train)
    _, steps, channels = train.beats.shape  # (n, 187, 1)
    return Data(
        train=train.loader(shuffle=True, batch_size=batch_size),
        test=valid.loader(shuffle=False, batch_size=batch_size),
        classes=CLASSES,
        example=torch.zeros(2, steps, channels),
        dims={"steps": steps, "channels": channels},
    )

"""The data of lesson 1's exercise: the published caches of image vectors, by dataset and
encoder."""

from functools import cache

import torch
from torch.utils.data import DataLoader
from vectormesh import VectorCache
from vectormesh.data import Collate, OneHot

from hpo.exercise import Data

# Every published cache, by dataset and encoder.
CACHES = {
    "dtd": {
        enc: f"pttrn-io/dtd-{enc}"
        for enc in [
            "dinov2-small",
            "dinov2-base",
            "dinov2-large",
            "resnet-18",
            "mobilenet_v2_1.0_224",
        ]
    },
    "eurosat": {
        enc: f"pttrn-io/eurosat-{enc}"
        for enc in ["dinov2-small", "resnet-18", "mobilenet_v2_1.0_224"]
    },
    "oxford-flowers": {
        enc: f"pttrn-io/oxford-flowers-{enc}"
        for enc in ["dinov2-small", "resnet-18", "mobilenet_v2_1.0_224"]
    },
    "fashion-mnist": {
        enc: f"pttrn-io/fashion-mnist-{enc}"
        for enc in ["dinov2-small", "mobilenet_v2_1.0_224"]
    },
}


def load(dataset: str, encoder: str, split: str) -> VectorCache:
    """One split of the cache of `dataset` under `encoder`, from the hub."""
    if encoder not in CACHES.get(dataset, {}):
        raise KeyError(
            f"no published cache for {dataset!r} with {encoder!r}; "
            f"CACHES has { ({d: list(e) for d, e in CACHES.items()}) }"
        )
    return VectorCache.from_hub(CACHES[dataset][encoder], split=split, revision=None)


@cache
def classes_of(dataset: str, encoder: str) -> list[str]:
    """The names of the classes of a cache, in the order of their labels."""
    return list(load(dataset, encoder, "train").dataset.features["label"].names)


@cache
def shape_of(dataset: str, encoder: str) -> tuple[int, int]:
    """(vector width, number of classes) of a cache."""
    train = load(dataset, encoder, "train")
    return train.dim, train.num_classes


def loaders(
    dataset: str, encoder: str, n_train: int | None, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """The train and test loaders of a cache. `n_train` takes a shuffled subset of the
    training vectors: the DTD cache is stored grouped by label, so its first rows are a
    few classes, not a smaller sample of all of them."""
    out = []
    for split in ("train", "test"):
        vectors = load(dataset, encoder, split)
        rows = vectors.dataset
        if n_train is not None and split == "train":
            # seed 0: the same subset for every run of one size
            rows = rows.shuffle(seed=0).select(range(n_train))
        onehot = OneHot(
            num_classes=vectors.num_classes, label_col="label", target_col="onehot"
        )
        collate = Collate(
            embedding_col="embed", target_col="onehot", padder=torch.stack
        )
        out.append(
            DataLoader(
                rows.map(onehot),
                batch_size=batch_size,
                shuffle=(split == "train"),
                collate_fn=collate,
            )
        )
    train, test = out
    return train, test


def vectors(dataset: str, encoder: str, n_train: int | None, batch_size: int) -> Data:
    """What a run trains and is scored on: the training vectors of `dataset` under
    `encoder` (`n_train` of them, or all), and every test vector."""
    train, test = loaders(dataset, encoder, n_train, batch_size)
    dim, _ = shape_of(dataset, encoder)
    return Data(
        train=train,
        test=test,
        classes=classes_of(dataset, encoder),
        example=torch.zeros(2, dim),
        dims={"embed_dim": dim},
    )

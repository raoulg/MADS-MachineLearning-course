"""The data of lesson 3's exercise: the seven-domain image mix, every image as two DINOv2
vectors, cut into the train rows of a run and the validation rows it is scored on."""

from dataclasses import dataclass
from functools import cache

import datasets
import numpy as np
import torch
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset
from vectormesh import VectorCache

from hpo.exercise import Data

# a notebook prints what a run found, not the progress of every download
datasets.disable_progress_bars()
hub_quiet()

CACHES = {
    "dinov2-small": ("pttrn-io/mix7-dinov2-small", "31320bc67d31dd9c8d12e91a0a0c85cdac337278"),
    "dinov2-base": ("pttrn-io/mix7-dinov2-base", "2a0c3239f2e9fc6b2ea0027ecc3d54c595d740db"),
}  # fmt: skip
# every vector folded row by row into a grid: 384 = 16 x 24, 768 = 24 x 32
GRIDS = {384: (16, 24), 768: (24, 32)}
DOMAINS = [
    "dtd",
    "eurosat",
    "oxford-flowers",
    "food101",
    "gtsrb",
    "galaxy10-decals",
    "bloodmnist",
]
# the cap that keeps every train row: the train rows of the largest class of the mix
PER_CLASS_ALL = 2397


@dataclass(frozen=True)
class Rows:
    """One split of the mix as arrays: `embed` `(n, 2, dim)` (CLS, patch mean), the
    label and the domain of every row."""

    embed: np.ndarray
    label: np.ndarray
    domain: np.ndarray


@cache
def load(encoder: str, split: str = "train") -> Rows:
    """Every row of one split of the mix, in the cache's order (domain by domain)."""
    if encoder not in CACHES:
        raise KeyError(
            f"no mix cache for the encoder {encoder!r}; CACHES has {list(CACHES)}"
        )
    repo, revision = CACHES[encoder]
    columns = VectorCache.from_hub(repo, split=split, revision=revision).dataset
    columns = columns.with_format("numpy")[:]
    return Rows(
        embed=np.asarray(columns["embed"], dtype=np.float32),
        label=np.asarray(columns["label"]),
        domain=np.asarray(columns["domain"]),
    )


@cache
def classes() -> list[str]:
    """The 321 class names, `<domain>/<class>`, in the order of their labels."""
    repo, revision = CACHES["dinov2-small"]
    vectors = VectorCache.from_hub(repo, split="train", revision=revision)
    return list(vectors.dataset.features["label"].names)


@cache
def order(encoder: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """The validation rows, and per class its train rows in the order a cap takes them:
    shuffled once with a fixed seed, so a cap of 80 keeps the first 80 of every class
    and is a subset of a cap of 250. Both encoders hold the same images in the same
    order, so they cut the same rows."""
    label = load(encoder).label
    rng = np.random.default_rng(0)
    valid, train = [], []
    for c in range(label.max() + 1):
        rows = rng.permutation(np.flatnonzero(label == c))
        n_valid = max(1, round(0.1 * len(rows)))  # a tenth of every class
        valid.append(rows[:n_valid])
        train.append(rows[n_valid:])
    return np.sort(np.concatenate(valid)), train


def check_cap(per_class: object) -> int:
    """`per_class` as it stands, or a `ValueError` that says what a cap is."""
    whole = isinstance(per_class, int | np.integer) and not isinstance(per_class, bool)
    if not whole or not 1 <= int(per_class) <= PER_CLASS_ALL:
        raise ValueError(
            "per_class is the most train rows of every class, a whole number from 1 "
            f"to {PER_CLASS_ALL} (every row), not {per_class!r}"
        )
    return int(per_class)


def cut(
    encoder: str, per_class: int = PER_CLASS_ALL, drop_domain: str = "none"
) -> tuple[np.ndarray, np.ndarray]:
    """The train rows of a run and the validation rows it is scored on: at most
    `per_class` rows of every class, without the domain `drop_domain`."""
    per_class = check_cap(per_class)
    if drop_domain != "none" and drop_domain not in DOMAINS:
        raise KeyError(
            f"drop_domain {drop_domain!r} is no domain of the mix: {DOMAINS}"
        )
    valid, by_class = order(encoder)
    largest = max(len(rows) for rows in by_class)
    if largest > PER_CLASS_ALL:
        raise ValueError(
            f"the largest class of {encoder!r} has {largest} train rows, more than "
            f"PER_CLASS_ALL ({PER_CLASS_ALL}), which is to keep every row"
        )
    train = np.sort(np.concatenate([rows[:per_class] for rows in by_class]))
    if drop_domain != "none":
        domain = load(encoder).domain
        dropped = DOMAINS.index(drop_domain)
        train, valid = train[domain[train] != dropped], valid[domain[valid] != dropped]
    return train, valid


def fold(embed: Tensor) -> Tensor:
    """`(n, 2, dim)` to `(n, 2, height, breadth)`: every vector folded row by row into
    the grid of `GRIDS`, as lesson 2 folded a beat."""
    return embed.reshape(len(embed), 2, *GRIDS[embed.shape[-1]])


def tensors(
    encoder: str,
    per_class: int = PER_CLASS_ALL,
    drop_domain: str = "none",
    form: str = "flat",
) -> tuple[TensorDataset, TensorDataset]:
    """The train and validation rows of a run as tensors, every number standardised with
    the mean and the spread of the train rows."""
    if form not in ("flat", "grid"):
        raise KeyError(f"form {form!r}: the loader gives 'flat' or 'grid'")
    train, valid = cut(encoder, per_class, drop_domain)
    rows = load(encoder)
    mean = rows.embed[train].mean(0)
    std = rows.embed[train].std(0) + 1e-6

    def split(at: np.ndarray) -> TensorDataset:
        embed = torch.from_numpy((rows.embed[at] - mean) / std)
        embed = fold(embed) if form == "grid" else embed
        return TensorDataset(embed, torch.from_numpy(rows.label[at]).long())

    return split(train), split(valid)


def loader(
    rows: TensorDataset, batch_size: int, steps: int | None = None
) -> DataLoader:
    """Batches of `batch_size` rows: `steps` batches drawn in random order (passing over the
    rows as often as that takes), or every row once, in order. A batch is cut from the
    tensors in one index, not row by row."""
    if steps is None:
        batches = BatchSampler(range(len(rows)), batch_size, drop_last=False)
    else:
        draw = RandomSampler(rows, num_samples=steps * batch_size)
        batches = BatchSampler(draw, batch_size, drop_last=False)
    return DataLoader(rows, sampler=batches, batch_size=None)


def images(
    encoder: str, per_class: int, drop_domain: str, form: str, batch_size: int
) -> Data:
    """What a run trains and is scored on: at most `per_class` train rows of every
    class and every validation row, without `drop_domain`, as `form`. An epoch is one
    pass over every train row of the mix in optimizer steps, whatever the cap."""
    train, valid = tensors(encoder, per_class, drop_domain, form)
    dim = int(load(encoder).embed.shape[-1])
    n_rows = sum(len(rows) for rows in order(encoder)[1])
    steps = -(-n_rows // batch_size)
    height, breadth = GRIDS[dim]
    return Data(
        train=loader(train, batch_size, steps),
        test=loader(valid, batch_size),
        classes=classes(),
        example=torch.zeros(2, *train.tensors[0].shape[1:]),
        dims={
            "dim": dim,
            "height": height,
            "breadth": breadth,
            "per_class": check_cap(per_class),
            "n_train": len(train),
            "steps_per_epoch": steps,
        },
    )

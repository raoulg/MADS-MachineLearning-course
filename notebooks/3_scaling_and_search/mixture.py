"""The tools of `02_mixture_of_experts`: load the seven-domain mix, train a head on it, and
time a head per image.

A head is trained with AdamW (learning rate 1e-3, weight decay 0.05), label smoothing 0.1,
batch 128, on inputs standardised with the mean and std of the train rows. Every seed cuts
its own validation split, 10% of the train rows of every class. The parameters of the epoch
with the best validation accuracy are kept, and the test split is scored once, with those.
"""

import logging
import sys
import time
from collections.abc import Callable

import datasets
import huggingface_hub.utils
import jaxtyping
import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from loguru import logger
from torch import Tensor, nn

# Quiet output: no download bars, no cache-loaded lines, no note about macOS redirects.
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(
    logging.ERROR
)
from vectormesh import VectorCache

datasets.disable_progress_bars()
huggingface_hub.utils.disable_progress_bars()
logger.remove()
logger.add(sys.stderr, level="WARNING")

MIX = ("pttrn-io/mix7-dinov2-small", "31320bc67d31dd9c8d12e91a0a0c85cdac337278")
DOMAINS = [
    "dtd",
    "eurosat",
    "oxford-flowers",
    "food101",
    "gtsrb",
    "galaxy10-decals",
    "bloodmnist",
]  # the order of the cache's `domain` labels
BATCH, LR, WEIGHT_DECAY, SMOOTHING = 128, 1e-3, 0.05, 0.1


def load_mix(
    split: str,
) -> tuple[Float[Tensor, "rows dim"], Int[Tensor, " rows"], np.ndarray]:
    """The CLS vector, the label and the domain of every row of one split of the mix.

    The labels run over the 321 classes of the whole mix, so no two domains share a class
    number. The cache also holds the mean of the patch tokens; the head reads the CLS
    token, the vector lesson 1's `ImageVectorizer` gives.
    """
    repo, revision = MIX
    rows = VectorCache.from_hub(repo, split=split, revision=revision).dataset
    rows = rows.with_format("numpy")[:]
    return (
        torch.from_numpy(np.asarray(rows["embed"][:, 0], dtype=np.float32)),
        torch.from_numpy(np.asarray(rows["label"])).long(),
        np.asarray(rows["domain"]),
    )


def split_valid(
    y: Int[Tensor, " rows"], seed: int, share: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of train and validation rows: `share` of every class goes to validation."""
    g = np.random.default_rng(seed)
    train, valid = [], []
    for c in np.unique(y.numpy()):
        rows = np.flatnonzero(y.numpy() == c)
        g.shuffle(rows)
        n = max(1, round(share * len(rows)))
        valid += rows[:n].tolist()
        train += rows[n:].tolist()
    return np.array(train), np.array(valid)


def train(
    make: Callable[[], nn.Module],
    train_rows: tuple[Float[Tensor, "rows dim"], Int[Tensor, " rows"], np.ndarray],
    X_test: Float[Tensor, "test dim"],
    seed: int,
    epochs: int,
) -> tuple[nn.Module, Float[Tensor, "test dim"], Int[Tensor, " test"], list[float]]:
    """Train make() on the train rows of `load_mix` and predict the test vectors once.

    Returns the trained model (in eval mode, on standardised inputs), the standardised test
    vectors, the test predictions and the validation accuracy after every epoch.
    """
    X_all, y_all = train_rows[0], train_rows[1]
    tr, va = split_valid(y_all, seed)
    mean, std = X_all[tr].mean(0), X_all[tr].std(0) + 1e-6
    X, y = (X_all[tr] - mean) / std, y_all[tr]
    X_valid, y_valid = (X_all[va] - mean) / std, y_all[va]
    X_test = (X_test - mean) / std

    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    valid_curve: list[float] = []
    best, kept = -1.0, {}
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            idx = perm[i : i + BATCH]
            loss = F.cross_entropy(model(X[idx]), y[idx], label_smoothing=SMOOTHING)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(X_valid).argmax(1) == y_valid).float().mean())
        valid_curve.append(acc)
        if acc > best:
            best, kept = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(kept)
    model.eval()
    with torch.no_grad():
        pred = model(X_test).argmax(1)
    return model, X_test, pred, valid_curve


def time_per_image(model: nn.Module, batch: int, dim: int, calls: int) -> float:
    """Median microseconds per image of one forward pass over `batch` images, one thread.

    Ten untimed passes warm up first; then `calls` passes are timed. vectormesh checks the
    shapes of the tensors on every call while you develop; a deployed model runs without that
    check, so the timing turns it off and restores it afterwards.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    checking = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    x = torch.randn(batch, dim)
    model.eval()
    times = []
    with torch.inference_mode():
        for _ in range(10):
            model(x)
        for _ in range(calls):
            start = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - start)
    torch.set_num_threads(threads)
    jaxtyping.config.update("jaxtyping_disable", checking)
    return float(np.median(times)) * 1e6 / batch

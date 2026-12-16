"""The head of notebook 7.2 and how it trains.

It reads a document as a matrix `(chunks, 1024)` from the SCOTUS cache, and is a chain
of blocks: `GaussianNoise -> Projection -> [TransformerBlock] -> aggregator -> Dropout
-> NeuralNet`, with `k` outputs. `CONFIG` holds the choices it is built with.
"""

from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import numpy as np
import torch
from datasets import Dataset
from jaxtyping import Int
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from vectormesh.components import (
    AttentionAggregator,
    FixedPadding,
    GaussianNoise,
    MaskedMeanAggregator,
    MeanAggregator,
    NeuralNet,
    Projection,
    RNNAggregator,
    Serial,
    TransformerBlock,
)
from vectormesh.components.metrics import Accuracy
from vectormesh.data import Collate
from vectormesh.training import Trainer, TrainerSettings


class HeadConfig(TypedDict):
    """The choices a head is built with: which aggregator, how many chunks of a
    document it reads, its width and depth, class-balanced sampling, and the strength
    of the input noise and the dropout."""

    aggregator: str
    max_chunks: int
    hidden_dim: int
    n_transformer_blocks: int
    num_heads: int
    balanced: bool
    sigma: float
    dropout: float


CONFIG: HeadConfig = {
    "aggregator": "attention",
    "max_chunks": 8,
    "hidden_dim": 64,
    "n_transformer_blocks": 0,
    "num_heads": 1,
    "balanced": True,
    "sigma": 0.05,
    "dropout": 0.2,
}

LOGDIR = Path(__file__).resolve().parents[2] / "artefacts" / "lesson7"


def mean(hidden_dim: int) -> nn.Module:
    return MeanAggregator()


def masked_mean(hidden_dim: int) -> nn.Module:
    return MaskedMeanAggregator()


def attention(hidden_dim: int) -> nn.Module:
    return AttentionAggregator(hidden_size=hidden_dim)


def rnn(hidden_dim: int) -> nn.Module:
    return RNNAggregator(hidden_size=hidden_dim)


AGGREGATORS = {
    "mean": mean,
    "masked_mean": masked_mean,
    "attention": attention,
    "rnn": rnn,
}


def build_pipeline(config: HeadConfig, embedding_dim: int, n_classes: int) -> Serial:
    """The head as a chain of blocks: it takes a batch `(documents, chunks,
    embedding_dim)` and gives `(documents, n_classes)` logits."""
    blocks: list[nn.Module] = [
        GaussianNoise(sigma=config["sigma"], relative=True),
        Projection(hidden_size=embedding_dim, out_size=config["hidden_dim"]),
    ]
    for _ in range(config["n_transformer_blocks"]):
        blocks.append(
            TransformerBlock(
                hidden_size=config["hidden_dim"],
                num_heads=config["num_heads"],
                dropout=0.1,
            )
        )
    blocks.append(AGGREGATORS[config["aggregator"]](config["hidden_dim"]))
    blocks.append(nn.Dropout(config["dropout"]))
    blocks.append(NeuralNet(hidden_size=config["hidden_dim"], out_size=n_classes))
    return Serial(blocks)


def make_loader(
    documents: Dataset,
    max_chunks: int,
    balanced: bool = False,
    shuffle: bool = True,
    batch_size: int = 32,
    label_col: str = "label",
) -> DataLoader:
    """Batches of documents, each padded or cut to `max_chunks` chunks: a batch is the
    chunk vectors `(documents, max_chunks, embedding_dim)` and the one-hot labels
    `(documents, classes)`.

    With `balanced`, every class of `label_col` is drawn equally often."""
    collate = Collate(
        embedding_col="embed",
        target_col="onehot",
        padder=FixedPadding(max_chunks=max_chunks),
    )
    if balanced:
        labels = np.asarray(
            [int(label) for label in documents[label_col]], dtype=np.int64
        )
        class_counts = np.bincount(labels, minlength=int(labels.max()) + 1)
        sample_weights = 1.0 / np.maximum(class_counts[labels], 1)
        sampler = WeightedRandomSampler(
            sample_weights.tolist(), len(labels), replacement=True
        )
        return DataLoader(
            documents,  # ty: ignore[invalid-argument-type]  (indexable, all DataLoader needs)
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate,
            num_workers=0,
        )
    return DataLoader(
        documents,  # ty: ignore[invalid-argument-type]  (indexable, all DataLoader needs)
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=0,
    )


class Predictions(NamedTuple):
    """Per document, in loader order: the class the model picks and the label."""

    predicted: Int[np.ndarray, " documents"]
    labels: Int[np.ndarray, " documents"]


def predict(model: nn.Module, loader: DataLoader, device: str = "cpu") -> Predictions:
    """The class with the highest output and the label, per document."""
    model.eval()
    predicted: list[int] = []
    labels: list[int] = []
    with torch.no_grad():
        for chunk_vectors, onehot_labels in loader:
            predicted += model(chunk_vectors.to(device)).argmax(-1).cpu().tolist()
            labels += onehot_labels.argmax(-1).tolist()
    return Predictions(np.asarray(predicted), np.asarray(labels))


class HeadRun(NamedTuple):
    """A trained head and its predictions on the validation documents."""

    model: Serial
    valid: Predictions


def run(
    config: HeadConfig,
    train_documents: Dataset,
    valid_documents: Dataset,
    epochs: int,
    seed: int,
    embedding_dim: int,
    n_classes: int,
    earlystop_kwargs: dict[str, Any] | None = None,
    logdir: str = "head",
    device: str = "cpu",
    label_col: str = "label",
) -> HeadRun:
    """Train one seed of `config`; return the model and its predictions on
    `valid_documents`."""
    torch.manual_seed(seed)
    train_loader = make_loader(
        train_documents,
        config["max_chunks"],
        balanced=config["balanced"],
        shuffle=True,
        batch_size=32,
        label_col=label_col,
    )
    valid_loader = make_loader(
        valid_documents,
        config["max_chunks"],
        balanced=False,
        shuffle=False,
        batch_size=32,
        label_col=label_col,
    )
    model = build_pipeline(config, embedding_dim, n_classes)
    settings = TrainerSettings(
        epochs=epochs,
        metrics=[Accuracy()],
        logdir=LOGDIR / logdir,
        train_steps=len(train_loader),
        valid_steps=len(valid_loader),
        optimizer_kwargs={
            "lr": 1e-3,
            "weight_decay": 0.0,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "amsgrad": False,
        },
        earlystop_kwargs=earlystop_kwargs,
        scheduler_kwargs=None,
        scheduler_interval="epoch",
    )
    Trainer(
        model=model,
        settings=settings,
        loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
        optimizer=torch.optim.Adam,
        traindataloader=train_loader,
        validdataloader=valid_loader,
        device=device,
        progress=False,
        scheduler=None,
        param_groups=None,
        step=None,
        reporters=(),
    ).loop()
    return HeadRun(model, predict(model, valid_loader, device))

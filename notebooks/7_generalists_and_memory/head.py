"""The head of notebook 7.2 and how it trains.

It reads a document as a matrix `(chunks, 1024)` from the SCOTUS cache, and is a chain
of blocks: `GaussianNoise -> Projection -> [TransformerBlock] -> aggregator -> Dropout
-> NeuralNet`, with `k` outputs. `CONFIG` holds the choices it is built with.
"""

from pathlib import Path

import numpy as np
import torch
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

CONFIG = {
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

AGGREGATORS = {
    "mean": lambda d: MeanAggregator(),
    "masked_mean": lambda d: MaskedMeanAggregator(),
    "attention": lambda d: AttentionAggregator(hidden_size=d),
    "rnn": lambda d: RNNAggregator(hidden_size=d),
}


def build_pipeline(config: dict, d_in: int, k: int) -> Serial:
    parts = [
        GaussianNoise(sigma=config["sigma"], relative=True),
        Projection(hidden_size=d_in, out_size=config["hidden_dim"]),
    ]
    for _ in range(config["n_transformer_blocks"]):
        parts.append(
            TransformerBlock(
                hidden_size=config["hidden_dim"], num_heads=config["num_heads"]
            )
        )
    parts.append(AGGREGATORS[config["aggregator"]](config["hidden_dim"]))
    parts.append(torch.nn.Dropout(config["dropout"]))
    parts.append(NeuralNet(hidden_size=config["hidden_dim"], out_size=k))
    return Serial(parts)


def make_loader(
    ds,
    max_chunks: int,
    balanced: bool = False,
    shuffle: bool = True,
    batch_size: int = 32,
    label_col: str = "label",
) -> DataLoader:
    """Batches of documents, each padded or cut to `max_chunks` chunks.

    With `balanced`, every class of `label_col` is drawn equally often."""
    collate = Collate(
        embedding_col="embed",
        target_col="onehot",
        padder=FixedPadding(max_chunks=max_chunks),
    )
    if balanced:
        labels = np.asarray([int(v) for v in ds[label_col]], dtype=np.int64)
        freq = np.bincount(labels, minlength=int(labels.max()) + 1)
        weights = 1.0 / np.maximum(freq[labels], 1)
        sampler = WeightedRandomSampler(weights.tolist(), len(labels), replacement=True)
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate,
            num_workers=0,
        )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0
    )


def predict(model, loader, device: str = "cpu"):
    """Argmax predictions and gold labels, in loader order."""
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for X, y in loader:
            preds += model(X.to(device)).argmax(-1).cpu().tolist()
            gold += y.argmax(-1).tolist()
    return np.asarray(preds), np.asarray(gold)


def run(
    config: dict,
    train_ds,
    valid_ds,
    epochs: int,
    seed: int,
    d_in: int,
    k: int,
    earlystop_kwargs: dict | None = None,
    logdir: str = "head",
    device: str = "cpu",
    label_col: str = "label",
):
    """Train one seed of `config` and return the model plus its predictions on `valid_ds`."""
    torch.manual_seed(seed)
    tr = make_loader(
        train_ds, config["max_chunks"], balanced=config["balanced"], label_col=label_col
    )
    va = make_loader(valid_ds, config["max_chunks"], shuffle=False)
    model = build_pipeline(config, d_in, k)
    settings = TrainerSettings(
        epochs=epochs,
        metrics=[Accuracy()],
        logdir=LOGDIR / logdir,
        train_steps=len(tr),
        valid_steps=len(va),
        earlystop_kwargs=earlystop_kwargs,
    )
    Trainer(
        model=model,
        settings=settings,
        loss_fn=torch.nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        traindataloader=tr,
        validdataloader=va,
        device=device,
        progress=False,
    ).loop()
    pred, gold = predict(model, va, device)
    return model, pred, gold

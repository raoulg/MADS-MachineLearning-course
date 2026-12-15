"""Helpers for notebook 6.3: training the linear head, and the texture images behind the DTD cache."""

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from beartype import beartype
from huggingface_hub import HfFileSystem
from jaxtyping import Float, Int, jaxtyped
from PIL import Image
from torch import Tensor, nn

# the source dataset and revision pinned on the dataset card of pttrn-io/dtd-dinov2-small;
# source_idx only points at the right image in this exact version of the source
DTD_SOURCE = "datasets/tanganke/dtd@d2afa97d9f335b1a6b3b09c637aef667f98f966e"


def dtd_images(
    source_rows: list[int], split: str = "test", max_side: int = 256
) -> list[Image.Image]:
    """The images at rows `source_rows` of the source split, shrunk to at most `max_side` px.

    The parquet file is read in row groups of about a hundred images, so only the groups
    that hold a requested row are downloaded (a few MB each, against 180 MB for the split).
    """
    parquet_file = pq.ParquetFile(
        HfFileSystem().open(f"{DTD_SOURCE}/data/{split}-00000-of-00001.parquet")
    )
    group_starts: list[int] = []  # the first row of every row group
    next_start = 0
    for group in range(parquet_file.metadata.num_row_groups):
        group_starts.append(next_start)
        next_start += parquet_file.metadata.row_group(group).num_rows

    images: list[Image.Image] = []
    loaded_groups: dict[int, pa.ChunkedArray] = {}  # row group -> its image column
    for row in source_rows:
        group = max(i for i, start in enumerate(group_starts) if start <= row)
        if group not in loaded_groups:
            loaded_groups[group] = parquet_file.read_row_group(
                group, columns=["image"]
            )["image"]
        image_cell = loaded_groups[group][row - group_starts[group]].as_py()
        image = Image.open(io.BytesIO(image_cell["bytes"])).convert("RGB")
        image.thumbnail((max_side, max_side))
        images.append(image)
    return images


@jaxtyped(typechecker=beartype)
def train_head(
    train_features: Float[Tensor, "train_images dim"],
    train_labels: Int[Tensor, " train_images"],
    validation_features: Float[Tensor, "validation_images dim"],
    validation_labels: Int[Tensor, " validation_images"],
    epochs: int,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[nn.Linear, dict[str, list[float]], int]:
    """Train `Linear(dim, classes)` with cross-entropy and Adam; keep the epoch with the
    lowest validation loss. Returns the head, the loss per epoch and the epoch kept (from 1)."""
    head = nn.Linear(train_features.shape[1], int(train_labels.max()) + 1)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history: dict[str, list[float]] = {"train": [], "validation": []}
    best_loss, best_epoch = float("inf"), 0
    best_state = {name: value.clone() for name, value in head.state_dict().items()}
    for epoch in range(epochs):
        head.train()
        permutation = torch.randperm(len(train_features))
        batch_losses: list[float] = []
        for i in range(0, len(train_features), batch_size):
            batch_rows = permutation[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(head(train_features[batch_rows]), train_labels[batch_rows])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        head.eval()
        with torch.no_grad():
            validation_loss = loss_fn(
                head(validation_features), validation_labels
            ).item()
        history["train"].append(float(np.mean(batch_losses)))
        history["validation"].append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch + 1
            best_state = {
                name: value.clone() for name, value in head.state_dict().items()
            }
    head.load_state_dict(best_state)
    return head, history, best_epoch

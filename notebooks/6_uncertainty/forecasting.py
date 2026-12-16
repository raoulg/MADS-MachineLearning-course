"""The forecasting problem of lesson 6, as 6.1 builds it: the window, the scaled
windows of one part, the seasonal naive forecast, the GRU trunk and a training loop
with early stopping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from australian_electricity import Demand
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from vectormesh.components import Recurrent
from vectormesh.training import Trainer, TrainerSettings
from windowing import window_index

DAY = 48  # half-hours in a day
HISTORY_STEPS = 4 * DAY  # the window of history: four days
HORIZON_STEPS = DAY  # the horizon: one day

# the windows of one part: per window its history and the horizon that follows it
Pair = tuple[Float[Tensor, "windows window"], Float[Tensor, "windows horizon"]]
# a loss on a forecast and its truth, a function or an `nn.Module`
LossFunction = Callable[[Tensor, Tensor], Tensor]


def train_scale(demand: Demand) -> tuple[float, float]:
    """Mean and standard deviation of the train part, MW."""
    train_demand = demand.part("train")
    return float(train_demand.mean()), float(train_demand.std())


@jaxtyped(typechecker=beartype)
def windows(demand: Demand, part: str, stride: int) -> Pair:
    """The windows of one part, scaled with train's mean and std: per window the
    history of `HISTORY_STEPS` steps and the horizon of `HORIZON_STEPS` steps after it.
    Windows start `stride` steps apart; the course takes half a day (`DAY // 2`) in
    train and a day (`DAY`) in the other parts."""
    mean, std = train_scale(demand)
    scaled = (demand.part(part) - mean) / std
    cut: Float[Tensor, "windows steps"] = scaled[
        window_index(len(scaled), HISTORY_STEPS + HORIZON_STEPS, stride)
    ]
    return cut[:, :HISTORY_STEPS], cut[:, HISTORY_STEPS:]


@jaxtyped(typechecker=beartype)
def seasonal_naive(
    history: Float[Tensor, "windows window"],
) -> Float[Tensor, "windows horizon"]:
    """Tomorrow is today: the last day of the history."""
    return history[:, -DAY:]


class GRUTrunk(nn.Module):
    """A GRU over the history; its state after the last step."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.gru = Recurrent(1, hidden, kind="gru", n_layers=1)

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch hidden"]:
        states: Float[Tensor, "batch window hidden"] = self.gru(history.unsqueeze(-1))
        return states[:, -1]  # the state that has seen the whole history


class Forecaster(nn.Module):
    """Seasonal naive plus a learned correction: the history goes through the trunk
    and the head, and its last day passes around them unchanged."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.trunk = GRUTrunk(hidden)
        self.head = nn.Linear(hidden, HORIZON_STEPS)

    def forward(
        self, history: Float[Tensor, "batch window"]
    ) -> Float[Tensor, "batch horizon"]:
        return seasonal_naive(history) + self.head(self.trunk(history))


@dataclass(frozen=True)
class Curves:
    """Mean loss per epoch on train and on validation; `best` is the epoch (from 1)
    whose weights the model holds after `fit`."""

    train: list[float]
    val: list[float]
    best: int


TrainPair = tuple[
    Float[Tensor, "train_windows window"], Float[Tensor, "train_windows horizon"]
]
ValidPair = tuple[
    Float[Tensor, "valid_windows window"], Float[Tensor, "valid_windows horizon"]
]


@jaxtyped(typechecker=beartype)
def fit(
    model: nn.Module,
    loss_fn: LossFunction,
    train: TrainPair,
    valid: ValidPair,
    max_epochs: int,
    patience: int,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> Curves:
    """Train `model` with Adam until the validation loss has not improved for
    `patience` epochs, or for `max_epochs`; the model keeps the weights of its best
    epoch."""
    trainloader = DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True)
    validloader = DataLoader(TensorDataset(*valid), batch_size=1024)
    curves = Curves(train=[], val=[], best=0)

    def record(
        epoch: int, train_loss: float, test_loss: float, metric_dict: dict[str, float]
    ) -> None:
        """vectormesh's `Reporter`: `test_loss` is the loss on the validloader."""
        curves.train.append(train_loss)
        curves.val.append(test_loss)

    settings = TrainerSettings(
        epochs=max_epochs,
        metrics=[],
        logdir=Path("modellogs"),
        train_steps=len(trainloader),
        valid_steps=len(validloader),
        optimizer_kwargs={"lr": lr},
        earlystop_kwargs={"patience": patience, "save": False, "verbose": False},
        scheduler_kwargs=None,
        scheduler_interval="epoch",
    )
    result = Trainer(
        model=model,
        settings=settings,
        loss_fn=loss_fn,
        optimizer=torch.optim.Adam,
        traindataloader=trainloader,
        validdataloader=validloader,
        progress=False,
        reporters=[record],
        scheduler=None,
        param_groups=None,
        step=None,
        device=None,
    ).loop()
    model.eval()
    return Curves(train=curves.train, val=curves.val, best=result.epoch + 1)

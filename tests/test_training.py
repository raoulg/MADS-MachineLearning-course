"""`hpo.measure.Training`, the training of every lesson: its defaults, and the parameter
groups, optimizer settings and scheduler it hands to vectormesh's `Trainer`."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.optimizer import ParamsT
from torch.utils.data import DataLoader, TensorDataset

from hpo.measure import Fit, Training

STEPS = 4  # the batches of one epoch


class Two(nn.Module):
    """A body and a head, to train at two learning rates."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(3, 3)
        self.head = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.body(x)))


def loaders() -> tuple[DataLoader, DataLoader]:
    torch.manual_seed(0)
    x = torch.randn(8 * STEPS, 3)
    rows = TensorDataset(x, (x[:, 0] > 0).long())
    return DataLoader(rows, batch_size=8, shuffle=True), DataLoader(rows, batch_size=8)


@pytest.fixture
def built() -> tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]]:
    """Every optimizer a `Spy` class builds, and the class itself."""
    seen: list[torch.optim.Optimizer] = []

    class Spy(torch.optim.AdamW):
        def __init__(self, params: ParamsT, **kwargs: object) -> None:
            super().__init__(params, **kwargs)  # ty: ignore[invalid-argument-type]  (the stand-in forwards whatever the trainer passes)
            seen.append(self)

    return seen, Spy


def fit(training: Training, model: nn.Module) -> Fit:
    train, test = loaders()
    return training.fit(model, train, test, ["no", "yes"])


def test_by_default_one_group_trains_every_parameter_at_lr_and_no_scheduler_moves_it(
    built: tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]],
    tmp_path: Path,
) -> None:
    seen, spy = built
    model = Two()
    training = Training(lr=1e-2, epochs=2, logdir=tmp_path, optimizer=spy, device="cpu")
    result = fit(training, model)
    (optimizer,) = seen
    (group,) = optimizer.param_groups
    assert {id(p) for p in group["params"]} == {id(p) for p in model.parameters()}
    assert group["lr"] == 1e-2
    assert (
        group["weight_decay"]
        == torch.optim.AdamW([torch.zeros(1)]).defaults["weight_decay"]
    )
    assert len(result.curves.accuracy) == 2


def test_param_groups_optimizer_kwargs_and_a_step_scheduler_reach_the_trainer(
    built: tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]],
    tmp_path: Path,
) -> None:
    seen, spy = built
    model = Two()
    training = Training(
        lr=1e-2,
        epochs=2,
        logdir=tmp_path,
        optimizer=spy,
        device="cpu",
        optimizer_kwargs={"weight_decay": 0.5},
        param_groups=lambda m: [
            {"params": m.head.parameters()},
            {"params": m.body.parameters(), "lr": 1e-4},
        ],
        scheduler=lambda optimizer: LambdaLR(optimizer, lambda step: 1 / (1 + step)),
        scheduler_interval="step",
    )
    fit(training, model)
    (optimizer,) = seen
    head, body = optimizer.param_groups
    assert {id(p) for p in head["params"]} == {id(p) for p in model.head.parameters()}
    assert {id(p) for p in body["params"]} == {id(p) for p in model.body.parameters()}
    assert [g["initial_lr"] for g in (head, body)] == [1e-2, 1e-4]
    assert [g["weight_decay"] for g in (head, body)] == [0.5, 0.5]
    # stepped after each of the 2 x STEPS optimizer steps, not once per epoch
    steps = 2 * STEPS
    assert head["lr"] == pytest.approx(1e-2 / (1 + steps))
    assert body["lr"] == pytest.approx(1e-4 / (1 + steps))


def test_a_scheduler_steps_once_per_epoch_by_default(
    built: tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]],
    tmp_path: Path,
) -> None:
    seen, spy = built
    training = Training(
        lr=1e-2,
        epochs=2,
        logdir=tmp_path,
        optimizer=spy,
        device="cpu",
        scheduler=lambda optimizer: LambdaLR(optimizer, lambda step: 1 / (1 + step)),
    )
    fit(training, Two())
    (optimizer,) = seen
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-2 / 3)

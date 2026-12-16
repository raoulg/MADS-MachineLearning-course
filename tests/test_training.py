"""`hpo.measure.Training`, the training of every lesson: the parameter groups,
optimizer settings, scheduler and early stopping it hands to vectormesh's `Trainer`."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.optimizer import ParamsT
from torch.utils.data import DataLoader, TensorDataset

from hpo.measure import Fit, ScoreMetric, Training, earlystop_params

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


def plain(
    logdir: Path, optimizer: type[torch.optim.Optimizer], **given: object
) -> Training:
    """One optimizer on every parameter at 1e-2 for 2 epochs, no scheduler and no early
    stopping, with `given` in place of any of these."""
    training = Training(
        lr=1e-2,
        epochs=2,
        logdir=logdir,
        optimizer=optimizer,
        optimizer_kwargs={},
        param_groups=None,
        scheduler=None,
        scheduler_interval="epoch",
        metrics=[],
        earlystop_kwargs=None,
        loss_fn=nn.CrossEntropyLoss(),
        device="cpu",
    )
    return training.model_copy(update=given)


def fit(training: Training, model: nn.Module) -> Fit:
    train, test = loaders()
    return training.fit(model, train, test, ["no", "yes"])


def test_without_groups_one_group_trains_every_parameter_at_lr_and_nothing_moves_it(
    built: tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]],
    tmp_path: Path,
) -> None:
    seen, spy = built
    model = Two()
    result = fit(plain(tmp_path, spy), model)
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
    training = plain(
        tmp_path,
        spy,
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


def test_an_epoch_scheduler_steps_once_per_epoch(
    built: tuple[list[torch.optim.Optimizer], type[torch.optim.Optimizer]],
    tmp_path: Path,
) -> None:
    seen, spy = built
    training = plain(
        tmp_path,
        spy,
        scheduler=lambda optimizer: LambdaLR(optimizer, lambda step: 1 / (1 + step)),
    )
    fit(training, Two())
    (optimizer,) = seen
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-2 / 3)


def test_early_stopping_scores_the_fit_on_the_best_epoch_it_restored(
    tmp_path: Path,
) -> None:
    # at lr 10 the loss jumps about; from seed 5 the run stops early, and its best epoch
    # scores another accuracy than its last one
    torch.manual_seed(5)
    model = Two()
    training = plain(
        tmp_path,
        torch.optim.SGD,
        lr=10.0,
        epochs=12,
        earlystop_kwargs={"patience": 2, "save": False, "verbose": False},
    )
    train, test = loaders()
    result = training.fit(model, train, test, ["no", "yes"])
    losses, accuracy = result.curves.test_loss, result.curves.accuracy
    best = losses.index(min(losses))
    assert len(losses) < 12
    assert accuracy[best] != accuracy[-1]
    assert result.scores().accuracy == pytest.approx(accuracy[best])


def test_early_stopping_on_a_score_metric_keeps_the_epoch_of_its_best_value(
    tmp_path: Path,
) -> None:
    # from seed 2 at lr 3 the best accuracy and the lowest loss fall in other epochs
    torch.manual_seed(2)
    model = Two()
    training = plain(
        tmp_path,
        torch.optim.SGD,
        lr=3.0,
        epochs=12,
        metrics=[ScoreMetric("accuracy", ["no", "yes"])],
        earlystop_kwargs={"patience": 2, "monitor": "accuracy", "mode": "max"},
    )
    train, test = loaders()
    result = training.fit(model, train, test, ["no", "yes"])
    accuracy = result.curves.accuracy
    best = accuracy.index(max(accuracy))
    losses = result.curves.test_loss
    assert accuracy[losses.index(min(losses))] != accuracy[best]
    assert result.kept_epoch == best + 1
    assert result.scores().accuracy == pytest.approx(accuracy[best])
    assert result.kept() == {"kept_epoch": best + 1}


def test_a_run_logs_whether_early_stopping_was_on_and_how() -> None:
    assert earlystop_params(None) == {"earlystop": False}
    assert earlystop_params({"patience": 3, "monitor": "accuracy", "mode": "max"}) == {
        "earlystop": True,
        "earlystop_monitor": "accuracy",
        "earlystop_patience": 3,
        "earlystop_delta": 0.0,
    }

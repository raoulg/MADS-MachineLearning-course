"""The design, the schedules, the checks and the trainer of lesson 5's exercise folder,
without the token caches and without the DINOv2 weights."""

import importlib.util
import itertools
import sys
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn
from torch.optim.optimizer import ParamsT
from torch.utils.data import TensorDataset

from hpo.exercise import Data
from hpo.measure import Fit

FOLDER = Path(__file__).resolve().parents[1] / "notebooks/5_unsupervised/exercises"


def load(name: str) -> ModuleType:
    # under a name of its own: other lessons' folders have modules called designs and
    # harness too
    spec = importlib.util.spec_from_file_location(
        f"lesson5_{name}", FOLDER / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def folder_on_path() -> Generator[None]:
    """The exercise folder as `study.py` runs from it, where `import designs` finds its
    own folder; the modules other lessons put under those names are put back after."""
    names = ("designs", "harness")
    kept = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(FOLDER))
    try:
        yield
    finally:
        sys.path.remove(str(FOLDER))
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(kept)


designs = load("designs")
harness = load("harness")
DESIGN, Config, Count = designs.DESIGN, designs.Config, designs.Count

DIM, N_CLASSES, N_BLOCKS = 16, 8, 3


def stand_ins() -> dict:
    """Three small transformer blocks and a LayerNorm in place of DINOv2's."""
    blocks = nn.ModuleList(
        nn.TransformerEncoderLayer(DIM, 2, 32, dropout=0.0, batch_first=True)
        for _ in range(N_BLOCKS)
    )
    return {"blocks": blocks, "norm": nn.LayerNorm(DIM), "n_classes": N_CLASSES}


def tokens(batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, 5, DIM)


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("pool", ["cls", "mean", "both"])
@pytest.mark.parametrize("n_frozen", [0, 1, N_BLOCKS])
@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_batch_by_classes(
    chosen: dict[str, bool], n_frozen: int, pool: str, depth: int
) -> None:
    config = Config(pool=pool, depth=depth, width=8, **chosen)
    model = Count(config, n_frozen=n_frozen, **stand_ins())
    assert model(tokens()).shape == (2, N_CLASSES)
    ran = [step.stage for step in DESIGN.trace(model, tokens())]
    assert ("unfrozen" in ran) == (n_frozen < N_BLOCKS)
    assert ("frozen" in ran) == (n_frozen > 0)
    assert ("hidden" in ran) == (depth > 0)
    assert ("attend" in ran) == (chosen["attend"] and pool != "cls")


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["attend"]


def test_attend_changes_what_the_model_computes() -> None:
    torch.manual_seed(0)
    model = Count(Config(attend=True), n_frozen=0, **stand_ins()).eval()
    x = tokens()
    with_it = model(x)
    object.__setattr__(model, "config", Config())
    assert not torch.allclose(with_it, model(x))


def test_the_frozen_blocks_give_no_gradient_and_the_others_do() -> None:
    model = Count(Config(), n_frozen=1, **stand_ins())
    x = tokens()
    assert not model.frozen(x).requires_grad
    assert model.unfrozen(x).requires_grad


def test_the_blocks_and_the_norm_stay_under_the_encoder() -> None:
    model = Count(Config(depth=1, width=8), n_frozen=1, **stand_ins())
    under = {n for n, _ in model.named_parameters() if n.startswith("encoder.")}
    assert any(n.startswith("encoder.norm.") for n in under)
    assert any(n.startswith("encoder.frozen.") for n in under)
    assert any(n.startswith("encoder.unfrozen.") for n in under)
    assert not any(n.startswith(("head.", "classifier.")) for n in under)


def test_a_hidden_layer_of_no_width_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="width must be at least 1"):
        Count(Config(depth=1, width=0), n_frozen=0, **stand_ins())


def test_the_study_searches_or_fixes_every_option_of_the_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the handed-out study.py holds placeholders, which pass only under the tester
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    with folder_on_path():
        study = load("study")
    study.SPACE.check(
        study.DESIGN.options(), study.DESIGN.choices(), study.HARNESS.trainer
    )
    assert set(study.DESIGN.options()) <= set(study.SPACE.axes)


# the schedules


def optimizer() -> torch.optim.Optimizer:
    return torch.optim.SGD(
        [
            {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.1},
            {"params": [nn.Parameter(torch.zeros(1))], "lr": 0.01},
        ],
        lr=0.1,
    )


def rates(kind: str, total: int, steps: int) -> list[list[float]]:
    """The learning rate of every group after each of `steps` steps of a run of `total`."""
    opt = optimizer()
    scheduler = harness.schedule(opt, kind, total)
    seen = []
    for _ in range(steps):
        opt.step()
        scheduler.step()
        seen.append([g["lr"] for g in opt.param_groups])
    return seen


@pytest.mark.parametrize("kind", harness.CHOICES["schedule"])
def test_a_schedule_is_a_scheduler_that_moves_every_group_by_one_factor(
    kind: str,
) -> None:
    scheduler = harness.schedule(optimizer(), kind, 20)
    assert isinstance(scheduler, torch.optim.lr_scheduler.LRScheduler)
    for first, second in rates(kind, 20, 10):
        assert first / second == pytest.approx(10, rel=1e-4)


def test_constant_keeps_the_learning_rates() -> None:
    assert rates("constant", 20, 20)[-1] == pytest.approx([0.1, 0.01])


def test_warmup_cosine_starts_low_peaks_and_ends_near_zero() -> None:
    seen = rates("warmup-cosine", 60, 60)
    assert seen[0][0] < 0.1
    assert max(r[0] for r in seen) == pytest.approx(0.1, rel=1e-6)
    assert seen[-1][0] == pytest.approx(0, abs=1e-6)
    assert seen[-1][1] == pytest.approx(0, abs=1e-7)


def test_warmup_linear_starts_low_peaks_and_falls_in_a_straight_line_to_zero() -> None:
    seen = rates("warmup-linear", 60, 60)  # 4 steps of warmup, 56 of decay
    assert seen[0][0] < 0.1
    assert max(r[0] for r in seen) == pytest.approx(0.1, rel=1e-6)
    assert seen[-1][0] == pytest.approx(0, abs=1e-6)
    assert seen[-1][1] == pytest.approx(0, abs=1e-7)
    decay = [r[0] for r in seen[3:]]
    drops = [a - b for a, b in itertools.pairwise(decay)]
    assert drops == pytest.approx([0.1 / 56] * len(drops), rel=1e-6)


def test_the_two_decays_differ_in_shape_halfway() -> None:
    # halfway through the decay cosine and the straight line meet at half the rate;
    # a quarter in, cosine is still higher
    cosine, linear = rates("warmup-cosine", 60, 60), rates("warmup-linear", 60, 60)
    assert cosine[3 + 28][0] == pytest.approx(linear[3 + 28][0], rel=1e-6)
    assert cosine[3 + 14][0] > linear[3 + 14][0]


def test_an_unknown_schedule_is_refused_by_name() -> None:
    with pytest.raises(KeyError, match="schedule 'linear'"):
        harness.schedule(optimizer(), "linear", 10)


# the checks


@pytest.mark.parametrize("n_labels", [250, 1000, 4000])
def test_n_labels_inside_its_range_is_taken_as_it_is(n_labels: object) -> None:
    assert harness.check_n_labels(n_labels) == n_labels


@pytest.mark.parametrize("n_labels", [249, 4001, 0, 500.0, "500", None, True])
def test_n_labels_that_is_no_count_in_range_is_refused_by_name(
    n_labels: object,
) -> None:
    with pytest.raises(ValueError, match="n_labels is the number of train rows"):
        harness.check_n_labels(n_labels)


@pytest.mark.parametrize("unfrozen", [0, 1, 2, 3])
def test_unfrozen_inside_its_range_is_taken_as_it_is(unfrozen: object) -> None:
    assert harness.check_unfrozen(unfrozen) == unfrozen


@pytest.mark.parametrize("unfrozen", [-1, 4, 1.0, "2", None, False])
def test_unfrozen_that_is_no_count_in_range_is_refused_by_name(
    unfrozen: object,
) -> None:
    with pytest.raises(ValueError, match="unfrozen is the number of last blocks"):
        harness.check_unfrozen(unfrozen)


@pytest.mark.parametrize("unfrozen, left", [(0, 1), (1, 1), (2, 3), (3, 3)], ids=str)
def test_the_cache_leaves_1_block_for_0_or_1_that_train_and_3_for_more(
    unfrozen: object, left: int
) -> None:
    assert harness.blocks_left(unfrozen) == left


# the trainer


class Tiny(nn.Module):
    """A stand-in model: a block under `encoder` that trains, and a head."""

    def __init__(self, encoder_trains: bool = True) -> None:
        super().__init__()
        self.encoder = nn.ModuleDict({"block": nn.Linear(4, 4)})
        self.encoder.requires_grad_(encoder_trains)
        self.head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.encoder["block"](x)))


def tiny_data() -> Data:
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    rows = TensorDataset(x, y)
    return Data(
        train=harness.loader(rows, steps=3),
        test=harness.loader(rows),
        classes=["a", "b"],
        example=torch.zeros(2, 4),
    )


@pytest.fixture
def groups(monkeypatch: pytest.MonkeyPatch) -> list[list[dict]]:
    """The parameter groups of every AdamW that `fit` builds."""
    built: list[list[dict]] = []

    class Spy(torch.optim.AdamW):
        def __init__(
            self, params: Iterable[dict[str, object]], *args: object, **kwargs: object
        ) -> None:
            params = list(params)
            built.append(params)
            super().__init__(params, *args, **kwargs)  # ty: ignore[invalid-argument-type]  (the stand-in forwards whatever the trainer passes)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    return built


def test_fit_trains_the_blocks_at_lr_blocks_and_the_head_at_lr(
    groups: list[list[dict]],
) -> None:
    model = Tiny()
    config = {"unfrozen": 1, "lr": 1e-2, "lr_blocks": 1e-4, "epochs": 1}
    fit = harness.HARNESS.fit(model, tiny_data(), config)
    (built,) = groups
    by_lr = {g["initial_lr"]: {id(p) for p in g["params"]} for g in built}
    assert set(by_lr) == {1e-2, 1e-4}
    assert by_lr[1e-4] == {id(p) for p in model.encoder.parameters()}
    assert by_lr[1e-2] == {id(p) for p in model.head.parameters()}
    assert isinstance(fit, Fit)
    assert len(fit.curves.train_loss) == len(fit.curves.test_loss) == 1
    assert len(fit.curves.accuracy) == 1
    assert fit.confusion is not None
    assert fit.seconds > 0


def test_fit_with_frozen_blocks_has_one_group_and_leaves_them_alone(
    groups: list[list[dict]],
) -> None:
    model = Tiny(encoder_trains=False)
    block = model.encoder["block"]
    assert isinstance(block, nn.Linear)
    before = block.weight.detach().clone()
    config = {"unfrozen": 0, "lr": 1e-2, "epochs": 1}
    fit = harness.HARNESS.fit(model, tiny_data(), config)
    (built,) = groups
    assert [g["initial_lr"] for g in built] == [1e-2]
    assert torch.equal(block.weight.cpu(), before)
    assert len(fit.curves.accuracy) == 1


def test_fit_reports_every_epoch_to_the_callback() -> None:
    seen = []
    harness.HARNESS.fit(
        Tiny(),
        tiny_data(),
        {"unfrozen": 1, "epochs": 2},
        on_epoch=lambda epoch, fit: seen.append((epoch, len(fit.curves.accuracy))),
    )
    assert seen == [(0, 1), (1, 2)]


def test_fit_refuses_blocks_that_train_when_none_sit_under_the_encoder_by_name() -> (
    None
):
    with pytest.raises(ValueError, match="no parameter under 'encoder.'"):
        harness.HARNESS.fit(
            Tiny(encoder_trains=False), tiny_data(), {"unfrozen": 2, "epochs": 1}
        )


def test_fit_moves_both_groups_after_every_step_down_to_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[torch.optim.Optimizer] = []

    class Spy(torch.optim.AdamW):
        def __init__(self, params: ParamsT, **kwargs: object) -> None:
            super().__init__(params, **kwargs)  # ty: ignore[invalid-argument-type]  (the stand-in forwards whatever the trainer passes)
            built.append(self)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    config = {"unfrozen": 1, "lr": 1e-2, "lr_blocks": 1e-4, "epochs": 1}
    harness.HARNESS.fit(Tiny(), tiny_data(), {**config, "schedule": "warmup-linear"})
    (optimizer,) = built
    # three steps: one of warmup, then two down a straight line to zero
    assert [g["lr"] for g in optimizer.param_groups] == [0.0, 0.0]
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.01, 0.01]


def test_the_loader_gives_float32_tokens_from_float16_rows() -> None:
    rows = TensorDataset(
        torch.zeros(5, 2, 3, dtype=torch.float16), torch.zeros(5).long()
    )
    x, y = next(iter(harness.loader(rows)))
    assert x.dtype == torch.float32
    assert y.dtype == torch.long

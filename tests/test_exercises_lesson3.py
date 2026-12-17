"""The design, the control width, the cut of the data, the front and a whole study of
lesson 3's exercise folder, without the hub."""

import importlib
import importlib.util
import json
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
import optuna
import pytest
import torch
from torch import nn
from vectormesh.components import Conv2D, SparseMoE

from hpo.exercise import Exercise, FunctionDesign, NotebookRuns, Questions
from hpo.measure import Architecture
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Param, Space


class Rows(Protocol):
    embed: np.ndarray
    label: np.ndarray
    domain: np.ndarray


LESSON = Path(__file__).resolve().parents[1] / "notebooks/3_scaling_and_search"


def load(name: str) -> ModuleType:
    # the package under a name of its own: every lesson has a folder called exercises
    package = "lesson3_exercises"
    if package not in sys.modules:
        folder = LESSON / "exercises"
        spec = importlib.util.spec_from_file_location(
            package, folder / "__init__.py", submodule_search_locations=[str(folder)]
        )
        assert spec is not None and spec.loader is not None
        sys.modules[package] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[package])
    return importlib.import_module(f"{package}.{name}")


designs = load("designs")
data = load("data")
harness = load("harness")
helper = load("notebook_helper")
Config, mix = designs.Config, designs.mix
DESIGN = FunctionDesign(mix)
SMALL = {"dim": 384, "height": 16, "breadth": 24, "n_classes": 321}
# the block of the design that every option puts in the model
BLOCK = {
    "kernel": Conv2D,
    "skip": designs.ProjectedSkip,
    "moe": SparseMoE,
}


def images(n: int = 4, grid: bool = False) -> torch.Tensor:
    return torch.randn(n, 2, 16, 24) if grid else torch.randn(n, 2, 384)


@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_batch_by_classes(chosen: dict[str, bool]) -> None:
    model = mix(Config(width=8, n_experts=3, **chosen), **SMALL)
    assert model(images(grid=True)).shape == (4, 321)
    for axis, on in chosen.items():
        assert any(isinstance(m, BLOCK[axis]) for m in model.modules()) == on


@pytest.mark.parametrize("input_", ["cls", "mean", "both"])
def test_the_plain_head_reads_both_forms_of_the_loader_alike(input_: str) -> None:
    model = mix(Config(width=8, input=input_), **SMALL).eval()
    flat = images()
    assert torch.allclose(model(flat), model(data.fold(flat)))


def test_the_kernel_reads_the_grid_and_refuses_the_flat_form_by_name() -> None:
    model = mix(Config(width=8, input="both", kernel=True), **SMALL)
    assert model(images(grid=True)).shape == (4, 321)
    with pytest.raises(ValueError, match="form='grid'"):
        model(images())


def test_the_base_encoder_folds_to_its_own_grid() -> None:
    model = mix(
        Config(width=8, kernel=True), dim=768, height=24, breadth=32, n_classes=5
    )
    assert model(torch.randn(3, 2, 24, 32)).shape == (3, 5)
    assert data.fold(torch.zeros(3, 2, 768)).shape == (3, 2, 24, 32)


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["kernel", "skip", "moe"]


def test_the_handed_out_space_fits_the_design_and_the_trainer() -> None:
    space = load("study").SPACE
    space.check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_the_input_changes_what_the_model_reads() -> None:
    x = images()
    torch.manual_seed(0)
    cls = mix(Config(width=8), **SMALL).eval()
    torch.manual_seed(0)
    mean = mix(Config(width=8, input="mean"), **SMALL).eval()
    # the same weights, read on another row
    assert all(torch.equal(a, b) for a, b in zip(cls.parameters(), mean.parameters()))
    assert not torch.allclose(cls(x), mean(x))


def test_the_skip_changes_what_the_head_computes() -> None:
    torch.manual_seed(0)
    model = mix(Config(width=8, skip=True), **SMALL).eval()
    x = images()
    with_it = model(x)
    # the same weights with the skip switched off: the hidden layers alone
    (block,) = [m for m in model.modules() if isinstance(m, designs.ProjectedSkip)]
    block.forward = lambda features: block.hidden(features)
    assert not torch.allclose(with_it, model(x))


def test_a_head_without_a_hidden_layer_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="depth must be at least 1"):
        Config(depth=0)


@pytest.mark.parametrize("width", [16, 64, 256])
def test_the_control_width_of_a_plain_head_is_its_own_width(width: int) -> None:
    model = mix(Config(width=width), **SMALL)
    flops = Architecture.of(model, torch.zeros(2, 2, 384)).flops_per_image
    assert flops is not None
    assert designs.control_width(flops, 384, 321) == width


def test_the_moe_and_its_control_cost_about_the_same_flops() -> None:
    moe = mix(Config(width=8, moe=True), **SMALL)
    mine = Architecture.of(moe, torch.zeros(2, 2, 384)).flops_per_image
    assert mine == 2 * (384 * 8 + 384 * 8 + 8 * 321)  # router and one head
    width = designs.control_width(mine, 384, 321)
    assert width == 12
    control = mix(Config(width=width), **SMALL)
    its = Architecture.of(control, torch.zeros(2, 2, 384)).flops_per_image
    assert its is not None
    assert abs(mine - its) / mine < 0.05


def test_the_baseline_is_one_linear_layer_on_the_cls_vector() -> None:
    model = harness.linear(384, 321)
    (layer,) = [m for m in model.modules() if isinstance(m, nn.Linear)]
    x = images()
    assert torch.allclose(model(x), layer(x[:, 0]))
    assert torch.allclose(model(data.fold(x)), layer(x[:, 0]))


def test_the_front_keeps_each_run_no_other_run_is_better_than() -> None:
    # d ties c on FLOPs and e ties a on accuracy: both are off; f equals a on both: on
    runs = [("a", 1, 0.5), ("b", 2, 0.4), ("c", 3, 0.7), ("d", 3, 0.6), ("e", 2, 0.5)]
    rows = [
        {"name": n, "flops": f, "accuracy": a} for n, f, a in [*runs, ("f", 1, 0.5)]
    ]
    assert [r["name"] for r in helper.front(rows)] == ["a", "f", "c"]


def test_the_front_reads_the_score_a_study_maximises() -> None:
    rows = [
        {"name": n, "flops": f, "objective": "macro_recall", "macro_recall": m}
        for n, f, m in [("a", 1, 0.5), ("b", 2, 0.4), ("c", 3, 0.7)]
    ]
    assert [r["name"] for r in helper.front(rows)] == ["a", "c"]


def fake_mix(monkeypatch: pytest.MonkeyPatch, sizes: list[int]) -> Rows:
    """A mix of 3 domains and 6 classes of `sizes` rows, as `data.load` gives it."""
    label = np.repeat(np.arange(6), sizes)
    rows = data.Rows(
        embed=np.random.default_rng(0)
        .normal(size=(len(label), 2, 384))
        .astype(np.float32),
        label=label,
        domain=label // 2,
    )
    monkeypatch.setattr(data, "load", lambda encoder, split="train": rows)
    monkeypatch.setattr(data, "classes", lambda: list("abcdef"))
    monkeypatch.setattr(data, "DOMAINS", ["a", "b", "c"])
    data.order.cache_clear()
    return rows


@pytest.fixture
def mix_rows(monkeypatch: pytest.MonkeyPatch) -> Generator[Rows]:
    """Six classes of 40 rows."""
    yield fake_mix(monkeypatch, [40] * 6)
    data.order.cache_clear()


@pytest.fixture
def uneven(monkeypatch: pytest.MonkeyPatch) -> Generator[Rows]:
    """Classes of unequal size: 36, 36, 18, 18, 9 and 9 train rows after validation."""
    yield fake_mix(monkeypatch, [40, 40, 20, 20, 10, 10])
    data.order.cache_clear()


def test_a_cap_is_nested_and_never_in_validation(mix_rows: Rows) -> None:
    small, valid = data.cut("fake", 9)
    large, valid_too = data.cut("fake", 18)
    assert np.array_equal(valid, valid_too)
    assert np.bincount(mix_rows.label[valid]).tolist() == [4] * 6  # 10% of each class
    assert np.bincount(mix_rows.label[small]).tolist() == [9] * 6
    assert set(small) <= set(large)
    assert not set(large) & set(valid)


def test_a_cap_cuts_the_large_classes_and_keeps_the_small_ones_whole(
    uneven: Rows,
) -> None:
    capped, _ = data.cut("fake", 12)
    assert np.bincount(uneven.label[capped]).tolist() == [12, 12, 12, 12, 9, 9]
    every, _ = data.cut("fake")
    assert np.bincount(uneven.label[every]).tolist() == [36, 36, 18, 18, 9, 9]
    assert set(capped) <= set(every)


def test_every_run_logs_its_cap_and_its_train_rows(uneven: Rows) -> None:
    whole = harness.HARNESS.data({})
    capped = harness.HARNESS.data({"per_class": 12})
    assert whole.dims["per_class"] == data.PER_CLASS_ALL
    assert (whole.dims["n_train"], capped.dims["n_train"]) == (126, 66)
    assert whole.dims["steps_per_epoch"] == capped.dims["steps_per_epoch"]
    params = harness.HARNESS.params({"lr": 1e-3}, capped)
    assert (params["per_class"], params["n_train"]) == (12, 66)


@pytest.mark.parametrize("value", [0, data.PER_CLASS_ALL + 1, True])
def test_a_cap_out_of_its_range_is_refused_by_name(value: object) -> None:
    with pytest.raises(ValueError, match="per_class"):
        harness.HARNESS.data({"per_class": value})


def test_a_stored_run_without_its_cap_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [{"name": "w16 s0.1", "experiment": "E2", "share": 0.1}]
    stored = tmp_path / "part1_stored.json"
    stored.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(helper, "STORED", stored)
    with pytest.raises(ValueError, match="without 'per_class'"):
        helper.stored_rows("E2")


def test_a_dropped_domain_is_left_out_of_train_and_validation(mix_rows: Rows) -> None:
    train, valid = data.cut("fake", drop_domain="b")
    assert 1 not in set(mix_rows.domain[train]) | set(mix_rows.domain[valid])
    with pytest.raises(KeyError, match="no domain"):
        data.cut("fake", drop_domain="zz")


def test_the_loader_standardises_on_the_train_rows_and_folds_the_grid(
    mix_rows: Rows,
) -> None:
    train, valid = data.tensors("fake", form="grid")
    assert train.tensors[0].shape[1:] == (2, 16, 24)
    flat = train.tensors[0].flatten(2)
    assert torch.allclose(flat.mean(0), torch.zeros(2, 384), atol=1e-5)
    assert len(valid) == 24


def test_a_study_runs_from_the_notebook_to_the_winner(
    mix_rows: Rows, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    store = Store(tmp_path, testing=True)
    monkeypatch.setattr(harness.HARNESS, "store", store)
    settled: dict[str, Param] = {"dataset": "mix7", "per_class": 20, "width": 8,
                                 "epochs": 1}  # fmt: skip
    space = Space({**settled, "input": Choice(["cls", "mean"]),
                   "kernel": False, "skip": Choice([False, True]),
                   "moe": False})  # fmt: skip

    runs = NotebookRuns(harness.HARNESS, "accuracy", seed=0, store=store)
    monkeypatch.setattr(helper, "RUNS", runs)
    row = helper.run("plain", settled, "control", "E2", DESIGN.model)
    assert (row["n_train"], row["epochs_run"]) == (120, 1)
    assert row["latency_us"] > 0 and row["minutes"] == row["seconds"] / 60
    rows = helper.search(space, 2, DESIGN.model, "E4")
    assert [r["name"] for r in rows] == ["trial 0", "trial 1"]
    assert all(r["latency_us"] > 0 for r in rows)
    assert set(runs.stored()) == {"plain", "trial 0", "trial 1"}
    assert "latency_us" in runs.stored()["trial 0"]

    questions = Questions(
        study="sam-skip", idea=Idea.of("does a skip pay", author="sam"),
        expects="higher", objective="accuracy", minutes=1,
    )  # fmt: skip
    outcome = Exercise(harness.HARNESS, questions, space, mix, store=store).run()
    logged = StudyLog.load(f"{outcome.study}-runs", store)
    assert {t.user_attrs["role"] for t in logged.trials()} == {"baseline", "final"}
    searched = StudyLog.load(outcome.study, store)
    trial = searched.trials(optuna.trial.TrialState.COMPLETE)[0]
    assert {"input", "skip"} <= set(trial.params)
    assert trial.user_attrs["earlystop_monitor"] == "accuracy"
    drawn = helper.rows_of(outcome.study, by="skip")
    assert {r["experiment"] for r in drawn} <= {"skip=False", "skip=True"}
    assert all(r["objective"] == "accuracy" and r["flops"] > 0 for r in drawn)

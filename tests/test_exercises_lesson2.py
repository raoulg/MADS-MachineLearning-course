"""The design, the loss weights and the space check of lesson 2's exercise folder, without
data."""

import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hpo.exercise import Data
from hpo.search import Space

FOLDER = (
    Path(__file__).resolve().parents[1]
    / "notebooks/2_kernels_state_and_gates/exercises"
)


def load(name: str) -> ModuleType:
    # under a name of its own: lesson 1's folder has modules called designs and harness too
    spec = importlib.util.spec_from_file_location(
        f"lesson2_{name}", FOLDER / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


designs = load("designs")
harness = load("harness")
DESIGN, Config, Beats = designs.DESIGN, designs.Config, designs.Beats


def beats(n: int = 4) -> torch.Tensor:
    return torch.randn(n, designs.STEPS, 1)


@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_batch_by_classes(chosen: dict[str, bool]) -> None:
    config = Config(width=8, depth=2, **chosen)
    model = Beats(config, n_classes=3)
    assert model(beats()).shape == (4, 3)
    ran = [step.stage for step in DESIGN.trace(model, beats())]
    for axis, on in chosen.items():
        assert (axis in ran) == on


@pytest.mark.parametrize("downsample", ["pool", "stride"])
@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
@pytest.mark.parametrize("depth", [1, 5])
def test_depth_downsample_and_norm_give_batch_by_classes(
    depth: int, norm: str, downsample: str
) -> None:
    config = Config(width=8, depth=depth, norm=norm, downsample=downsample, skip=True)
    assert Beats(config, n_classes=3)(beats()).shape == (4, 3)


def test_options_names_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["parallel", "fold", "skip", "excite", "state", "gate"]


@pytest.mark.parametrize("axis", DESIGN.options())
def test_an_option_changes_what_the_model_computes(axis: str) -> None:
    torch.manual_seed(0)
    model = Beats(Config(width=8, depth=2, **{axis: True}), n_classes=3).eval()
    x = beats()
    with_it = model(x)
    object.__setattr__(model, "config", Config(width=8, depth=2))
    assert not torch.allclose(with_it, model(x))


def test_a_model_without_a_block_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="depth must be at least 1"):
        Beats(Config(depth=0), n_classes=3)


def test_weights_run_from_plain_to_balanced() -> None:
    counts = np.array([900, 30, 70])
    assert torch.allclose(harness.weights(counts, 0.0), torch.ones(3))
    balanced = harness.weights(counts, 1.0)
    # every class weighs as much in the loss: weight times count is the same for each
    assert np.allclose(balanced.numpy() * counts, balanced[0].item() * counts[0])


def check(space: dict) -> None:
    Space(space).check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_the_handed_out_space_searches_every_option() -> None:
    source = (FOLDER / "study.py").read_text(encoding="utf-8")
    for axis in DESIGN.options():
        assert f'"{axis}":' in source


def test_check_space_refuses_an_unused_axis() -> None:
    space = {axis: False for axis in DESIGN.options()} | {"dataset": "mitbih"}
    check(space)
    with pytest.raises(ValueError, match="'weight_decay', which neither"):
        check({**space, "weight_decay": 1e-4})


def test_the_design_script_runs_to_the_end_and_shows_every_combination(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runpy.run_path(str(FOLDER / "designs.py"), run_name="__main__")
    shown = capsys.readouterr().out
    assert "params)" in shown and "classify" in shown


def test_make_model_builds_what_a_drawn_config_chooses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # study.py imports its folder's designs and harness by their plain names
    monkeypatch.setitem(sys.modules, "designs", designs)
    monkeypatch.setitem(sys.modules, "harness", harness)
    # the handed-out study.py holds placeholders, which pass only under the tester
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    study = load("study")
    loader: Any = DataLoader(TensorDataset(torch.zeros(1, 1), torch.zeros(1)))
    data = Data(
        train=loader,
        test=loader,
        classes=["N", "S", "V"],
        example=beats(2),
    )
    for chosen in DESIGN.combinations():
        drawn = {"width": 8, "depth": 2, "lr": 1e-3, "dataset": "mitbih", **chosen}
        model = study.make_model(drawn, data)
        assert isinstance(model, Beats)
        assert model(beats()).shape == (4, 3)
        assert model.config.state == chosen["state"]

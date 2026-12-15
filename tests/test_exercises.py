"""The design and the space check of lesson 1's exercise folder, without data."""

import importlib.util
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "notebooks/1_representation_and_head/exercises"
    ),
)

from designs import DESIGN, Config, Head  # ty: ignore[import-not-found]  (the exercise folder is put on sys.path above)
from harness import HARNESS  # ty: ignore[import-not-found]
from vectormesh.design import axis_of, option

from hpo.exercise import Data
from hpo.search import Space

LESSON = Path(__file__).resolve().parents[1] / "notebooks/1_representation_and_head"


@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
def test_every_combination_gives_batch_by_classes(
    chosen: dict[str, bool], norm: str
) -> None:
    config = Config(hidden_dim=16, n_hidden_layers=2, norm=norm, dropout=0.1, **chosen)
    model = Head(config, dim=12, n_classes=5)
    assert model(torch.randn(4, 12)).shape == (4, 5)
    ran = [step.stage for step in DESIGN.trace(model, torch.randn(4, 12))]
    for axis, on in chosen.items():
        assert (axis in ran) == on


def test_options_names_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["skip", "gate"]
    assert len(list(DESIGN.combinations())) == 4


def test_option_leaves_the_stage_as_it_is() -> None:
    def stage(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    assert option("width")(stage) is stage
    assert axis_of(stage) == "width"


SPACE = {
    "dataset": "dtd",
    "encoder": "dinov2-small",
    "hidden_dim": 64,
    "skip": False,
    "gate": True,
    "lr": 1e-3,
    "epochs": 1,
}


def check(space: dict) -> None:
    Space(space).check(DESIGN.options(), DESIGN.choices(), HARNESS.trainer)


def test_check_space_takes_a_space_that_searches_every_option() -> None:
    check(SPACE)


def test_check_space_refuses_a_missing_option() -> None:
    space = {k: v for k, v in SPACE.items() if k != "gate"}
    with pytest.raises(ValueError, match="no axis 'gate'"):
        check(space)


def test_check_space_refuses_an_unused_axis() -> None:
    with pytest.raises(ValueError, match="'weight_decay', which neither"):
        check({**SPACE, "weight_decay": 1e-4})


def test_drawn_keeps_the_choices_of_the_design_and_leaves_the_trainers() -> None:
    config = DESIGN.drawn(
        {"hidden_dim": 48, "skip": True, "lr": 1e-3, "dataset": "dtd"}
    )
    assert (config.hidden_dim, config.skip, config.gate) == (48, True, False)


@pytest.mark.parametrize("axis", DESIGN.options())
def test_an_option_changes_what_the_head_computes(axis: str) -> None:
    torch.manual_seed(0)
    model = Head(Config(hidden_dim=16, **{axis: True}), dim=12, n_classes=5).eval()
    embed = torch.randn(4, 12)
    with_it = model(embed)
    object.__setattr__(model, "config", Config(hidden_dim=16))
    assert not torch.allclose(with_it, model(embed))


def test_trace_leaves_the_model_as_it_found_it() -> None:
    model = Head(Config(hidden_dim=16, skip=True), dim=12, n_classes=5).train()
    DESIGN.trace(model, torch.randn(4, 12))
    assert model.training and "skip" not in vars(model)


def test_a_head_without_a_hidden_block_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="n_hidden_layers must be at least 1"):
        Head(Config(n_hidden_layers=0), dim=12, n_classes=5)


@pytest.mark.parametrize(
    "script", [LESSON / "exercises/designs.py", LESSON / "fusion_architecture.py"]
)
def test_a_design_script_runs_to_the_end_and_shows_every_combination(
    script: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runpy.run_path(str(script), run_name="__main__")
    shown = capsys.readouterr().out
    assert "params)" in shown and "classify" in shown


def test_make_model_builds_what_a_drawn_config_chooses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the handed-out study.py holds placeholders, which pass only under the tester
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    spec = importlib.util.spec_from_file_location(
        "lesson1_study", LESSON / "exercises/study.py"
    )
    assert spec is not None and spec.loader is not None
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    loader: Any = DataLoader(TensorDataset(torch.zeros(1, 1), torch.zeros(1)))
    data = Data(
        train=loader,
        test=loader,
        classes=["a", "b", "c"],
        example=torch.randn(2, 12),
        dims={"embed_dim": 12},
    )
    for chosen in DESIGN.combinations():
        drawn = {"hidden_dim": 16, "lr": 1e-3, "dataset": "dtd", **chosen}
        model = study.make_model(drawn, data)
        assert isinstance(model, Head)
        assert model(torch.randn(4, 12)).shape == (4, 3)
        assert (model.config.skip, model.config.gate) == (
            chosen["skip"],
            chosen["gate"],
        )

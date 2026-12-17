"""The design, the loss weights, the space check and a whole study of lesson 2's exercise
folder, without the hub."""

import importlib
import importlib.util
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import optuna
import pytest
import torch
from vectormesh.components import Highway, Skip

from hpo.exercise import Data, Exercise, FunctionDesign, NotebookRuns, Questions
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Float, Int, Param, Space

LESSON = Path(__file__).resolve().parents[1] / "notebooks/2_kernels_state_and_gates"
PACKAGE = "lesson2_exercises"


def load(name: str) -> ModuleType:
    # the package under a name of its own: every lesson has a folder called exercises
    if PACKAGE not in sys.modules:
        folder = LESSON / "exercises"
        spec = importlib.util.spec_from_file_location(
            PACKAGE, folder / "__init__.py", submodule_search_locations=[str(folder)]
        )
        assert spec is not None and spec.loader is not None
        sys.modules[PACKAGE] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[PACKAGE])
    return importlib.import_module(f"{PACKAGE}.{name}")


designs = load("designs")
data = load("data")
harness = load("harness")
Config, beat = designs.Config, designs.beat
DESIGN = FunctionDesign(beat)
# the block of the design that every option puts in the model
BLOCK = {
    "parallel": "Concatenate3D",
    "fold": "Grid",
    "state": "Recurrent",
}
# the blocks that every route around a kernel block puts in the model
ROUTE = {
    "none": set(),
    "add": {"Skip"},
    "highway": {"Highway"},
    "excite": {"Skip", "SqueezeExcite"},
}


def beats(n: int = 4) -> torch.Tensor:
    return torch.randn(n, 187, 1)


def build(**choices: Param) -> torch.nn.Module:
    return beat(Config(**choices), steps=187, n_classes=3)


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == list(BLOCK)


@pytest.mark.parametrize("skip", list(ROUTE))
@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_batch_by_classes(
    chosen: dict[str, bool], skip: str
) -> None:
    model = build(width=8, depth=2, skip=skip, **chosen)
    assert model(beats()).shape == (4, 3)
    built = {type(module).__name__ for module in model.modules()}
    for axis, on in chosen.items():
        assert (BLOCK[axis] in built) == on
    assert built & {"Skip", "Highway", "SqueezeExcite"} == ROUTE[skip]


@pytest.mark.parametrize("downsample", ["pool", "stride"])
@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
@pytest.mark.parametrize("depth", [1, 5])
def test_depth_downsample_and_norm_give_batch_by_classes(
    depth: int, norm: str, downsample: str
) -> None:
    model = build(width=8, depth=depth, norm=norm, downsample=downsample, skip="add")
    assert model(beats()).shape == (4, 3)


@pytest.mark.parametrize("axis", DESIGN.options())
def test_an_option_changes_what_the_model_computes(axis: str) -> None:
    x = beats()
    torch.manual_seed(0)
    plain = build(width=8, depth=2).eval()
    torch.manual_seed(0)
    with_it = build(width=8, depth=2, **{axis: True}).eval()
    assert not torch.allclose(plain(x), with_it(x))


@pytest.mark.parametrize("skip", ["add", "highway", "excite"])
def test_a_route_changes_what_the_model_computes(skip: str) -> None:
    x = beats()
    torch.manual_seed(0)
    plain = build(width=8, depth=2).eval()
    torch.manual_seed(0)
    routed = build(width=8, depth=2, skip=skip).eval()
    assert not torch.allclose(plain(x), routed(x))


def test_the_highway_gate_chooses_between_the_block_and_its_input() -> None:
    torch.manual_seed(0)
    model = build(width=8, depth=1, skip="highway").eval()
    (highway,) = [m for m in model.modules() if isinstance(m, Highway)]
    features = torch.randn(4, 187, 8)
    normed = highway.norm(features)
    with torch.no_grad():
        highway.project.weight.zero_()
        highway.project.bias.fill_(30.0)  # open: the block passes
        assert torch.allclose(highway(features), highway.transform(normed), atol=1e-5)
        highway.project.bias.fill_(-30.0)  # closed: the block's input passes
        assert torch.allclose(highway(features), normed, atol=1e-5)


def test_squeeze_excite_scales_the_block_before_its_input_is_added() -> None:
    torch.manual_seed(0)
    model = build(width=8, depth=1, skip="excite").eval()
    (skip,) = [m for m in model.modules() if isinstance(m, Skip)]
    (excite,) = [m for m in model.modules() if isinstance(m, designs.SqueezeExcite)]
    # the block on the skip's route is the kernels, then squeeze-excite
    kernels = skip.transform.get_submodule("components.0")
    features = torch.randn(4, 187, 8)
    normed = skip.layernorm(features)
    with torch.no_grad():
        # a closed gate on every channel leaves the input: the route around the block
        excite.excite[2].weight.zero_()
        excite.excite[2].bias.fill_(-30.0)
        assert torch.allclose(skip(features), normed, atol=1e-5)
        excite.excite[2].bias.fill_(30.0)  # open: the block plus its input
        assert torch.allclose(skip(features), kernels(normed) + normed, atol=1e-5)


def test_a_model_without_a_block_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="depth must be at least 1"):
        Config(depth=0)


def test_weights_run_from_plain_to_balanced() -> None:
    counts = np.array([900, 30, 70])
    assert torch.allclose(harness.weights(counts, 0.0), torch.ones(3))
    balanced = harness.weights(counts, 1.0)
    # every class weighs as much in the loss: weight times count is the same for each
    assert np.allclose(balanced.numpy() * counts, balanced[0].item() * counts[0])


def check(space: dict) -> None:
    Space(space).check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_the_handed_out_space_fits_the_design_and_the_trainer() -> None:
    space = load("study").SPACE
    space.check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_check_space_refuses_an_unused_axis() -> None:
    space = {axis: False for axis in DESIGN.options()} | {"dataset": "mitbih"}
    check(space)
    with pytest.raises(ValueError, match="'weight_decay', which neither"):
        check({**space, "weight_decay": 1e-4})


def test_the_design_script_shows_every_combination(
    capsys: pytest.CaptureFixture[str],
) -> None:
    designs.main()
    shown = capsys.readouterr().out
    assert shown.count("params)") == len(ROUTE) * 2 ** len(DESIGN.options())
    assert "Linear                 (2, 3)" in shown


def test_the_design_builds_what_a_drawn_config_chooses() -> None:
    loader: Any = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros(1, 1), torch.zeros(1))
    )
    sizes = Data(
        train=loader,
        test=loader,
        classes=["N", "S", "V"],
        example=beats(2),
        dims={"steps": 187, "channels": 1},
    )
    for chosen in DESIGN.combinations():
        drawn = {"width": 8, "depth": 2, "lr": 1e-3, "dataset": "mitbih", **chosen}
        model = DESIGN.model(drawn, sizes)
        assert model(beats()).shape == (4, 3)
        built = {type(module).__name__ for module in model.modules()}
        assert ("Recurrent" in built) == chosen["state"]


def test_the_trainer_takes_its_epochs_from_the_harness() -> None:
    axes = harness.HARNESS.axes({"lr": 3e-4, "width": 8})
    assert (axes.epochs, axes.lr, axes.class_weight) == (
        harness.HARNESS.epochs,
        3e-4,
        0.0,
    )


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """200 train beats and 60 validation beats of N, S and V, as `data.splits` gives
    them."""
    rng = np.random.default_rng(0)

    def split(n: int) -> object:
        beats = torch.from_numpy(rng.normal(size=(n, 187, 1)).astype("f4"))
        labels = torch.from_numpy(rng.choice(3, n, p=[0.8, 0.1, 0.1])).long()
        return data.Split(beats, labels)

    parts = (split(200), split(60))
    monkeypatch.setattr(data, "splits", lambda max_rows: parts)
    yield


def test_a_study_runs_from_the_notebook_to_the_winner_and_the_stored_pictures(
    stand_in: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    store = Store(tmp_path / "optuna", testing=True)
    monkeypatch.setattr(harness.HARNESS, "store", store)
    helper = load("notebook_helper")
    runs = NotebookRuns(harness.HARNESS, objective="macro_recall", seed=0, store=store)
    monkeypatch.setattr(helper, "RUNS", runs)
    settled: dict[str, Param] = {"dataset": "mitbih", "width": 8, "depth": 2,
        "parallel": False, "fold": False, "state": False,
        "class_weight": 0.0, "lr": 1e-3, "epochs": 1}  # fmt: skip
    # the axes Part 1 searches, each drawn, as part1_stored.py reads them
    space = Space({**settled, "kernel_size": Choice([3, 5]), "width": Int(4, 8),
                   "depth": Int(1, 2), "downsample": Choice(["pool", "stride"]),
                   "skip": Choice(["none", "add", "highway"]),
                   "lr": Float(1e-3, 3e-3, log=True)})  # fmt: skip

    # Part 1 of the notebook: the repeated runs and the search
    base = harness.HARNESS.baseline("mitbih")
    linear = helper.spread("baseline", {**base.config, "epochs": 1}, "baseline", "E1",
                           lambda config, sizes: base.make(sizes))  # fmt: skip
    assert len(linear.values("macro_recall")) == harness.HARNESS.repeats
    helper.spread("handed-out design", settled, "hypothesis", "E2", DESIGN.model)
    table = helper.search(space, 2)
    assert table.columns[0] == "macro_recall" and "skip" in table.columns
    best = StudyLog.load("lesson2-notebook", store).best()
    helper.spread("winner", best, "final", "E4", DESIGN.model)
    balanced = {**best, "class_weight": 1.0}
    helper.spread("winner, balanced loss", balanced, "control", "E5", DESIGN.model)
    stored = runs.stored()
    assert stored["E3 search"]["trials"] == ["trial 0", "trial 1"]
    assert len(stored["winner"]["values"]) == harness.HARNESS.repeats

    # part1_stored.py draws its pictures from those rows
    monkeypatch.setitem(sys.modules, "exercises", sys.modules[PACKAGE])
    monkeypatch.setitem(sys.modules, "exercises.data", data)
    monkeypatch.setitem(sys.modules, "exercises.notebook_helper", helper)
    spec = importlib.util.spec_from_file_location(
        "lesson2_part1_stored", LESSON / "part1_stored.py"
    )
    assert spec is not None and spec.loader is not None
    stored_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stored_script)
    monkeypatch.setattr(stored_script, "IMG", tmp_path / "img")
    stored_script.main()
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == [
        "part1-balanced.png",
        "part1-search.png",
        "part1-winner.png",
    ]

    # Part 2: a study of one's own
    questions = Questions(
        study="sam-skip-or-highway", idea=Idea.of("does a skip pay", author="sam"),
        expects="higher", objective="macro_recall", minutes=1,
    )  # fmt: skip
    outcome = Exercise(harness.HARNESS, questions, space, beat, store=store).run()
    logged = StudyLog.load(f"{outcome.study}-runs", store)
    assert {t.user_attrs["role"] for t in logged.trials()} == {"baseline", "final"}
    searched = StudyLog.load(outcome.study, store)
    trial = searched.trials(optuna.trial.TrialState.COMPLETE)[0]
    assert {"kernel_size", "skip"} <= set(trial.params)
    assert trial.user_attrs["earlystop"] is False

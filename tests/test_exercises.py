"""The design, the space check, the data and a whole study of lesson 1's exercise
folder, without the hub."""

import importlib
import importlib.util
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import datasets
import numpy as np
import optuna
import pytest
import torch

from hpo.exercise import Exercise, FunctionDesign, NotebookRuns, Questions
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Param, Space

LESSON = Path(__file__).resolve().parents[1] / "notebooks/1_representation_and_head"


def load(name: str) -> ModuleType:
    # the package under a name of its own: every lesson has a folder called exercises
    package = "lesson1_exercises"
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
Config, head = designs.Config, designs.head
DESIGN = FunctionDesign(head)
# the block that every route around the hidden block puts in the model
ROUTE = {"add": designs.Residual, "highway": designs.Highway}


def routes(model: torch.nn.Module) -> set[type]:
    """The route blocks `model` holds."""
    return {type(m) for m in model.modules()} & set(ROUTE.values())


@pytest.mark.parametrize("skip", ["none", "add", "highway"])
@pytest.mark.parametrize("norm", ["none", "batch", "layer"])
def test_every_route_gives_batch_by_classes(skip: str, norm: str) -> None:
    config = Config(hidden_dim=16, n_hidden_layers=2, norm=norm, dropout=0.1, skip=skip)
    model = head(config, embed_dim=12, n_classes=5)
    assert model(torch.randn(4, 12)).shape == (4, 5)
    assert routes(model) == ({ROUTE[skip]} if skip in ROUTE else set())


def test_a_route_the_design_does_not_have_is_refused() -> None:
    with pytest.raises(ValueError, match="skip"):
        Config(skip="gate")


SPACE = {
    "dataset": "dtd",
    "encoder": "dinov2-small",
    "hidden_dim": 64,
    "skip": "highway",
    "lr": 1e-3,
    "epochs": 1,
}


def check(space: dict[str, Param]) -> None:
    Space(space).check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_check_space_takes_a_space_of_axes_the_design_and_the_trainer_read() -> None:
    check(SPACE)


def test_check_space_refuses_an_unused_axis() -> None:
    with pytest.raises(ValueError, match="'weight_decay', which neither"):
        check({**SPACE, "weight_decay": 1e-4})


def test_the_handed_out_space_fits_the_design_and_the_trainer() -> None:
    space = load("study").SPACE
    space.check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_drawn_keeps_the_choices_of_the_design_and_leaves_the_trainers() -> None:
    config = DESIGN.drawn(
        {"hidden_dim": 48, "skip": "add", "lr": 1e-3, "dataset": "dtd"}
    )
    assert config.model_dump(include={"hidden_dim", "skip", "dropout"}) == {
        "hidden_dim": 48,
        "skip": "add",
        "dropout": 0.0,
    }


@pytest.mark.parametrize("skip", list(ROUTE))
def test_a_route_changes_what_the_head_computes(skip: str) -> None:
    torch.manual_seed(0)
    model = head(Config(hidden_dim=16, skip=skip), embed_dim=12, n_classes=5)
    model.eval()
    embed = torch.randn(4, 12)
    with_it = model(embed)
    (added,) = [m for m in model.modules() if isinstance(m, ROUTE[skip])]
    with torch.no_grad():
        for parameter in added.projection.parameters():
            parameter.add_(1.0)
    assert not torch.allclose(with_it, model(embed))


def test_the_highway_gate_chooses_between_the_block_and_the_projected_input() -> None:
    torch.manual_seed(0)
    model = head(Config(hidden_dim=16, skip="highway"), embed_dim=12, n_classes=5)
    (highway,) = [m for m in model.eval().modules() if isinstance(m, designs.Highway)]
    x = torch.randn(4, 12)
    with torch.no_grad():
        highway.gate.weight.zero_()
        highway.gate.bias.fill_(30.0)  # open: every unit from the block
        assert torch.allclose(highway(x), highway.block(x), atol=1e-5)
        highway.gate.bias.fill_(-30.0)  # closed: every unit from the projected input
        assert torch.allclose(highway(x), highway.projection(x), atol=1e-5)
        highway.gate.bias.zero_()  # half open: the mean of the two routes
        halfway = (highway.block(x) + highway.projection(x)) / 2
        assert torch.allclose(highway(x), halfway, atol=1e-5)


def test_the_skip_adds_the_projected_input_to_the_hidden_block() -> None:
    torch.manual_seed(0)
    model = head(Config(hidden_dim=16, skip="add"), embed_dim=12, n_classes=5).eval()
    (residual,) = [m for m in model.modules() if isinstance(m, designs.Residual)]
    x = torch.randn(4, 12)
    expected = residual.block(x) + residual.projection(x)
    assert torch.allclose(residual(x), expected)
    # plain addition: no norm of the input before the block
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in residual.modules())


def test_a_head_without_a_hidden_block_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="n_hidden_layers must be at least 1"):
        Config(n_hidden_layers=0)


def test_the_baseline_is_one_linear_layer() -> None:
    model = harness.linear(12, 5)
    assert isinstance(model, torch.nn.Linear)
    assert (model.in_features, model.out_features) == (12, 5)


N_CLASSES, DIM = 5, 12


def fake_cache(split: str) -> SimpleNamespace:
    """A cache of 12-wide vectors of 5 classes, stored grouped by label as DTD is."""
    rng = np.random.default_rng(0 if split == "train" else 1)
    labels = np.sort(rng.integers(0, N_CLASSES, 100 if split == "train" else 20))
    embed = rng.normal(size=(len(labels), DIM)).astype("float32")
    features = datasets.Features(
        {
            "embed": datasets.Sequence(datasets.Value("float32")),
            "label": datasets.ClassLabel(names=[f"c{i}" for i in range(N_CLASSES)]),
        }
    )
    rows = datasets.Dataset.from_dict(
        {"embed": embed.tolist(), "label": labels.tolist()}, features=features
    ).with_format("torch")
    return SimpleNamespace(dataset=rows, dim=DIM, num_classes=N_CLASSES)


@pytest.fixture
def caches(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Every dataset and encoder of `CACHES` as the same small stand-in cache."""
    datasets.disable_progress_bars()
    split = {s: fake_cache(s) for s in ("train", "test")}

    def stand_in(dataset: str, encoder: str, part: str) -> SimpleNamespace:
        if encoder not in data.CACHES.get(dataset, {}):
            raise KeyError(f"no published cache for {dataset!r} with {encoder!r}")
        return split[part]

    monkeypatch.setattr(data, "load", stand_in)
    data.classes_of.cache_clear()
    data.shape_of.cache_clear()
    yield
    data.classes_of.cache_clear()
    data.shape_of.cache_clear()


def test_a_run_logs_the_width_of_its_vectors_and_n_train_takes_every_class(
    caches: None,
) -> None:
    whole = harness.HARNESS.data({"dataset": "dtd", "encoder": "dinov2-small"})
    small = harness.HARNESS.data(
        {"dataset": "dtd", "encoder": "dinov2-small", "n_train": 40}
    )
    assert whole.dims == {"embed_dim": DIM} and len(whole.classes) == N_CLASSES
    assert len(whole.train.dataset) == 100 and len(small.train.dataset) == 40
    # the stand-in is grouped by label: its first 40 rows hold fewer classes, a
    # shuffled 40 hold them all
    assert len({int(label) for label in small.train.dataset["label"][:]}) == N_CLASSES
    params = harness.HARNESS.params({"lr": 1e-3}, small)
    assert params["embed_dim"] == DIM


def test_a_cache_that_is_not_published_is_refused_by_name(caches: None) -> None:
    with pytest.raises(KeyError, match="no published cache"):
        harness.HARNESS.data({"dataset": "eurosat", "encoder": "dinov2-large"})


@pytest.mark.parametrize(
    "axis, value", [("n_train", "940"), ("lr", "fast"), ("epochs", 1.5)]
)
def test_an_axis_of_the_trainer_of_the_wrong_type_is_refused_by_name(
    axis: str, value: object
) -> None:
    config = {"dataset": "dtd", "encoder": "dinov2-small", axis: value}
    with pytest.raises(ValueError, match=axis):
        harness.HARNESS.axes(config)


def test_the_model_of_a_drawn_config_is_what_it_chooses(caches: None) -> None:
    for skip in ("none", "add", "highway"):
        drawn = {"dataset": "dtd", "encoder": "dinov2-small", "hidden_dim": 16,
                 "lr": 1e-3, "skip": skip}  # fmt: skip
        model = DESIGN.model(drawn, harness.HARNESS.data(drawn))
        assert model(torch.randn(4, DIM)).shape == (4, N_CLASSES)
        assert routes(model) == ({ROUTE[skip]} if skip in ROUTE else set())


def test_a_study_runs_from_the_notebook_to_the_winner(
    caches: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    store = Store(tmp_path, testing=True)
    monkeypatch.setattr(harness.HARNESS, "store", store)
    settled: dict[str, Param] = {"dataset": "dtd", "encoder": "dinov2-small",
               "hidden_dim": 8, "lr": 1e-3, "epochs": 1}  # fmt: skip
    space = Space({**settled, "skip": Choice(["none", "add", "highway"])})

    # the handed-out search of the notebook measures what a trial costs
    notebook = NotebookRuns(harness.HARNESS, "accuracy", seed=0, store=store)
    rows = notebook.search(space, 2, DESIGN.model, "E3")
    assert [r["name"] for r in rows] == ["trial 0", "trial 1"]

    questions = Questions(
        study="sam-highway-on-dtd", idea=Idea.of("does a highway pay", author="sam"),
        expects="higher", objective="accuracy", minutes=1,
    )  # fmt: skip
    outcome = Exercise(harness.HARNESS, questions, space, head, store=store).run()
    runs = StudyLog.load(f"{outcome.study}-runs", store)
    assert {t.user_attrs["role"] for t in runs.trials()} == {"baseline", "final"}
    searched = StudyLog.load(outcome.study, store)
    trial = searched.trials(optuna.trial.TrialState.COMPLETE)[0]
    assert "skip" in trial.params
    assert trial.user_attrs["embed_dim"] == DIM

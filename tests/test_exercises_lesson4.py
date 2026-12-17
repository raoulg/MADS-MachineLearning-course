"""The design, the cut of the data, the streams and a whole study of lesson 4's exercise
folder, without the hub."""

import importlib
import importlib.util
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
import optuna
import pytest
import torch
from vectormesh.types import Padded

from hpo.exercise import Exercise, FunctionDesign, NotebookRuns, Questions
from hpo.measure import Architecture
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Param, Space


class Streams(Protocol):
    streams: dict[str, list[torch.Tensor]]
    labels: torch.Tensor


LESSON = Path(__file__).resolve().parents[1] / "notebooks/4_language"
# the folder a notebook of the lesson runs in: `long_documents` is found there
sys.path.insert(0, str(LESSON))


def load(name: str) -> ModuleType:
    # the package under a name of its own: every lesson has a folder called exercises
    package = "lesson4_exercises"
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
Config, opinion = designs.Config, designs.opinion
DESIGN = FunctionDesign(opinion)
SIZES = {"dim": 1024, "n_patterns": 58, "n_classes": 13}
# the block of the design that every option puts in the model
BLOCK = {"attention": "Attention", "regex": "Concatenate2D", "dense": "Dense"}


def opinions(lengths: tuple[int, ...] = (5, 3)) -> tuple[Padded, Padded]:
    """Opinions of `lengths` chunks, padded to the longest, as the loader gives them."""
    longest = max(lengths)
    mask = torch.tensor([[i < n for i in range(longest)] for n in lengths])
    return (
        Padded(torch.randn(len(lengths), longest, 1024), mask),
        Padded(torch.randn(len(lengths), longest, 58), mask),
    )


@pytest.mark.parametrize("aggregate", ["mean", "weighted"])
@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_batch_by_areas(
    chosen: dict[str, bool], aggregate: str
) -> None:
    model = opinion(Config(width=8, heads=2, aggregate=aggregate, **chosen), **SIZES)
    x = opinions()
    assert model(x).shape == (2, 13)
    graph = Architecture.of(model, x).graph
    assert graph is not None
    ran = {node.kind for node in graph.nodes}
    for axis, on in chosen.items():
        assert (BLOCK[axis] in ran) == on


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["attention", "regex", "dense"]


@pytest.mark.parametrize("aggregate", ["mean", "weighted"])
@pytest.mark.parametrize("attention", [False, True])
def test_padding_changes_nothing_an_opinion_scores(
    attention: bool, aggregate: str
) -> None:
    torch.manual_seed(0)
    config = Config(
        width=8, heads=2, attention=attention, regex=True, aggregate=aggregate
    )
    model = opinion(config, **SIZES).eval()
    alone = opinions((3,))
    padded = tuple(
        Padded(
            torch.cat([s.values, torch.randn(1, 4, s.values.shape[-1])], dim=1),
            torch.cat([s.mask, torch.zeros(1, 4, dtype=torch.bool)], dim=1),
        )
        for s in alone
    )
    assert torch.allclose(model(alone), model(padded), atol=1e-5)


def test_the_handed_out_space_fits_the_design_and_the_trainer() -> None:
    space = load("study").SPACE
    space.check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


def test_a_width_that_does_not_split_over_the_heads_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="does not split over 3 heads"):
        Config(width=8, heads=3, attention=True)
    with pytest.raises(ValueError, match="width must be at least 1"):
        Config(width=0)


def test_the_baseline_is_the_masked_mean_and_one_linear_layer() -> None:
    model = harness.linear(1024, 13)
    (layer,) = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    x = opinions((2, 4))
    mean = x[0].values[0, :2].mean(0)
    assert torch.allclose(model(x)[0], layer(mean), atol=1e-5)


def fake_opinions(
    monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> tuple[Streams, Streams]:
    """Areas of `sizes` training opinions and 2 validation opinions each, of 1 to 6
    chunks, as `data.parts` gives them."""
    rng = np.random.default_rng(0)

    def streams(per_area: list[int]) -> Streams:
        labels = torch.tensor(np.repeat(np.arange(len(per_area)), per_area))
        lengths = rng.integers(1, 7, len(labels))
        embed = [torch.randn(int(n), 1024) for n in lengths]
        regex = [
            torch.from_numpy(rng.integers(0, 2, (int(n), 58))).float() for n in lengths
        ]
        return data.Streams({"embed": embed, "regex": regex}, labels)

    train, valid = streams(sizes), streams([2] * len(sizes))
    monkeypatch.setattr(data, "parts", lambda: (train, valid))
    data.order.cache_clear()
    return train, valid


@pytest.fixture
def areas(monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Streams, Streams]]:
    """Areas of 40, 20 and 3 training opinions."""
    yield fake_opinions(monkeypatch, [40, 20, 3])
    data.order.cache_clear()


def test_a_share_is_nested_and_keeps_at_least_one_opinion_of_every_area(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    small, large = data.cut(0.1), data.cut(0.5)
    assert np.bincount(train.labels.numpy()[small]).tolist() == [4, 2, 1]
    assert np.bincount(train.labels.numpy()[large]).tolist() == [20, 10, 2]
    assert set(small) <= set(large)
    assert len(data.cut(1.0)) == 63


def test_the_regex_stream_is_standardised_on_the_training_opinions(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    done = data.standardise(train, train)
    shares = torch.stack([m.mean(0) for m in done.streams["regex"]])
    assert torch.allclose(shares.mean(0), torch.zeros(58), atol=1e-5)
    assert done.streams["embed"] is train.streams["embed"]


def test_a_batch_is_both_streams_cut_to_max_chunks_and_padded_alike(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    docs = data.Opinions(train, max_chunks=2)
    (embed, regex), labels = docs[[0, 1, 2]]
    assert embed.values.shape[1] <= 2 and embed.values.shape[-1] == 1024
    assert torch.equal(embed.mask, regex.mask)
    assert labels.tolist() == train.labels[[0, 1, 2]].tolist()


def test_every_run_logs_its_training_opinions_and_the_chunks_it_reads(
    areas: tuple[Streams, Streams],
) -> None:
    whole = harness.HARNESS.data({})
    small = harness.HARNESS.data({"share": 0.1, "max_chunks": 1})
    assert (whole.dims["n_train"], small.dims["n_train"]) == (63, 7)
    assert small.dims["chunks_read"] == 1
    assert whole.dims["steps_per_epoch"] == small.dims["steps_per_epoch"]
    (embed, _), y = next(iter(small.train))
    assert embed.values.shape[1] == 1 and len(y) == harness.HARNESS.batch_size
    params = harness.HARNESS.params({"lr": 1e-3}, small)
    assert (params["n_train"], params["max_chunks"]) == (7, 1)


@pytest.mark.parametrize(
    "axis, value", [("share", 0.01), ("share", 1.5), ("max_chunks", 0)]
)
def test_an_axis_of_the_trainer_out_of_its_range_is_refused_by_name(
    axis: str, value: float
) -> None:
    with pytest.raises(ValueError, match=axis):
        harness.HARNESS.data({axis: value})


def test_a_study_runs_from_the_notebook_to_the_winner(
    areas: tuple[Streams, Streams], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    store = Store(tmp_path, testing=True)
    monkeypatch.setattr(harness.HARNESS, "store", store)
    settled: dict[str, Param] = {"dataset": "scotus", "max_chunks": 2, "width": 8, "heads": 2,
               "aggregate": "mean", "dense": False, "epochs": 1}  # fmt: skip
    space = Space({**settled, "attention": Choice([False, True]),
                   "regex": Choice([False, True])})  # fmt: skip

    notebook = NotebookRuns(harness.HARNESS, "macro_f1", seed=0, store=store)
    row = notebook.run("plain", settled, "control", "E2", DESIGN.model)
    assert (row["n_train"], row["epochs_run"]) == (63, 1)
    rows = notebook.search(space, 2, DESIGN.model, "E4")
    assert [r["name"] for r in rows] == ["trial 0", "trial 1"]
    assert set(notebook.stored()) == {"plain", "trial 0", "trial 1"}

    questions = Questions(
        study="sam-attention", idea=Idea.of("does attention pay", author="sam"),
        expects="higher", objective="macro_f1", minutes=1,
    )  # fmt: skip
    outcome = Exercise(harness.HARNESS, questions, space, opinion, store=store).run()
    runs = StudyLog.load(f"{outcome.study}-runs", store)
    assert {t.user_attrs["role"] for t in runs.trials()} == {"baseline", "final"}
    searched = StudyLog.load(outcome.study, store)
    trial = searched.trials(optuna.trial.TrialState.COMPLETE)[0]
    assert {"attention", "regex"} <= set(trial.params)
    assert trial.user_attrs["earlystop_monitor"] == "macro_f1"

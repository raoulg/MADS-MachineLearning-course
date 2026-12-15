"""The design, the cut of the data, the streams and the stopping rule of lesson 4's
exercise folder, without the hub."""

import importlib.util
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
import pytest
import torch
from vectormesh.types import Padded

from hpo.measure import Confusion, Fit


class Streams(Protocol):
    streams: dict[str, list[torch.Tensor]]
    labels: torch.Tensor


FOLDER = Path(__file__).resolve().parents[1] / "notebooks/4_language/exercises"


def load(name: str) -> ModuleType:
    # under a name of its own: other lessons' folders have modules called designs and
    # harness too
    spec = importlib.util.spec_from_file_location(
        f"lesson4_{name}", FOLDER / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


designs = load("designs")
harness = load("harness")
DESIGN, Config, Opinion = designs.DESIGN, designs.Config, designs.Opinion
SIZES = {"dim": 1024, "n_patterns": 58, "n_classes": 13}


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
    model = Opinion(Config(width=8, heads=2, aggregate=aggregate, **chosen), **SIZES)
    assert model(opinions()).shape == (2, 13)
    ran = [step.stage for step in DESIGN.trace(model, opinions())]
    for axis, on in chosen.items():
        stage = {"attention": "attend", "regex": "patterns", "dense": "hidden"}[axis]
        assert (stage in ran) == on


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
    model = Opinion(config, **SIZES).eval()
    alone = opinions((3,))
    padded = tuple(
        Padded(
            torch.cat([s.values, torch.randn(1, 4, s.values.shape[-1])], dim=1),
            torch.cat([s.mask, torch.zeros(1, 4, dtype=torch.bool)], dim=1),
        )
        for s in alone
    )
    assert torch.allclose(model(alone), model(padded), atol=1e-5)


@pytest.mark.parametrize("axis", ["attention", "regex", "dense"])
def test_an_option_changes_what_the_model_computes(axis: str) -> None:
    torch.manual_seed(0)
    model = Opinion(Config(width=8, heads=2, **{axis: True}), **SIZES).eval()
    x = opinions()
    with_it = model(x)
    plain = Config(width=8, heads=2)
    object.__setattr__(model, "config", plain)
    if axis == "regex":
        object.__setattr__(model, "d_fused", 8)
        object.__setattr__(model, "d_head", 8)
        object.__setattr__(model, "classifier", torch.nn.Linear(8, 13))
    if axis == "dense":
        object.__setattr__(model, "classifier", torch.nn.Linear(8, 13))
    assert not torch.allclose(with_it, model(x))


def test_a_width_that_does_not_split_over_the_heads_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="does not split over 3 heads"):
        Opinion(Config(width=8, heads=3, attention=True), **SIZES)
    with pytest.raises(ValueError, match="width must be at least 1"):
        Opinion(Config(width=0), **SIZES)


def test_the_baseline_is_the_masked_mean_and_one_linear_layer() -> None:
    model = harness.Linear(1024, 13)
    x = opinions((2, 4))
    mean = x[0].values[0, :2].mean(0)
    assert torch.allclose(model(x)[0], model.linear(mean), atol=1e-5)


def fake_opinions(
    monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> tuple[Streams, Streams]:
    """Areas of `sizes` training opinions and 2 validation opinions each, of 1 to 6
    chunks, as `harness.parts` gives them."""
    rng = np.random.default_rng(0)

    def streams(per_area: list[int]) -> Streams:
        labels = torch.tensor(np.repeat(np.arange(len(per_area)), per_area))
        lengths = rng.integers(1, 7, len(labels))
        embed = [torch.randn(int(n), 1024) for n in lengths]
        regex = [
            torch.from_numpy(rng.integers(0, 2, (int(n), 58))).float() for n in lengths
        ]
        return harness.Streams({"embed": embed, "regex": regex}, labels)

    train, valid = streams(sizes), streams([2] * len(sizes))
    monkeypatch.setattr(harness, "parts", lambda: (train, valid))
    monkeypatch.setattr(harness, "N_TRAIN_ALL", sum(sizes))
    harness.order.cache_clear()
    return train, valid


@pytest.fixture
def areas(monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[Streams, Streams]]:
    """Areas of 40, 20 and 3 training opinions."""
    yield fake_opinions(monkeypatch, [40, 20, 3])
    harness.order.cache_clear()


def test_a_share_is_nested_and_keeps_at_least_one_opinion_of_every_area(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    small, large = harness.cut(0.1), harness.cut(0.5)
    assert np.bincount(train.labels.numpy()[small]).tolist() == [4, 2, 1]
    assert np.bincount(train.labels.numpy()[large]).tolist() == [20, 10, 2]
    assert set(small) <= set(large)
    assert len(harness.cut(1.0)) == 63


@pytest.mark.parametrize("share", [0, 0.01, 1.5, True, "0.5"])
def test_a_share_that_is_no_share_is_refused_by_name(
    areas: tuple[Streams, Streams], share: object
) -> None:
    with pytest.raises(ValueError, match="share is the share of the training"):
        harness.cut(share)


@pytest.mark.parametrize("max_chunks", [0, 2.5, True, 10**6])
def test_a_max_chunks_that_is_no_count_is_refused_by_name(
    areas: tuple[Streams, Streams], max_chunks: object
) -> None:
    with pytest.raises(ValueError, match="max_chunks is the most chunks"):
        harness.HARNESS.data({"max_chunks": max_chunks})


def test_a_config_with_a_cap_per_class_is_refused_by_name(
    areas: tuple[Streams, Streams],
) -> None:
    with pytest.raises(KeyError, match="no axis 'per_class'"):
        harness.HARNESS.data({"per_class": 10})


def test_the_regex_stream_is_standardised_on_the_training_opinions(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    done = harness.standardise(train, train)
    shares = torch.stack([m.mean(0) for m in done.streams["regex"]])
    assert torch.allclose(shares.mean(0), torch.zeros(58), atol=1e-5)
    assert done.streams["embed"] is train.streams["embed"]


def test_a_batch_is_both_streams_cut_to_max_chunks_and_padded_alike(
    areas: tuple[Streams, Streams],
) -> None:
    train, _ = areas
    docs = harness.Opinions(train, max_chunks=2)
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
    assert embed.values.shape[1] == 1 and len(y) == harness.BATCH
    params = harness.HARNESS.params({"lr": 1e-3}, small)
    assert (params["n_train"], params["max_chunks"]) == (7, 1)


def fit_at(accuracy: float) -> Fit:
    right = round(100 * accuracy)
    truth = torch.zeros(100, dtype=torch.long)
    guess = torch.cat([torch.zeros(right), torch.ones(100 - right)]).long()
    return Fit(confusion=Confusion.of(truth, guess, ["a", "b"]))


def test_patience_stops_after_epochs_without_a_better_macro_f1_and_keeps_the_best() -> (
    None
):
    model = torch.nn.Linear(2, 2)
    patience = harness.Patience(model, patience=2)
    stops = [patience.see(e, fit_at(a)) for e, a in enumerate([0.5, 0.7, 0.6, 0.65])]
    assert stops == [False, False, False, True]
    assert patience.epoch == 2
    assert patience.kept().scores().accuracy == pytest.approx(0.7)

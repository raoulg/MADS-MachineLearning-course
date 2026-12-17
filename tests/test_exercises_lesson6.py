"""The design, the space, the measures and the trainer of lesson 6's exercise folder, on
a stand-in demand series in place of the one from the hub."""

import importlib
import importlib.util
import math
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType

import optuna
import pandas as pd
import pytest
import torch
from torch import nn

from hpo.exercise import Data, Exercise, FunctionDesign, Questions
from hpo.measure import Architecture, Fit
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Config, Int, Param, Space

LESSON = Path(__file__).resolve().parents[1] / "notebooks/6_uncertainty"
# the folder a notebook of the lesson runs in: its own modules are found there
sys.path.insert(0, str(LESSON))

import australian_electricity as electricity
from forecasting import DAY, HISTORY_STEPS, HORIZON_STEPS, windows
from probabilistic import interval, middle


def load(name: str) -> ModuleType:
    # the package under a name of its own: every lesson has a folder called exercises
    package = "lesson6_exercises"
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
measures = load("measures")
harness = load("harness")
study = load("study")
Design, forecast = designs.Config, designs.forecast
DESIGN = FunctionDesign(forecast)
OUT = {"gaussian": 2, "quantile": 10}
HEAD = {"gaussian": "GaussianHead", "quantile": "QuantileHead"}


def history(n: int = 4) -> torch.Tensor:
    return torch.randn(n, HISTORY_STEPS)


# the design


@pytest.mark.parametrize("head", ["gaussian", "quantile"])
@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_a_distribution_per_half_hour(
    head: str, chosen: dict[str, bool]
) -> None:
    model = forecast(Design(head=head, hidden=8, depth=2, **chosen))
    assert model(history()).shape == (4, HORIZON_STEPS, OUT[head])
    assert type(model.head).__name__ == HEAD[head]
    graph = Architecture.of(model, history(2)).graph
    assert graph is not None
    ran = {node.kind for node in graph.nodes}
    assert ("Conv1D" in ran) == chosen["kernels"]


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["kernels"]


def test_the_forecast_starts_from_the_naive_day() -> None:
    # with every weight at zero the correction is zero: the middle is the copied day
    model = forecast(Design(head="quantile", hidden=8))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    x = history()
    out = model(x)
    assert torch.equal(out, x[:, -HORIZON_STEPS:].unsqueeze(-1).expand_as(out))


def test_an_even_kernel_is_refused() -> None:
    with pytest.raises(ValueError, match="kernel_size is odd"):
        Design(kernels=True, kernel_size=4)


def test_the_handed_out_space_fits_the_design_and_the_trainer() -> None:
    study.SPACE.check(DESIGN.options(), DESIGN.choices(), harness.HARNESS.trainer)


# the measures, on a stand-in series

DAYS = {"train": 40, "val": 12, "cal": 12, "test": 12}


def demand(
    series: str = "T1", level: float = 5000.0, seed: int = 0
) -> electricity.Demand:
    """A series with a daily rhythm and noise, cut into parts of `DAYS` days."""
    steps = HORIZON_STEPS
    n = sum(DAYS.values()) * steps
    t = torch.arange(n, dtype=torch.float32)
    noise = torch.randn(n, generator=torch.Generator().manual_seed(seed))
    values = level * (1 + 0.2 * torch.sin(2 * math.pi * t / steps) + 0.02 * noise)
    ends, end = [], 0
    for part in electricity.PARTS:
        end += DAYS[part] * steps
        ends.append(end)
    stamps = pd.date_range("2002-01-01", periods=n, freq="30min")
    return electricity.Demand(values, stamps, tuple(ends), series=series)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """The stand-in series in place of the demand from the hub, for every series."""
    data.parts.cache_clear()
    monkeypatch.setattr(data, "load_demand", lambda series="T1": demand(series))
    yield
    data.parts.cache_clear()


VALID = {"crps", "mae", "coverage_90", "width_90_mw"}
CORRECTED = {"crps", "coverage_90", "width_90_mw"}
MEASURES = {
    *VALID,
    *(f"test_{m}" for m in VALID),
    *(f"test_{m}_corrected" for m in CORRECTED),
}


def config(head: str = "quantile", **more: Param) -> Config:
    return {"dataset": "electricity", "series": "T1", "head": head, "hidden": 8,
            "kernels": False, "kernel_size": 5, "depth": 0, "dropout": 0.0,
            "lr": 1e-2, "epochs": 2, **more}  # fmt: skip


def trained(head: str, **more: Param) -> tuple[nn.Module, Data, Config, Fit]:
    cfg = config(head, **more)
    windows_ = harness.HARNESS.data(cfg)
    torch.manual_seed(0)
    model = forecast(Design(head=head, hidden=8))
    return model, windows_, cfg, harness.HARNESS.fit(model, windows_, cfg)


@pytest.mark.parametrize("head", ["gaussian", "quantile"])
def test_fit_trains_until_it_stops_and_logs_every_measure(
    stand_in: None, head: str
) -> None:
    _, _, cfg, fit = trained(head)
    assert fit.confusion is None  # a forecast has no classes
    assert set(fit.measures) == MEASURES
    assert 1 <= len(fit.curves.test_loss) <= int(cfg["epochs"])
    assert fit.seconds > 0
    for name in ("coverage_90", "test_coverage_90", "test_coverage_90_corrected"):
        assert 0 <= fit.measures[name] <= 1
    assert fit.get("crps") == fit.measures["crps"]
    # one fit is a run of one repeat, with its measures and no confusion
    repeats = fit.as_repeats()
    assert len(repeats) == 1 and repeats.logged() == list(fit.measures)


def test_the_search_never_reads_test_or_the_calibration_year(stand_in: None) -> None:
    model, _, cfg, fit = trained("quantile")
    four = harness.HARNESS.axes(cfg).parts()
    other = data.Parts(
        four.train, four.val, windows(demand(seed=7), "val", stride=DAY),
        windows(demand(seed=9), "test", stride=DAY), four.mean, four.std,
    )  # fmt: skip
    again = measures.measured(model, other, "quantile")
    for name in VALID:
        assert again[name] == fit.measures[name]
    assert again["test_crps"] != fit.measures["test_crps"]


def test_the_correction_holds_its_share_on_the_year_it_was_fitted_on(
    stand_in: None,
) -> None:
    model, _, cfg, _ = trained("gaussian")
    four = harness.HARNESS.axes(cfg).parts()
    # with the calibration year as the test year too, the widened 90% interval holds
    # 90% of its truths, up to the interpolation of the quantile of the misses
    same = data.Parts(four.train, four.val, four.cal, four.cal, four.mean, four.std)
    measured = measures.measured(model, same, "gaussian")
    assert measured["test_coverage_90_corrected"] == pytest.approx(0.9, abs=0.005)


def test_a_gaussian_read_as_quantiles_keeps_its_middle_and_its_interval() -> None:
    out = torch.stack(
        [torch.randn(3, HORIZON_STEPS), torch.rand(3, HORIZON_STEPS) + 0.1], dim=-1
    )
    q = measures.as_quantiles(out, "gaussian")
    assert q.shape == (3, HORIZON_STEPS, 10)
    assert torch.allclose(middle(q, "quantile"), out[..., 0], atol=1e-5)
    lo, hi = interval(out, 0.9, "gaussian")
    q_lo, q_hi = interval(q, 0.9, "quantile")
    assert torch.allclose(lo, q_lo, atol=1e-4) and torch.allclose(hi, q_hi, atol=1e-4)


def test_the_baseline_is_the_naive_distribution_and_trains_nothing(
    stand_in: None,
) -> None:
    base = harness.HARNESS.baseline("electricity")
    cfg = {**base.config, "series": "T1"}
    windows_ = harness.HARNESS.data(cfg)
    model = base.make(windows_)
    assert not list(model.parameters())
    fit = harness.HARNESS.fit(model, windows_, cfg)
    assert fit.seconds == 0 and not fit.curves.test_loss
    assert set(fit.measures) == MEASURES
    x, y = harness.HARNESS.axes(cfg).parts().val
    # its middle is the copied day
    assert fit.measures["mae"] == pytest.approx(
        float((x[:, -HORIZON_STEPS:] - y).abs().mean())
    )


def test_a_width_is_in_mw_of_its_own_series(
    stand_in: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, windows_, cfg, fit = trained("quantile")
    # a series at a tenth of the level: the same scaled windows, a tenth of the MW
    data.parts.cache_clear()
    monkeypatch.setattr(data, "load_demand", lambda series: demand(series, 500.0))
    small = measures.measured(model, harness.HARNESS.axes(cfg).parts(), "quantile")
    assert small["crps"] == pytest.approx(fit.measures["crps"], rel=1e-4)
    assert small["width_90_mw"] == pytest.approx(
        fit.measures["width_90_mw"] / 10, rel=1e-3
    )
    params = harness.HARNESS.params(cfg, windows_)
    assert params["series"] == "T1" and params["n_test"] == windows_.dims["n_test"]
    assert params["scale_mw"] == pytest.approx(
        harness.HARNESS.axes(cfg).parts().std, abs=0.1
    )


def test_a_series_or_a_dataset_the_harness_does_not_give_is_refused_by_name(
    stand_in: None,
) -> None:
    with pytest.raises(ValueError, match="series"):
        harness.HARNESS.data(config(series="T9"))
    with pytest.raises(ValueError, match="dataset"):
        harness.HARNESS.data({"dataset": "mitbih"})


# the study around the harness


def exercise(
    space: Space,
    objective: str = "crps",
    store: Store | None = None,
    timed: Config | None = None,
) -> Exercise:
    questions = Questions(
        study="sam-kernels", idea=Idea.of("do kernels lower the crps", author="sam"),
        expects="lower", objective=objective, minutes=1,
    )  # fmt: skip
    return Exercise(
        harness.HARNESS, questions, space, forecast, store=store, timed=timed
    )


SETTLED = {"dataset": "electricity", "series": "T1", "epochs": 2, "kernels": False}


def test_the_study_minimises_the_crps(tmp_path: Path) -> None:
    on = exercise(Space(SETTLED), store=Store(tmp_path))
    assert on.direction == "minimize"
    assert {"crps", "test_crps", "test_crps_corrected"} <= set(on.minimised)
    with pytest.raises(ValueError, match="OBJECTIVE 'coverage_90'"):
        on.direction_of("coverage_90")


def test_the_search_may_not_choose_on_test(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="the search chooses on 'crps'"):
        exercise(Space(SETTLED), "test_crps", store=Store(tmp_path))


@pytest.mark.parametrize(
    "axis, drawn",
    [("series", Choice(["T1", "T3"])), ("epochs", Int(2, 4))],
)
def test_a_setting_of_the_study_is_never_drawn(
    tmp_path: Path, axis: str, drawn: Choice | Int
) -> None:
    with pytest.raises(ValueError, match=f"SPACE draws '{axis}', a setting"):
        exercise(Space({**SETTLED, axis: drawn}), store=Store(tmp_path))


def test_a_study_runs_from_the_timing_trial_to_the_winner(
    stand_in: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    store = Store(tmp_path, testing=True)
    timed = {**harness.HARNESS.timed, "epochs": 1}
    space = Space({**SETTLED, "epochs": 1, "head": Choice(["gaussian", "quantile"]),
                   "hidden": Int(4, 8)})  # fmt: skip
    on = exercise(space, store=store, timed=timed)
    outcome = on.run()
    timing = StudyLog.load("lesson6-notebook", store)
    assert len(timing.trials(optuna.trial.TrialState.COMPLETE)) == 1
    on.budget()  # a second look at the budget measures nothing again
    assert len(timing.trials()) == 1
    assert outcome.direction == "minimize"
    runs = StudyLog.load(f"{outcome.study}-runs", store)
    logged = {t.user_attrs["role"]: t for t in runs.trials()}
    assert set(logged) == {"baseline", "final"}
    for run in logged.values():
        assert "metrics" not in run.user_attrs and "confusion" not in run.user_attrs
        assert set(run.user_attrs["measures"]) == MEASURES
        assert run.params["series"] == "T1"
        assert run.value == pytest.approx(run.user_attrs["measures"]["crps"], abs=1e-5)
    assert runs.study.user_attrs["minimised"] == sorted(harness.HARNESS.directions)

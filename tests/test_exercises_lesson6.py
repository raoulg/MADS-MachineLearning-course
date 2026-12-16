"""The design, the space, the measures and the trainer of lesson 6's exercise folder, on
a stand-in demand series in place of the one from the hub."""

import importlib.util
import math
import runpy
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import optuna
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from hpo.exercise import Data, Exercise, Questions
from hpo.measure import Fit
from hpo.record import Idea, Store, StudyLog
from hpo.search import Choice, Int, Space

FOLDER = Path(__file__).resolve().parents[1] / "notebooks/6_uncertainty/exercises"


def load(name: str) -> ModuleType:
    # under a name of its own: other lessons' folders have modules called designs and
    # harness too
    spec = importlib.util.spec_from_file_location(
        f"lesson6_{name}", FOLDER / f"{name}.py"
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
electricity = sys.modules["australian_electricity"]
DESIGN, Config, Forecast = designs.DESIGN, designs.Config, designs.Forecast
HISTORY_STEPS, HORIZON_STEPS = harness.HISTORY_STEPS, harness.HORIZON_STEPS
OUT = {"gaussian": 2, "quantile": 10}


def history(n: int = 4) -> torch.Tensor:
    return torch.randn(n, HISTORY_STEPS)


# the design


@pytest.mark.parametrize("head", ["gaussian", "quantile"])
@pytest.mark.parametrize("chosen", list(DESIGN.combinations()), ids=str)
def test_every_combination_gives_a_distribution_per_half_hour(
    head: str, chosen: dict[str, bool]
) -> None:
    model = Forecast(Config(head=head, hidden=8, depth=2, **chosen))
    assert model(history()).shape == (4, HORIZON_STEPS, OUT[head])
    ran = [step.stage for step in DESIGN.trace(model, history())]
    for axis, on in chosen.items():
        assert (axis in ran) == on
    assert head in ran and "naive" in ran


def test_options_name_the_axes_of_the_design() -> None:
    assert DESIGN.options() == ["kernels"]


def test_the_forecast_starts_from_the_naive_day() -> None:
    # with every weight at zero the correction is zero: the middle is the copied day
    model = Forecast(Config(head="quantile", hidden=8))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    x = history()
    out = model(x)
    assert torch.equal(out, x[:, -HORIZON_STEPS:].unsqueeze(-1).expand_as(out))


def test_an_even_kernel_is_refused() -> None:
    with pytest.raises(ValueError, match="kernel_size is odd"):
        Forecast(Config(kernels=True, kernel_size=4))


def test_the_design_script_runs_to_the_end_and_shows_every_combination(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runpy.run_path(str(FOLDER / "designs.py"), run_name="__main__")
    shown = capsys.readouterr().out
    assert "params)" in shown and "quantile" in shown and "kernels" in shown


# the study


def study_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # the handed-out study.py holds placeholders, which pass only under the tester
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    with folder_on_path():
        return load("study")


def test_the_study_searches_or_fixes_every_option_of_the_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = study_module(monkeypatch)
    study.SPACE.check(
        study.DESIGN.options(), study.DESIGN.choices(), study.HARNESS.trainer
    )
    assert set(study.DESIGN.options()) <= set(study.SPACE.axes)
    # the objective is the CRPS on validation, minimised; the settings are fixed
    assert study.OBJECTIVE == "crps"
    assert study.HARNESS.directions[study.OBJECTIVE] == "minimize"
    for key in study.HARNESS.settings:
        assert key in study.SPACE.fixed()


def test_make_model_builds_what_a_drawn_config_chooses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study = study_module(monkeypatch)
    loader: Any = DataLoader(TensorDataset(torch.zeros(1, 1), torch.zeros(1)))
    data = Data(
        loader,
        loader,
        [],
        history(2),
        dims={"steps": HISTORY_STEPS, "horizon": HORIZON_STEPS},
    )
    for head in ("gaussian", "quantile"):
        for chosen in DESIGN.combinations():
            drawn = {"head": head, "hidden": 8, "depth": 1, "lr": 1e-3, **chosen}
            model = study.make_model({"dataset": "electricity", **drawn}, data)
            assert type(model).__name__ == "Forecast"
            assert model(history()).shape == (4, HORIZON_STEPS, OUT[head])


# the measures, on a stand-in series

DAYS = {"train": 40, "val": 12, "cal": 12, "test": 12}


def demand(series: str = "T1", level: float = 5000.0, seed: int = 0) -> object:
    """A series with a daily rhythm and noise, cut into parts of `DAYS` days."""
    steps = harness.HORIZON_STEPS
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
    harness.parts.cache_clear()
    monkeypatch.setattr(harness, "load_demand", lambda series="T1": demand(series))
    yield
    harness.parts.cache_clear()


VALID = {"crps", "mae", "coverage_90", "width_90_mw"}
CORRECTED = {"crps", "coverage_90", "width_90_mw"}
MEASURES = {
    *VALID,
    *(f"test_{m}" for m in VALID),
    *(f"test_{m}_corrected" for m in CORRECTED),
}


def config(head: str = "quantile", **more: object) -> dict:
    return {"dataset": "electricity", "series": "T1", "head": head, "hidden": 8,
            "kernels": False, "kernel_size": 5, "depth": 0, "dropout": 0.0,
            "lr": 1e-2, "epochs": 2, **more}  # fmt: skip


def trained(head: str, **more: object) -> tuple[nn.Module, Data, dict, Fit]:
    cfg = config(head, **more)
    data = harness.HARNESS.data(cfg)
    torch.manual_seed(0)
    model = Forecast(Config(head=head, hidden=8))
    return model, data, cfg, harness.HARNESS.fit(model, data, cfg)


@pytest.mark.parametrize("head", ["gaussian", "quantile"])
def test_fit_trains_until_it_stops_and_logs_every_measure(
    stand_in: None, head: str
) -> None:
    _, _, cfg, fit = trained(head)
    assert fit.confusion is None  # a forecast has no classes
    assert set(fit.measures) == MEASURES
    assert 1 <= len(fit.curves.test_loss) <= cfg["epochs"]
    assert fit.seconds > 0
    for name in ("coverage_90", "test_coverage_90", "test_coverage_90_corrected"):
        assert 0 <= fit.measures[name] <= 1
    assert fit.get("crps") == fit.measures["crps"]
    # one fit is a run of one repeat, with its measures and no confusion
    repeats = fit.as_repeats()
    assert len(repeats) == 1 and repeats.logged() == list(fit.measures)


def test_the_search_never_reads_test_or_the_calibration_year(stand_in: None) -> None:
    model, _, cfg, fit = trained("quantile")
    four = harness.parts_of(cfg)
    other = harness.Parts(
        four.train, four.val, harness.windows(demand(seed=7), "val", stride=harness.DAY),
        harness.windows(demand(seed=9), "test", stride=harness.DAY), four.mean, four.std,
    )  # fmt: skip
    again = harness.measured(model, other, "quantile")
    for name in VALID:
        assert again[name] == fit.measures[name]
    assert again["test_crps"] != fit.measures["test_crps"]


def test_the_correction_holds_its_share_on_the_year_it_was_fitted_on(
    stand_in: None,
) -> None:
    model, _, cfg, _ = trained("gaussian")
    four = harness.parts_of(cfg)
    # with the calibration year as the test year too, the widened 90% interval holds
    # 90% of its truths, up to the interpolation of the quantile of the misses
    same = harness.Parts(four.train, four.val, four.cal, four.cal, four.mean, four.std)
    measured = harness.measured(model, same, "gaussian")
    assert measured["test_coverage_90_corrected"] == pytest.approx(0.9, abs=0.005)


def test_a_gaussian_read_as_quantiles_keeps_its_middle_and_its_interval() -> None:
    out = torch.stack(
        [torch.randn(3, HORIZON_STEPS), torch.rand(3, HORIZON_STEPS) + 0.1], dim=-1
    )
    q = harness.as_quantiles(out, "gaussian")
    assert q.shape == (3, HORIZON_STEPS, 10)
    assert torch.allclose(harness.middle(q, "quantile"), out[..., 0], atol=1e-5)
    lo, hi = harness.interval(out, 0.9, "gaussian")
    q_lo, q_hi = harness.interval(q, 0.9, "quantile")
    assert torch.allclose(lo, q_lo, atol=1e-4) and torch.allclose(hi, q_hi, atol=1e-4)


def test_the_baseline_is_the_naive_distribution_and_trains_nothing(
    stand_in: None,
) -> None:
    base = harness.HARNESS.baseline("electricity")
    cfg = {**base.config, "series": "T1"}
    data = harness.HARNESS.data(cfg)
    model = base.make(data)
    assert not list(model.parameters())
    fit = harness.HARNESS.fit(model, data, cfg)
    assert fit.seconds == 0 and not fit.curves.test_loss
    assert set(fit.measures) == MEASURES
    x, y = harness.parts_of(cfg).val
    # its middle is the copied day
    assert fit.measures["mae"] == pytest.approx(
        float((x[:, -HORIZON_STEPS:] - y).abs().mean())
    )


def test_a_width_is_in_mw_of_its_own_series(
    stand_in: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, data, cfg, fit = trained("quantile")
    # a series at a tenth of the level: the same scaled windows, a tenth of the MW
    harness.parts.cache_clear()
    monkeypatch.setattr(harness, "load_demand", lambda series: demand(series, 500.0))
    small = harness.measured(model, harness.parts_of(cfg), "quantile")
    assert small["crps"] == pytest.approx(fit.measures["crps"], rel=1e-4)
    assert small["width_90_mw"] == pytest.approx(
        fit.measures["width_90_mw"] / 10, rel=1e-3
    )
    params = harness.HARNESS.params(cfg, data)
    assert params["series"] == "T1" and params["n_test"] == data.dims["n_test"]
    assert params["scale_mw"] == pytest.approx(harness.parts_of(cfg).std, abs=0.1)


def test_a_series_or_a_dataset_the_harness_does_not_give_is_refused_by_name(
    stand_in: None,
) -> None:
    with pytest.raises(KeyError, match="series 'T9'"):
        harness.HARNESS.data(config(series="T9"))
    with pytest.raises(KeyError, match="one dataset, 'electricity'"):
        harness.HARNESS.data({"dataset": "mitbih"})


def test_the_baseline_and_the_winner_take_the_same_settings() -> None:
    assert harness.HARNESS.settings == {"series", "epochs"}
    assert harness.HARNESS.settings <= harness.HARNESS.trainer


# the study around the harness


def exercise(
    space: Space, objective: str = "crps", store: Store | None = None
) -> Exercise:
    questions = Questions(
        study="sam-kernels", idea=Idea.of("do kernels lower the crps", author="sam"),
        expects="lower", objective=objective, minutes=1,
    )  # fmt: skip
    make = lambda c, d: DESIGN.build(c)
    return Exercise(
        harness.HARNESS, questions, space, DESIGN, make, FOLDER / "designs.py", store=store
    )  # fmt: skip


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
    monkeypatch.setattr(harness, "TIMED", {**harness.TIMED, "epochs": 1})
    make = lambda c, d: DESIGN.build(c)
    harness.timed(make, store)
    timing = StudyLog.load(harness.NOTEBOOK, store)
    assert len(timing.trials(optuna.trial.TrialState.COMPLETE)) == 1
    harness.timed(make, store)  # a second call measures nothing again
    assert len(timing.trials()) == 1

    space = Space({**SETTLED, "epochs": 1, "head": Choice(["gaussian", "quantile"]),
                   "hidden": Int(4, 8)})  # fmt: skip
    outcome = exercise(space, store=store).run()
    assert outcome.direction == "minimize"
    runs = StudyLog.load(f"{outcome.study}-runs", store)
    logged = {t.user_attrs["role"]: t for t in runs.trials()}
    assert set(logged) == {"baseline", "final"}
    for run in logged.values():
        assert "metrics" not in run.user_attrs and "confusion" not in run.user_attrs
        assert set(run.user_attrs["measures"]) == MEASURES
        assert run.params["series"] == "T1"
        assert run.value == pytest.approx(run.user_attrs["measures"]["crps"], abs=1e-5)
    assert runs.study.user_attrs["minimised"] == sorted(harness.MINIMISED)

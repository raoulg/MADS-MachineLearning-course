"""The runs of a lesson's exercise notebook: single runs and one handed-out search, each
logged to Optuna and kept as a row."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import optuna
import torch
from loguru import logger
from torch import nn

from hpo.exercise.harness import Data, Harness
from hpo.measure.architecture import Architecture
from hpo.measure.metrics import Direction, MetricName
from hpo.measure.training import Fit
from hpo.record.ideas import Idea
from hpo.record.runs import Role, RunRecord, StudyLog
from hpo.record.store import Store
from hpo.search.space import Config, Space

# builds the model of a config on the data of that config
Make = Callable[[Config, Data], nn.Module]
# one run as the notebook reads it: its name, its scores, its size, its config
Row = dict[str, Any]


def quiet_logs() -> None:
    """Print what a run found, not the progress of every download and every trial."""
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    optuna.logging.set_verbosity(optuna.logging.WARNING)


class NotebookRuns:
    """The runs of the exercise notebook in a lesson's harness, under the course's idea "lesson <N> as
    handed out": `run` logs one run to the study `lesson<N>-notebook-runs`, `search`
    draws trials in the study `lesson<N>-notebook`, and both keep their rows in
    `artefacts/lesson<N>/notebook_runs.json`."""

    def __init__(
        self,
        harness: Harness,
        objective: MetricName,
        seed: int,
        store: Store | None = None,
    ) -> None:
        self.harness = harness
        self.objective = objective
        self.seed = seed
        self.store = store or Store.default()
        self.name = f"lesson{harness.lesson}-notebook"
        directions: Mapping[str, Direction] = getattr(harness, "directions", {})
        # the measures the harness minimises
        self.minimised = sorted(m for m, d in directions.items() if d == "minimize")
        self.idea = Idea.handed_out(lesson=harness.lesson)
        quiet_logs()

    @cached_property
    def runs(self) -> StudyLog:
        """The study of the runs that are no trials of a search."""
        return StudyLog.runs(
            name=f"{self.name}-runs",
            idea=self.idea,
            objective=self.objective,
            minimised=self.minimised,
            choices=self.harness.choices,
            store=self.store,
        )

    def results(self) -> Path:
        """The file every row is kept in, by name."""
        name = "notebook_runs-test.json" if self.store.testing else "notebook_runs.json"
        return self.store.root.parent / f"lesson{self.harness.lesson}" / name

    def stored(self) -> dict[str, Row]:
        path = self.results()
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def keep(self, rows: Sequence[Row]) -> None:
        kept = self.stored() | {row["name"]: row for row in rows}
        self.results().parent.mkdir(parents=True, exist_ok=True)
        self.results().write_text(json.dumps(kept), encoding="utf-8")

    def run(
        self, name: str, config: Config, role: Role, experiment: str, make: Make
    ) -> Row:
        """One run of `config` from the seed: trained by the harness, measured, logged
        and kept under `name`. Its row holds the scores, the size, the curves, the
        config and the sizes of its data."""
        data = self.harness.data(config)
        torch.manual_seed(self.seed)
        model = make(config, data)
        start = time.time()
        fit = self.harness.fit(model, data, config)
        seconds = time.time() - start
        architecture = Architecture.of(model, data.example)
        self.runs.log(
            name=name,
            role=role,
            results=fit.as_repeats(),
            dataset=str(config.get("dataset")),
            params=self.harness.params(config, data),
            architecture=architecture,
        )
        scores = fit.scores()
        curve: list[float] = getattr(fit.curves, self.objective)
        row: Row = {
            **config,
            **data.dims,
            "name": name,
            "experiment": experiment,
            "macro_f1": scores.macro_f1,
            "accuracy": scores.accuracy,
            "f1": scores.f1,
            "flops": architecture.flops_per_image,
            "n_params": architecture.n_params,
            "kept_epoch": fit.kept_epoch or len(curve),
            "epochs_run": len(curve),
            "seconds": seconds,
            "curve": curve,
            "train_loss": fit.curves.train_loss,
        }
        self.keep([row])
        return row

    def search(
        self, space: Space, n_trials: int, make: Make, experiment: str
    ) -> list[Row]:
        """`n_trials` trials drawn at random from `space`, each trained by the harness
        and logged with its size. Their rows hold the objective, the size, the drawn
        config and the sizes of its data. The objective is a metric of the confusion or
        a measure of the harness."""
        log = StudyLog.search(
            name=self.name,
            space=space,
            idea=self.idea,
            objective=self.objective,
            minimised=self.minimised,
            attrs={"origin": "notebook"},
            sampler=optuna.samplers.RandomSampler(),
            pruner=optuna.pruners.NopPruner(),
            store=self.store,
        )
        dims: dict[int, dict[str, int]] = {}  # per trial of this search, its data

        def run_trial(trial: optuna.Trial) -> float:
            config = space.draw(trial)
            data = self.harness.data(config)
            dims[trial.number] = data.dims
            model = make(config, data)
            seen = Fit()

            def to_optuna(epoch: int, fit: Fit) -> None:
                trial.report(fit.get(self.objective), epoch)

            try:
                seen = self.harness.fit(model, data, config, to_optuna)
                return seen.get(self.objective)
            finally:
                log.record(
                    trial,
                    RunRecord(
                        role="trial",
                        dataset=str(config.get("dataset")),
                        config=config,
                        fixed=space.fixed(),
                        train_seconds=seen.seconds,
                        curves=seen.curves,
                        scores=seen.confusion.scores() if seen.confusion else None,
                        confusion=seen.confusion,
                        measures=seen.measures,
                        extra={**data.dims, **seen.kept()},
                    ),
                    Architecture.of(model, data.example),
                )

        # no progress bar: a saved notebook keeps it at its first frame
        log.study.optimize(run_trial, n_trials=n_trials)
        done = log.trials(optuna.trial.TrialState.COMPLETE)
        rows: list[Row] = [
            {
                **dims[t.number],
                **t.params,
                "name": f"trial {t.number}",
                "experiment": experiment,
                self.objective: t.value,
                "flops": t.user_attrs["flops_per_image"],
                "seconds": t.user_attrs.get("train_seconds"),
            }
            for t in done
            if t.number in dims
        ]
        self.keep(rows)
        return rows

    def timed(self, config: Config, make: Make) -> None:
        """Measure once on this machine what one trial costs: one trial of `config`,
        which a study reads its budget from. A store that holds a finished trial
        already is left as it is."""
        try:
            StudyLog.load(self.name, self.store).seconds_per_trial()
            return
        except ValueError:
            pass
        print(
            "budget   : one trial of the handed-out design measures what a trial costs"
        )
        self.search(Space(config), 1, make, "timing")

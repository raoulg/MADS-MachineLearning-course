"""The study of an exercise, the same in every lesson: a baseline, a search over a design
of the student's own, the winner rerun, and the difference with the baseline in points.

A lesson says what is its own in a `Harness` (`hpo.exercise.harness`). Every lesson's
`exercises/study.py` is then the student's answers (`Questions`), a space, a design, and
one call. The design is a function `build(config, **sizes)` (`hpo.exercise.design`):

    Exercise(HARNESS, QUESTIONS, SPACE, build).run()

or a `vectormesh.design.Design`, with the function that builds its model on the data of
a config and the script it is written in:

    Exercise(HARNESS, QUESTIONS, SPACE, DESIGN, make_model, Path(designs.__file__)).run()

The search goes to the study `lesson<N>-study-<study>`, the baseline and the winner to
`lesson<N>-study-<study>-runs`.

The objective is a metric of the confusion, which the search maximises, or a measure the
harness takes of a trained model (`Fit.measures`) and names in its optional
`directions`, with the way it is better: lesson 6 minimises the CRPS of its forecasts.
"""

from __future__ import annotations

import re
import time
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path

import optuna
import pandas as pd
from notebooktester import param
from pydantic import BaseModel, ConfigDict, field_validator
from torch import nn
from vectormesh.design import Design

from hpo.exercise.design import Build, FunctionDesign
from hpo.exercise.harness import Baseline, Data, Harness
from hpo.exercise.notebook import NotebookRuns
from hpo.measure.architecture import Architecture
from hpo.measure.compare import Comparison
from hpo.measure.metrics import (
    OBJECTIVES,
    Direction,
    MetricName,
    Repeats,
    is_share,
    lower_is_better,
)
from hpo.measure.training import Fit, repeat
from hpo.record.ideas import IDEA_PLACEHOLDER, STUDY_PLACEHOLDER, Idea, study_name
from hpo.record.runs import DesignScript, RunRecord, StudyLog
from hpo.record.store import Store, under_tester
from hpo.search.budget import Budget
from hpo.search.space import Choice, Config, Space

EXPECTS_PLACEHOLDER = "say what you expect, and why"

# builds the model a drawn config chooses, on the data of that config
MakeModel = Callable[[Config, Data], nn.Module]


class StudyFile(BaseModel):
    """The answers of a student as `exercises/study.toml` holds them, before a study
    runs. A key the student has not answered yet is empty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study: str = ""
    idea: str = ""
    builds_on: str | list[str] = ""  # the name of an idea, or several
    expects: str = ""
    objective: MetricName
    minutes: float

    @classmethod
    def read(cls, path: Path) -> StudyFile:
        """The study file at `path`; a `ValueError` names a key it does not know."""
        with path.open("rb") as file:
            return cls.model_validate(tomllib.load(file))

    def unanswered(self) -> list[str]:
        """The questions that are still empty."""
        asked = {"study": self.study, "idea": self.idea, "expects": self.expects}
        return [key for key, answer in asked.items() if not answer.strip()]


class Questions(BaseModel):
    """What the student answers before anything runs: in `exercises/study.toml`, read
    with `Questions.read`."""

    model_config = ConfigDict(frozen=True)

    # your first name and what the study studies: "sam-gate-on-eurosat"
    study: str
    # what it investigates, and the idea of the class it builds on
    idea: Idea
    # what you expect to happen, and why: one line, written before you run
    expects: str
    # the metric the search maximises (or, for a measure, searches the way the harness
    # says); every run logs them all
    objective: MetricName = "accuracy"
    # the time you give the study on this machine
    minutes: float

    @field_validator("study")
    @classmethod
    def _named(cls, name: str) -> str:
        return study_name(name)

    @field_validator("expects")
    @classmethod
    def _said(cls, expects: str) -> str:
        said = expects.strip()
        if not said or (said == EXPECTS_PLACEHOLDER and not under_tester()):
            raise ValueError(
                "EXPECTS: say in one line what you expect to happen and why, before "
                f"you run, instead of {EXPECTS_PLACEHOLDER!r}"
            )
        return said

    @classmethod
    def read(cls, path: Path, lesson: int) -> Questions:
        """The answers in the study file `path` of `lesson`, for the entry point of a
        study. An idea that names no `builds_on` builds on the lesson as handed out. A
        file a study cannot start from ends the program with what is wrong in it: a
        question still empty, a key it does not know, a name that is not a study name.
        Under notebooktester the placeholders stand in for empty questions."""
        try:
            return cls._read(path, lesson)
        except ValueError as error:
            raise SystemExit(f"{path}: {error}") from None

    @classmethod
    def _read(cls, path: Path, lesson: int) -> Questions:
        said = StudyFile.read(path)
        missing = said.unanswered()
        if missing and not under_tester():
            raise ValueError(
                f"no answer yet for {', '.join(missing)}, and a study starts from "
                "them: fill them in and run the study again"
            )
        idea = Idea.of(
            said.idea or IDEA_PLACEHOLDER,
            builds_on=said.builds_on or Idea.handed_out(lesson).name,
        )
        return cls(
            study=said.study or STUDY_PLACEHOLDER,
            idea=idea,
            expects=said.expects or EXPECTS_PLACEHOLDER,
            objective=said.objective,
            minutes=said.minutes,
        )


class Outcome(BaseModel):
    """What a study found, as data."""

    study: str
    objective: MetricName
    direction: Direction = "maximize"
    budget: Budget
    best: Config
    baseline: Comparison
    winner: Comparison


class Exercise:
    """One study of a student, over `design` with `space`, in a lesson's harness.

    The cost of a trial is measured on the search study `like`, `lesson<N>-notebook` by
    default: the handed-out search of the lesson's exercise notebook. A lesson without
    such a notebook gives `timed`, the config of one trial that measures the cost on
    this machine before the first study."""

    def __init__(
        self,
        harness: Harness,
        questions: Questions,
        space: Space,
        design: Design | Build,
        make_model: MakeModel | None = None,
        design_file: Path | None = None,
        *,
        pruner: optuna.pruners.BasePruner | None = None,
        sampler: optuna.samplers.BaseSampler | None = None,
        like: str | None = None,
        timed: Config | None = None,
        store: Store | None = None,
    ) -> None:
        self.harness = harness
        self.questions = questions
        self.space = space
        if isinstance(design, Design):
            if make_model is None or design_file is None:
                raise TypeError(
                    "Exercise: a vectormesh Design comes with make_model, which builds "
                    "its model on the data of a config, and design_file, its script"
                )
            self.design: Design | FunctionDesign = design
        else:
            self.design = FunctionDesign(design)
            make_model = make_model or self.design.model
            design_file = design_file or self.design.file()
        self.make_model = make_model
        self.script = DesignScript.read(design_file)
        self.pruner = pruner
        self.sampler = sampler
        self.store = store or Store.default()
        self.like = like or f"lesson{harness.lesson}-notebook"
        self.timed = timed
        # The tester's run of a script keeps a study of its own: under notebooktester
        # the placeholder names the notebook's own study as well, which holds another
        # space.
        testing = "-script" if self.store.testing else ""
        self.name = f"lesson{harness.lesson}-study-{questions.study}{testing}"
        directions: Mapping[str, Direction] = getattr(harness, "directions", {})
        # the measures the harness minimises, carried by both studies as data
        self.minimised = sorted(m for m, d in directions.items() if d == "minimize")
        self.direction = self.direction_of(questions.objective)
        settings: frozenset[str] = getattr(harness, "settings", frozenset())
        drawn = sorted(set(space.searched()) & settings)
        if drawn:
            raise ValueError(
                f"SPACE draws {drawn[0]!r}, a setting of the study: give it one value "
                f"({drawn[0]!r}: 2.0), since a study is read at the settings it fixes"
            )

    @property
    def objective(self) -> MetricName:
        return self.questions.objective

    def direction_of(self, objective: MetricName) -> Direction:
        """The way `objective` is better: up for a metric of the confusion and for a
        measure the harness does not minimise (`lower_is_better`). A `ValueError` names
        the objectives there are."""
        directions: Mapping[str, Direction] = getattr(self.harness, "directions", {})
        if objective.startswith("test_"):
            raise ValueError(
                f"OBJECTIVE {objective!r} is counted on the test part, which is read "
                f"once for the winner; the search chooses on {objective[5:]!r}"
            )
        if objective in OBJECTIVES or objective in directions:
            lower = lower_is_better(objective, self.minimised)
            return "minimize" if lower else "maximize"
        raise ValueError(
            f"OBJECTIVE {objective!r}: the study searches one of "
            f"{[*OBJECTIVES, *directions]}"
        )

    def budget(self) -> Budget:
        if self.timed is not None:
            notebook = NotebookRuns(self.harness, self.objective, 0, self.store)
            notebook.timed(self.timed, self.make_model)
        try:
            like = StudyLog.load(self.like, self.store)
            return Budget.at(
                self.questions.minutes,
                like.seconds_per_trial(self.harness.epochs),
                like.name,
                space=self.space,
                epochs=self.harness.epochs,
                repeats=self.harness.repeats,
            )
        except ValueError as error:
            measured = re.match(r"lesson(\d+)", self.like)
            lesson = measured.group(1) if measured else self.harness.lesson
            raise ValueError(
                f"budget: run Part 1 of lesson {lesson}'s exercise notebook on this "
                f"machine first; it measures what one trial costs here ({error})"
            ) from None

    def repeats(
        self, make: Callable[[], nn.Module], data: Data, config: Config
    ) -> Repeats:
        return repeat(
            make,
            lambda model: self.harness.fit(model, data, config),
            self.harness.repeats,
        )

    def baselines(self) -> dict[str, tuple[Baseline, Data, Repeats]]:
        """The baseline of every dataset the space can draw, measured before the search.
        A harness that names `settings` (keys of its trainer, such as the series a
        forecast is made for) has the baseline run with the values the space fixes for
        them, so the baseline and the winner are measured alike."""
        drawn = self.space.get("dataset")
        datasets = drawn.choices if isinstance(drawn, Choice) else [drawn]
        settings: frozenset[str] = getattr(self.harness, "settings", frozenset())
        shared = {k: v for k, v in self.space.fixed().items() if k in settings}
        out = {}
        for dataset in map(str, datasets):
            base = self.harness.baseline(dataset)
            base = Baseline(config={**base.config, **shared}, make=base.make)
            data = self.harness.data(base.config)
            make = base.make
            out[dataset] = (
                base,
                data,
                self.repeats(
                    lambda make=make, data=data: make(data), data, base.config
                ),
            )
            print(f"baseline : measured on {dataset}")
        return out

    def trial(self, search: StudyLog) -> Callable[[optuna.Trial], float]:
        """What the search calls once per trial: draw a config, build it, train it with
        the harness, report the objective after every epoch, and return it after the
        last. A pruned trial is recorded as well, with the epochs it ran."""

        # a measure is taken once training ends, so a trial on one reports no value
        # per epoch, and no pruner can stop it early
        per_epoch = self.objective in OBJECTIVES

        def run_trial(trial: optuna.Trial) -> float:
            config = self.space.draw(trial)
            data = self.harness.data(config)
            model = self.make_model(config, data)
            seen = Fit()

            # every epoch reaches the store, and the study's pruner can stop a trial
            # that is behind the others
            def to_optuna(epoch: int, fit: Fit) -> None:
                nonlocal seen
                seen = fit
                if not per_epoch:
                    return
                trial.report(fit.scores().get(self.objective), epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            try:
                seen = self.harness.fit(model, data, config, to_optuna)
                return seen.get(self.objective)
            finally:
                search.record(
                    trial,
                    RunRecord(
                        role="trial",
                        dataset=str(config.get("dataset")),
                        config=config,
                        fixed=self.space.fixed(),
                        train_seconds=seen.seconds,
                        curves=seen.curves,
                        scores=seen.confusion.scores() if seen.confusion else None,
                        confusion=seen.confusion,
                        measures=seen.measures,
                        # what the harness logs of a run besides its config: the
                        # sizes of its data, the training settings no axis names
                        extra={
                            **{
                                k: v
                                for k, v in self.harness.params(config, data).items()
                                if k not in config
                            },
                            **seen.kept(),
                        },
                    ),
                    Architecture.of(model, data.example),
                    self.script,
                )

        return run_trial

    def run(self) -> Outcome:
        """Check the space, turn the minutes into trials, measure the baselines, search,
        rerun the winner, log baseline and winner, and print what it found."""
        design = self.design
        self.space.check(design.options(), design.choices(), self.harness.trainer)
        budget = self.budget()
        n_trials = param(budget.n_trials, test=2)
        print(f"budget   : {budget}")
        if n_trials == 0:
            raise ValueError(
                f"budget: {budget.minutes} minutes hold no trial on this machine once the "
                "baseline and the winner are set aside; give the study more minutes or "
                "fewer epochs"
            )
        baselines = self.baselines()

        idea = self.questions.idea
        search = StudyLog.search(
            self.name,
            self.space,
            idea,
            self.objective,
            minimised=self.minimised,
            sampler=self.sampler,
            pruner=self.pruner,
            attrs={
                "origin": "study",
                "study": self.questions.study,
                "budget": {**budget.model_dump(), "n_trials": n_trials},
                # a study over a design of your own never searches the handed-out space
                "space_is_default": False,
                "expects": self.questions.expects,
            },
            store=self.store,
        )
        # The study's finished trials count toward its budget: run again and the search
        # goes on where it stopped, with as many trials as MINUTES still holds.
        finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        before = 0 if self.store.testing else len(search.trials(*finished))
        left = max(0, n_trials - before)
        if before:
            print(f"resume   : {before} of {n_trials} trials ran before; {left} left")
        # the search gets the seconds the budget gave its trials, so a machine slower
        # than measured stops on time instead of running every trial
        seconds = left * budget.seconds_per_trial
        start = time.time()
        stopped = False
        try:
            if left:
                search.optimize(self.trial(search), left, timeout=seconds)
        except KeyboardInterrupt:
            stopped = True
            print(
                "\nstopped  : you stopped the search; the winner is rerun from the "
                "trials so far (Ctrl-C again stops it all)"
            )
        took = time.time() - start
        ran = len(search.trials(*finished)) - before
        done = search.trials(optuna.trial.TrialState.COMPLETE)
        if not done:
            raise ValueError(
                "search: no trial finished, so there is no winner to rerun; run make "
                "study again to go on, or give the study more minutes"
            )
        print(f"{ran} trials in {took:.0f}s; {len(done)} finished in all")
        if ran < left:
            why = (
                "before you stopped it"
                if stopped
                else f"in the time they were given (about {took / max(ran, 1):.0f}s a "
                f"trial against {budget.seconds_per_trial:.0f}s measured)"
            )
            print(
                f"time     : {ran} of {left} trials ran {why}; the trials are kept, "
                f"and make study runs the {left - ran} left"
            )
        table = pd.DataFrame([{self.objective: t.value, **t.params} for t in done])
        lowest_first = self.direction == "minimize"
        print(
            table.sort_values(self.objective, ascending=lowest_first)
            .head(6)
            .to_string(index=False)
        )

        best = search.best()
        runs = StudyLog.runs(
            f"{self.name}-runs", idea, self.objective, minimised=self.minimised,
            choices=self.harness.choices, store=self.store,
        )  # fmt: skip
        base, base_data, base_runs = baselines[str(best.get("dataset"))]
        runs.log(
            "baseline",
            "baseline",
            base_runs,
            params=self.harness.params(base.config, base_data),
            dataset=str(base.config.get("dataset")),
            architecture=Architecture.of(base.make(base_data), base_data.example),
            design=self.script,
        )
        data = self.harness.data(best)
        win_runs = self.repeats(lambda: self.make_model(best, data), data, best)
        runs.log(
            "winner",
            "final",
            win_runs,
            params=self.harness.params(best, data),
            dataset=str(best.get("dataset")),
            architecture=Architecture.of(self.make_model(best, data), data.example),
            design=self.script,
            attrs={"search_space": self.space.line()},
        )

        share = is_share(self.objective)
        baseline = Comparison.of(
            f"baseline on {best.get('dataset')}",
            base_runs.values(self.objective),
            share=share,
        )
        winner = Comparison.of(
            "your search winner",
            win_runs.values(self.objective),
            versus=base_runs.values(self.objective),
            share=share,
        )
        better = "lower" if self.direction == "minimize" else "higher"
        print()
        print("winner   :", {k: v for k, v in best.items() if k != "epochs"})
        print(f"objective: {self.objective} ({better} is better)")
        print(baseline)
        print(winner)
        print(f"\nthe winner against the baseline: {winner.difference()}")
        print(f"idea     : {idea}")
        print(f"studies  : {self.name}, {self.name}-runs  (make optuna-dashboard)")
        return Outcome(
            study=self.name,
            objective=self.objective,
            direction=self.direction,
            budget=budget,
            best=best,
            baseline=baseline,
            winner=winner,
        )

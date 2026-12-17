"""Every metric of a classification run, from one confusion matrix over the whole test set.

A run logs all of them, whatever its study searches: a question a student asks later
(does the gate help the rare class?) is then answered by runs that are already shared.
It logs the confusion matrix itself as well, so a metric that counts (balanced accuracy,
Cohen's kappa) can be added later: from every run in the student's own store, and in the
class repository from the `final` run of a study, the one run that submits its matrix.

    accuracy       the fraction of test rows predicted right
    macro_recall   the mean over the classes of each class's recall: every class counts
                   as much, however rare it is
    macro_f1       the mean over the classes of each class's F1: every class counts as
                   much, and a class is only high when it is both found and predicted right
    recall         per class: of the rows of that class, the fraction predicted as it
    precision      per class: of the rows predicted as that class, the fraction that is it
                   (0 for a class that is never predicted)
    f1             per class: the harmonic mean of the two

A lesson may measure more on a trained model than its confusion, or measure it without
one: lesson 6 forecasts a distribution and scores it with its CRPS, its error and the
coverage of its intervals. Those numbers are a run's measures (`Repeats.measures`), each under a name of its own (`MEASURE_NAME`); a
measure is not bounded to 0 and 1, and a study may search one, minimising or
maximising it (`Direction`).

A class without rows in the test set has no recall and no F1: it is left out of `recall`,
`f1` and the means of `macro_recall` and `macro_f1`, rather than counted as 0. It keeps its precision,
since a model can still predict it.

The confusion is counted over the whole test set at once. An average of per-batch values
is not the same number for macro recall, precision or F1, because a batch holds few rows
of a rare class, so these are never averaged over batches.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, get_args

import numpy as np
import torch
from beartype import beartype
from jaxtyping import jaxtyped
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn

from hpo.measure.tensors import Batch, Counts, Labels, PerRepeat, Targets

# The metrics with one value for the whole test set; one of them is a study's objective.
Objective = Literal["accuracy", "macro_recall", "macro_f1"]
OBJECTIVES: tuple[Objective, ...] = get_args(Objective)
# The metrics with one value per class.
PerClass = Literal["recall", "precision", "f1"]
PER_CLASS: tuple[PerClass, ...] = get_args(PerClass)
# A scalar (`macro_recall`), one class of a metric per class (`recall/F`), or a measure
# (`total_cost`).
MetricName = str
# The way a study's objective is better: every metric of the confusion is maximised; a
# measure says its own way.
Direction = Literal["maximize", "minimize"]
# The name of a measure: lowercase letters, digits and underscores.
MEASURE_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
DECIMALS = 5


def is_share(name: MetricName) -> bool:
    """True for a metric of the confusion, a share between 0 and 1 that a difference
    reads in points; False for a measure, read in its own units."""
    head, _, cls = name.partition("/")
    return (head in OBJECTIVES and not cls) or (head in PER_CLASS and bool(cls))


def lower_is_better(metric: MetricName, minimised: Iterable[str]) -> bool:
    """True when a lower `metric` is the better one: a measure that the studies name as
    minimised (`minimised`, the study attr of that name). A metric of the confusion is
    always better higher."""
    return not is_share(metric) and metric in set(minimised)


def check_measures(measures: Mapping[str, float]) -> None:
    """A `ValueError` for a measure whose name is no `MEASURE_NAME` or that shadows a
    metric of the confusion."""
    for name in measures:
        if not MEASURE_NAME.fullmatch(name) or name in OBJECTIVES or name in PER_CLASS:
            raise ValueError(
                f"measure {name!r}: a measure is named in lowercase letters, digits and "
                f"underscores, and is none of the metrics of the confusion"
            )


class Scores(BaseModel):
    """Every metric of one run, or the mean or the spread of them over its repeats."""

    model_config = ConfigDict(frozen=True)

    accuracy: float
    macro_recall: float
    macro_f1: float
    recall: dict[str, float]
    precision: dict[str, float]
    f1: dict[str, float]

    def get(self, name: MetricName) -> float:
        """One metric: `scores.get("macro_recall")`, `scores.get("recall/F")`."""
        head, _, cls = name.partition("/")
        if head in OBJECTIVES and not cls:
            return getattr(self, head)
        if head in PER_CLASS and cls in getattr(self, head):
            return getattr(self, head)[cls]
        raise KeyError(f"no metric {name!r} in {self.names()}")

    def names(self) -> list[MetricName]:
        """Every metric by the name `get` takes."""
        return [*OBJECTIVES, *(f"{m}/{c}" for m in PER_CLASS for c in getattr(self, m))]

    def scalars(self) -> dict[Objective, float]:
        return {m: getattr(self, m) for m in OBJECTIVES}

    def rounded(self) -> Scores:
        """The same scores to `DECIMALS` decimals, as a run logs them."""
        return Scores(
            **{m: round(v, DECIMALS) for m, v in self.scalars().items()},
            **{
                m: {c: round(v, DECIMALS) for c, v in getattr(self, m).items()}
                for m in PER_CLASS
            },
        )


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with 0 where den is 0 (a class with no rows, or never predicted)."""
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


class Confusion(BaseModel):
    """The confusion matrix of a run, under the names of its classes: row = the true
    class, column = the predicted class."""

    model_config = ConfigDict(frozen=True)

    classes: list[str]
    counts: list[list[int]]

    @model_validator(mode="after")
    def _square(self) -> Confusion:
        n = len(self.classes)
        if len(self.counts) != n or any(len(row) != n for row in self.counts):
            raise ValueError(f"a confusion of {n} classes is {n} x {n} counts")
        return self

    @classmethod
    @jaxtyped(typechecker=beartype)
    def of(cls, labels: Labels, predicted: Labels, classes: Sequence[str]) -> Confusion:
        """The confusion of the predictions `predicted` against the labels `labels`,
        both class indices into `classes`."""
        n = len(classes)
        flat = labels.long().cpu() * n + predicted.long().cpu()
        counts = torch.bincount(flat, minlength=n * n).reshape(n, n)
        return cls(classes=[str(c) for c in classes], counts=counts.tolist())

    def matrix(self) -> Counts:
        return np.asarray(self.counts, dtype=np.int64).reshape(
            len(self.classes), len(self.classes)
        )

    def __add__(self, other: Confusion) -> Confusion:
        """The counts of two runs on the same classes together."""
        if other.classes != self.classes:
            raise ValueError("only confusions of the same classes add up")
        return Confusion(
            classes=self.classes, counts=(self.matrix() + other.matrix()).tolist()
        )

    def scores(self) -> Scores:
        matrix = self.matrix()
        hit = np.diag(matrix).astype(float)
        support = matrix.sum(axis=1)
        recall = _ratio(hit, support)
        precision = _ratio(hit, matrix.sum(axis=0))
        f1 = _ratio(2 * precision * recall, precision + recall)
        present = support > 0

        def per_class(values: np.ndarray, only_present: bool) -> dict[str, float]:
            return {
                name: float(v)
                for name, v, keep in zip(self.classes, values, present, strict=True)
                if keep or not only_present
            }

        return Scores(
            accuracy=float(hit.sum() / max(1, matrix.sum())),
            # a class without test rows has no recall to average
            macro_recall=float(recall[present].mean()) if present.any() else 0.0,
            macro_f1=float(f1[present].mean()) if present.any() else 0.0,
            recall=per_class(recall, only_present=True),
            precision=per_class(precision, only_present=False),
            f1=per_class(f1, only_present=True),
        )


@jaxtyped(typechecker=beartype)
def labels_of(targets: Targets) -> Labels:
    """Class indices from a batch of targets: one-hot rows, or indices already."""
    return targets.argmax(dim=-1) if targets.ndim > 1 else targets.long()


class Scorer:
    """The confusion of a model on one test loader: `Scorer(test_dl, classes)(model)`."""

    def __init__(self, batches: Iterable[Batch], classes: Sequence[str]) -> None:
        self.batches = batches
        self.classes = [str(c) for c in classes]

    @jaxtyped(typechecker=beartype)
    def predict(self, model: nn.Module) -> tuple[Labels, Labels]:
        """(labels, predictions) of `model` over every batch, in eval mode and without
        gradients; the model's mode is restored afterwards."""
        training = model.training
        device = next((p.device for p in model.parameters()), torch.device("cpu"))
        truth, guess = [], []
        try:
            model.eval()
            with torch.no_grad():
                for x, y in self.batches:
                    if isinstance(x, tuple | list):
                        x = type(x)(part.to(device) for part in x)
                    else:
                        x = x.to(device)
                    guess.append(model(x).argmax(dim=-1).cpu())
                    truth.append(labels_of(y).cpu())
        finally:
            model.train(training)
        return torch.cat(truth), torch.cat(guess)

    def __call__(self, model: nn.Module) -> Confusion:
        truth, guess = self.predict(model)
        return Confusion.of(truth, guess, self.classes)


class Repeats(BaseModel):
    """The repeats of one run, each from other random weights: the confusion of every
    repeat, the mean seconds a repeat spent in training steps, and, when the lesson
    measures more than the confusion, the measures of every repeat. A lesson whose model
    gives no classes (a forecast) has measures only, and no confusion."""

    model_config = ConfigDict(frozen=True)

    runs: list[Confusion]
    seconds: float
    measures: list[dict[str, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _some(self) -> Repeats:
        if not self.runs and not self.measures:
            raise ValueError("a run has at least one repeat")
        if any(r.classes != self.runs[0].classes for r in self.runs):
            raise ValueError("the repeats of a run are scored on the same classes")
        if self.measures:
            if self.runs and len(self.measures) != len(self.runs):
                raise ValueError("a run with measures has them for every repeat")
            if any(set(m) != set(self.measures[0]) for m in self.measures):
                raise ValueError("every repeat of a run has the same measures")
            check_measures(self.measures[0])
        return self

    def __len__(self) -> int:
        return len(self.runs) or len(self.measures)

    @property
    def counted(self) -> bool:
        """True when every repeat has a confusion, so the metrics of the confusion exist."""
        return bool(self.runs)

    def scores(self) -> list[Scores]:
        return [r.scores() for r in self.runs]

    def measured(self) -> list[str]:
        """The names of the measures, in the order the lesson gives them."""
        return list(self.measures[0]) if self.measures else []

    def logged(self) -> list[MetricName]:
        """The scalar metrics: a run with its confusion logs them all, and its measures."""
        return [*(OBJECTIVES if self.counted else []), *self.measured()]

    def values(self, name: MetricName = "accuracy") -> PerRepeat:
        """One metric of every repeat: `repeats.values("recall/F")`,
        `repeats.values("total_cost")`."""
        if name in self.measured():
            return np.array([m[name] for m in self.measures], dtype=float)
        return np.array([s.get(name) for s in self.scores()], dtype=float)

    def mean(self) -> Scores:
        return self._over(spread=False)

    def std(self) -> Scores:
        """The spread over the repeats, in the shape of the scores."""
        return self._over(spread=True)

    def measures_mean(self) -> dict[str, float]:
        """Every measure, the mean over the repeats; its spread is logged as every
        scalar's is, under `<measure>_std`."""
        return {m: float(self.values(m).mean()) for m in self.measured()}

    def confusion(self) -> Confusion:
        """The counts of every repeat together."""
        total = self.runs[0]
        for run in self.runs[1:]:
            total = total + run
        return total

    def _over(self, spread: bool) -> Scores:
        scores = self.scores()
        first = scores[0]

        def of(name: MetricName) -> float:
            values = np.array([s.get(name) for s in scores], dtype=float)
            return float(values.std() if spread else values.mean())

        return Scores(
            **{m: of(m) for m in OBJECTIVES},
            **{m: {c: of(f"{m}/{c}") for c in getattr(first, m)} for m in PER_CLASS},
        )


class Scalars(BaseModel):
    """The repeats of a run that has the scalar metrics only, such as a nearest
    neighbour floor or a run scored by a trainer's own accuracy."""

    model_config = ConfigDict(frozen=True)

    accuracy: list[float] | None = None
    macro_recall: list[float] | None = None
    macro_f1: list[float] | None = None
    seconds: float = 0.0

    @model_validator(mode="after")
    def _some(self) -> Scalars:
        given = [getattr(self, m) for m in OBJECTIVES if getattr(self, m) is not None]
        if not given or not all(given):
            raise ValueError(f"Scalars: give one or more of {OBJECTIVES}, per repeat")
        if len({len(v) for v in given}) > 1:
            raise ValueError("Scalars: every metric has one value per repeat")
        return self

    def __len__(self) -> int:
        return len(next(getattr(self, m) for m in OBJECTIVES if getattr(self, m)))

    def logged(self) -> list[MetricName]:
        return [m for m in OBJECTIVES if getattr(self, m) is not None]

    def values(self, name: MetricName = "accuracy") -> PerRepeat:
        if name not in self.logged():
            raise KeyError(f"no metric {name!r}: this run logs {self.logged()}")
        return np.array(getattr(self, name), dtype=float)


# What a run logged, per repeat: every metric, or the scalars alone.
Results = Repeats | Scalars

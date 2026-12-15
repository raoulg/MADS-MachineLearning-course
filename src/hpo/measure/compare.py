"""A set of repeats as its mean and spread, and against another set, the difference of
their means."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from hpo.measure.tensors import PerRepeat


class Comparison(BaseModel):
    """The mean and spread of `name`'s repeats; against another set, also the difference
    of the means: in points for a share (`share`, a metric of the confusion), in the
    metric's own units for a measure."""

    model_config = ConfigDict(frozen=True)

    name: str
    values: list[float]
    mean: float
    std: float
    # the difference with the other set: in points for a share, in the metric's own
    # unit for a measure
    points: float | None = None
    share: bool = True

    @classmethod
    def of(
        cls,
        name: str,
        scores: PerRepeat,
        versus: PerRepeat | None = None,
        share: bool = True,
    ) -> Comparison:
        points = None
        if versus is not None:
            points = (100 if share else 1) * float(scores.mean() - versus.mean())
        return cls(
            name=name,
            values=[float(v) for v in scores],
            mean=float(scores.mean()),
            std=float(scores.std()),
            points=points,
            share=share,
        )

    def difference(self) -> str:
        """The difference with the other set, signed: `+1.25 pt`, or `-312` for a
        measure; empty without another set."""
        if self.points is None:
            return ""
        return f"{self.points:+.2f} pt" if self.share else f"{self.points:+.4g}"

    def __str__(self) -> str:
        # a spread only beside repeated runs: one run has none to show
        spread = f" +/- {self.std:.4f}" if len(self.values) > 1 else ""
        line = f"{self.name:<32} {self.mean:.4f}{spread}   (n={len(self.values)})"
        if self.points is not None:
            line += f"   {self.difference()}"
        return line

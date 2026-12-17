"""A design written as a function: `build(config, **sizes)` gives the model a config
chooses."""

from __future__ import annotations

import inspect
import itertools
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import get_type_hints

from pydantic import BaseModel
from torch import nn
from vectormesh.types import TensorInput

from hpo.exercise.harness import Data
from hpo.measure.architecture import Graph
from hpo.search.space import Param

# builds the model a config chooses, at the sizes the data fixes
Build = Callable[..., nn.Module]


class FunctionDesign:
    """The design `build(config, **sizes)`.

    The first parameter of `build` is its config, a pydantic model that holds the
    choices; every other parameter is a size the data fixes (`dim`, `n_classes`). A
    choice of type `bool` is an option: a block the search may leave out."""

    def __init__(self, build: Build) -> None:
        name = getattr(build, "__name__", type(build).__name__)
        parameters = list(inspect.signature(build).parameters)
        config = get_type_hints(build).get(parameters[0]) if parameters else None
        if not (isinstance(config, type) and issubclass(config, BaseModel)):
            raise TypeError(
                f"design: the first parameter of {name} is its config, "
                "annotated with a pydantic model that holds the choices"
            )
        self.build = build
        self.name = name
        self.config: type[BaseModel] = config
        self.sizes = parameters[1:]

    def choices(self) -> list[str]:
        """The field names of the config: the axes the design reads."""
        return list(self.config.model_fields)

    def options(self) -> list[str]:
        """The choices of type `bool`, in the order the config names them."""
        return [
            name
            for name, field in self.config.model_fields.items()
            if field.annotation is bool
        ]

    def combinations(self) -> Iterator[dict[str, bool]]:
        """Every combination of the options, each option on or off."""
        axes = self.options()
        for values in itertools.product([False, True], repeat=len(axes)):
            yield dict(zip(axes, values, strict=True))

    def drawn(self, config: Mapping[str, Param]) -> BaseModel:
        """The choices of the design in a config a trial drew; the rest of the config
        (the dataset, the learning rate, ...) is the trainer's."""
        names = self.config.model_fields
        return self.config(**{k: v for k, v in config.items() if k in names})

    def model(self, config: Mapping[str, Param], data: Data) -> nn.Module:
        """The model `config` chooses, at the sizes of `data`: its `dims` and
        `n_classes`, the number of its classes."""
        sizes = {**data.dims, "n_classes": len(data.classes)}
        missing = [size for size in self.sizes if size not in sizes]
        if missing:
            raise ValueError(
                f"design: {self.name} asks for {missing}, which the data "
                f"does not give; it gives {sorted(sizes)}"
            )
        return self.build(self.drawn(config), **{s: sizes[s] for s in self.sizes})

    def file(self) -> Path:
        """The script the design is written in."""
        return Path(inspect.getfile(self.build)).resolve()

    def show(
        self,
        example: TensorInput,
        choices: Mapping[str, Param] | None = None,
        **sizes: int,
    ) -> None:
        """Print, for every combination of the options, its number of params and the
        shape after every block. A choice that is no option takes its value from
        `choices`, or keeps its default."""
        for options in self.combinations():
            chosen = {**(choices or {}), **options}
            model = self.build(self.config(**chosen), **sizes)
            n_params = sum(p.numel() for p in model.parameters())
            label = (
                "  ".join(f"{axis}={value}" for axis, value in chosen.items())
                or "(no options)"
            )
            print(f"{label}   ({n_params:,} params)")
            for node in Graph.of(model, example).nodes:
                if node.kind not in ("input", "output"):
                    print(f"  {node.kind:<22} {tuple(node.output_shape or ())}")
            print()

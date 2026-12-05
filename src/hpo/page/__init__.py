"""Pictures of runs, the same for the class page and a student's page: the blocks
(`front`, `curves`, `grid`, `contrast`, `chain`, `space`), what they read from a frame of
runs, and how a student looks in every one of them (`looks`).

    from hpo.page import blocks, looks

    fig = blocks.front(runs, title="...", cost="flops", cost_label="FLOPs per image")
"""

from hpo.page import blocks
from hpo.page.look import Look, looks
from hpo.page.read import (
    LEAST,
    best_cell,
    cells,
    levels,
    median_curve,
    moved,
    pareto,
    searches,
)

__all__ = [
    "LEAST",
    "Look",
    "best_cell",
    "blocks",
    "cells",
    "levels",
    "looks",
    "median_curve",
    "moved",
    "pareto",
    "searches",
]

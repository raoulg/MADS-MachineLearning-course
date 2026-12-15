"""The exercise folder of lesson 6: a design (`designs.py`) and the study that searches
it (`study.py`). Its routes, for atlas, are the design's exports."""

from .designs import Config, Forecast  # ty: ignore[import-not-found]  (the folder is no package on ty's search path)

__all__ = ["Config", "Forecast"]

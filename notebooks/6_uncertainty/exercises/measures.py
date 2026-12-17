"""The measures of a run of lesson 6: on the validation year, and on the test year
before and after the correction fitted on the calibration year."""

import torch
from probabilistic import (
    QUANTILES,
    STANDARD,
    conformal_widths,
    coverage,
    crps,
    interval,
    middle,
    widen,
)
from torch import Tensor, nn

from .data import Parts


def as_quantiles(out: Tensor, head: str) -> Tensor:
    """The forecast as its ten quantiles at `QUANTILES`, (batch, horizon, 10): a quantile
    head as it is, a Gaussian head as `mu + z sigma` at every level."""
    if head == "quantile":
        return out
    z = STANDARD.icdf(QUANTILES)
    return out[..., :1] + z * out[..., 1:2]


def scored(out: Tensor, y: Tensor, head: str, std: float) -> dict[str, float]:
    """The measures of one part, without prefix."""
    lo, hi = interval(out, 0.9, head)
    return {
        "crps": float(crps(out, y, head).mean()),
        "mae": float((middle(out, head) - y).abs().mean()),
        "coverage_90": coverage(out, y, 0.9, head),
        "width_90_mw": float((hi - lo).mean()) * std,
    }


def measured(model: nn.Module, four: Parts, head: str) -> dict[str, float]:
    """The measures of a trained model: on validation, which the search chooses on; on
    test under the prefix `test_`, before and after the correction fitted on the
    calibration year."""
    model.eval()
    with torch.no_grad():
        val, cal, test = (model(part[0]) for part in (four.val, four.cal, four.test))
    y_cal, y_test = four.cal[1], four.test[1]
    q_cal = as_quantiles(cal, head)
    shift = float((y_cal - middle(q_cal, "quantile")).mean())
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]  # the intervals the correction widens
    widths = conformal_widths(q_cal + shift, y_cal, levels)
    corrected = widen(as_quantiles(test, head) + shift, widths)
    after = scored(corrected, y_test, "quantile", four.std)
    on_test = scored(test, y_test, head, four.std)
    return {
        **scored(val, four.val[1], head, four.std),
        **{f"test_{name}": value for name, value in on_test.items()},
        "test_crps_corrected": after["crps"],
        "test_coverage_90_corrected": after["coverage_90"],
        "test_width_90_mw_corrected": after["width_90_mw"],
    }

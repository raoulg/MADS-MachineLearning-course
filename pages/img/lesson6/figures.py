"""Figures for the lesson 6 slides (pages/presentaties/les6.html).

Run from the repository root:

    uv run python pages/img/lesson6/figures.py            # draw from data.json
    uv run python pages/img/lesson6/figures.py --train    # retrain 6.1 and 6.2 first

Writes the PNG files next to this script. Each figure is drawn from what the notebooks
of `notebooks/6_uncertainty/` store or compute:

- 6.1 and 6.2 train for minutes, so their models are trained once, with `--train`:
  the GRU(16) point forecast, the Gaussian head, the quantile head and the best design
  of the search, each built and seeded as the notebooks build them. The run stops when
  a model does not reproduce a number the notebook prints; otherwise it stores the
  predictions the figures draw in `data.json`. A plain run draws from `data.json`.
  The series, the windows, the capacity and seasonal naive are recomputed from the
  data; the search of 6.2.6 is read from `results/search_crps.json`.
- 6.3 and 6.4 train in seconds, so they are recomputed with the notebooks' modules and
  seeds: the linear head on the DTD cache, and lesson 2's handed-out design on the
  heartbeats.

A figure with build steps is written once per step (`name_1.png`, `name_2.png`, ...),
each complete, so the deck can stack them. Every PNG is drawn at twice the size it has
on the 1920 by 1080 slide.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text
from scipy.stats import norm
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LESSON = ROOT / "notebooks" / "6_uncertainty"
sys.path.insert(0, str(LESSON))
sys.path.insert(0, str(ROOT / "notebooks" / "2_kernels_state_and_gates" / "exercises"))
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(
    logging.ERROR
)

from australian_electricity import load_demand
from forecasting import DAY, HORIZON_STEPS, seasonal_naive, train_scale, windows

# the deck's colours
PAPER, INK = "#f4f1ec", "#141210"
TEXT, MUTED, RULE = "#111111", "#5a544d", "#cfc7bb"
PETROL, PETROL_LIGHT = "#1d5a73", "#c9dde4"
VERMILION, VERMILION_LIGHT = "#c43a14", "#f3cdbf"
# Okabe-Ito, for groups
BLUE, ORANGE, GREEN, PURPLE, SKY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"
BEFORE, AFTER = PURPLE, GREEN  # an uncalibrated and a calibrated classifier
FORECAST = BLUE  # the forecast's coverage, in a hue none of the four parts has
NORMAL, ABNORMAL = BLUE, ORANGE  # the two kinds of beat

PX = 1 / 100  # inches per slide pixel; saved at dpi 200, twice the slide size
PT = 72 / 100  # points per slide pixel


def fonts() -> None:
    """Use the deck's fonts, Outfit and JetBrains Mono, where the system has them."""
    found = [
        f for f in font_manager.findSystemFonts() if "Outfit" in f or "JetBrains" in f
    ]
    for f in found:
        font_manager.fontManager.addfont(f)
    names = {font_manager.FontProperties(fname=f).get_name() for f in found}
    if "Outfit" not in names:
        print("warning: Outfit is not installed; the figures fall back to DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": ["Outfit", "DejaVu Sans"],
            "font.size": 24 * PT,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": MUTED,
            "axes.linewidth": 1.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 22 * PT,
            "ytick.labelsize": 22 * PT,
            "axes.labelsize": 24 * PT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "legend.frameon": False,
            "legend.fontsize": 22 * PT,
        }
    )


def canvas(w: int, h: int, facecolor: str | None = None) -> Figure:
    """A figure of w by h slide pixels."""
    return plt.figure(figsize=(w * PX, h * PX), facecolor=facecolor)


def save(fig: Figure, name: str) -> None:
    fig.savefig(HERE / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


def mono(
    ax: Axes,
    x: float,
    y: float,
    s: str,
    fontsize: float = 22 * PT,
    color: str = MUTED,
    ha: Literal["left", "center", "right"] = "left",
    va: Literal["baseline", "bottom", "center", "center_baseline", "top"] = "baseline",
) -> Text:
    return ax.text(
        x,
        y,
        s,
        family=["JetBrains Mono", "DejaVu Sans Mono"],
        fontsize=fontsize,
        color=color,
        ha=ha,
        va=va,
    )


# ---------------------------------------------------------------------------------
# 6.1 and 6.2: the models, trained once into data.json

DATA = HERE / "data.json"
LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]
# what notebooks 6.1 and 6.2 print, which the trained models must reproduce
PRINTED = {
    "point validation MAE": 0.2174,
    "Gaussian validation NLL": -0.891,
    "Gaussian validation MAE": 0.2283,
    "quantile validation pinball": 0.0849,
    "best design validation CRPS": 0.1193,
    "test 90% before": 0.811,
    "test 90% after": 0.880,
}


def train_forecasts() -> None:
    """Train the models of notebooks 6.1 and 6.2 as the notebooks do, with their seeds
    and settings, and store what the figures draw in data.json."""
    import os
    import tempfile

    from forecasting import Forecaster, GRUTrunk, fit
    from loguru import logger
    from probabilistic import (
        LOSSES,
        GaussianForecaster,
        QuantileForecaster,
        build,
        conformal_widths,
        coverage,
        crps,
        exceed,
        gaussian_nll,
        interval,
        middle,
        pinball,
        widen,
    )

    logger.remove()
    demand = load_demand()
    mean, std = train_scale(demand)
    x_train, y_train = windows(demand, "train", stride=DAY // 2)
    x_val, y_val = windows(demand, "val", stride=DAY)
    x_cal, y_cal = windows(demand, "cal", stride=DAY)
    x_test, y_test = windows(demand, "test", stride=DAY)
    stored = json.loads(
        (LESSON / "results" / "search_crps.json").read_text(encoding="utf-8")
    )
    hidden, epochs, patience = 16, 80, 5

    def mw(z: torch.Tensor | npt.NDArray[np.float64]) -> list[float]:
        return [round(float(v), 1) for v in (z * std + mean).flatten()]

    found = {}
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)  # the Trainer writes its logs in the working directory
        try:
            # 6.1, and again in 6.2.1: the point forecast
            torch.manual_seed(0)
            point = Forecaster(hidden)
            fit(
                point,
                nn.MSELoss(),
                (x_train, y_train),
                (x_val, y_val),
                epochs,
                patience,
            )
            with torch.no_grad():
                point_val = point(x_val)
            found["point validation MAE"] = float((point_val - y_val).abs().mean())
            # 6.2.2: the Gaussian head
            torch.manual_seed(0)
            gauss = GaussianForecaster(GRUTrunk(hidden), hidden)
            curves = fit(
                gauss,
                gaussian_nll,
                (x_train, y_train),
                (x_val, y_val),
                epochs,
                patience,
            )
            with torch.no_grad():
                gauss_val = gauss(x_val)
            found["Gaussian validation NLL"] = curves.val[curves.best - 1]
            found["Gaussian validation MAE"] = float(
                (middle(gauss_val, "gaussian") - y_val).abs().mean()
            )
            # 6.2.4: the quantile head
            torch.manual_seed(0)
            quant = QuantileForecaster(GRUTrunk(hidden), hidden)
            curves = fit(
                quant, pinball, (x_train, y_train), (x_val, y_val), epochs, patience
            )
            with torch.no_grad():
                quant_val = quant(x_val)
            found["quantile validation pinball"] = curves.val[curves.best - 1]
            # 6.2.7: the best design of the search
            best = next(
                t for t in stored["trials"] if t["number"] == stored["best"]["number"]
            )
            p = best["params"]
            torch.manual_seed(0)
            model = build(p["trunk"], p["hidden"], p["head"])
            fit(
                model,
                LOSSES[p["head"]],
                (x_train, y_train),
                (x_val, y_val),
                stored["epochs"],
                stored["patience"],
                stored["lr"],
            )
            with torch.no_grad():
                val_q, cal_q, test_q = model(x_val), model(x_cal), model(x_test)
        finally:
            os.chdir(here)
    found["best design validation CRPS"] = float(crps(val_q, y_val, "quantile").mean())
    # 6.2.8: shift and widen on the calibration year, check on the test year
    shift = float((y_cal - middle(cal_q, "quantile")).mean())
    widths = conformal_widths(cal_q + shift, y_cal, LEVELS)
    after = widen(test_q + shift, widths)
    found["test 90% before"] = coverage(test_q, y_test, 0.9, "quantile")
    found["test 90% after"] = coverage(after, y_test, 0.9, "quantile")

    # equal at the precision the notebook prints: 4 decimals, or 3 for -0.891 and the shares
    wrong = [
        f"{name}: the notebook prints {want}, this run gives {found[name]:.4f}"
        for name, want in PRINTED.items()
        if round(found[name], len(str(want).split(".")[1])) != want
    ]
    for name, want in PRINTED.items():
        print(f"  {name:30s} notebook {want:+.4f}  here {found[name]:+.4f}")
    if wrong:
        raise SystemExit(
            "The trained models do not reproduce notebook 6.2; data.json is not written.\n"
            + "\n".join(wrong)
        )

    # 6.2.1: the three validation days near the capacity
    peaks = (y_val * std + mean).max(1).values
    capacity = float(torch.quantile(peaks, 0.9).round(decimals=-2))
    near = torch.nonzero((peaks - capacity).abs() < 300).flatten()
    days = near[torch.linspace(0, len(near) - 1, 3).long()].tolist()
    p_over = exceed(gauss_val, (capacity - mean) / std)
    # 6.2.4: the day on which the quantile band leans most to one side
    q_lo, q_hi = interval(quant_val, 0.9, "quantile")
    q_mid = middle(quant_val, "quantile")
    skewed = int(((q_hi - q_mid) - (q_mid - q_lo)).sum(1).abs().argmax())
    cal_lo, cal_hi = interval(cal_q, 0.9, "quantile")
    data = {
        "checks": {k: round(v, 4) for k, v in found.items()},
        "point": {"window": 140, "forecast": mw(point_val[140])},
        "gaussian": {
            "capacity": capacity,
            "days": days,
            "mu": [mw(gauss_val[i, :, 0]) for i in days],
            "sigma": [
                [round(float(v * std), 1) for v in gauss_val[i, :, 1]] for i in days
            ],
            "p_over": [[round(float(v), 4) for v in p_over[i]] for i in days],
        },
        "quantile": {
            "window": skewed,
            "q05": mw(q_lo[skewed]),
            "middle": mw(q_mid[skewed]),
            "q95": mw(q_hi[skewed]),
        },
        "calibration": {
            "levels": LEVELS,
            "calibration year": [
                round(coverage(cal_q, y_cal, lv, "quantile"), 4) for lv in LEVELS
            ],
            "band width 90% (MW)": round(float((cal_hi - cal_lo).mean() * std), 1),
            "test before": [
                round(coverage(test_q, y_test, lv, "quantile"), 4) for lv in LEVELS
            ],
            "test after": [
                round(coverage(after, y_test, lv, "quantile"), 4) for lv in LEVELS
            ],
            "shift (MW)": round(shift * std, 1),
            "widths (MW)": [round(widths[lv] * std, 1) for lv in LEVELS],
        },
    }
    DATA.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote data.json ({DATA.stat().st_size / 1024:.0f} KB)")


# ---------------------------------------------------------------------------------
# 6.1 and 6.2: the electricity demand


class Electricity:
    def __init__(self) -> None:
        self.demand = load_demand()
        self.mean, self.std = train_scale(self.demand)
        self.x_train, self.y_train = windows(self.demand, "train", stride=DAY // 2)
        self.x_val, self.y_val = windows(self.demand, "val", stride=DAY)
        self.hours = np.arange(HORIZON_STEPS) / 2
        # 6.2.1: the capacity, and the three validation days near it
        peaks = self.mw(self.y_val).max(1)
        self.capacity = float(np.round(np.quantile(peaks, 0.9), -2))
        near = np.flatnonzero(np.abs(peaks - self.capacity) < 300)
        self.days = near[np.linspace(0, len(near) - 1, 3).astype(int)].tolist()
        self.data = json.loads(DATA.read_text(encoding="utf-8"))
        if self.data["gaussian"]["days"] != self.days:
            raise SystemExit("data.json belongs to other days; rebuild it with --train")

    def mw(self, z: torch.Tensor | npt.NDArray[np.float64]) -> np.ndarray:
        return np.asarray(z) * self.std + self.mean

    def date(self, i: int) -> pd.Timestamp:
        start = self.demand.parts["val"].start
        return self.demand.timestamps[start + i * DAY + 4 * DAY]

    def gru_day(self) -> np.ndarray:
        """The GRU(16) forecast (MW) of validation window 140."""
        return np.array(self.data["point"]["forecast"])

    def gauss_day(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """μ, σ (MW) and the probability over the capacity on the k-th day of 6.2.3."""
        g = self.data["gaussian"]
        return np.array(g["mu"][k]), np.array(g["sigma"][k]), np.array(g["p_over"][k])

    def quantile_day(self) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """The day of 6.2.4's two bands, and the quantile head's q05, middle and q95."""
        q = self.data["quantile"]
        return (
            q["window"],
            np.array(q["q05"]),
            np.array(q["middle"]),
            np.array(q["q95"]),
        )


# ---------------------------------------------------------------------------------
# the slides of the forecast part


def cover(el: Electricity) -> None:
    mu, sigma, _ = el.gauss_day(1)
    truth = el.mw(el.y_val[el.days[1]])
    fig = canvas(860, 330, facecolor=INK)
    ax = fig.add_axes((0, 0.04, 1, 0.92), facecolor=INK)
    ax.fill_between(
        el.hours, mu - 1.645 * sigma, mu + 1.645 * sigma, color="#2f4f5c", lw=0
    )
    ax.plot(el.hours, mu, color="#86b9c9", lw=3)
    ax.plot(el.hours, truth, color=PAPER, lw=3.5)
    ax.set_axis_off()
    fig.savefig(HERE / "cover.png", dpi=200, facecolor=INK)
    plt.close(fig)
    print("wrote cover.png")


def week(el: Electricity) -> None:
    t, v = el.demand.timestamps, el.demand.values.numpy()
    sel = np.asarray((t >= "2010-07-05") & (t < "2010-07-12"))
    hours = np.arange(sel.sum()) / 2
    fig = canvas(1720, 500)
    ax = fig.add_axes((0.07, 0.16, 0.92, 0.8))
    for d in range(1, 7):
        ax.axvline(24 * d, color=RULE, lw=1.5)
    ax.axvspan(120, 168, color="#ebe6de", lw=0)
    ax.plot(hours, v[sel], color=PETROL, lw=3)
    ax.set_xlim(0, 168)
    ax.set_xticks(np.arange(12, 168, 24))
    ax.set_xticklabels(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=24 * PT
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(4000, 12000)
    ax.set_yticks([4000, 8000, 12000])
    ax.set_yticklabels(["4 000", "8 000", "12 000"])
    ax.set_ylabel("demand (MW)")
    save(fig, "week.png")


def naive(el: Electricity) -> None:
    i = 140
    last = el.mw(el.x_val[i, -DAY:])
    truth = el.mw(el.y_val[i])
    copy = el.mw(seasonal_naive(el.x_val[i : i + 1])[0])
    gru = el.gru_day()
    print(
        f"naive: {el.date(i):%a %d %b %Y}, largest miss of the copy "
        f"{np.abs(copy - truth).max():.0f} MW, of the GRU {np.abs(gru - truth).max():.0f} MW"
    )
    before, after = np.arange(-DAY, 0) / 2, el.hours
    for step in (1, 2):
        fig = canvas(1720, 520)
        ax = fig.add_axes((0.07, 0.15, 0.7, 0.8))
        ax.axvline(-0.25, color=RULE, lw=1.5)
        ax.plot(before, last, color=MUTED, lw=3)
        ax.fill_between(after, copy, truth, color="#ebe6de", lw=0)
        ax.plot(after, copy, color=MUTED, lw=3, ls=(0, (4, 2)))
        ax.plot(after, truth, color=TEXT, lw=3.5)
        if step == 2:
            ax.plot(after, gru, color=PETROL, lw=3.5)
        ax.set_xlim(-24, 24)
        ax.set_xticks([-24, -12, 0, 12, 24])
        ax.set_xticklabels(["0:00", "12:00", "0:00", "12:00", "24:00"])
        ax.set_ylim(4000, 10200)
        ax.set_yticks([4000, 6000, 8000, 10000])
        ax.set_yticklabels(["4 000", "6 000", "8 000", "10 000"])
        ax.set_ylabel("demand (MW)")
        ax.text(
            -12, 10050, "Sunday: the last day seen", ha="center", va="top", color=MUTED
        )
        ax.text(
            12,
            10050,
            f"Monday {el.date(i):%d %B %Y}",
            ha="center",
            va="top",
            color=TEXT,
        )
        lab = fig.add_axes((0.78, 0.15, 0.22, 0.8))
        lab.set_axis_off()
        lab.set_ylim(0, 1)
        lab.set_xlim(0, 1)
        rows = [
            (TEXT, "-", "the truth"),
            (MUTED, (0, (4, 2)), "seasonal naive:\nSunday copied"),
        ]
        if step == 2:
            rows.append((PETROL, "-", "GRU of 16 units:\na correction on the copy"))
        for k, (colour, ls, label) in enumerate(rows):
            y = 0.86 - k * 0.27
            lab.plot([0.02, 0.2], [y, y], color=colour, lw=3.5, ls=ls)
            lab.text(
                0.26, y, label, va="center", color=colour if colour != MUTED else MUTED
            )
        save(fig, f"naive_{step}.png")


def limit(el: Electricity) -> None:
    k = 1
    i = el.days[k]
    mu, sigma, p = el.gauss_day(k)
    h = int(np.argmax(p))
    print(
        f"limit: {el.date(i):%a %d %b %Y}, highest p over the capacity {p[h]:.1%} at {el.hours[h]:.1f} h"
    )
    cap = el.capacity
    for step in (1, 2):
        fig = canvas(1720, 540)
        ax = fig.add_axes((0.07, 0.14, 0.62, 0.82))
        if step == 2:
            ax.fill_between(
                el.hours,
                mu - 1.645 * sigma,
                mu + 1.645 * sigma,
                color=PETROL_LIGHT,
                lw=0,
            )
            ax.axvline(el.hours[h], color=MUTED, lw=1.5, ls=(0, (2, 2)))
        ax.plot(el.hours, mu, color=PETROL, lw=3.5)
        ax.axhline(cap, color=VERMILION, lw=3, ls=(0, (5, 3)))
        ax.text(
            0.3,
            cap + 80,
            f"capacity {cap:,.0f} MW".replace(",", " "),
            color=VERMILION,
            va="bottom",
        )
        ax.set_xlim(0, 23.5)
        ax.set_xticks([0, 6, 12, 18])
        ax.set_xticklabels(["0:00", "6:00", "12:00", "18:00"])
        ax.set_ylim(4500, 10500)
        ax.set_yticks([5000, 7000, 9000])
        ax.set_yticklabels(["5 000", "7 000", "9 000"])
        ax.set_ylabel("demand (MW)")
        ax.text(23.3, 4700, f"{el.date(i):%A %d %B %Y}", ha="right", color=MUTED)
        if step == 2:
            side = fig.add_axes((0.72, 0.14, 0.26, 0.82))
            side.set_ylim(4500, 10500)
            side.set_axis_off()
            # the model's bell at that half hour: a normal curve with its μ and σ
            z = np.linspace(mu[h] - 4 * sigma[h], mu[h] + 4 * sigma[h], 400)
            dens = norm.pdf(z, mu[h], sigma[h])
            dens = dens / dens.max()
            side.fill_betweenx(z, 0, dens, color=PETROL_LIGHT, lw=0)
            side.fill_betweenx(z, 0, dens, where=z >= cap, color=VERMILION, lw=0)
            side.plot(dens, z, color=PETROL, lw=2.5)
            side.axhline(cap, color=VERMILION, lw=3, ls=(0, (5, 3)))
            side.plot([0, 0], [z[0], z[-1]], color=MUTED, lw=1.5)
            side.set_xlim(0, 1.6)
            side.text(
                0.95,
                cap + 120,
                f"{p[h]:.0%} above",
                color=VERMILION,
                fontsize=34 * PT,
                fontweight="medium",
                va="bottom",
            )
            side.text(
                0.1,
                mu[h] - 4.2 * sigma[h],
                f"the forecast at {el.hours[h]:.0f}:00",
                color=PETROL,
                va="top",
            )
        save(fig, f"limit_{step}.png")


def fan(el: Electricity) -> None:
    x, y = el.x_train, el.y_train
    probe = 400
    distance = ((x[:, -DAY:] - x[probe, -DAY:]) ** 2).mean(1)
    neighbours = distance.argsort()[1:41]
    futures = el.mw(y[neighbours])
    last = el.mw(x[probe, -DAY:])
    lo, hi = np.quantile(futures, 0.05, axis=0), np.quantile(futures, 0.95, axis=0)
    mid = np.median(futures, axis=0)
    before, after = np.arange(-DAY, 0) / 2, el.hours
    extra = [1.0, 0.45, 0.0]  # a sketch: the width a model adds on top of the fan
    for step in (1, 2, 3):
        fig = canvas(1720, 520)
        ax = fig.add_axes((0.08, 0.15, 0.38, 0.75))
        ax.axvline(0, color=RULE, lw=1.5)
        ax.plot(before, last, color=TEXT, lw=3.5)
        for f in futures:
            ax.plot(after, f, color=PETROL, lw=1.2, alpha=0.45)
        ax.set_xlim(-24, 24)
        ax.set_xticks([-24, 0, 24])
        ax.set_xticklabels(["0:00", "0:00", "24:00"])
        ax.set_ylim(3500, 12600)
        ax.set_yticks([4000, 7000, 10000])
        ax.set_yticklabels(["4 000", "7 000", "10 000"])
        ax.set_ylabel("demand (MW)")
        ax.text(-23, 12500, "a last day", va="top", color=TEXT)
        ax.text(
            1,
            12500,
            "40 days that ended like\nthis one: their next day",
            va="top",
            color=PETROL,
        )
        ax.set_title(
            "aleatoric: the world varies",
            color=PETROL,
            fontsize=28 * PT,
            loc="left",
            pad=8,
        )
        if step >= 2:
            labels = ["little data", "more data", "much data"]
            for j in range(3 if step == 3 else 1):
                small = fig.add_axes((0.52 + j * 0.162, 0.15, 0.145, 0.6))
                width = (hi - lo) / 2
                out_lo, out_hi = (
                    mid - width * (1 + extra[j]),
                    mid + width * (1 + extra[j]),
                )
                small.fill_between(after, out_lo, out_hi, color=VERMILION_LIGHT, lw=0)
                small.fill_between(after, lo, hi, color=PETROL_LIGHT, lw=0)
                for f in futures:
                    small.plot(after, f, color=PETROL, lw=0.8, alpha=0.3)
                small.set_xlim(0, 23.5)
                small.set_ylim(3500, 11000)
                small.set_xticks([])
                small.set_yticks([])
                small.spines["left"].set_visible(False)
                small.set_xlabel(labels[j], fontsize=24 * PT, color=TEXT)
            fig.text(
                0.52,
                0.9,
                "epistemic: the model has seen too little (a sketch)",
                color=VERMILION,
                fontsize=28 * PT,
            )
            fig.text(0.52, 0.83, "■", color=PETROL_LIGHT, fontsize=30 * PT, va="center")
            fig.text(
                0.54, 0.83, "the days themselves: stays", color=PETROL, va="center"
            )
            fig.text(
                0.74, 0.83, "■", color=VERMILION_LIGHT, fontsize=30 * PT, va="center"
            )
            fig.text(
                0.76,
                0.83,
                "extra width of the model: shrinks",
                color=VERMILION,
                va="center",
            )
            if step == 3:
                fig.text(
                    0.52, 0.03, "more training data  →", color=MUTED, fontsize=24 * PT
                )
        save(fig, f"fan_{step}.png")


def quantiles(el: Electricity) -> None:
    day, q05, middle, q95 = el.quantile_day()
    truth = el.mw(el.y_val[day])
    print(f"quantile day: {el.date(day):%a %d %b %Y}")
    for step in (1, 2):
        fig = canvas(1720, 520)
        ax = fig.add_axes((0.07, 0.15, 0.5, 0.78))
        ax.fill_between(el.hours, q05, q95, color=PETROL_LIGHT, lw=0)
        ax.plot(el.hours, q95, color=PETROL, lw=2.5)
        ax.plot(el.hours, q05, color=PETROL, lw=2.5)
        ax.plot(el.hours, middle, color=PETROL, lw=2.5, ls=(0, (4, 2)))
        ax.plot(el.hours, truth, color=TEXT, lw=3.5)
        ends = [q05[-1] - 250, middle[-1], q95[-1] + 250]
        for name, yy in zip(("q05", "middle", "q95"), ends, strict=True):
            ax.text(23.8, yy, name, color=PETROL, va="center")
        k = int(np.argmax(q95 - q05))
        ax.annotate(
            "q05 to q95:\na 90% interval",
            xy=(el.hours[k], (q05[k] + q95[k]) / 2 + 250),
            xytext=(1.0, 9450),
            color=PETROL,
            va="center",
            arrowprops={"arrowstyle": "-", "color": PETROL, "lw": 1.5},
        )
        j = 30  # 15:00, where the truth lies under the band
        ax.text(
            el.hours[j], truth[j] - 330, "the truth", color=TEXT, va="top", ha="center"
        )
        ax.set_xlim(0, 23.5)
        ax.set_xticks([0, 6, 12, 18])
        ax.set_xticklabels(["0:00", "6:00", "12:00", "18:00"])
        ax.set_ylim(4700, 9800)
        ax.set_yticks([5000, 7000, 9000])
        ax.set_yticklabels(["5 000", "7 000", "9 000"])
        ax.set_ylabel("demand (MW)")
        ax.text(23.3, 4800, f"{el.date(day):%A %d %B %Y}", ha="right", color=MUTED)
        if step == 2:
            v = fig.add_axes((0.68, 0.22, 0.3, 0.7))
            miss = np.linspace(-1, 1, 201)
            tau = 0.95
            v.plot(
                miss, np.maximum(tau * miss, (tau - 1) * miss), color=VERMILION, lw=3.5
            )
            v.axvline(0, color=RULE, lw=1.5)
            v.set_xlim(-1, 1)
            v.set_ylim(0, 1.3)
            v.set_xticks([-1, 0, 1])
            v.set_xticklabels(["", "q95", ""])
            v.set_yticks([])
            v.set_ylabel("pinball loss of q95")
            v.text(
                0.05,
                1.27,
                "truth above q95:\ncosts 0.95 per unit",
                color=VERMILION,
                va="top",
                fontsize=26 * PT,
            )
            v.text(
                -0.97,
                0.2,
                "truth below:\n0.05 per unit",
                color=VERMILION,
                va="bottom",
                fontsize=26 * PT,
            )
        save(fig, f"quantile_{step}.png")


def crps_pair() -> None:
    # 6.2.5's example: middle 0.3, truth 0; a narrow (σ 0.2) and a wide (σ 1.0) bell
    centre, truth = 0.3, 0.0

    def crps(s: float) -> float:
        w = (truth - centre) / s
        return s * (w * (2 * norm.cdf(w) - 1) + 2 * norm.pdf(w) - 1 / np.sqrt(np.pi))

    z = np.linspace(-3, 3.6, 600)
    rows = [("narrow", 0.2), ("wide", 1.0)]
    print("crps: " + ", ".join(f"{n} {crps(s):.2f}" for n, s in rows))
    for step in (1, 2):
        fig = canvas(1720, 520)
        for k, (name, s) in enumerate(rows):
            ax = fig.add_axes((0.04, 0.58 - k * 0.48, 0.56, 0.38))
            dens = norm.pdf(z, centre, s)
            ax.fill_between(z, 0, dens / norm.pdf(0, 0, 0.2), color=PETROL_LIGHT, lw=0)
            ax.plot(z, dens / norm.pdf(0, 0, 0.2), color=PETROL, lw=3)
            ax.plot([centre, centre], [0, 1.3], color=PETROL, lw=2, ls=(0, (4, 2)))
            ax.plot([truth, truth], [0, 1.3], color=TEXT, lw=4)
            ax.set_xlim(-3, 3.6)
            ax.set_ylim(0, 1.45)
            ax.set_yticks([])
            ax.set_xticks([])
            ax.spines["left"].set_visible(False)
            ax.text(truth - 0.08, 1.3, "truth", ha="right", va="top", color=TEXT)
            ax.text(centre + 0.08, 1.3, "middle", ha="left", va="top", color=PETROL)
            ax.text(-2.95, 0.55, name, color=TEXT, fontsize=30 * PT)
            mono(
                ax,
                4.0,
                0.62,
                f"MAE  {abs(centre - truth):.2f}",
                fontsize=30 * PT,
                color=TEXT,
            )
            if step == 2:
                mono(
                    ax,
                    4.0,
                    0.2,
                    f"CRPS {crps(s):.2f}",
                    fontsize=30 * PT,
                    color=VERMILION,
                )
        save(fig, f"crps_{step}.png")


def search() -> None:
    stored = json.loads(
        (LESSON / "results" / "search_crps.json").read_text(encoding="utf-8")
    )
    trials = stored["trials"]
    naive_crps = stored["naive"]["crps"]
    best = stored["best"]["number"]
    fig = canvas(1720, 520)
    ax = fig.add_axes((0.07, 0.15, 0.68, 0.8))
    colour = {"gaussian": BLUE, "quantile": ORANGE}
    marker = {"linear": "s", "kernel": "^", "gru": "o"}
    ax.axhline(naive_crps, color=MUTED, lw=2.5, ls=(0, (5, 3)))
    ax.text(
        15.4,
        naive_crps - 0.004,
        f"naive distribution  {naive_crps:.3f}",
        ha="right",
        va="top",
        color=MUTED,
    )
    for t in trials:
        p = t["params"]
        ax.plot(
            t["number"],
            t["crps"],
            marker[p["trunk"]],
            color=colour[p["head"]],
            ms=17,
            mec=TEXT,
            mew=1.2,
        )
    t = next(t for t in trials if t["number"] == best)
    ax.text(
        t["number"],
        t["crps"] - 0.009,
        f"lowest: {t['crps']:.3f}",
        ha="center",
        va="top",
        color=TEXT,
    )
    ax.set_xlim(-0.8, 15.8)
    ax.set_ylim(0.09, 0.26)
    ax.set_xticks(range(0, 16, 3))
    ax.set_xlabel("trial, in the order of the search")
    ax.set_ylabel("CRPS on validation")
    leg = fig.add_axes((0.78, 0.15, 0.22, 0.8))
    leg.set_axis_off()
    leg.set_xlim(0, 1)
    leg.set_ylim(0, 1)
    leg.text(0, 0.95, "head", color=TEXT, fontsize=24 * PT, va="top")
    for k, (name, c) in enumerate(colour.items()):
        leg.plot(0.06, 0.82 - k * 0.1, "o", color=c, ms=17, mec=TEXT, mew=1.2)
        leg.text(
            0.14,
            0.82 - k * 0.1,
            "Gaussian" if name == "gaussian" else name,
            va="center",
            color=TEXT,
        )
    leg.text(0, 0.56, "trunk", color=TEXT, fontsize=24 * PT, va="top")
    for k, (name, m) in enumerate(marker.items()):
        leg.plot(0.06, 0.43 - k * 0.1, m, color="#ebe6de", ms=17, mec=TEXT, mew=1.2)
        leg.text(
            0.14,
            0.43 - k * 0.1,
            "GRU" if name == "gru" else name,
            va="center",
            color=TEXT,
        )
    save(fig, "search.png")


def calibrated() -> None:
    reached = np.array(
        json.loads(DATA.read_text(encoding="utf-8"))["calibration"]["calibration year"]
    )
    print("calibration year, reached:", np.round(reached, 3))
    # the example of goal 6.6: ten intervals of 90 %, six hold the truth
    centres = [0.62, 0.55, 0.66, 0.5, 0.58, 0.6, 0.52, 0.64, 0.57, 0.61]
    truths = [0.63, 0.83, 0.62, 0.27, 0.31, 0.65, 0.78, 0.69, 0.55, 0.6]
    for step in (1, 2, 3):
        fig = canvas(1720, 540)
        ax = fig.add_axes((0.03, 0.12, 0.42, 0.78))
        for k, (c, t) in enumerate(zip(centres, truths, strict=True)):
            inside = abs(t - c) <= 0.12
            ax.plot(
                [k, k], [c - 0.12, c + 0.12], color=PETROL, lw=7, solid_capstyle="butt"
            )
            ax.plot(
                k,
                t,
                "o",
                ms=17,
                color=TEXT if inside else ORANGE,
                mec=PAPER,
                mew=2,
                zorder=3,
            )
        ax.set_xlim(-0.8, 11)
        ax.set_ylim(0.12, 0.95)
        ax.set_axis_off()
        ax.text(
            4.5,
            0.93,
            "ten intervals of 90 %",
            ha="center",
            va="top",
            color=PETROL,
            fontsize=26 * PT,
        )
        ax.text(
            4.5,
            0.17,
            "6 of 10 hold the truth",
            ha="center",
            color=TEXT,
            fontsize=28 * PT,
        )
        for j, (colour, label) in enumerate(((TEXT, "holds"), (ORANGE, "misses"))):
            ax.plot(9.3, 0.88 - j * 0.07, "o", ms=14, color=colour, mec=PAPER)
            ax.text(9.5, 0.88 - j * 0.07, label, va="center", color=colour)
        if step >= 2:
            c = fig.add_axes((0.58, 0.15, 0.3, 0.8))
            c.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)))
            c.plot(0.9, 0.6, "o", ms=18, color=VERMILION, mec=PAPER, mew=2, zorder=3)
            c.plot([0.9, 0.9], [0, 0.6], color=RULE, lw=1.5, ls=(0, (2, 2)))
            c.plot([0, 0.9], [0.6, 0.6], color=RULE, lw=1.5, ls=(0, (2, 2)))
            c.text(0.92, 0.55, "the example", ha="center", va="top", color=VERMILION)
            c.text(
                0.55,
                0.62,
                "calibrated",
                rotation=45,
                ha="center",
                color=MUTED,
                fontsize=22 * PT,
            )
            if step == 3:
                levels = [0.1, 0.3, 0.5, 0.7, 0.9]
                c.plot(
                    levels,
                    reached,
                    "o-",
                    color=FORECAST,
                    lw=3,
                    ms=13,
                    mec=PAPER,
                    mew=1.5,
                )
                c.text(
                    0.5,
                    0.2,
                    "our forecast,\na year held apart",
                    color=FORECAST,
                    ha="left",
                )
            c.set_xlim(0, 1)
            c.set_ylim(0, 1)
            c.set_aspect("equal")
            c.set_xticks([0, 0.5, 1])
            c.set_xticklabels(["0 %", "50 %", "100 %"])
            c.set_yticks([0, 0.5, 1])
            c.set_yticklabels(["0 %", "50 %", "100 %"])
            c.set_xlabel("coverage asked")
            c.set_ylabel("coverage reached")
        save(fig, f"calibrated_{step}.png")


def recalibrated() -> None:
    stored = json.loads(DATA.read_text(encoding="utf-8"))["calibration"]
    before, after = np.array(stored["test before"]), np.array(stored["test after"])
    print("test year, before:", np.round(before, 3), "after:", np.round(after, 3))
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    # not to scale: train is ten years, each other part one
    parts = [
        ("train", 3.0, SKY),
        ("validation", 1.3, GREEN),
        ("calibration year", 1.3, PURPLE),
        ("test", 1.3, ORANGE),
    ]
    for step in (1, 2, 3):
        fig = canvas(1720, 560)
        bar = fig.add_axes((0.02, 0.45, 0.5, 0.3))
        x = 0.0
        for name, length, c in parts:
            bar.add_patch(Rectangle((x, 0), length, 1, color=c, alpha=0.35, lw=0))
            bar.add_patch(Rectangle((x, 0), length, 1, fill=False, ec=PAPER, lw=3))
            bar.text(
                x + length / 2,
                -0.25,
                name,
                ha="center",
                va="top",
                color=TEXT,
                fontsize=22 * PT,
            )
            x += length
        bar.annotate(
            "fit the correction",
            xy=(4.95, 1.05),
            xytext=(3.4, 2.1),
            color=VERMILION,
            ha="center",
            arrowprops={"arrowstyle": "-|>", "color": VERMILION, "lw": 2.5},
        )
        bar.annotate(
            "check it",
            xy=(6.25, 1.05),
            xytext=(6.4, 2.1),
            color=TEXT,
            ha="center",
            arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 2.5},
        )
        bar.add_patch(Rectangle((4.3, 0), 1.3, 1, fill=False, ec=VERMILION, lw=4))
        bar.set_xlim(0, 7.0)
        bar.set_ylim(-1, 2.6)
        bar.set_axis_off()
        if step >= 2:
            c = fig.add_axes((0.62, 0.14, 0.32, 0.82))
            c.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)))
            c.plot(
                levels, before, "o-", color=FORECAST, lw=3, ms=13, mec=PAPER, mew=1.5
            )
            c.text(0.62, 0.38, "before", color=FORECAST)
            if step == 3:
                c.plot(levels, after, "o-", color=TEXT, lw=3, ms=13, mec=PAPER, mew=1.5)
                c.text(0.3, 0.42, "after", color=TEXT, ha="right")
            c.set_xlim(0, 1)
            c.set_ylim(0, 1)
            c.set_aspect("equal")
            c.set_xticks([0, 0.5, 1])
            c.set_xticklabels(["0 %", "50 %", "100 %"])
            c.set_yticks([0, 0.5, 1])
            c.set_yticklabels(["0 %", "50 %", "100 %"])
            c.set_xlabel("coverage asked")
            c.set_ylabel("coverage reached, test year")
        save(fig, f"recalibrated_{step}.png")


# ---------------------------------------------------------------------------------
# 6.3: conformal prediction on the DTD cache


def conformal_part() -> None:
    import datasets
    from conformal import dtd_images, train_head
    from huggingface_hub.utils import disable_progress_bars
    from loguru import logger
    from vectormesh import VectorCache

    logger.remove()
    datasets.disable_progress_bars()
    disable_progress_bars()
    train_cache = VectorCache.from_hub("pttrn-io/dtd-dinov2-small", split="train")
    test_cache = VectorCache.from_hub("pttrn-io/dtd-dinov2-small", split="test")
    names = train_cache.features["label"].names
    n_classes = len(names)
    X, y = train_cache["embed"][:], train_cache["label"][:]
    X_held, y_held = test_cache["embed"][:], test_cache["label"][:]
    source_held = test_cache["source_idx"][:]
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(len(X), generator=g)
    n_valid = len(X) // 5
    Xva, yva = X[order[:n_valid]], y[order[:n_valid]]
    Xtr, ytr = X[order[n_valid:]], y[order[n_valid:]]
    order = torch.randperm(len(X_held), generator=g)
    n_cal = len(X_held) // 2
    Xca, yca = X_held[order[:n_cal]], y_held[order[:n_cal]]
    Xte, yte = X_held[order[n_cal:]], y_held[order[n_cal:]]
    source_te = source_held[order[n_cal:]]

    torch.manual_seed(0)
    head, _, best_epoch = train_head(Xtr, ytr, Xva, yva, epochs=20)

    def probabilities(Z: torch.Tensor) -> npt.NDArray[np.float32]:
        with torch.no_grad():
            return torch.softmax(head(Z), dim=-1).numpy()

    p_cal, p_test, p_valid = probabilities(Xca), probabilities(Xte), probabilities(Xva)
    y_cal, y_test, y_valid = yca.numpy(), yte.numpy(), yva.numpy()
    correct = p_test.argmax(1) == y_test
    valid_correct = p_valid.argmax(1) == y_valid
    class_accuracy = np.array(
        [valid_correct[y_valid == k].mean() for k in range(n_classes)]
    )

    def cut(scores: npt.NDArray[np.float64], alpha: float) -> float:
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    scores_cal = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
    q_hat = cut(scores_cal, 0.1)
    sets = p_test >= 1.0 - q_hat
    size = sets.sum(1)
    covered = sets[np.arange(len(y_test)), y_test]
    print(
        f"conformal: kept epoch {best_epoch}, accuracy {correct.mean():.3f}, q-hat {q_hat:.3f}, "
        f"coverage {covered.mean():.3f}, mean size {size.mean():.2f}"
    )

    # s15: the scores, the cut, and one new item
    item = int(np.flatnonzero(size == 3)[0])
    item_scores = 1 - p_test[item]
    for step in (1, 2, 3):
        fig = canvas(1720, 540)
        ax = fig.add_axes((0.07, 0.47, 0.9, 0.49))
        ax.hist(scores_cal, bins=40, range=(0, 1), color=PETROL, ec=PAPER, lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylabel("calibration items")
        top = ax.get_ylim()[1]
        ax.text(0.03, top * 0.55, "sure and right", color=TEXT, va="center")
        pile = np.histogram(scores_cal, bins=40, range=(0, 1))[0][-1]
        ax.annotate(
            "sure and wrong",
            xy=(0.985, pile + 4),
            xytext=(0.9, top * 0.45),
            ha="right",
            va="center",
            color=TEXT,
            arrowprops={"arrowstyle": "-", "color": TEXT, "lw": 1.5},
        )
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels([])
        if step >= 2:
            ax.axvline(q_hat, color=VERMILION, lw=4)
            ax.text(
                q_hat - 0.01,
                ax.get_ylim()[1] * 0.92,
                f"q̂ = {q_hat:.3f}\n90 % of the scores lie left of it",
                ha="right",
                va="top",
                color=VERMILION,
            )
        strip = fig.add_axes((0.07, 0.17, 0.9, 0.24))
        strip.set_xlim(0, 1)
        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.spines["left"].set_visible(False)
        strip.set_xticks([0, 0.25, 0.5, 0.75, 1])
        strip.set_xlabel("score  1 − p(class)")
        if step == 3:
            strip.axvline(q_hat, color=VERMILION, lw=4)
            order_k = np.argsort(item_scores)
            inside = [k for k in order_k if item_scores[k] <= q_hat]
            outside = [k for k in order_k if item_scores[k] > q_hat]
            strip.plot(
                item_scores[outside],
                np.full(len(outside), 0.25),
                "|",
                color=MUTED,
                ms=30,
                mew=2,
            )
            for j, k in enumerate(inside):
                strip.plot(
                    item_scores[k], 0.25, "o", color=PETROL, ms=16, mec=PAPER, mew=1.5
                )
                strip.text(
                    item_scores[k],
                    0.55,
                    names[k],
                    rotation=0,
                    ha="right" if j == len(inside) - 1 else "center",
                    va="bottom",
                    color=PETROL,
                    fontsize=22 * PT,
                )
            strip.text(
                0.975,
                0.55,
                "44 others",
                ha="center",
                va="bottom",
                color=MUTED,
                fontsize=20 * PT,
            )
            strip.text(0.0, 0.98, "a new item, every class:", va="top", color=TEXT)
        save(fig, f"conformal_{step}.png")
    print(
        "conformal item: "
        + ", ".join(
            f"{names[k]} {p_test[item, k]:.2f}" for k in np.flatnonzero(sets[item])
        )
    )

    # s16: a sure item and a doubtful one
    sure = int(np.flatnonzero((size == 1) & correct)[0])
    doubt = int(np.flatnonzero(size >= 5)[0])
    images = dtd_images([int(source_te[sure]), int(source_te[doubt])], max_side=400)
    fig = canvas(1720, 520)
    for col, (i, image) in enumerate(zip((sure, doubt), images, strict=True)):
        ax = fig.add_axes((0.0 + col * 0.5, 0.06, 0.88 * 520 / 1720, 0.88))
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        members = sorted(np.flatnonzero(sets[i]), key=lambda k: -p_test[i, k])
        chips = fig.add_axes((0.29 + col * 0.5, 0.06, 0.19, 0.88))
        chips.set_axis_off()
        chips.set_xlim(0, 1)
        chips.set_ylim(0, 1)
        chips.text(
            0, 0.97, f"set of {len(members)}", va="top", color=TEXT, fontsize=30 * PT
        )
        mono(chips, 0.9, 0.9, "p(class)", va="center", ha="right", fontsize=20 * PT)
        for j, k in enumerate(members):
            yy = 0.76 - j * 0.15
            chips.add_patch(
                FancyBboxPatch(
                    (0, yy - 0.055),
                    0.95,
                    0.11,
                    boxstyle="square,pad=0",
                    fc=PETROL_LIGHT,
                    ec=PETROL,
                    lw=2,
                )
            )
            chips.text(0.04, yy, names[k], va="center", color=TEXT)
            mono(
                chips,
                0.9,
                yy,
                f"{p_test[i, k]:.3f}",
                va="center",
                ha="right",
                color=PETROL,
            )
        print(
            f"set of {len(members)}: true {names[y_test[i]]}; "
            + ", ".join(f"{names[k]} {p_test[i, k]:.2f}" for k in members)
        )
    save(fig, "sets.png")

    # s17: coverage on the hardest and easiest classes (ranked on validation), then a
    # cut from the easy classes only
    third = n_classes // 3
    by_difficulty = np.argsort(class_accuracy)
    easy, hard = by_difficulty[-third:], by_difficulty[:third]
    cal_easy = np.isin(y_cal, easy)
    q_easy = cut(1 - p_cal[cal_easy][np.arange(cal_easy.sum()), y_cal[cal_easy]], 0.1)
    rows = {}
    for name, ks in (("easy", easy), ("hard", hard)):
        m = np.isin(y_test, ks)
        s = p_test[m] >= 1 - q_easy
        rows[name] = (s[np.arange(m.sum()), y_test[m]].mean(), s.sum(1).mean())
    print(
        f"shift: q-hat from easy {q_easy:.3f}; easy {rows['easy'][0]:.3f} ({rows['easy'][1]:.2f}), "
        f"hard {rows['hard'][0]:.3f} ({rows['hard'][1]:.2f})"
    )
    groups = [
        (f"the {third} hardest\nclasses", covered[np.isin(y_test, hard)].mean()),
        ("all classes", covered.mean()),
        (f"the {third} easiest\nclasses", covered[np.isin(y_test, easy)].mean()),
    ]
    print(
        "coverage: "
        + ", ".join(f"{n.split()[1] if 'the' in n else n} {v:.3f}" for n, v in groups)
    )
    for step in (1, 2):
        fig = canvas(1720, 520)
        ax = fig.add_axes((0.08, 0.17, 0.4, 0.73))
        ax.bar(range(3), [v for _, v in groups], color=PETROL, width=0.6)
        for k, (_, v) in enumerate(groups):
            mono(
                ax,
                k,
                v - 0.07,
                f"{v:.3f}",
                ha="center",
                va="top",
                color=PAPER,
                fontsize=24 * PT,
            )
        ax.axhline(0.9, color=VERMILION, lw=3)
        ax.text(2.45, 0.97, "asked: 90%", ha="right", va="bottom", color=VERMILION)
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for n, _ in groups])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.50", "1"])
        ax.set_ylabel("coverage on test")
        ax.set_title(
            "one cut from all calibration items",
            loc="left",
            color=TEXT,
            fontsize=26 * PT,
        )
        if step == 2:
            b = fig.add_axes((0.58, 0.17, 0.3, 0.73))
            values = [rows["easy"][0], rows["hard"][0]]
            b.bar([0, 1], values, color=PETROL, width=0.6)
            b.axhline(0.9, color=VERMILION, lw=3)
            for k, v in enumerate(values):
                mono(
                    b,
                    k,
                    v - 0.07,
                    f"{v:.3f}",
                    ha="center",
                    va="top",
                    color=PAPER,
                    fontsize=24 * PT,
                )
            b.set_xticks([0, 1])
            b.set_xticklabels(
                ["tested on\nthe easy classes", "tested on\nthe hard classes"]
            )
            b.set_xlim(-0.5, 1.5)
            b.set_ylim(0, 1.1)
            b.set_yticks([])
            b.spines["left"].set_visible(False)
            b.set_title(
                "one cut from the easy classes only",
                loc="left",
                color=TEXT,
                fontsize=26 * PT,
            )
        save(fig, f"classes_{step}.png")


# ---------------------------------------------------------------------------------
# 6.4: decisions on the heartbeats


def decisions_part() -> None:
    import decisions as dc
    from designs import Beats, Config  # ty: ignore[import-not-found]  (lesson 2 exercises are on sys.path)
    from loguru import logger

    logger.remove()
    parts = dc.load()
    torch.manual_seed(0)
    model = Beats(Config(), n_classes=3)
    run = dc.fit(model, parts, 30)
    scores_calib, scores_test = (
        dc.logits(model, parts.calibration),
        dc.logits(model, parts.test),
    )
    y_calib, y_test = parts.calibration.abnormal, parts.test.abnormal
    p_calib, p_test = dc.p_abnormal(scores_calib), dc.p_abnormal(scores_test)
    temperature = dc.fit_temperature(scores_calib, y_calib)
    curve = dc.fit_curve(p_calib, y_calib)
    pc = curve.predict(p_calib)
    costs = dc.Costs(missed=10, false_alarm=5, referral=2)
    print(
        f"decisions: kept epoch {run.best_epoch}, T {temperature:.2f}, "
        f"0.5 costs {dc.cost_one(pc, y_calib, 0.5, costs):.0f}, 1/3 costs {dc.cost_one(pc, y_calib, 1 / 3, costs):.0f}, "
        f"0.2/0.6 costs {dc.cost_two(pc, y_calib, 0.2, 0.6, costs):.0f} on calib, "
        f"{dc.cost_two(curve.predict(p_test), y_test, 0.2, 0.6, costs):.0f} on test"
    )

    # s13: the reliability plot of the model's own p on calib
    table = dc.reliability(p_calib, y_calib)
    fig = canvas(900, 560)
    ax = fig.add_axes((0.2, 0.14, 0.75, 0.82))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ok = table["count"] > 0
    area = 60 + 2400 * np.sqrt(table["count"][ok] / table["count"].max())
    ax.scatter(
        table["mean_p"][ok],
        table["share"][ok],
        s=area,
        color=BEFORE,
        ec=PAPER,
        lw=1.5,
        zorder=3,
    )
    k = 8  # the bin 0.8 to 0.9
    ax.annotate(
        f"given {table['mean_p'][k]:.2f} on average,\n{table['share'][k]:.0%} abnormal",
        xy=(table["mean_p"][k], table["share"][k]),
        xytext=(1.0, 0.04),
        ha="right",
        color=BEFORE,
        arrowprops={"arrowstyle": "-|>", "color": BEFORE, "lw": 2},
    )
    ax.text(
        0.5, 0.56, "calibrated", rotation=45, ha="center", color=MUTED, fontsize=22 * PT
    )
    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.03, 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0 %", "50 %", "100 %"])
    ax.set_xlabel("p(abnormal) the model gives, per bin")
    ax.set_ylabel("share abnormal")
    print(
        "reliability, calib: "
        + ", ".join(
            f"{m:.2f}:{s:.2f}"
            for m, s in zip(table["mean_p"][ok], table["share"][ok], strict=True)
        )
    )
    save(fig, "reliability.png")

    # s18: the threshold on the calibrated p, calib
    bins = np.linspace(0, 1, 21)
    normal, abnormal = pc[y_calib == 0], pc[y_calib == 1]
    for step, t in ((1, 0.5), (2, 0.2)):
        recall = (abnormal >= t).mean()
        precision = y_calib[pc >= t].mean()
        fig = canvas(1720, 540)
        for k, (values, colour, name) in enumerate(
            ((normal, NORMAL, "normal beats"), (abnormal, ABNORMAL, "abnormal beats"))
        ):
            ax = fig.add_axes((0.07, 0.58 - k * 0.44, 0.66, 0.36))
            share = np.histogram(values, bins)[0] / len(values)
            left = bins[:-1]
            wrong = (left >= t) if k == 0 else (left < t)
            ax.bar(
                left,
                share,
                width=0.05,
                align="edge",
                color=colour,
                alpha=0.35,
                ec=PAPER,
                lw=1,
            )
            ax.bar(
                left[wrong],
                share[wrong],
                width=0.05,
                align="edge",
                color=colour,
                ec=PAPER,
                lw=1,
            )
            ax.axvline(t, color=VERMILION, lw=4)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["0", "all"])
            ax.text(
                0.99, 0.95, name, ha="right", va="top", color=colour, fontsize=26 * PT
            )
            mistake = (
                f"false alarms: {(values >= t).mean():.0%}"
                if k == 0
                else f"missed: {(values < t).mean():.0%}"
            )
            ax.text(
                t + 0.01 if k == 0 else t - 0.01,
                0.5,
                mistake,
                ha="left" if k == 0 else "right",
                color=TEXT,
            )
            if k == 1:
                ax.set_xlabel("p(abnormal), calibrated")
            else:
                ax.set_xticklabels([])
        side = fig.add_axes((0.76, 0.1, 0.24, 0.84))
        side.set_axis_off()
        side.set_xlim(0, 1)
        side.set_ylim(0, 1)
        side.text(0, 0.9, f"threshold {t}", color=VERMILION, fontsize=30 * PT, va="top")
        mono(side, 0, 0.66, f"recall     {recall:.2f}", fontsize=28 * PT, color=TEXT)
        mono(side, 0, 0.52, f"precision  {precision:.2f}", fontsize=28 * PT, color=TEXT)
        print(f"threshold {t}: recall {recall:.2f}, precision {precision:.2f}")
        save(fig, f"threshold_{step}.png")

    # s19: total cost against the threshold, calib
    grid = dc.GRID
    total = np.array([dc.cost_one(pc, y_calib, t, costs) for t in grid])
    best = float(grid[total.argmin()])
    for step in (1, 2):
        fig = canvas(1720, 520)
        ax = fig.add_axes((0.09, 0.16, 0.62, 0.78))
        ax.plot(grid, total, color=PETROL, lw=3.5)
        at = dc.cost_one(pc, y_calib, 0.5, costs)
        ax.plot(0.5, at, "o", ms=16, color=MUTED, mec=PAPER, mew=2)
        ax.text(
            0.52, at - 600, f"0.5: {at:,.0f}".replace(",", " "), color=MUTED, va="top"
        )
        if step == 2:
            low = total.min()
            ax.axvline(1 / 3, color=VERMILION, lw=3, ls=(0, (5, 3)))
            ax.plot(best, low, "o", ms=18, color=VERMILION, mec=PAPER, mew=2, zorder=3)
            ax.text(
                1 / 3 - 0.01, 30000, "from the costs: 0.33", ha="right", color=VERMILION
            )
            ax.text(
                best - 0.02,
                low - 1500,
                f"lowest: {low:,.0f}".replace(",", " "),
                color=VERMILION,
                va="top",
                ha="right",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 40000)
        ax.set_yticks([0, 20000, 40000])
        ax.set_yticklabels(["0", "20 000", "40 000"])
        ax.set_xlabel("threshold on p(abnormal)")
        ax.set_ylabel("total cost, calibration beats")
        side = fig.add_axes((0.75, 0.16, 0.25, 0.78))
        side.set_axis_off()
        side.set_xlim(0, 1)
        side.set_ylim(0, 1)
        side.text(0, 0.95, "cost of one beat", color=TEXT, va="top", fontsize=26 * PT)
        mono(side, 0, 0.72, "missed abnormal  10", color=TEXT, fontsize=24 * PT)
        mono(side, 0, 0.6, "false alarm       5", color=TEXT, fontsize=24 * PT)
        mono(side, 0, 0.48, "right decision    0", color=TEXT, fontsize=24 * PT)
        print(f"cost: lowest {total.min():.0f} at {best:.2f}")
        save(fig, f"cost_{step}.png")

    # s20: the expected cost of each action for one beat with a calibrated p
    p = np.linspace(0, 1, 201)
    actions = [
        ("nothing: 10 × p", 10 * p, GREEN),
        ("alarm: 5 × (1 − p)", 5 * (1 - p), ORANGE),
        ("refer: 2", np.full_like(p, 2.0), PURPLE),
    ]
    for step in (1, 2):
        fig = canvas(1720, 540)
        ax = fig.add_axes((0.08, 0.38, 0.6, 0.58))
        shown = actions if step == 2 else actions[:2]
        for name, cost, colour in shown:
            ax.plot(p, cost, color=colour, lw=4)
        cuts = [1 / 3] if step == 1 else [0.2, 0.6]
        for c in cuts:
            ax.axvline(c, color=VERMILION, lw=3)
        ax.text(0.03, 9.2, actions[0][0], color=GREEN, va="top")
        ax.text(0.01, 5.3, actions[1][0], color=ORANGE, va="bottom")
        if step == 2:
            ax.text(0.97, 2.25, actions[2][0], color=PURPLE, ha="right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 10)
        ax.set_xticks([])
        ax.set_yticks([0, 5, 10])
        ax.set_ylabel("expected cost of one beat")
        zone = fig.add_axes((0.08, 0.17, 0.6, 0.13))
        zone.set_xlim(0, 1)
        zone.set_ylim(0, 1)
        zone.set_yticks([])
        for s in ("left", "top", "right"):
            zone.spines[s].set_visible(False)
        edges = [0, *cuts, 1]
        names = ["nothing", "alarm"] if step == 1 else ["nothing", "refer", "alarm"]
        colours = [GREEN, ORANGE] if step == 1 else [GREEN, PURPLE, ORANGE]
        for a, b, n, c in zip(edges[:-1], edges[1:], names, colours, strict=True):
            zone.add_patch(Rectangle((a, 0.15), b - a, 0.7, color=c, alpha=0.3, lw=0))
            zone.text((a + b) / 2, 0.5, n, ha="center", va="center", color=TEXT)
        for c in cuts:
            zone.axvline(c, color=VERMILION, lw=3)
        zone.set_xticks([0, *cuts, 1])
        zone.set_xticklabels(
            [
                "0",
                *[f"{c:.2f}".rstrip("0") if c != 1 / 3 else "0.33" for c in cuts],
                "1",
            ]
        )
        zone.set_xlabel("p(abnormal), calibrated")
        save(fig, f"refer_{step}.png")
    print(
        f"refer: calib 0.2/0.6 costs {dc.cost_two(pc, y_calib, 0.2, 0.6, costs):.0f}, "
        f"{np.mean((pc >= 0.2) & (pc < 0.6)):.1%} referred"
    )


def main() -> None:
    if "--train" in sys.argv or not DATA.exists():
        train_forecasts()
    fonts()
    el = Electricity()
    cover(el)
    week(el)
    naive(el)
    limit(el)
    fan(el)
    quantiles(el)
    crps_pair()
    search()
    calibrated()
    recalibrated()
    conformal_part()
    decisions_part()


if __name__ == "__main__":
    main()

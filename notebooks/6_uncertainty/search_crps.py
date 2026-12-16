"""A search over forecasting designs on CRPS, with every trial stored.

A design is a trunk (linear, kernel or GRU), its size and a head (Gaussian or quantile),
as `probabilistic.build` assembles them. Every trial trains one design once, seed 0,
with early stopping on the validation loss, and is scored by its CRPS on the validation
year, which the search minimises. Notebook 6.2 trains the best design once more, with
the same seed, to calibrate it.

    uv run python notebooks/6_uncertainty/search_crps.py
    uv run python notebooks/6_uncertainty/search_crps.py --trials 2 --epochs 1 --out /tmp/x.json

The result is `results/search_crps.json`: the settings, the CRPS and MAE of seasonal
naive as a distribution, per trial its design, its validation CRPS and MAE, its loss
curves, its parameter count and its seconds, and which trial was best.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, TypedDict

import optuna
import torch
from loguru import logger

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from australian_electricity import load_demand
from forecasting import DAY, fit, seasonal_naive, windows
from probabilistic import LOSSES, build, crps, middle, naive_gaussian

LR = 1e-3
PATIENCE = 5


class Design(TypedDict):
    """A design of the search: its trunk, its size and its head."""

    trunk: str
    hidden: int
    head: str


# a float, or lists of them nested to any depth


def suggest(trial: optuna.Trial) -> Design:
    """The search space: the trunk, its size and the head."""
    return {
        "trunk": trial.suggest_categorical("trunk", ["linear", "kernel", "gru"]),
        "hidden": trial.suggest_int("hidden", 8, 64, log=True),
        "head": trial.suggest_categorical("head", ["gaussian", "quantile"]),
    }


def rounded(values: list[float], digits: int) -> list[float]:
    """The values rounded to `digits`, to keep the file small."""
    return [round(value, digits) for value in values]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "search_crps.json"
    )
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    demand = load_demand(series="T1")
    train_windows, valid_windows = (
        windows(demand, "train", stride=DAY // 2),
        windows(demand, "val", stride=DAY),
    )
    train_history, train_horizon = train_windows
    valid_history, valid_horizon = valid_windows

    # seasonal naive as a distribution: a bell around the copied day, with the spread
    # of its errors on the train windows per step of the horizon
    naive_std = (train_horizon - seasonal_naive(train_history)).std(0)
    naive_forecast = naive_gaussian(valid_history, naive_std)
    result: dict[str, Any] = {
        "epochs": args.epochs,
        "patience": PATIENCE,
        "lr": LR,
        "sampler": "TPESampler(seed=0)",
        "naive": {
            "crps": round(
                float(crps(naive_forecast, valid_horizon, "gaussian").mean()), 4
            ),
            "mae": round(
                float((seasonal_naive(valid_history) - valid_horizon).abs().mean()), 4
            ),
        },
        "trials": [],
    }

    def objective(trial: optuna.Trial) -> float:
        design = suggest(trial)
        torch.manual_seed(0)
        model = build(design["trunk"], design["hidden"], design["head"])
        start = time.perf_counter()
        curves = fit(
            model,
            LOSSES[design["head"]],
            train_windows,
            valid_windows,
            args.epochs,
            PATIENCE,
            LR,
            batch_size=64,
        )
        seconds = time.perf_counter() - start
        with torch.no_grad():
            forecast = model(valid_history)
        valid_crps = float(crps(forecast, valid_horizon, design["head"]).mean())
        valid_mae = float(
            (middle(forecast, design["head"]) - valid_horizon).abs().mean()
        )
        result["trials"].append(
            {
                "number": trial.number,
                "params": design,
                "crps": round(valid_crps, 4),
                "mae": round(valid_mae, 4),
                "n_params": sum(weights.numel() for weights in model.parameters()),
                "seconds": round(seconds, 1),
                "best_epoch": curves.best,
                "train": rounded(curves.train, 4),
                "val": rounded(curves.val, 4),
            }
        )
        print(
            f"{trial.number:3d}  CRPS {valid_crps:.4f}  MAE {valid_mae:.4f}  "
            f"{len(curves.val):2d} epochs  {seconds:5.1f}s  {design}",
            flush=True,
        )
        return valid_crps

    start = time.perf_counter()
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=0)
    )
    study.optimize(objective, n_trials=args.trials)
    result["seconds"] = round(time.perf_counter() - start, 1)

    best = study.best_trial
    result["best"] = {"number": best.number, "params": best.params}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"best trial {best.number}: {best.params}, CRPS {best.value:.4f}")
    print(f"{result['seconds']:.0f} s in all; wrote {args.out}")


if __name__ == "__main__":
    main()

"""From a probability to a decision on the heartbeats: notebook 6.4 and the study of
`exercises/` use these.

The data is MIT-BIH as in lesson 2 (`pttrn-io/heartbeats-mitbih-raw`), a beat is
`(187, 1)` with the label N, S or V. Here a beat is abnormal when it is S or V, and the
model's p(abnormal) is 1 - p(N).

The four parts, all split by patient record:

- train and valid: the train split of the dataset, with lesson 2's six `VAL_RECORDS`
  as valid (early stopping);
- calibration and test: the 22 records of the test split, sorted by record number,
  taken in turn. Everything fitted after training (the temperature, the calibration
  curve, the thresholds) is fitted on calibration and reported on test.

The decision costs: an alarm on a normal beat (a false alarm), nothing on an abnormal
beat (a missed patient), and a referral on any beat. One beat stands for one decision.
"""

import time
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch
from beartype import beartype
from datasets import disable_progress_bars
from huggingface_hub.utils import disable_progress_bars as hub_quiet
from jaxtyping import Float, Int, jaxtyped
from matplotlib.axes import Axes
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from vectormesh import VectorCache

REPO = "pttrn-io/heartbeats-mitbih-raw"
REVISION = "b03962404ac3081ec1e3679171ea3a108d5e3601"
CLASSES = ["N", "S", "V"]
VAL_RECORDS = (118, 124, 201, 207, 215, 223)  # lesson 2's validation patients
# the thresholds a search tries
GRID: Float[np.ndarray, " thresholds"] = np.round(np.arange(0.01, 1.0, 0.01), 2)


@dataclass(frozen=True)
class Costs:
    """What one decision costs, on one scale."""

    missed: float = 10.0  # nothing done for an abnormal beat
    false_alarm: float = 5.0  # an alarm for a normal beat
    referral: float = 2.0  # a referral, on any beat; it settles the case


@dataclass(frozen=True)
class Split:
    """One part as tensors: the beats, their labels in N/S/V, and the patient record
    of every beat."""

    beats: Float[Tensor, "beats steps channels"]
    labels: Int[Tensor, " beats"]
    records: Int[np.ndarray, " beats"]

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def abnormal(self) -> Int[np.ndarray, " beats"]:
        """1 for an S or V beat, 0 for an N beat."""
        return (self.labels.numpy() > 0).astype(int)

    def counts(self) -> dict[str, int]:
        found = np.bincount(self.labels.numpy(), minlength=len(CLASSES))
        return dict(zip(CLASSES, found.tolist(), strict=True))

    def loader(self, batch_size: int = 128, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            TensorDataset(self.beats, self.labels),
            batch_size=batch_size,
            shuffle=shuffle,
        )


@dataclass(frozen=True)
class Parts:
    train: Split
    valid: Split
    calibration: Split
    test: Split


@jaxtyped(typechecker=beartype)
def _split(cache: VectorCache, rows: Int[np.ndarray, " rows"]) -> Split:
    columns = cache.dataset.with_format("numpy")[:]
    return Split(
        torch.from_numpy(columns["beat"][rows]),
        torch.from_numpy(columns["label"][rows]).long(),
        columns["record"][rows],
    )


def load(max_train: int | None = None) -> Parts:
    """The four parts. `max_train` keeps that many train beats, drawn with a fixed seed,
    so a run under notebooktester stays cheap; the other parts are always whole."""
    disable_progress_bars()
    hub_quiet()
    train_cache = VectorCache.from_hub(REPO, split="train", revision=REVISION)
    train_records = np.asarray(train_cache.dataset.with_format(None)["record"])
    is_valid = np.isin(train_records, VAL_RECORDS)
    train_rows = np.flatnonzero(~is_valid)
    if max_train is not None and max_train < len(train_rows):
        generator = np.random.default_rng(0)
        train_rows = np.sort(generator.choice(train_rows, max_train, replace=False))

    test_cache = VectorCache.from_hub(REPO, split="test", revision=REVISION)
    held_records = np.asarray(test_cache.dataset.with_format(None)["record"])
    record_numbers = np.unique(held_records)  # sorted
    calibration_records = record_numbers[0::2]
    is_calibration = np.isin(held_records, calibration_records)
    return Parts(
        train=_split(train_cache, train_rows),
        valid=_split(train_cache, np.flatnonzero(is_valid)),
        calibration=_split(test_cache, np.flatnonzero(is_calibration)),
        test=_split(test_cache, np.flatnonzero(~is_calibration)),
    )


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainingRun:
    """One training run: the loss per epoch and the epoch whose weights are kept."""

    train_loss: list[float]
    valid_loss: list[float]
    best_epoch: int  # counted from 1
    seconds: float


@torch.no_grad()
def _loss(model: nn.Module, split: Split, loss_fn: nn.Module) -> float:
    model.eval()
    model_device = next(model.parameters()).device
    total = 0.0
    for beats, labels in split.loader(batch_size=512):
        loss = loss_fn(model(beats.to(model_device)), labels.to(model_device))
        total += loss.item() * len(labels)
    return total / len(split)


def fit(
    model: nn.Module,
    parts: Parts,
    epochs: int,
    patience: int = 5,
    lr: float = 1e-3,
    seed: int = 0,
) -> TrainingRun:
    """Train `model` on train with Adam and cross-entropy over N, S and V. After every
    epoch the loss on valid is measured; training stops when it has not fallen for
    `patience` epochs, and the model keeps the weights of its lowest valid loss."""
    model_device = device()
    model.to(model_device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    torch.manual_seed(seed)
    train_loss: list[float] = []
    valid_loss: list[float] = []
    best_loss = np.inf
    best_state = {
        name: weights.detach().clone() for name, weights in model.state_dict().items()
    }
    start_time = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total = 0.0
        for beats, labels in parts.train.loader(shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(beats.to(model_device)), labels.to(model_device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        train_loss.append(total / len(parts.train))
        valid_loss.append(_loss(model, parts.valid, loss_fn))
        if valid_loss[-1] < best_loss:
            best_loss = valid_loss[-1]
            best_state = {
                name: weights.detach().clone()
                for name, weights in model.state_dict().items()
            }
        elif len(valid_loss) - 1 - int(np.argmin(valid_loss)) >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    seconds = time.perf_counter() - start_time
    return TrainingRun(train_loss, valid_loss, int(np.argmin(valid_loss)) + 1, seconds)


@jaxtyped(typechecker=beartype)
@torch.no_grad()
def logits(model: nn.Module, split: Split) -> Float[Tensor, "beats classes"]:
    """The model's three scores per beat, on the CPU."""
    model.eval()
    model_device = next(model.parameters()).device
    return torch.cat(
        [
            model(beats.to(model_device)).cpu()
            for beats, _ in split.loader(batch_size=512)
        ]
    )


@jaxtyped(typechecker=beartype)
def p_abnormal(
    scores: Float[Tensor, "beats classes"], temperature: float = 1.0
) -> Float[np.ndarray, " beats"]:
    """p(abnormal) = 1 - p(N), with the scores divided by `temperature` before the
    softmax."""
    return 1.0 - torch.softmax(scores / temperature, dim=-1)[:, 0].numpy()


class Reliability(TypedDict):
    """Per bin of p(abnormal): `mean_p`, the mean predicted probability; `share`, the
    share of abnormal beats; `count`, the number of beats."""

    mean_p: Float[np.ndarray, " bins"]
    share: Float[np.ndarray, " bins"]
    count: Int[np.ndarray, " bins"]


@jaxtyped(typechecker=beartype)
def reliability(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    bins: int = 10,
) -> Reliability:
    """The beats in `bins` equal bins of their p(abnormal) `probabilities`. Per bin:
    `mean_p`, the mean predicted probability; `share`, the share of `abnormal` beats;
    `count`, the number of beats. A bin without beats has NaN for `mean_p` and `share`."""
    bin_of_beat = np.minimum((probabilities * bins).astype(int), bins - 1)
    count = np.bincount(bin_of_beat, minlength=bins)
    with np.errstate(invalid="ignore"):
        promised = np.bincount(bin_of_beat, weights=probabilities, minlength=bins)
        kept = np.bincount(bin_of_beat, weights=abnormal, minlength=bins)
        mean_p, share = promised / count, kept / count
    return {"mean_p": mean_p, "share": share, "count": count}


COLOURS = ("#0072B2", "#D55E00", "#CC79A7")  # Okabe-Ito, one per version


def reliability_plot(
    ax: Axes, tables: dict[str, Reliability], title: str, shares: bool = False
) -> None:
    """Draw the `reliability` of every version in `tables` on `ax`, against the diagonal.
    The area of a dot is the number of beats in its bin; `shares` writes the share
    abnormal beside every dot. The count of the lowest bin of the last version is named."""
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="calibrated")
    for colour, (name, table) in zip(COLOURS, tables.items(), strict=False):
        ax.plot(
            table["mean_p"], table["share"], "o-", color=colour, lw=1, ms=3, label=name
        )
        dot_area = 3 + 400 * table["count"] / table["count"].sum()
        ax.scatter(
            table["mean_p"],
            table["share"],
            s=dot_area,
            color=colour,
            alpha=0.6,
            clip_on=False,
        )
        if shares:
            for i, (mean_p, share) in enumerate(
                zip(table["mean_p"], table["share"], strict=True)
            ):
                offset = (10, 4) if i == 0 else (6, -10)
                ax.annotate(
                    f"{share:.0%}",
                    (mean_p, share),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8,
                )
    last_table = list(tables.values())[-1]
    ax.annotate(
        f"{last_table['count'][0]} beats in the lowest bin",
        (last_table["mean_p"][0], last_table["share"][0]),
        xytext=(0.45, 0.04),
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.8},
    )
    ax.set_xlabel("mean p(abnormal) in the bin")
    ax.set_ylabel("share of beats that are abnormal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="upper left")


@jaxtyped(typechecker=beartype)
def nll(
    scores: Float[Tensor, "beats classes"],
    abnormal: Int[np.ndarray, " beats"],
    temperature: float,
) -> float:
    """The NLL: the mean of -log p of what happened, for the `abnormal` labels under
    p(abnormal) at `temperature`. The cross-entropy, on two labels."""
    probabilities = np.clip(p_abnormal(scores, temperature), 1e-7, 1 - 1e-7)
    return float(
        -np.mean(
            abnormal * np.log(probabilities)
            + (1 - abnormal) * np.log(1 - probabilities)
        )
    )


@jaxtyped(typechecker=beartype)
def fit_temperature(
    scores: Float[Tensor, "beats classes"], abnormal: Int[np.ndarray, " beats"]
) -> float:
    """The one temperature T with the lowest `nll` on these beats, between 0.05 and 20."""

    def nll_at(log_temperature: float) -> float:
        return nll(scores, abnormal, float(np.exp(log_temperature)))

    search = minimize_scalar(  # search log T, so that T stays positive
        nll_at,
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    return float(np.exp(search.x))


@jaxtyped(typechecker=beartype)
def fit_curve(
    probabilities: Float[np.ndarray, " beats"], abnormal: Int[np.ndarray, " beats"]
) -> IsotonicRegression:
    """A calibration curve fitted on these beats: isotonic regression of the `abnormal`
    labels on their p(abnormal) `probabilities`, a staircase that only goes up. Its
    `predict(probabilities)` gives the calibrated p(abnormal), one per beat, clipped to
    0 and 1 outside the fitted range of p."""
    curve = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    return curve.fit(probabilities, abnormal)


@jaxtyped(typechecker=beartype)
def cost_one(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    threshold: float,
    costs: Costs,
) -> float:
    """The total cost of an alarm when p >= `threshold` and nothing below it."""
    alarm = probabilities >= threshold
    missed = np.sum(~alarm & (abnormal == 1))  # abnormal, nothing done
    false_alarms = np.sum(alarm & (abnormal == 0))  # normal, an alarm
    return float(missed * costs.missed + false_alarms * costs.false_alarm)


@jaxtyped(typechecker=beartype)
def cost_two(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    lower: float,
    upper: float,
    costs: Costs,
) -> float:
    """The total cost of nothing below `lower`, an alarm at or above `upper`, and a
    referral in between. Needs `lower <= upper`; with them equal nobody is referred."""
    nothing, alarm = probabilities < lower, probabilities >= upper
    referred = ~nothing & ~alarm
    missed = np.sum(nothing & (abnormal == 1))  # abnormal, nothing done
    false_alarms = np.sum(alarm & (abnormal == 0))  # normal, an alarm
    return float(
        missed * costs.missed
        + false_alarms * costs.false_alarm
        + referred.sum() * costs.referral
    )


@jaxtyped(typechecker=beartype)
def cost_grid(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    costs: Costs,
) -> Float[np.ndarray, "lower upper"]:
    """The total cost of `cost_two` for every pair of thresholds of `GRID`,
    `(lower, upper)`, NaN where lower > upper. The diagonal is one threshold."""
    count = len(GRID)
    totals = np.full((count, count), np.nan)
    for i, lower in enumerate(GRID):
        for j in range(i, count):
            totals[i, j] = cost_two(probabilities, abnormal, lower, GRID[j], costs)
    return totals


@jaxtyped(typechecker=beartype)
def best_one(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    costs: Costs,
) -> tuple[float, float]:
    """The threshold of `GRID` with the lowest `cost_one`, and that cost."""
    totals = [cost_one(probabilities, abnormal, threshold, costs) for threshold in GRID]
    i = int(np.argmin(totals))
    return float(GRID[i]), totals[i]


@jaxtyped(typechecker=beartype)
def best_two(
    probabilities: Float[np.ndarray, " beats"],
    abnormal: Int[np.ndarray, " beats"],
    costs: Costs,
) -> tuple[float, float, float]:
    """The pair `(lower, upper)` of `GRID` with the lowest `cost_two`, and that cost."""
    totals = cost_grid(probabilities, abnormal, costs)
    i, j = np.unravel_index(np.nanargmin(totals), totals.shape)
    return float(GRID[i]), float(GRID[j]), float(totals[i, j])


def from_costs(costs: Costs) -> tuple[float, float]:
    """The thresholds that follow from the costs for calibrated probabilities: refer
    while the referral costs less than both p * missed and (1 - p) * false_alarm.
    Without a profitable referral both are the one threshold of an alarm."""
    alarm = costs.false_alarm / (costs.false_alarm + costs.missed)
    lower = costs.referral / costs.missed
    upper = 1.0 - costs.referral / costs.false_alarm
    if lower >= upper:
        return alarm, alarm
    return lower, upper

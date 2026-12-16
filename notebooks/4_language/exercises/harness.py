"""What lesson 4 gives the study of `study.py`: the SCOTUS opinions as two streams, the
trainer, the baseline and the params a run logs. The study itself (the budget, the
search, the winner rerun, the difference with the baseline in points) is
`hpo.exercise.Exercise`, the same in every lesson.

The data is that of notebooks 4.3 and 4.5: the opinions of lex_glue's train years
(1946–1982), every chunk of 512 tokens, as two streams of the same chunks
(`long_documents.period_streams`):

- `embed`: one `bge-large-en-v1.5` vector of 1024 numbers per chunk;
- `regex`: per chunk a 0 or 1 for each of 58 legal patterns, standardised with the mean
  and the standard deviation of the shares of the run's training opinions, as 4.5 did.

Every batch is the two streams as `Padded` batches, `(embed, regex)`, each padded to the
longest opinion of the batch. They are carved as in 4.3: 4,000 opinions to train, 500 to
validate on, 500 to test. A run is scored on validation; test is left alone, for the end
of the course.

The trainer axes, besides `lr`:

- `share`: the share of the training opinions a run trains on, from 0.05 to 1, the same
  share of every issue area (at least one opinion each). The opinions under a smaller
  share are a subset of those under a larger one. Every run logs `n_train`;
- `max_chunks`: the most chunks a run reads of an opinion, its first ones, from 1 to
  `CHUNKS_ALL` (every chunk of the longest opinion). Every run logs `chunks_read`, the
  chunks it reads of an opinion on average.

An epoch is a fixed number of optimizer steps, one pass over all 4,000 training
opinions, whatever the share: under a share of 0.25 an epoch passes over its opinions
four times. A run trains until its validation macro F1 has not improved for `PATIENCE`
epochs, or for `EPOCHS` epochs at most, and keeps the parameters of its best epoch.

The notebook's helpers are at the end: `run` (one run, logged and stored), `table`,
`f1_per_area`, `search` (the search of Part 1) and `from_study` (a setting of
`study.py`).
"""

import ast
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from loguru import logger
from notebooktester import param
from pandas.io.formats.style import Styler
from torch import Tensor, nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from vectormesh.components import DynamicPadding
from vectormesh.types import Padded

# long_documents.py sits in the lesson folder, one up from this one
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from long_documents import (
    AREAS,
    CLASSES,
    DIM,
    Streams,
    carve,
    period_streams,
)

from hpo.exercise import Baseline, Data
from hpo.measure import (
    Architecture,
    Confusion,
    Fit,
    OnEpoch,
    ScoreMetric,
    Training,
)
from hpo.record import Idea, RunRecord, Store, StudyLog
from hpo.record.runs import Role
from hpo.search import Choice, Config, Float, Int, Param, Space

# the notebook and study.py print what a run found, not the progress of every download
logger.remove()
logger.add(sys.stderr, level="WARNING")
optuna.logging.set_verbosity(optuna.logging.WARNING)

EPOCHS = param(100, test=1)  # the most epochs a run trains
# the epochs in a row without a better validation macro F1 after which a run stops
PATIENCE = param(10, test=1)
REPEATS = 1  # one seed per run, the course's default
BATCH = 64
N_PATTERNS = 58
# The longest opinion of the training years, in chunks: a run with this `max_chunks`
# reads every chunk of every opinion.
CHUNKS_ALL = 234
N_TRAIN_ALL = 4000  # the training opinions of the carve, share 1

# The values a string param can take, for the runs that are given their params (see
# hpo.record.StudyLog).
CHOICES: dict[str, list[str]] = {
    "dataset": ["scotus"],
    "aggregate": ["mean", "weighted"],
}

# The baseline's choices, under the names the class view puts on its axes: the masked
# mean of the chunk vectors and one linear layer, every chunk, every training opinion.
LINEAR: Config = {
    "dataset": "scotus",
    "share": 1.0,
    "max_chunks": CHUNKS_ALL,
    "width": 0,
    "attention": False,
    "aggregate": "mean",
    "regex": False,
    "dense": False,
    "dropout": 0.0,
    "lr": 1e-3,
}


@cache
def parts() -> tuple[Streams, Streams]:
    """The training and the validation opinions of the carve of 4.3."""
    train, valid, _ = carve(period_streams("train"))
    return train, valid


@cache
def order() -> list[np.ndarray]:
    """Per issue area its training opinions in the order a share takes them: shuffled
    once with a fixed seed, so a share of 0.25 is a subset of a share of 0.5."""
    labels = parts()[0].labels.numpy()
    rng = np.random.default_rng(0)
    return [rng.permutation(np.flatnonzero(labels == c)) for c in range(len(CLASSES))]


def check_share(share: object) -> float:
    """`share` as it stands, or a `ValueError` that says what a share is."""
    number = isinstance(share, int | float) and not isinstance(share, bool)
    if not number or not 0.05 <= float(share) <= 1:
        raise ValueError(
            "share is the share of the training opinions a run trains on, a number "
            f"from 0.05 to 1 (every opinion), not {share!r}"
        )
    return float(share)


def check_max_chunks(max_chunks: object) -> int:
    """`max_chunks` as it stands, or a `ValueError` that says what it is."""
    whole = isinstance(max_chunks, int | np.integer) and not isinstance(
        max_chunks, bool
    )
    if not whole or not 1 <= int(max_chunks) <= CHUNKS_ALL:
        raise ValueError(
            "max_chunks is the most chunks a run reads of an opinion, a whole number "
            f"from 1 to {CHUNKS_ALL} (every chunk), not {max_chunks!r}"
        )
    return int(max_chunks)


def cut(share: float = 1.0) -> np.ndarray:
    """The rows of the training opinions a run trains on: `share` of every issue area,
    at least one opinion each."""
    share = check_share(share)
    taken = [rows[: max(1, round(share * len(rows)))] for rows in order()]
    return np.sort(np.concatenate(taken))


def standardise(train: Streams, docs: Streams) -> Streams:
    """`docs` with every pattern of its regex stream minus its mean share over the
    opinions of `train`, divided by its standard deviation there. The masked mean of
    the standardised chunks is then the standardised share of an opinion, as in 4.5."""
    shares = torch.stack([m.mean(0) for m in train.streams["regex"]])
    mean, std = shares.mean(0), shares.std(0) + 1e-6
    regex = [(m - mean) / std for m in docs.streams["regex"]]
    return Streams({"embed": docs.streams["embed"], "regex": regex}, docs.labels)


class Opinions(torch.utils.data.Dataset):
    """Opinions as batches: the item of a list of rows is the two streams of those
    opinions as `Padded` batches, the first `max_chunks` chunks of each, and their
    labels."""

    def __init__(self, docs: Streams, max_chunks: int) -> None:
        self.docs = docs
        self.max_chunks = max_chunks
        self.pad = DynamicPadding()  # every batch to its longest opinion

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, index: list[int]) -> tuple[tuple[Padded, Padded], Tensor]:
        rows, k = index, self.max_chunks
        embed, regex = (
            self.pad([stream[i][:k] for i in rows])
            for stream in self.docs.streams.values()
        )
        return (embed, regex), self.docs.labels[rows]

    def chunks_read(self) -> float:
        """The chunks a run reads of an opinion, on average."""
        return float(
            np.mean([min(len(m), self.max_chunks) for m in self.docs.streams["embed"]])
        )


def loader(docs: Opinions, steps: int | None = None) -> DataLoader:
    """Batches of `BATCH` opinions: `steps` batches drawn in random order (passing over
    the opinions as often as that takes), or every opinion once, in order."""
    if steps is None:
        batches = BatchSampler(range(len(docs)), BATCH, drop_last=False)
    else:
        draw = RandomSampler(range(len(docs)), num_samples=steps * BATCH)
        batches = BatchSampler(draw, BATCH, drop_last=False)
    return DataLoader(docs, sampler=batches, batch_size=None, collate_fn=lambda b: b)


def example(chunks: int) -> tuple[Padded, Padded]:
    """Two opinions of `chunks` chunks each, as a batch: what the FLOPs and the latency
    of a model are measured on."""
    full = torch.ones(2, chunks, dtype=torch.bool)
    return (
        Padded(torch.zeros(2, chunks, DIM), full),
        Padded(torch.zeros(2, chunks, N_PATTERNS), full),
    )


@dataclass
class Patience:
    """Stops a run once its validation macro F1 has not improved for `patience` epochs,
    and keeps the parameters and the scores of its best epoch."""

    model: nn.Module
    patience: int
    best: float = -1.0
    epoch: int = 0  # the kept epoch, counted from 1
    waited: int = 0
    state: dict[str, Tensor] = field(default_factory=dict)
    confusion: Confusion | None = None
    fit: Fit = field(default_factory=Fit)

    def see(self, epoch: int, fit: Fit) -> bool:
        """Record the fit after `epoch` (counted from 0); True when the run should stop."""
        f1 = fit.scores().macro_f1
        self.fit = fit
        if f1 > self.best:
            self.best, self.epoch, self.waited = f1, epoch + 1, 0
            self.state = {
                k: v.detach().clone() for k, v in self.model.state_dict().items()
            }
            self.confusion = fit.confusion
        else:
            self.waited += 1
        return self.waited >= self.patience

    def kept(self) -> Fit:
        """The fit with the parameters and the confusion of the kept epoch."""
        if self.state:
            self.model.load_state_dict(self.state)
        return self.fit.model_copy(update={"confusion": self.confusion})


class Settled(Exception):
    """Raised after an epoch to end a run whose validation macro F1 stopped improving."""


class Linear(nn.Module):
    """The baseline: the masked mean of an opinion's chunk vectors, one linear layer."""

    def __init__(self, dim: int, n_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, n_classes)

    def forward(self, streams: tuple[Padded, Padded]) -> Tensor:
        embed = streams[0]
        mask = embed.mask.unsqueeze(-1).float()
        mean = (embed.values * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.linear(mean)


@dataclass
class Lesson4:
    """Lesson 4's harness for `hpo.exercise.Exercise`: a model over an opinion's chunks."""

    lesson: int = 4
    epochs: int = EPOCHS
    repeats: int = REPEATS
    patience: int = PATIENCE
    # the keys of a search space the harness reads; every other key is the design's
    trainer: frozenset[str] = frozenset(
        {"dataset", "share", "max_chunks", "epochs", "lr"}
    )
    choices: Mapping[str, Sequence[str]] = field(default_factory=lambda: CHOICES)
    store: Store = field(default_factory=Store.default)

    def data(self, config: Config) -> Data:
        if config.get("dataset", "scotus") != "scotus":
            raise KeyError(
                f"lesson 4 has one dataset, 'scotus', not {config['dataset']!r}"
            )
        if "per_class" in config:
            raise KeyError(
                "the harness has no axis 'per_class': a run shrinks its data with "
                "'share', the share of the training opinions, from 0.05 to 1"
            )
        max_chunks = check_max_chunks(config.get("max_chunks", CHUNKS_ALL))
        all_train, valid = parts()
        train = all_train.take(cut(check_share(config.get("share", 1.0))))
        train_docs = Opinions(standardise(train, train), max_chunks)
        valid_docs = Opinions(standardise(train, valid), max_chunks)
        steps = -(-N_TRAIN_ALL // BATCH)  # one pass over every training opinion
        read = train_docs.chunks_read()
        return Data(
            train=loader(train_docs, steps),
            test=loader(valid_docs),
            classes=CLASSES,
            example=example(max(1, round(read))),
            dims={
                "dim": DIM,
                "n_patterns": N_PATTERNS,
                "max_chunks": max_chunks,
                "chunks_read": round(read),
                "n_train": len(train),
                "steps_per_epoch": steps,
            },
        )

    def fit(
        self,
        model: nn.Module,
        data: Data,
        config: Config,
        on_epoch: OnEpoch | None = None,
    ) -> Fit:
        """Train `model` until its validation macro F1 settles, and keep its best epoch.
        Every setting of `hpo.measure.Training` is named, defaults included."""
        patience = Patience(model, self.patience)

        def watch(epoch: int, fit: Fit) -> None:
            if on_epoch is not None:
                on_epoch(epoch, fit)
            if patience.see(epoch, fit):
                raise Settled

        training = Training(
            lr=float(config.get("lr", 1e-3)),
            epochs=int(config.get("epochs", EPOCHS)),
            logdir=self.store.logdir(),
            optimizer=torch.optim.AdamW,
            optimizer_kwargs={
                "weight_decay": 0.01,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "amsgrad": False,
            },
            param_groups=None,  # every parameter in one group, at `lr`
            scheduler=None,  # `lr` stays where it starts
            scheduler_interval="epoch",
            # a run stops through `Patience` (PATIENCE), which watches the validation
            # macro F1, not vectormesh's early stopping on the loss
            metrics=[
                ScoreMetric("accuracy", data.classes),
                ScoreMetric("macro_recall", data.classes),
                ScoreMetric("macro_f1", data.classes),
            ],
            earlystop_kwargs=None,
            loss_fn=nn.CrossEntropyLoss(weight=None, label_smoothing=0.0),
            device="cpu",
        )
        try:
            training.fit(model, data.train, data.test, data.classes, watch)
        except Settled:
            pass
        return patience.kept()

    def baseline(self, dataset: str) -> Baseline:
        """The masked mean of the chunk vectors and one linear layer, every chunk of
        every training opinion."""
        return Baseline(
            config={**LINEAR, "dataset": dataset, "epochs": EPOCHS},
            make=lambda data: Linear(data.dims["dim"], len(data.classes)),
        )

    def params(self, config: Config, data: Data) -> dict[str, Param]:
        """The params of a run: its choices, the budget, and the size of its data, with
        the training opinions (`n_train`) and the chunks read of an opinion
        (`chunks_read`)."""
        return {"epochs": EPOCHS, **config, **data.dims}


def kept_epoch(fit: Fit) -> int:
    """The epoch whose parameters a run kept, counted from 1: its best validation
    macro F1."""
    return int(np.argmax(fit.curves.macro_f1)) + 1


HARNESS = Lesson4()


# The notebook's helpers. Part 1 is the same for everyone, so its idea is the course's:
# "lesson 4 as handed out".
SEED = 0
OBJECTIVE = "macro_f1"
NOTEBOOK = "lesson4-notebook"
# Okabe-Ito, one hue per group, told apart without colour vision
HUES = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
Make = Callable[[Config, Data], nn.Module]


@cache
def notebook_runs() -> StudyLog:
    """The study `lesson4-notebook-runs`: the runs of Part 1 that are not trials."""
    return StudyLog.runs(
        name=f"{NOTEBOOK}-runs",
        idea=Idea.handed_out(lesson=4),
        objective=OBJECTIVE,
        choices=CHOICES,
    )


def results() -> Path:
    """The file every run of Part 1 is stored in, by name."""
    name = "part1-test.json" if HARNESS.store.testing else "part1.json"
    return HARNESS.store.root.parent / "lesson4" / name


def stored() -> dict:
    path = results()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def store(rows: Sequence[dict]) -> None:
    kept = stored() | {row["name"]: row for row in rows}
    results().parent.mkdir(parents=True, exist_ok=True)
    results().write_text(json.dumps(kept), encoding="utf-8")


def run(name: str, config: Config, role: Role, experiment: str, make: Make) -> dict:
    """One run of `config` from `SEED`: trained until it settles, its macro F1, F1 per
    issue area, FLOPs and latency measured, logged to `lesson4-notebook-runs` and
    stored under `name`."""
    data = HARNESS.data(config)
    torch.manual_seed(SEED)
    model = make(config, data)
    start = time.time()
    fit = HARNESS.fit(model, data, config)
    seconds = time.time() - start
    architecture = Architecture.of(model, data.example)
    notebook_runs().log(
        name=name,
        role=role,
        results=fit.as_repeats(),
        dataset="scotus",
        params=HARNESS.params(config, data),
        architecture=architecture,
    )
    scores = fit.scores()
    row = {
        "name": name,
        "experiment": experiment,
        "macro_f1": scores.macro_f1,
        "accuracy": scores.accuracy,
        "f1": scores.f1,
        "flops": architecture.flops_per_image,
        "n_params": architecture.n_params,
        "kept_epoch": kept_epoch(fit),
        "epochs_run": len(fit.curves.macro_f1),
        "seconds": seconds,
        "curve": fit.curves.macro_f1,
        "train_loss": fit.curves.train_loss,
        "share": float(config.get("share", 1.0)),
        "n_train": data.dims["n_train"],
        "max_chunks": data.dims["max_chunks"],
        "chunks_read": data.dims["chunks_read"],
    }
    store([row])
    return row


def table(rows: Sequence[dict]) -> Styler:
    """The runs side by side: their data, validation macro F1, size, and how they
    settled."""
    columns = [
        "n_train",
        "chunks_read",
        "macro_f1",
        "accuracy",
        "n_params",
        "flops",
        "kept_epoch",
        "epochs_run",
        "seconds",
    ]
    return (
        pd.DataFrame(rows)
        .set_index("name")[columns]
        .style.format(
            {
                "n_train": "{:,.0f}",
                "macro_f1": "{:.3f}",
                "accuracy": "{:.3f}",
                "n_params": "{:,.0f}",
                "flops": "{:,.0f}",
                "seconds": "{:.0f}",
            }
        )
    )


def area_counts(shares: Sequence[float] = (1.0,)) -> pd.DataFrame:
    """Per issue area, from the largest to the smallest: its training opinions under
    every share of `shares`, and its validation opinions."""
    labels = parts()[0].labels.numpy()
    columns = {
        f"train at share {share:g}": np.bincount(
            labels[cut(share)], minlength=len(CLASSES)
        )
        for share in shares
    }
    columns["validation"] = np.bincount(
        parts()[1].labels.numpy(), minlength=len(CLASSES)
    )
    frame = pd.DataFrame(columns, index=[f"{c} {AREAS[c]}" for c in CLASSES])
    return frame.iloc[
        np.argsort(-np.bincount(labels, minlength=len(CLASSES)), kind="stable")
    ]


def f1_per_area(rows: Sequence[dict]) -> Styler:
    """The validation F1 of every issue area, one column per run, beside the area's
    training opinions under the runs' shares and its validation opinions, from the
    largest area to the smallest."""
    shares = sorted({float(r.get("share", 1.0)) for r in rows}, reverse=True)
    names: list[str] = [str(r["name"]) for r in rows]
    counts = area_counts(shares)
    for name, r in zip(names, rows, strict=True):
        counts[name] = [r["f1"][label.split()[0]] for label in counts.index]
    formats: dict[str, str] = dict.fromkeys(names, "{:.2f}")
    styled: Styler = counts.style
    styled.format(formats)
    return styled


def search(space: Space, n_trials: int, make: Make, experiment: str) -> list[dict]:
    """The search of Part 1 in the study `lesson4-notebook`: `n_trials` trials drawn at
    random from `space`, each trained until it settles and logged with its FLOPs and
    latency. Returns them as rows."""
    log = StudyLog.search(
        name=NOTEBOOK,
        space=space,
        idea=Idea.handed_out(lesson=4),
        objective=OBJECTIVE,
        attrs={"origin": "notebook"},
        sampler=optuna.samplers.RandomSampler(),
        pruner=optuna.pruners.NopPruner(),
    )

    mine: list[int] = []  # the numbers of this search's trials

    def run_trial(trial: optuna.Trial) -> float:
        mine.append(trial.number)
        config = space.draw(trial)
        data = HARNESS.data(config)
        model = make(config, data)
        seen = Fit()

        def to_optuna(epoch: int, fit: Fit) -> None:
            trial.report(fit.scores().get(OBJECTIVE), epoch)

        try:
            seen = HARNESS.fit(model, data, config, to_optuna)
            return seen.scores().get(OBJECTIVE)
        finally:
            log.record(
                trial,
                RunRecord(
                    role="trial",
                    dataset="scotus",
                    config=config,
                    fixed=space.fixed(),
                    train_seconds=seen.seconds,
                    curves=seen.curves,
                    scores=seen.confusion.scores() if seen.confusion else None,
                    confusion=seen.confusion,
                    extra=dict(data.dims),
                ),
                Architecture.of(model, data.example),
            )

    # no progress bar: a saved notebook keeps it at its first frame
    log.study.optimize(run_trial, n_trials=n_trials)
    done = [t for t in log.trials(optuna.trial.TrialState.COMPLETE) if t.number in mine]
    rows = [
        {
            "name": f"trial {t.number}",
            "experiment": experiment,
            "macro_f1": t.value,
            "n_train": t.user_attrs["n_train"],
            "chunks_read": t.user_attrs["chunks_read"],
            "flops": t.user_attrs["flops_per_image"],
            "seconds": t.user_attrs.get("train_seconds"),
            **t.params,
        }
        for t in done
    ]
    store(rows)
    return rows


def rows_of(study: str) -> list[dict]:
    """The finished trials of the Optuna study `study` as rows for `table` and
    `f1_per_area`: every axis of the config beside macro F1, F1 per area, the chunks
    read and the FLOPs."""
    done = StudyLog.load(name=study).trials(optuna.trial.TrialState.COMPLETE)
    return [
        {
            **t.user_attrs["config"],
            "name": f"trial {t.number}",
            "macro_f1": t.value,
            "f1": t.user_attrs["metrics"]["f1"],
            "n_train": t.user_attrs["n_train"],
            "chunks_read": t.user_attrs["chunks_read"],
            "flops": t.user_attrs["flops_per_image"],
            "n_params": t.user_attrs["n_params"],
            "seconds": t.user_attrs.get("train_seconds"),
        }
        for t in done
    ]


def from_study(name: str) -> Param | Space:
    """The value `study.py` gives `name` (`"SPACE"`, `"MINUTES"`), as it stands. Only that
    assignment is read: the rest of `study.py` asks for your own words first."""
    source = (Path(__file__).resolve().parent / "study.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name:
            names = {"Space": Space, "Choice": Choice, "Float": Float, "Int": Int}
            given = {"EPOCHS": EPOCHS, "CHUNKS_ALL": CHUNKS_ALL}
            return eval(ast.unparse(node.value), {**names, **given})
    raise ValueError(f"study.py gives no value to {name}")

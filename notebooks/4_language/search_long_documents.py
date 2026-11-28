"""A search over how a head reads a long document: the aggregation and the number of
chunks it keeps, scored on validation macro F1, for notebook 4.3.5.

Every trial trains a head of `long_documents.py` on the opinions of lex_glue's train
years: the first `max_chunks` chunks of every opinion, padded to `max_chunks` with zero
chunks, then projected, aggregated and scored on the validation 10% of the same years.
Optuna's TPE sampler (seed 0) picks the trials. The test 10% of those years and the later
years are not read: notebook 4.3.6 scores the chosen head on them.

    uv run python notebooks/4_language/search_long_documents.py
    uv run python notebooks/4_language/search_long_documents.py --out results/my_search.json
    uv run python notebooks/4_language/search_long_documents.py --test

The result goes to `--out`, a path next to this script, by default the course's
`results/search_long_documents.json` (with `--test`: two trials of two epochs, into
`results/test/` under the same name): the space, per trial its config, its validation macro F1
per epoch, its kept epoch and its seconds, and the best trial.

The values of the `aggregation` axis are the keys of `AGGREGATORS` below. A new value is
one more entry: its name, and a function that builds its stages for a given width.
"""

import argparse
import json
import time
from pathlib import Path

import long_documents
import optuna
import torch
from long_documents import carve, head, period, train
from vectormesh.components import FixedPadding

from hpo.search import Choice, Int, Space

HERE = Path(__file__).parent
# The values of the aggregation axis: the three heads of notebook 4.3, and any added here.
AGGREGATORS = {
    **long_documents.AGGREGATORS,
}
SPACE = Space(
    {
        "chunks": "512/51",  # the chunk setting of the cache, fixed
        "aggregation": Choice(list(AGGREGATORS)),
        "max_chunks": Int(1, 13),  # 13: the p95 of the chunks per opinion in the cache
    }
)
TRIALS = 24


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--test", action="store_true", help="two short trials, into results/test/"
    )
    parser.add_argument(
        "--out",
        default="results/search_long_documents.json",
        help="where the result goes, relative to this script's folder",
    )
    args = parser.parse_args()
    trials, epochs, patience = (2, 2, 1) if args.test else (TRIALS, 200, 10)
    out = HERE / args.out
    if args.test:
        out = HERE / "results" / "test" / out.name
    torch.set_num_threads(8)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        config = SPACE.draw(trial)
        train_docs, valid_docs, _ = carve(period("train", str(config["chunks"])))
        run = train(
            head(str(config["aggregation"]), aggregators=AGGREGATORS),
            train_docs,
            valid_docs,
            FixedPadding(int(config["max_chunks"])),
            epochs=epochs,
            patience=patience,
        )
        rows.append(
            {
                "number": trial.number,
                "config": config,
                "valid_f1": run.best,
                "curve": run.valid_f1,
                "kept_epoch": run.kept_epoch,
                "seconds": run.seconds,
            }
        )
        print(
            f"{trial.number:3d}  macro F1 {run.best:.3f}  {run.seconds:5.1f}s  {config}",
            flush=True,
        )
        return run.best

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
    )
    start = time.perf_counter()
    study.optimize(objective, n_trials=trials)
    minutes = (time.perf_counter() - start) / 60

    best = rows[study.best_trial.number]
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "space": SPACE.line(),
        "sampler": "TPE, seed 0",
        "minutes": minutes,
        "trials": rows,
        "best": best,
    }
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        f"best trial {best['number']}: {best['config']}, validation {best['valid_f1']:.3f}"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()

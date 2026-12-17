"""The stored run of Part 1 of `05_exercise.ipynb`, for a student who runs it with
`QUICK = True`: `part1_stored.json`, the rows of one full run of Part 1. Run Part 1 in
full first; nothing is trained here.

    cd notebooks/3_scaling_and_search && uv run python part1_stored.py
"""

import json

from exercises.notebook_helper import RUNS, STORED
from optuna.trial import TrialState

from hpo.record import StudyLog


def main() -> None:
    """Keep the rows of E1 to E3 the notebook stored, and the trials of E4 that are in
    its search as it stands. Every kept row says its cap (`per_class`) and its train
    rows (`n_train`); a row without them is left out and named."""
    rows = RUNS.stored()
    done = StudyLog.load(RUNS.name, RUNS.store).trials(TrialState.COMPLETE)
    trials = {f"trial {t.number}" for t in done}
    capped = [r for r in rows.values() if {"per_class", "n_train"} <= r.keys()]
    capless = [r["name"] for r in rows.values() if r not in capped]
    if capless:
        print(f"left out, without per_class and n_train: {', '.join(capless)}")
    kept = [r for r in capped if r["experiment"] != "E4" or r["name"] in trials]
    STORED.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    counts = {
        e: sum(r["experiment"] == e for r in kept) for e in ("E1", "E2", "E3", "E4")
    }
    print(f"written: {STORED.name}, {counts}")


if __name__ == "__main__":
    main()

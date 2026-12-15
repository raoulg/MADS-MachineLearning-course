"""The numbers behind the pictures of class_analysis.py, and the page it writes."""

import json
import math
import re
import types
from collections.abc import Mapping, Sequence
from pathlib import Path

import class_analysis  # ty: ignore[import-not-found]
import pandas as pd
import pytest
from conftest import make_submission
from run_submission import Submission, idea_id, idea_name  # ty: ignore[import-not-found]

from hpo.page.look import Look


def sub(
    student: str,
    experiment: str,
    name: str,
    role: object,
    value: float,
    *,
    lesson: int = 1,
    std: float | None = None,
    n: int = 3,
    **extra: object,
) -> Submission:
    """A submission of the shape submit_runs writes, with the attrs the analysis reads."""
    s = make_submission(student, lesson)
    attrs = {"role": role, "dataset": "dtd", "n_repeats": n, **extra}
    if std is not None:
        attrs["accuracy_std"] = std
    run = s.run.model_copy(
        update={
            "experiment": experiment,
            "run_name": name,
            "value": value,
            "attrs": attrs,
            "params": {"lr": 0.01},
        }
    )
    return s.model_copy(update={"run": run})


def test_origin_and_study_come_from_the_experiment_name() -> None:
    assert class_analysis.origin_of("lesson1-notebook") == "notebook"
    assert class_analysis.origin_of("lesson1-notebook-runs") == "notebook"
    assert class_analysis.origin_of("lesson1-study-sam-depth-runs") == "study"
    assert class_analysis.origin_of("lesson1-search") == "other"
    assert class_analysis.study_of("lesson1-study-sam-depth-runs") == "sam-depth"
    assert class_analysis.study_of("lesson1-study-sam-depth") == "sam-depth"
    assert class_analysis.study_of("lesson1-notebook") is None


def test_only_the_latest_session_of_a_handed_out_run_counts() -> None:
    old = sub(
        "alice",
        "lesson1-notebook-runs",
        "baseline",
        "baseline",
        0.70,
        session="2026-11-01 10:00:00",
    )
    new = sub(
        "alice",
        "lesson1-notebook-runs",
        "baseline",
        "baseline",
        0.80,
        session="2026-11-02 10:00:00",
    )
    other = sub(
        "bob",
        "lesson1-notebook-runs",
        "baseline",
        "baseline",
        0.75,
        session="2026-11-01 10:00:00",
    )
    df = class_analysis.runs_frame([old, new, other])
    assert sorted(df.score) == [0.75, 0.80]


def test_baseline_against_final_in_points_with_both_spreads() -> None:
    study = "lesson1-study-alice-depth"
    df = class_analysis.runs_frame(
        [
            sub("alice", f"{study}-runs", "baseline", "baseline", 0.80, std=0.01),
            sub("alice", f"{study}-runs", "winner", "final", 0.83, std=0.01),
            sub("alice", study, "trial-00", "trial", 0.84),
            sub("alice", study, "trial-01", "trial", 0.79),
        ]
    )
    [row] = class_analysis.comparisons(df).itertuples()
    assert (row.student, row.study) == ("alice", "alice-depth")
    assert row.gain_pt == pytest.approx(3.0)
    assert (row.base_std, row.final_std) == (0.01, 0.01)
    assert "sigma" not in class_analysis.comparisons(df)
    assert row.best_trial == 0.84
    assert row.survived == pytest.approx(0.03 / 0.04)
    assert row.n_trials == 2


def test_the_page_and_compare_give_the_same_gain_for_the_same_repeats() -> None:
    import numpy as np

    from hpo.measure.compare import Comparison

    base, final = np.array([0.80, 0.81, 0.795]), np.array([0.82, 0.835, 0.81, 0.83])
    study = "lesson1-study-alice-depth"
    df = class_analysis.runs_frame(
        [
            sub("alice", f"{study}-runs", "baseline", "baseline", float(base.mean()),
                std=float(base.std()), n=len(base)),
            sub("alice", f"{study}-runs", "winner", "final", float(final.mean()),
                std=float(final.std()), n=len(final)),
        ]
    )  # fmt: skip
    [row] = class_analysis.comparisons(df).itertuples()
    assert row.gain_pt == pytest.approx(Comparison.of("final", final, base).points)


def test_a_study_without_a_baseline_or_a_final_is_not_compared() -> None:
    study = "lesson1-study-alice-depth"
    df = class_analysis.runs_frame(
        [sub("alice", f"{study}-runs", "baseline", "baseline", 0.80, std=0.01)]
    )
    assert class_analysis.comparisons(df).empty


def idea_attrs(author: str, words: str, parents: Sequence[str] = ()) -> dict[str, str]:
    """The five study attrs of an idea, as hpo.record.ideas.Idea.attrs gives them."""
    names = sorted(parents)
    id_ = idea_id(author, words, names)
    return {
        "idea": words,
        "idea_author": author,
        "idea_parents": ",".join(names),
        "idea_id": id_,
        "idea_name": idea_name(id_),
    }


def with_idea(s: Submission, attrs: Mapping[str, str]) -> Submission:
    """`s` with its study carrying the idea `attrs`."""
    study = s.run.study.model_copy(update={"attrs": {**s.run.study.attrs, **attrs}})
    return s.model_copy(update={"run": s.run.model_copy(update={"study": study})})


ROOT = idea_attrs("course", "a head on frozen features")
GHOST = idea_attrs("carol", "an idea nobody submitted", [ROOT["idea_name"]])
ALICE = idea_attrs("alice", "does depth still help", [ROOT["idea_name"]])
BOB = idea_attrs("bob", "is a wider head better", [ROOT["idea_name"]])
MERGE = idea_attrs("alice", "depth and width together", [ALICE["idea_name"], BOB["idea_name"]])  # fmt: skip
ON_GHOST = idea_attrs("bob", "building on a lost idea", [GHOST["idea_name"]])


def class_with_ideas() -> list[Submission]:
    """Two students on the course's root, a merge of both, and one on a lost parent."""
    study = "lesson1-study-alice-depth"
    return [
        with_idea(sub("alice", "lesson1-notebook-runs", "baseline", "baseline", 0.8), ROOT),
        with_idea(sub("bob", "lesson1-notebook-runs", "baseline", "baseline", 0.8), ROOT),
        with_idea(sub("bob", "lesson1-notebook", "trial-00", "trial", 0.81), ROOT),
        with_idea(sub("alice", f"{study}-runs", "baseline", "baseline", 0.80, std=0.01), ALICE),
        with_idea(sub("alice", f"{study}-runs", "winner", "final", 0.83, std=0.01), ALICE),
        with_idea(sub("alice", study, "trial-00", "trial", 0.84), ALICE),
        with_idea(sub("bob", "lesson1-study-bob-wide", "wide", "final", 0.7), BOB),
        with_idea(sub("alice", "lesson1-study-alice-both", "both", "final", 0.7), MERGE),
        with_idea(sub("bob", "lesson1-study-bob-lost", "lost", "final", 0.7), ON_GHOST),
        sub("carol", "lesson1-notebook-runs", "baseline", "baseline", 0.8),
    ]  # fmt: skip


def test_a_run_without_an_idea_has_empty_idea_columns() -> None:
    df = class_analysis.runs_frame(class_with_ideas())
    carol = df[df.student == "carol"].iloc[0]
    assert (carol.idea, carol.idea_name, carol.idea_author, carol.idea_parents) == (
        "", "", "", ""
    )  # fmt: skip
    assert class_analysis.ideas(df[df.student == "carol"], df.iloc[:0]).empty


def test_ideas_merge_share_the_root_and_keep_a_dangling_parent() -> None:
    df = class_analysis.runs_frame(class_with_ideas())
    ids = class_analysis.ideas(df, class_analysis.comparisons(df)).set_index("name")
    assert len(ids) == 5  # carol's run carries no idea, her lost idea is no row
    root = ids.loc[ROOT["idea_name"]]
    assert root.author == "course" and root.parents == []
    assert root.students == ["alice", "bob"] and root.n_runs == 3
    merge = ids.loc[MERGE["idea_name"]]
    assert sorted(merge.parents) == sorted([ALICE["idea_name"], BOB["idea_name"]])
    assert merge.missing == [] and math.isnan(merge.final)
    lost = ids.loc[ON_GHOST["idea_name"]]
    assert lost.parents == lost.missing == [GHOST["idea_name"]]
    alice = ids.loc[ALICE["idea_name"]]
    assert alice.gain_pt == pytest.approx(3.0)


def test_an_idea_searched_twice_shows_the_study_with_the_most_trials() -> None:
    attrs = idea_attrs("alice", "depth on dtd once more")
    runs = []
    for study, final, n in (("alice-aaa", 0.80, 1), ("alice-zzz", 0.85, 3)):
        full = f"lesson1-study-{study}"
        runs += [
            sub("alice", f"{full}-runs", "baseline", "baseline", 0.80, std=0.01),
            sub("alice", f"{full}-runs", "winner", "final", final, std=0.01),
            *(sub("alice", full, f"trial-{i:02d}", "trial", 0.8) for i in range(n)),
        ]
    df = class_analysis.runs_frame([with_idea(r, attrs) for r in runs])
    [row] = class_analysis.ideas(df, class_analysis.comparisons(df)).itertuples()
    assert (row.study, row.final) == ("alice-zzz", 0.85)


def test_the_page_reads_the_objective_most_studies_search() -> None:
    s = sub("alice", "lesson2-study-a-runs", "final", "final", 0.5)
    on_recall = s.model_copy(
        update={
            "run": s.run.model_copy(
                update={
                    "study": s.run.study.model_copy(
                        update={"attrs": {"objective": "macro_recall"}}
                    )
                }
            )
        }
    )
    assert class_analysis.page_metric([on_recall, on_recall, s]) == "macro_recall"
    assert class_analysis.page_metric([]) == "accuracy"


def test_a_run_without_the_metric_has_no_score() -> None:
    old = sub("alice", "lesson1-study-a-runs", "final", "final", 0.8)
    df = class_analysis.runs_frame([old], "macro_recall")
    assert df.score.isna().all()


# ---- the ideas on top of the page, and the window ------------------------------------


def study_runs(
    student: str,
    name: str,
    attrs: Mapping[str, str],
    base: float,
    final: float,
    std: float = 0.01,
    trials: Sequence[tuple[float, str, dict[str, float]]] = (),
    **study: str,
) -> list[Submission]:
    """The runs of one student's study as `hpo.exercise.study.Exercise` logs them: the
    baseline and the winner with their spread, and `trials` as (score, status, params),
    each with its curve; `study` adds study attrs (expects, searched_axes, objective)."""
    full = f"lesson1-study-{name}"
    attrs = {**attrs, **study}
    runs = [
        sub(student, f"{full}-runs", "baseline", "baseline", base, std=std),
        sub(student, f"{full}-runs", "winner", "final", final, std=std),
    ]
    for i, (score, status, params) in enumerate(trials):
        t = sub(
            student,
            full,
            f"trial-{i:02d}",
            "trial",
            score,
            accuracy=[score - 0.1, score],
        )
        run = t.run.model_copy(
            update={"status": status, "params": params, "start_time": i}
        )
        runs.append(t.model_copy(update={"run": run}))
    return [with_idea(r, attrs) for r in runs]


def with_attrs(s: Submission, **attrs: object) -> Submission:
    """`s` with `attrs` added to its run's user attrs."""
    run = s.run.model_copy(update={"attrs": {**s.run.attrs, **attrs}})
    return s.model_copy(update={"run": run})


def rehearsal() -> tuple[list[Submission], dict[str, dict[str, str]]]:
    """The plan of the rehearsal: a1 and b2 on the course's idea, b1 on a1, c1 on b2, c2 a
    merge of b1 and c1, d1 on c1."""
    a1 = idea_attrs("a", "does a wider head still help", [ROOT["idea_name"]])
    b2 = idea_attrs("b", "skip or gate, which one carries it", [ROOT["idea_name"]])
    b1 = idea_attrs("b", "a second layer on the wide head", [a1["idea_name"]])
    c1 = idea_attrs("c", "the skip with a lower learning rate", [b2["idea_name"]])
    c2 = idea_attrs(
        "c", "wide and deep with the skip", [b1["idea_name"], c1["idea_name"]]
    )
    d1 = idea_attrs("d", "input noise on the skip head", [c1["idea_name"]])
    runs = [
        with_idea(
            sub("a", "lesson1-notebook-runs", "baseline", "baseline", 0.70, std=0.01),
            ROOT,
        )
    ]
    for student, name, attrs, final in (
        ("a", "a-wide", a1, 0.75), ("b", "b-skip", b2, 0.74), ("b", "b-deep", b1, 0.755),
        ("c", "c-lr", c1, 0.76), ("c", "c-both", c2, 0.80), ("d", "d-noise", d1, 0.70),
    ):  # fmt: skip
        runs += study_runs(student, name, attrs, 0.70, final, expects=f"{name} pays")
    return runs, {"a1": a1, "b2": b2, "b1": b1, "c1": c1, "c2": c2, "d1": d1}


def test_an_idea_stands_one_column_right_of_its_furthest_parent() -> None:
    runs, named = rehearsal()
    df = class_analysis.runs_frame(runs)
    ids = class_analysis.ideas(df, class_analysis.comparisons(df)).set_index("name")
    depth = class_analysis.idea_depths(ids.reset_index())
    rounds = {k: depth[v["idea_name"]] for k, v in named.items()}
    assert rounds == {"a1": 1, "b2": 1, "b1": 2, "c1": 2, "c2": 3, "d1": 3}
    assert depth[ROOT["idea_name"]] == 0
    assert ids.loc[named["c2"]["idea_name"], "expects"] == "c-both pays"
    eds = class_analysis.edges(ids.reset_index())
    assert len(eds) == 7 and eds.number.sum() == 5  # the two from the course carry none


def test_a_link_carries_the_childs_final_on_its_parents_final_with_its_spread() -> None:
    runs, named = rehearsal()
    df = class_analysis.runs_frame(runs)
    assert (
        class_analysis.class_noise(df) is None
    )  # every baseline scores 0.70: no spread
    eds = class_analysis.edges(class_analysis.ideas(df, class_analysis.comparisons(df)))
    arrow = eds.set_index(["parent", "child"])
    # two finals of three repeats, each a std of 0.01 (ddof=0)
    se = math.sqrt(2 * 0.01**2 / 2)

    def at(parent: str, child: str) -> pd.Series:
        return arrow.loc[(named[parent]["idea_name"], named[child]["idea_name"])]

    near = at("a1", "b1")  # 0.755 on 0.75
    assert near.diff_pt == pytest.approx(0.5)
    assert near.spread_pt == pytest.approx(100 * se)
    assert at("c1", "c2").diff_pt == pytest.approx(4.0)  # 0.80 on 0.76
    lower = at("c1", "d1")  # 0.70 on 0.76
    assert lower.diff_pt == pytest.approx(-6.0)
    assert not {"sigma", "verdict", "band_pt"} & set(eds.columns)
    course = arrow.loc[(ROOT["idea_name"], named["a1"]["idea_name"])]
    assert not course.number and "handed-out" in course.why


def test_a_link_reads_the_class_noise_when_the_baseline_was_rerun() -> None:
    a = idea_attrs("a", "the parent", [ROOT["idea_name"]])
    b = idea_attrs("b", "the child", [a["idea_name"]])
    runs = study_runs("a", "a-p", a, 0.70, 0.75) + study_runs("b", "b-c", b, 0.72, 0.76)
    runs += [sub(f"s{i}", "lesson1-notebook-runs", "baseline", "baseline", 0.71, std=0.01)
             for i in range(2)]  # fmt: skip
    df = class_analysis.runs_frame(runs)
    noise = class_analysis.class_noise(df)
    assert noise is not None and noise.n == 4
    assert noise.spread == pytest.approx(
        class_analysis.pd.Series([0.70, 0.72, 0.71, 0.71]).std()
    )
    assert noise.between == pytest.approx(math.sqrt(2) * noise.spread)
    eds = class_analysis.edges(
        class_analysis.ideas(df, class_analysis.comparisons(df)), noise
    )
    [arrow] = eds[eds.number].itertuples()
    assert arrow.diff_pt == pytest.approx(1.0)
    assert arrow.spread_pt == pytest.approx(100 * noise.between)


GHOST_CHILD = idea_attrs("dave", "on a parent nobody sent", ["plaid-eagle-75"])


def test_the_demo_keeps_a_merge_a_missing_parent_and_curves() -> None:
    from class_demo import demo_submissions  # ty: ignore[import-not-found]

    df = class_analysis.runs_frame(demo_submissions())
    ids = class_analysis.ideas(df, class_analysis.comparisons(df))
    assert (ids.parents.map(len) == 2).any()
    assert ids.missing.map(bool).any()
    assert (ids[ids.author != "course"].expects != "").all()
    assert df[df.role == "trial"].curve.map(bool).all()
    assert class_analysis.edges(ids).number.any()


# ---- a large class, the teacher, and what an arrow or a window shows -----------------


def big_class(n: int = 30) -> list[Submission]:
    """`n` students, each with a baseline and a final of a study of their own on the
    course's root."""
    runs = []
    for i in range(n):
        student = f"s{i:02d}"
        idea = idea_attrs(student, f"idea number {i}", [ROOT["idea_name"]])
        runs += study_runs(student, f"{student}-x", idea, 0.70, 0.70 + i / 1000)
    return runs


def test_a_merge_is_as_deep_as_its_deepest_parent_not_its_nearest() -> None:
    runs, named = rehearsal()
    # on a1 (depth 1) and b1 (depth 2): depth 3 by the longest path, 2 by the shortest
    e1 = idea_attrs("e", "the wide head and its second layer", [named["a1"]["idea_name"], named["b1"]["idea_name"]])  # fmt: skip
    runs += study_runs("e", "e-merge", e1, 0.70, 0.76)
    df = class_analysis.runs_frame(runs)
    ids = class_analysis.ideas(df, class_analysis.comparisons(df))
    assert class_analysis.idea_depths(ids)[e1["idea_name"]] == 3


def teacher_class() -> list[Submission]:
    """Four students' studies, and the teacher's handed-out notebook run twice: an
    earlier execution and the latest, which holds two baselines."""
    runs, _ = rehearsal()
    for session, n in (("2026-11-16 22:00:00", 1), ("2026-11-16 23:00:00", 2)):
        for i in range(n):
            runs.append(
                with_idea(
                    sub("tutor", "lesson1-notebook-runs", "baseline", "baseline", 0.71 + i / 100,
                        std=0.01, session=session),
                    ROOT,
                )
            )  # fmt: skip
    return runs


def test_the_page_says_one_number_of_runs_and_names_the_rest() -> None:
    runs = teacher_class()
    df = class_analysis.runs_frame(runs)
    assert len(runs) - len(df) == 1  # the teacher's earlier execution
    page = class_analysis.build_page(df, 1, "owner/runs at main", teacher="tutor",
                                     submitted=len(runs))  # fmt: skip
    line = class_analysis.source_line("owner/runs at main", len(runs), len(df))
    assert line.startswith(
        f"{len(runs)} runs submitted to owner/runs at main. 1 of them"
    )
    assert f"the page reads {len(df)} runs." in line
    assert class_analysis.html.escape(line) in page
    same = class_analysis.source_line("owner/runs at main", len(df), len(df))
    assert same == f"{len(df)} runs submitted to owner/runs at main."


def test_the_class_repository_names_its_owner() -> None:
    m = class_analysis.GITHUB.search("https://github.com/someone/class-runs.git")
    assert m is not None and m.groups() == ("someone", "class-runs")
    m = class_analysis.GITHUB.search("git@github.com:owner/runs")
    assert m is not None and m.groups() == ("owner", "runs")


def test_the_demo_has_a_teacher_who_ran_the_notebook_twice() -> None:
    from class_demo import DEMO_TEACHER, demo_submissions  # ty: ignore[import-not-found]

    subs = demo_submissions()
    df = class_analysis.runs_frame(subs)
    assert len(subs) - len(df) == 25  # the teacher's earlier baseline and 24 trials
    page = class_analysis.build_page(df, 1, "made-up data", teacher=DEMO_TEACHER,
                                     submitted=len(subs))  # fmt: skip
    assert "<b>8 students</b>" in page


def test_a_link_compares_final_with_final_not_gain_with_gain() -> None:
    a = idea_attrs("a", "the parent", [ROOT["idea_name"]])
    b = idea_attrs("b", "the child", [a["idea_name"]])
    # the same gain of 5 pt, on baselines 1 pt apart: the child's final is 1 pt higher
    runs = study_runs("a", "a-p", a, 0.70, 0.75) + study_runs("b", "b-c", b, 0.71, 0.76)
    df = class_analysis.runs_frame(runs)
    eds = class_analysis.edges(class_analysis.ideas(df, class_analysis.comparisons(df)))
    [arrow] = eds[eds.number].itertuples()
    assert arrow.diff_pt == pytest.approx(1.0)


def test_a_link_without_a_final_or_with_a_single_run_has_no_number() -> None:
    a = idea_attrs("a", "the parent", [ROOT["idea_name"]])
    b = idea_attrs("b", "no final", [a["idea_name"]])
    c = idea_attrs("c", "one run", [a["idea_name"]])
    runs = study_runs("a", "a-p", a, 0.70, 0.75)
    runs += [
        r
        for r in study_runs("b", "b-b", b, 0.70, 0.76)
        if r.run.attrs["role"] != "final"
    ]
    runs += [
        with_attrs(r, n_repeats=1) if r.run.attrs["role"] == "final" else r
        for r in study_runs("c", "c-c", c, 0.70, 0.76)
    ]
    df = class_analysis.runs_frame(runs)
    eds = class_analysis.edges(class_analysis.ideas(df, class_analysis.comparisons(df)))
    why = dict(zip(eds.child, eds.why, strict=True))
    assert not eds[eds.child == b["idea_name"]].number.any()
    assert why[b["idea_name"]] == "no final at both ends"
    # a final of one run still gives its difference, only without a spread
    single = eds.set_index("child").loc[c["idea_name"]]
    assert single.number and single.diff_pt == pytest.approx(1.0)
    assert math.isnan(single.spread_pt)


def test_the_page_can_load_plotly_from_cdnjs_with_its_hash() -> None:
    from plotly.offline import get_plotlyjs_version

    df = class_analysis.runs_frame(teacher_class())
    small = class_analysis.build_page(df, 1, plotly="cdn")
    url = f"cdnjs.cloudflare.com/ajax/libs/plotly.js/{get_plotlyjs_version()}/plotly.min.js"
    assert url in small and 'integrity="sha384-' in small
    assert len(small) < len(class_analysis.build_page(df, 1)) - 4_000_000


def test_a_page_links_the_course_start_page_only_when_asked() -> None:
    df = class_analysis.runs_frame(
        [sub("carol", "lesson1-notebook-runs", "baseline", "baseline", 0.8)]
    )
    own = class_analysis.build_page(df, 1)
    assert "course-link" not in own and "MADS-ML start" not in own
    start = "https://raoulg.github.io/MADS-MachineLearning-course/index.html"
    published = class_analysis.build_page(df, 1, course=start)
    assert f"<a href='{start}'>← MADS-ML start</a>" in published
    assert published.index("course-link'") < published.index("<h1>")
    ids = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    rest = published.replace(class_analysis.course_link(start), "")
    assert ids.sub("id", rest) == ids.sub("id", own)  # plotly draws fresh div ids


def test_the_command_line_links_the_start_page_only_with_course_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = "https://example.invalid/course/index.html"
    pages = {}
    for name, extra in (("linked", ["--course-link", start]), ("own", [])):
        out = tmp_path / f"{name}.html"
        argv = ["class_analysis.py", "--demo", "--plotly", "cdn", "--out", str(out)]
        monkeypatch.setattr("sys.argv", argv + extra)
        class_analysis.main()
        pages[name] = out.read_text(encoding="utf-8")
    assert pages["linked"].count(class_analysis.course_link(start)) == 1
    assert "course-link" not in pages["own"]


def test_training_compute_counts_parameters_rows_and_epochs() -> None:
    trials = class_analysis.pd.DataFrame({
        "n_params": [1000, 1000, None], "epochs_run": [15, 15, 15], "dataset": ["dtd", "dtd", "dtd"],
        "p_n_train": [None, 100, None],
    })  # fmt: skip
    flops = class_analysis.train_flops(trials)
    assert flops[0] == 6 * 1000 * 3760 * 15  # the whole train split of dtd
    assert flops[1] == 6 * 1000 * 100 * 15  # a subset of 100 rows
    assert class_analysis.math.isnan(flops[2])
    assert class_analysis.flops_text(2.5e9) == "2.5 G"


def test_a_run_has_loss_curves_only_when_it_logs_both_as_numbers() -> None:
    both = {"train_loss": [1.0, 0.5], "test_loss": [1.1, 0.9]}
    assert class_analysis.loss_curves(both) == ([1.0, 0.5], [1.1, 0.9])
    assert class_analysis.loss_curves({"train_loss": [1.0]}) is None
    assert class_analysis.loss_curves({"train_loss": [1.0], "test_loss": ["x"]}) is None
    assert class_analysis.loss_curves({"train_loss": [], "test_loss": []}) is None


def idea_row(
    idea: str, axes: list[str], author: str = "alice"
) -> types.SimpleNamespace:
    return class_analysis.SimpleNamespace(
        idea=idea, axes=axes, author=author, name="an-idea", student=author
    )


@pytest.mark.parametrize(
    ("idea", "axes", "tags"),
    [
        ("Helpt een dieper hoofd?", ["n_hidden_layers"], ["depth"]),
        ("Does a deeper and wider head help?", ["n_hidden_layers", "hidden_dim"], ["depth", "width"]),
        # a word the study did not search is no tag: the axes it searched are
        ("Does a deeper head help?", ["dropout"], ["dropout"]),
        ("Fusing two encoders", ["encoder", "head"], ["two encoders"]),
        ("What does the head need?", ["n_hidden_layers", "hidden_dim", "dropout", "norm", "skip"], ["whole head"]),
    ],
)  # fmt: skip
def test_an_idea_is_tagged_by_the_words_of_its_question_that_its_study_searched(
    idea: str, axes: list[str], tags: list[str]
) -> None:
    df = class_analysis.pd.DataFrame()
    assert class_analysis.idea_tags(df, idea_row(idea, axes)) == tags


def test_the_handed_out_idea_is_tagged_as_the_handed_out_search() -> None:
    df = class_analysis.pd.DataFrame()
    row = idea_row("baseline", [], author=class_analysis.COURSE)
    assert class_analysis.idea_tags(df, row) == ["handed-out search"]


def test_the_cost_is_the_measured_flops_and_a_run_without_them_is_predicted() -> None:
    pd = class_analysis.pd
    runs = pd.DataFrame({
        "n_params": [1000, 2000, 4000, 8000, 3000],
        "flops_per_image": [1e5, 2e5, 4e5, 8e5, None],
        "dataset": ["mitbih"] * 5, "epochs_run": [8] * 5,
    })  # fmt: skip
    out = class_analysis.with_cost(runs)
    assert out.flops.iloc[:4].tolist() == [1e5, 2e5, 4e5, 8e5]
    assert out.flops.iloc[4] == pytest.approx(3e5)
    assert out.flops_kind.tolist() == ["measured"] * 4 + ["from parameters"]
    # where no run logs FLOPs, the cost is the compute of training the head
    plain = class_analysis.with_cost(
        runs.drop(columns="flops_per_image").assign(dataset="dtd")
    )
    assert set(plain.flops_kind) == {"training"}
    assert plain.flops.iloc[0] == pytest.approx(6 * 1000 * 8 * 3760)


# ---- the page: five views, filled by the lesson's card ---------------------------------


VIEW_IDS = ("front", "curves", "grids", "effects", "ideas")


def figures(page: str) -> dict[str, dict]:
    """The figures a page draws, by key, from its JSON."""
    found = re.search(
        r"<script type='application/json' id='figs'>(.*?)</script>", page, re.DOTALL
    )
    assert found is not None
    return class_analysis.json.loads(found.group(1).replace("<\\/", "</"))


def test_a_single_run_keeps_its_gain() -> None:
    study = "lesson1-study-alice-depth"
    df = class_analysis.runs_frame(
        [
            sub("alice", f"{study}-runs", "baseline", "baseline", 0.80, std=0.0, n=1),
            sub("alice", f"{study}-runs", "winner", "final", 0.83, std=0.0, n=1),
        ]
    )
    [row] = class_analysis.comparisons(df).itertuples()
    assert row.gain_pt == pytest.approx(3.0)


def test_pruned_trials_are_not_scores_of_the_pooled_search() -> None:
    kept = sub("alice", "lesson1-notebook", "trial-00", "trial", 0.8)
    stopped = kept.model_copy(
        update={
            "run": kept.run.model_copy(update={"status": "PRUNED", "run_id": "d" * 32})
        }
    )
    df = class_analysis.runs_frame([kept, stopped])
    assert len(class_analysis.finished(df[df.role == "trial"])) == 1


def test_the_page_says_so_without_any_idea() -> None:
    page = class_analysis.build_page(
        class_analysis.runs_frame([sub("carol", "lesson1-notebook-runs", "baseline", "baseline", 0.8)]),
        1,
    )  # fmt: skip
    assert "No submitted run carries an idea of a student yet." in page


def test_a_lesson_without_runs_says_so_on_its_page() -> None:
    page = class_analysis.build_page(class_analysis.pd.DataFrame(), 3)
    assert "No runs of lesson 3 were handed in yet." in page
    assert "make share LESSON=3" in page


def test_the_page_is_five_views_in_a_fixed_order_in_one_file() -> None:
    from class_demo import demo_submissions  # ty: ignore[import-not-found]

    page = class_analysis.build_page(
        class_analysis.runs_frame(demo_submissions()), 1, "made-up data"
    )
    assert "<script src" not in page and "<link" not in page  # nothing is fetched
    tabs = re.findall(r"id='tab-(\w+)'", page)
    assert tuple(tabs) == VIEW_IDS
    names = re.findall(r"role='tab'[^>]*><b>\d</b>([^<]+)</button>", page)
    assert names == [
        "Pareto curve", "Learning curves", "Heatmaps",
        "What a choice moved", "Ideas to build on",
    ]  # fmt: skip
    # the first view opens; the others wait behind their tab
    assert "id='view-front' aria-labelledby='tab-front'>" in page
    for v in VIEW_IDS[1:]:
        assert f"id='view-{v}' aria-labelledby='tab-{v}' hidden>" in page
    for gone in ("Run again", "Search space", "Highlights", "What they investigated"):
        assert gone not in page
    assert "σ" not in page


def test_an_attr_of_another_type_is_read_as_absent() -> None:
    odd = sub(
        "mallory", "lesson1-notebook-runs", "baseline", {"a": 1}, 0.8,
        session=7, config=["not", "a", "dict"], architecture=3, builds_on=[1],
    )  # fmt: skip
    odd.run.attrs["dataset"] = 12
    df = class_analysis.runs_frame(
        [odd, sub("carol", "lesson1-notebook-runs", "baseline", "baseline", 0.8)]
    )
    [row] = df[df.student == "mallory"].itertuples()
    assert (row.role, row.dataset, row.builds_on) == ("-", "unknown", "")
    assert row.session is None and row.architecture is None
    assert "id='view-ideas'" in class_analysis.build_page(df, 1)


def test_a_students_words_and_names_hold_no_tag() -> None:
    words = "<a href='https://example.org'>click</a>"
    a = idea_attrs("a", words, [ROOT["idea_name"]])
    page = class_analysis.build_page(
        class_analysis.runs_frame(study_runs("a", "a-q", a, 0.7, 0.8)), 1
    )
    assert words not in page and "&lt;a href=" in page


def test_a_quote_in_a_students_words_shows_as_a_quote() -> None:
    a = idea_attrs("a", 'the "wide" head', [ROOT["idea_name"]])
    page = class_analysis.build_page(
        class_analysis.runs_frame(study_runs("a", "a-q", a, 0.7, 0.8)), 1
    )
    assert class_analysis.html.escape('the "wide" head') in page


def test_a_parent_that_is_not_submitted_is_named_on_the_card() -> None:
    df = class_analysis.runs_frame(
        [with_idea(sub("bob", "lesson1-study-bob-x", "trial-00", "trial", 0.8),
                   idea_attrs("bob", "an idea on a parent nobody sent", ["plaid-eagle-75"]))]
    )  # fmt: skip
    ids = class_analysis.ideas(df, class_analysis.comparisons(df))
    [name] = ids.name
    depth = class_analysis.idea_depths(ids)
    assert depth["plaid-eagle-75"] == 0 and depth[name] == 1
    page = class_analysis.build_page(df, 1)
    assert "builds on an idea that was not submitted" in page
    assert "plaid-eagle-75" not in page


def test_a_parent_of_another_lesson_is_named_with_its_lesson() -> None:
    s = with_idea(
        sub("bram", "lesson2-study-b-runs", "final", "final", 0.5, lesson=2),
        idea_attrs("bram", "a gate on beats", ["blissful-bee-18"]),
    )
    page = class_analysis.build_page(
        class_analysis.runs_frame([s]), 2, elsewhere={"blissful-bee-18": 1}
    )
    assert "builds on an idea of lesson 1" in page


def test_the_page_reads_any_logged_metric_and_names_it() -> None:
    import class_demo  # ty: ignore[import-not-found]

    subs = class_demo.demo_submissions()
    names = class_analysis.metric_names(subs)
    assert names[:2] == ["accuracy", "macro_recall"]
    assert "recall/blotchy" in names
    by_accuracy = class_analysis.runs_frame(subs, "accuracy")
    by_recall = class_analysis.runs_frame(subs, "macro_recall")
    assert (by_recall.score < by_accuracy.score).all()
    page = class_analysis.build_page(by_recall, 1, "", "macro_recall", names)
    assert '"title":{"text":"macro_recall"}' in page


def test_a_link_between_datasets_or_from_a_lost_parent_has_no_number() -> None:
    alice = idea_attrs("alice", "does depth still help", [ROOT["idea_name"]])
    on_beats = idea_attrs("bob", "depth on another dataset", [alice["idea_name"]])
    on_recall = idea_attrs("carol", "depth searched on recall", [alice["idea_name"]])
    runs = study_runs("alice", "alice-a", alice, 0.7, 0.8)
    runs += [
        with_attrs(r, dataset="beats")
        for r in study_runs("bob", "bob-b", on_beats, 0.7, 0.8)
    ]
    runs += study_runs(
        "carol", "carol-c", on_recall, 0.7, 0.8, objective="macro_recall"
    )
    runs = [
        with_attrs(r, metrics={"accuracy": r.run.value, "macro_recall": r.run.value})
        for r in runs
    ]
    runs += study_runs("dave", "dave-d", GHOST_CHILD, 0.7, 0.8)
    df = class_analysis.runs_frame(runs)
    eds = class_analysis.edges(class_analysis.ideas(df, class_analysis.comparisons(df)))
    why = dict(zip(eds.child, eds.why, strict=True))
    numbered = dict(zip(eds.child, eds.number, strict=True))
    assert why[on_beats["idea_name"]].startswith("different datasets")
    assert not numbered[on_beats["idea_name"]]
    # a search on another objective is still read on the page's metric
    assert numbered[on_recall["idea_name"]]
    assert "not among the submissions" in why[GHOST_CHILD["idea_name"]]


def test_the_summary_counts_students_ideas_and_trials() -> None:
    runs, _ = rehearsal()
    df = class_analysis.runs_frame(runs)
    ids = class_analysis.ideas(df, class_analysis.comparisons(df))
    text = class_analysis.class_summary(df, ids)
    assert "<b>4 students</b>" in text and "<b>6 ideas</b>" in text


def test_a_class_with_only_studies_of_its_own_says_what_is_missing() -> None:
    alice = idea_attrs("alice", "does depth still help", [ROOT["idea_name"]])
    df = class_analysis.runs_frame(study_runs("alice", "alice-a", alice, 0.7, 0.8))
    page = class_analysis.build_page(df, 1)
    assert (
        "Too few runs of the handed-out baseline to say how far a score moves." in page
    )


def test_the_page_builds_for_thirty_students_with_a_baseline_and_a_final_each() -> None:
    page = class_analysis.build_page(class_analysis.runs_frame(big_class()), 1)
    assert page.count("<article class='idea'") == 30


def test_a_card_reads_its_final_against_its_parent_with_its_spread() -> None:
    a = idea_attrs("a", "the parent", [ROOT["idea_name"]])
    b = idea_attrs("b", "the child", [a["idea_name"]])
    # two finals of three repeats, std 0.01 each: the standard error is 0.01
    child = 0.75 + 1.5 * 0.01
    runs = study_runs("a", "a-p", a, 0.70, 0.75) + study_runs(
        "b", "b-c", b, 0.70, child
    )
    df = class_analysis.runs_frame(runs)
    ids = class_analysis.ideas(df, class_analysis.comparisons(df))
    [arrow] = class_analysis.edges(ids)[lambda e: e.number].itertuples()
    assert arrow.spread_pt == pytest.approx(1.0)
    page = class_analysis.build_page(df, 1)
    assert "+1.5 ± 1.0 pt on what it builds on" in page
    assert "<span class='gain num plus'>+1.5<small> ± 1.0</small></span>" in page
    assert "changed against what it builds on" not in page  # the same config: no chips
    assert f'builds_on = "{b["idea_name"]}"' in page


def test_a_dataset_name_on_the_page_is_escaped() -> None:
    a = idea_attrs("a", "the parent", [ROOT["idea_name"]])
    b = idea_attrs("b", "the child", [a["idea_name"]])
    runs = study_runs("a", "a-p", a, 0.7, 0.75) + [
        with_attrs(r, dataset="<b>beats</b>")
        for r in study_runs("b", "b-c", b, 0.7, 0.76)
    ]
    page = class_analysis.build_page(class_analysis.runs_frame(runs), 1)
    assert "<b>beats</b>" not in page


def test_a_class_with_a_teacher_counts_its_students_without_the_teacher() -> None:
    runs = teacher_class()
    df = class_analysis.runs_frame(runs)
    page = class_analysis.build_page(df, 1, "owner/runs at main", teacher="tutor",
                                     submitted=len(runs))  # fmt: skip
    assert "<b>4 students</b>" in page
    shown = class_analysis.as_teacher(df, "tutor")
    assert class_analysis.students(shown) == ["a", "b", "c", "d"]
    ids = class_analysis.ideas(shown, class_analysis.comparisons(shown))
    course = ids[ids.author == "course"]
    assert len(course) == 1 and "tutor · teacher" in course.iloc[0].students


def test_an_idea_of_the_teacher_is_named_as_the_teachers() -> None:
    t = idea_attrs("tutor", "the teacher's own try", [ROOT["idea_name"]])
    a = idea_attrs("a", "a student's try", [ROOT["idea_name"]])
    df = class_analysis.runs_frame(
        study_runs("tutor", "tutor-t", t, 0.7, 0.8)
        + study_runs("a", "a-a", a, 0.7, 0.8)
    )
    page = class_analysis.build_page(df, 1, teacher="tutor")
    assert "<span class='muted'>tutor · teacher</span>" in page


def test_the_noise_is_of_the_handed_out_design_where_the_baseline_trains_nothing() -> (
    None
):
    """A baseline that predicts the largest class scores the same every time; the
    spread of a trained model is then read from the handed-out design."""
    runs = [sub(f"s{i}", "lesson2-notebook-runs", "baseline", "baseline", 0.337)
            for i in range(4)]  # fmt: skip
    runs += [sub(f"s{i}", "lesson2-notebook-runs", "handed-out design", "hypothesis", v)
             for i, v in enumerate([0.54, 0.55, 0.56, 0.55])]  # fmt: skip
    df = class_analysis.runs_frame(runs)
    assert [name for name, _ in class_analysis.repeated(df)] == [
        "baseline",
        "handed-out design",
    ]
    noise = class_analysis.class_noise(df)
    assert noise.of == "handed-out design" and noise.n == 4
    assert noise.center == pytest.approx(0.337)  # scores are still read on the baseline
    assert noise.spread == pytest.approx(
        class_analysis.pd.Series([0.54, 0.55, 0.56, 0.55]).std()
    )


def test_the_axes_of_a_lesson_without_a_list_are_those_its_studies_varied() -> None:
    pd = class_analysis.pd
    trials = pd.DataFrame({
        "experiment": ["s1"] * 3 + ["s2"] * 3 + ["s3"] * 3,
        "status": ["COMPLETE"] * 9, "score": [0.5, 0.6, 0.7] * 3,
        "p_kernel_size": [3, 5, 9, 3, 5, 9, 5, 5, 5],
        "p_gate": [True, False, True, True, True, True, True, True, True],
        "p_lr": [0.1, 0.01, 0.001] * 3,
        "p_dataset": ["mitbih"] * 9,
        "p_downsample": ["pool", "stride", "pool"] + [None] * 6,
    })  # fmt: skip
    assert class_analysis.varied_axes(trials) == [
        "kernel_size",
        "gate",
        "downsample",
        "lr",
    ]


# ---- the lesson cards ---------------------------------------------------------------------


def test_lessons_one_to_six_have_a_card_and_another_lesson_reads_flops() -> None:
    assert set(class_analysis.CARDS) == {1, 2, 3, 4, 5, 6}
    for card in class_analysis.CARDS.values():
        assert card.title and card.metric and card.costs
        for a, b in card.grids:
            assert a != b
    assert class_analysis.CARDS[2].per_class
    three = class_analysis.CARDS[3]
    assert [c for c, _ in three.costs] == ["flops_per_image", "training_flops"]
    assert {"encoder", "per_class"} <= set(three.never_pooled)
    assert class_analysis.CARDS[4].metric == "macro_f1"
    # what one forward pass costs and what the whole training cost, from lesson 3 on
    for lesson in (4, 5, 6):
        costs = [c for c, _ in class_analysis.CARDS[lesson].costs]
        assert costs == ["flops_per_image", "training_flops"]
    six = class_analysis.CARDS[6]
    # the cost every study is read on alike, at the costs as handed out
    assert six.metric == "crps"
    assert six.never_pooled == ("series",)
    other = class_analysis.card_of(9)
    assert other.costs == (("flops", "FLOPs"),) and not other.grids and not other.own


def lesson3_runs() -> list[Submission]:
    """A study of lesson 3: four trials of which three logged their FLOPs and their
    train rows, on two encoders."""
    runs = []
    for i, (flops, encoder) in enumerate(((1e6, "small"), (2e6, "small"), (4e6, "large"), (None, "large"))):  # fmt: skip
        extra = {"flops_per_image": flops, "n_train": 100 * (i + 1)} if flops else {}
        t = sub("ann", "lesson3-study-ann-x", f"trial-{i:02d}", "trial", 0.6 + i / 100,
                lesson=3, n_params=1000 * (i + 1), **extra)  # fmt: skip  # ty: ignore[invalid-argument-type]
        run = t.run.model_copy(update={"params": {"lr": 0.01, "encoder": encoder}})
        runs.append(t.model_copy(update={"run": run}))
    return runs


def test_lesson_three_reads_flops_per_image_or_of_training_and_says_how_many_it_left_out() -> (
    None
):
    df = class_analysis.runs_frame(lesson3_runs())
    # three times a forward pass, for every train row in every epoch run
    assert list(df.training_flops[:3]) == [3 * 1e6 * 100, 3 * 2e6 * 200, 3 * 4e6 * 300]
    assert df.training_flops.isna().sum() == 1
    page = class_analysis.build_page(df, 3)
    assert "Left out: 1 trial that logged no FLOPs per image." in page
    figs = figures(page)
    keys = [k for k in figs if k.count("|") == 2]
    assert {k.split("|")[0] for k in keys} == {"flops_per_image", "training_flops"}
    # the encoder is never pooled over: a chip per encoder splits the view
    assert {k.split("|")[2] for k in keys} >= {"all", "small", "large"}
    [people] = [
        figs[k]
        for k in keys
        if k.startswith("flops_per_image|student|") and k.endswith("|all")
    ]
    written = re.search(r"id='cards'>(.*?)</script>", page, re.DOTALL)
    assert written is not None
    table = class_analysis.json.loads(written.group(1))["table"]
    places = {n for t in people["data"] for n in t.get("customdata") or []}
    # the encoder is read per point, on the card of its run
    assert "encoder large" in " ".join(table[n][2] for n in places)


# ---- who is who ------------------------------------------------------------------------


def test_the_roster_names_a_student_and_the_page_shows_logins_without_it(
    tmp_path: Path,
) -> None:
    roster = tmp_path / "roster.toml"
    roster.write_text('[names]\nann = "Ann"\n', encoding="utf-8")
    assert class_analysis.read_roster(roster) == {"ann": "Ann"}
    flat = tmp_path / "flat.toml"
    flat.write_text('ann = "Ann"\nben = "Ben"\n', encoding="utf-8")
    assert class_analysis.read_roster(flat) == {"ann": "Ann", "ben": "Ben"}
    assert class_analysis.read_roster(tmp_path / "missing.toml") == {}
    assert class_analysis.read_roster(None) == {}
    names = class_analysis.display_names(
        ["ann", "cas", "tutor" + class_analysis.TEACHER], {"ann": "Ann", "tutor": "T"}
    )
    assert names == {"ann": "Ann", "cas": "cas", "tutor · teacher": "T · teacher"}


def test_a_student_keeps_one_look_in_every_lesson() -> None:
    course = ["ann", "ben", "cas"]
    a = idea_attrs("ben", "ben's idea", [ROOT["idea_name"]])
    alone = class_analysis.runs_frame(study_runs("ben", "ben-x", a, 0.7, 0.8))
    page = class_analysis.build_page(alone, 1, logins=course, roster={"ben": "Ben"})
    ben = class_analysis.looks(course)["ben"]
    # ben is the second login of the course, whoever else handed in this lesson
    assert ben.colour == class_analysis.HUES[1]
    assert f"style='--c:{ben.colour}'" in page
    assert "<span class='muted'>Ben</span>" in page and ">ben<" not in page


# ---- the parts of the views ---------------------------------------------------------------


def test_a_card_names_what_its_final_changed_against_its_parent() -> None:
    new = {"skip": True, "gate": False, "depth": 4.0, "lr": 0.01, "width": 32.0}
    old = {"skip": False, "gate": True, "depth": 5.0, "lr": 0.1, "width": 32.0}
    assert class_analysis.changed(new, old) == ["depth 5 → 4", "− gate", "+ skip"]
    assert class_analysis.changed({"embed_dim": 1024.0}, {"embed_dim": 384.0}) == [
        "embed dim 384 → 1024"
    ]
    # a param the parent does not have shows as its value; channels and steps count
    assert class_analysis.changed(
        {"kernel_size": 9.0, "channels": 32.0, "steps": 4.0, "skip": True, "lr": 0.1},
        {},
    ) == ["channels 32", "kernel size 9", "+ skip", "steps 4"]
    # 0 is a value a parent can hold; a new param switched off or at 0 changed nothing
    assert class_analysis.changed(
        {
            "class_weight": 0.728,
            "n_hidden_layers": 1.0,
            "ecg_features": False,
            "dropout": False,
        },
        {"class_weight": 0.0, "n_hidden_layers": 0.0, "dropout": 0.0},
    ) == ["class weight 0 → 0.728", "hidden layers 0 → 1"]


def with_params(s: Submission, **params: object) -> Submission:
    """`s` with `params` as its run's params."""
    return s.model_copy(update={"run": s.run.model_copy(update={"params": params})})


def test_a_root_idea_is_read_against_the_handed_out_design_the_class_ran() -> None:
    design = {"depth": 3, "kernel_size": 9, "width": 16}
    runs = [with_params(sub(f"s{i}", "lesson1-notebook-runs", "baseline", "baseline", 0.337), depth=0)
            for i in range(4)]  # fmt: skip
    runs += [with_params(sub(f"s{i}", "lesson1-notebook-runs", "handed-out design", "hypothesis", v), **design)
             for i, v in enumerate([0.54, 0.55, 0.56, 0.55])]  # fmt: skip
    runs = [with_idea(r, ROOT) for r in runs]
    a = idea_attrs("ann", "one layer deeper", [ROOT["idea_name"]])
    own = study_runs("ann", "ann-d", a, 0.55, 0.6)
    own[1] = with_params(own[1], depth=4, kernel_size=9, width=16)
    page = class_analysis.build_page(class_analysis.runs_frame(runs + own), 1)
    [card] = re.findall(r"<article class='idea'.*?</article>", page, re.DOTALL)
    assert "changed against the handed-out design" in card
    # a change is a button that filters the list on what the final holds afterwards
    assert (
        "<button type='button' class='tag f' data-f='ch' data-v='depth 4'>depth 3 → 4</button>"
        in card
    )
    assert "data-ch='depth 4'" in card
    assert "kernel size" not in card and "0 →" not in card
    assert "builds on the handed-out baseline" in card


def test_a_change_filters_on_what_the_final_holds_after_it() -> None:
    new = {"bottleneck_dim": 64.0, "skip": True, "gate": False, "form": "flat grid"}
    old = {"bottleneck_dim": 32.0, "gate": True, "form": "a b"}
    assert class_analysis.changes(new, old) == [
        ("bottleneck dim 32 → 64", "bottleneck dim 64"),
        ("form a b → flat grid", "form flat grid"),
        ("− gate", "− gate"),
        ("+ skip", "+ skip"),
    ]
    assert class_analysis.changes({"bottleneck_dim": 64.0}, {}) == [
        ("bottleneck dim 64", "bottleneck dim 64")
    ]


def test_the_lineage_counts_the_whole_chain_up_and_every_idea_below() -> None:
    # root ← a ← b ← c, a ← d, and e on both b and d; x builds on a parent not submitted
    parents = {
        "root": [], "a": ["root"], "b": ["a"], "c": ["b"], "d": ["a"],
        "e": ["b", "d"], "x": ["lost"],
    }  # fmt: skip
    lines = class_analysis.lineage(parents)
    assert lines["c"].up == ["b", "a", "root"]
    assert sorted(lines["e"].up) == ["a", "b", "d", "root"]
    assert lines["x"].up == ["lost"]
    assert lines["root"].up == [] and lines["root"].down == ["a"]
    assert sorted(lines["a"].down) == ["b", "d"]
    assert sorted(lines["a"].tree) == ["b", "c", "d", "e"]
    assert lines["c"].tree == [] and lines["c"].down == []


def row_of(page: str, name: str) -> dict[str, str]:
    """The opening tag of the row of idea `name` on `page`, as a dict of its attrs."""
    [tag] = re.findall(
        rf"<article class='idea' id='{class_analysis.card_id(name)}'[^>]*>", page
    )
    return dict(re.findall(r"(data-[a-z]+)='([^']*)'", tag))


def test_a_row_carries_its_score_gain_and_lineage_to_sort_and_filter_by() -> None:
    # the handed-out idea ← a ← b ← c, and a ← d
    a = idea_attrs("ann", "a deeper head", [ROOT["idea_name"]])
    b = idea_attrs("ben", "deeper and wider", [a["idea_name"]])
    c = idea_attrs("cas", "wider still", [b["idea_name"]])
    d = idea_attrs("dee", "a gate", [a["idea_name"]])
    runs = study_runs("ann", "ann-a", a, 0.7, 0.75)
    runs += study_runs("ben", "ben-b", b, 0.7, 0.80)
    runs += study_runs("cas", "cas-c", c, 0.7, 0.78)
    runs += study_runs("dee", "dee-d", d, 0.7, 0.76)
    runs += [with_idea(r, ROOT) for r in study_runs("t", "t-r", ROOT, 0.6, 0.6)]
    page = class_analysis.build_page(class_analysis.runs_frame(runs), 1)
    ra, rb, rc = (row_of(page, x["idea_name"]) for x in (a, b, c))
    assert float(rb["data-score"]) == pytest.approx(0.80)
    assert float(rb["data-gain"]) == pytest.approx(5.0)
    assert float(rc["data-gain"]) == pytest.approx(-2.0)
    assert ra["data-gain"] == ""  # on the handed-out idea: no number on the link
    # ↑ counts up to the handed-out idea; ↓ the ideas on it directly and all below
    assert (ra["data-up"], rb["data-up"], rc["data-up"]) == ("1", "2", "3")
    assert (ra["data-down"], ra["data-tree"]) == ("2", "3")
    assert (rb["data-down"], rb["data-tree"]) == ("1", "1")
    assert (rc["data-down"], rc["data-tree"]) == ("0", "0")
    assert rc["data-parents"] == b["idea_name"]
    assert "↓ 2 · 3 in all</button>" in page
    # the handed-out idea heads the list, so what builds on it is one click away
    assert (
        f"<article class='idea handed' id='{class_analysis.card_id(ROOT['idea_name'])}'"
        in page
    )
    assert page.count("<article class='idea'") == 4


def test_a_card_says_what_it_builds_on_by_tags_and_student_and_links_there() -> None:
    a = idea_attrs("ann", "a deeper head", [ROOT["idea_name"]])
    b = idea_attrs("ben", "deeper and wider", [a["idea_name"]])
    runs = study_runs("ann", "ann-p", a, 0.7, 0.75, searched_axes="n_hidden_layers")
    runs += study_runs("ben", "ben-c", b, 0.7, 0.8, searched_axes="hidden_dim")
    page = class_analysis.build_page(class_analysis.runs_frame(runs), 1)
    cards = set(re.findall(r"<article class='idea' id='([^']+)'", page))
    parent = class_analysis.card_id(a["idea_name"])
    assert parent in cards
    child_id = class_analysis.card_id(b["idea_name"])
    [child] = re.findall(rf"<article class='idea' id='{child_id}'.*?</article>", page, re.DOTALL)  # fmt: skip
    assert (
        f"<p class='on small'>builds on <a href='#{parent}'>depth · ann</a></p>"
        in child
    )
    text = re.sub(r"<[^>]+>", " ", child)
    assert a["idea_name"] not in text  # the codename only in the line to copy
    assert text.count(b["idea_name"]) == 1


def test_a_grid_reads_only_the_searches_that_tried_both_axes() -> None:
    trials = grid_trials()
    both = class_analysis.tried_both(trials, "depth", "width")
    assert set(both.experiment) == {"s1", "s2"}  # s3 held the width at 8


def test_a_card_shows_the_final_per_class() -> None:
    a = idea_attrs("ann", "a gate on beats", [ROOT["idea_name"]])
    full = "lesson1-study-ann-g"
    base = {"macro_recall": 0.6, "recall": {"N": 0.9, "S": 0.3}}
    final = {"macro_recall": 0.68, "recall": {"N": 0.95, "S": 0.41}}
    runs = [
        with_idea(sub("ann", f"{full}-runs", "baseline", "baseline", 0.6, metrics=base), a),
        with_idea(sub("ann", f"{full}-runs", "winner", "final", 0.68, metrics=final), a),
    ]  # fmt: skip
    df = class_analysis.runs_frame(runs, "macro_recall")
    page = class_analysis.build_page(df, 1, metric="macro_recall")
    [card] = re.findall(r"<article class='idea'.*?</article>", page, re.DOTALL)
    assert "<b>.680</b> macro_recall · N .95 S .41<br>" in card


def a_range(
    levels: list[str], searches: list[str] | None = None
) -> class_analysis.Range:
    """A `Range` of one axis: the level of each trial, and its search."""
    pd = class_analysis.pd
    level = pd.Series(levels, dtype=object)
    order = sorted(set(levels), key=float)
    search = pd.Series(searches or ["s"] * len(levels), dtype=object)
    return class_analysis.Range(level, order, search)


def test_an_edge_line_says_when_the_best_lies_at_the_edge_of_what_was_tried() -> None:
    tried = a_range(["3", "5", "9"])
    line = class_analysis.edge_line(
        "kernel_size", "9", ["3", "5", "9"], tried, True, "cell"
    )
    assert line == (
        "The best cell is at kernel size 9, the largest anyone tried: nobody looked past it."
    )
    smallest = class_analysis.edge_line("depth", "1", ["1", "2"], a_range(["1", "2"]), True, "cell")  # fmt: skip
    assert "smallest anyone tried" in smallest
    inside = a_range(["1", "2", "3"])
    assert (
        class_analysis.edge_line("depth", "2", ["1", "2", "3"], inside, True, "cell")
        == ""
    )
    assert class_analysis.edge_line("norm", "layer", ["batch", "layer"], a_range(["1", "2"]), False, "cell") == ""  # fmt: skip


def test_an_edge_line_names_what_was_tried_past_the_grid_elsewhere() -> None:
    # the grid shows depth 1 to 5; one other search ran depth 6, eleven times
    tried = a_range(["1"] * 3 + ["5"] * 3 + ["6"] * 11, ["a"] * 6 + ["x"] * 11)
    line = class_analysis.edge_line("depth", "5", ["1", "5"], tried, True, "cell")
    assert (
        line == "Depth 6 was tried in 11 trials of one search, outside these searches."
    )
    assert "nobody looked" not in line


def grid_trials(third: bool = True) -> pd.DataFrame:
    """Two searches that crossed depth 1–2 with width 8–16, the teacher among the runs
    of the first; and, with `third`, a search that held the width and ran depth 3."""
    pd = class_analysis.pd
    rows = []
    for search, who in (("s1", "a"), ("s2", "b")):
        for depth in (1, 2):
            for width in (8, 16):
                for k in range(3):
                    rows.append({
                        "experiment": search, "origin": "study", "idea_name": "",
                        "student": "tutor · teacher" if (search, k) == ("s1", 2) else who,
                        "p_depth": depth, "p_width": width,
                        "score": 0.5 + 0.1 * depth + 0.01 * width / 8 + 0.001 * k,
                    })  # fmt: skip
    if third:
        rows += [{"experiment": "s3", "origin": "study", "idea_name": "", "student": "c",
                  "p_depth": 3, "p_width": 8, "score": 0.6} for _ in range(4)]  # fmt: skip
    return pd.DataFrame(rows)


def grid_card() -> class_analysis.LessonCard:
    return class_analysis.LessonCard(title="t", grids=(("depth", "width"),))


def test_a_grid_holds_the_searches_that_tried_both_and_no_line_under_it() -> None:
    page, _ = class_analysis.grids_view(grid_trials(), grid_card(), None, "accuracy")
    # the search that held the width is not in the grid
    assert "2 searches that tried both" in page
    assert "callout" not in page


def test_a_grid_crosses_a_choice_with_a_cost_per_power_of_ten() -> None:
    trials = grid_trials(third=False).assign(
        n_params=lambda d: 3 * 10 ** (2 + d.p_depth)
    )
    card = class_analysis.LessonCard(title="t", grids=(("width", "n_params"),))
    _, figs = class_analysis.grids_view(trials, card, None, "accuracy")
    fig = figs["grid0-0"]
    assert fig.layout.title.text == "width × parameters"
    assert list(fig.layout.xaxis.ticktext) == ["3·10³–10⁴", "3·10⁴–10⁵"]


def test_a_grid_counts_students_and_not_the_teacher() -> None:
    page, figs = class_analysis.grids_view(grid_trials(False), grid_card(), None, "accuracy")  # fmt: skip
    assert "24 trials of 2 students" in page
    texts = [
        t for t in figs["grid0-0"].data if t.type == "scatter" and t.mode == "text"
    ]
    cell = [w for w in texts[0].text if "n 6" in w]
    assert cell and all("2 students" in w for w in cell)
    assert not any("people" in w or "person" in w for w in texts[0].text)


def test_the_teacher_is_last_in_the_who_list_and_has_no_strip() -> None:
    runs = [
        sub("tutor", "lesson1-notebook", f"trial-{i:02d}", "trial", 0.7 + i / 100,
            flops_per_image=1e6 * (i + 1))
        for i in range(3)
    ]  # fmt: skip
    runs += [
        sub("ann", "lesson1-study-ann-x", f"trial-{i:02d}", "trial", 0.75, flops_per_image=2e6)
        for i in range(3)
    ]  # fmt: skip
    page = class_analysis.build_page(
        class_analysis.runs_frame(runs), 1, teacher="tutor"
    )
    who = re.findall(r"<button type='button' data-who='([^']+)'", page)
    assert who == ["ann", "tutor · teacher"]
    assert (
        "<span>teacher · the handed-out search</span><small class='num'></small>"
        in page
    )
    assert page.count("no study of their own") == 0
    people = figures(page)["flops|student|all"]
    assert list(people["layout"]["yaxis2"]["ticktext"]) == ["ann"]


def encoder_trials() -> pd.DataFrame:
    """One search that switched the skip on two encoders, and switched the encoder."""
    pd = class_analysis.pd
    rows = []
    for encoder, gain in (("dinov2-small", 0.01), ("dinov2-large", 0.05)):
        for skip in (False, True):
            for k in range(3):
                rows.append({
                    "experiment": "s1", "origin": "study", "student": "a", "idea_name": "",
                    "p_encoder": encoder, "p_skip": skip,
                    "score": 0.7 + (0.1 if encoder == "dinov2-large" else 0) + gain * skip + k / 1000,
                })  # fmt: skip
    frame = pd.DataFrame(rows)
    frame["p_skip"] = frame.p_skip.astype(object)
    return frame


def test_a_choice_moved_is_read_per_encoder_and_the_encoder_per_search() -> None:
    people = class_analysis.looks(["a"])
    _, fig = class_analysis.effects_view(
        encoder_trials(), class_analysis.card_of(1), None, people, {}, "accuracy"
    )
    [dots] = [t for t in fig.data if t.meta == "a"]
    rows = list(dots.y)
    assert rows.count("skip on") == 2  # one per encoder, never pooled
    # the encoder itself: one dot per search
    assert len([r for r in rows if r.startswith("encoder")]) == 1
    skip = sorted(x for x, y in zip(dots.x, dots.y, strict=True) if y == "skip on")
    assert skip == pytest.approx([1.0, 5.0])
    hover = " ".join(dots.hovertext)
    assert "encoder dinov2-small" in hover and "encoder dinov2-large" in hover


def test_the_effects_and_curves_views_carry_the_run_panel_and_the_cards() -> None:
    people = class_analysis.looks(["a"])
    trials = encoder_trials().assign(
        ref=lambda t: [f"r{i}" for i in range(len(t))],
        n_params=100.0,
        losses=[([1.0, 0.5], [1.1, 0.9])] * 12,
    )
    card = class_analysis.card_of(1)
    cards = class_analysis.run_cards(trials, card, {}, {}, people)
    html, fig = class_analysis.effects_view(
        trials, card, None, people, {}, "score", cards
    )
    assert "data-fig='effects' data-runs" in html and "<section class='run'" in html
    [dots] = [t for t in fig.data if t.meta == "a"]
    skip = [c for c, y in zip(dots.customdata, dots.y, strict=True) if y == "skip on"]
    # the best trial on the side that scored higher, so a ref that exists in the page
    assert all(c[7] in set(trials.ref) for c in skip)
    assert skip[0][5] == pytest.approx(trials[trials.ref == skip[0][7]].score.iloc[0])
    html, figs = class_analysis.curves_view(trials, card, "score", cards)
    assert (
        "data-fig='curves|n_params' data-runs" in html
        and "<section class='run'" in html
    )
    fig = figs["curves|n_params"]
    lines = [t for t in fig.data if t.customdata is not None]
    assert lines and all(len(t.customdata) == len(t.x) for t in lines)
    assert {t.customdata[0][7] for t in lines} <= set(trials.ref)


def language_trials() -> pd.DataFrame:
    """Six trials of lesson 4: one search that crossed chunk dropout with input dropout,
    and one trial on a fixed selection that trains on extra years."""
    rows = [
        {"experiment": "s1", "p_chunk_dropout": chunk, "p_input_dropout": read, "n_train": 4000.0}
        for chunk in (0.0, 0.3) for read in (0.0, 0.2)
    ]  # fmt: skip
    rows.append({"experiment": "s2", "p_dropout": 0.2, "p_seed": 0, "n_train": 4000.0})
    rows.append({"experiment": "s2", "p_dropout": 0.4, "p_seed": 1, "p_projection": "best", "n_train": 5400.0})  # fmt: skip
    return pd.DataFrame(rows).assign(
        origin="study", student="a", idea_name="", score=[0.6, 0.62, 0.64, 0.7, 0.65, 0.66],
        ref=[f"r{i}" for i in range(6)], n_params=[1e3] * 6,
        losses=[([1.0, 0.5], [1.1, 0.9])] * 6,
    )  # fmt: skip


def test_a_theme_reads_what_a_run_has_from_its_params() -> None:
    card = class_analysis.card_of(4)
    trials = class_analysis.with_themes(language_trials(), card)
    assert list(trials.p_regulariser) == [
        "no regulariser", "on the input", "chunk dropout", "chunk + input",
        "dropout in the model", "dropout in the model",
    ]  # fmt: skip
    assert list(trials.p_data)[-2:] == ["4000 opinions", "over 4000 opinions"]
    assert list(trials.p_first_layer)[-2:] == ["learned projection", "fixed selection"]
    # a theme is read from the params and is none of them
    details = class_analysis.run_details(trials, {}, {}, ["regulariser", "data"])
    assert "chunk_dropout" in details["r3"]["config"]
    assert "regulariser" not in details["r3"]["config"]


def test_the_curves_take_the_levels_of_a_theme_as_panels() -> None:
    card = class_analysis.card_of(4)
    trials = class_analysis.with_themes(language_trials(), card)
    html, figs = class_analysis.curves_view(trials, card, "score", None)
    assert "every finished trial" in html and "curves|regulariser" in figs
    titles = [a.text for a in figs["curves|regulariser"].layout.annotations]
    # the levels in the theme's order, each with the trials that have it
    assert [t.split(" · ")[0] for t in titles] == [
        "no regulariser", "dropout in the model", "on the input", "chunk dropout", "chunk + input",
    ]  # fmt: skip
    assert titles[1].endswith("2 trials")


def test_a_card_without_grids_crosses_what_one_search_tried_together() -> None:
    card = class_analysis.card_of(4)
    trials = class_analysis.with_themes(language_trials(), card)
    themes = [t.name for t in class_analysis.themes_of(card)]
    # the seed is no choice, a theme is no param, and dropout was crossed with nothing
    assert class_analysis.crossed_pairs(trials, themes) == [
        ("chunk_dropout", "input_dropout")
    ]
    html, figs = class_analysis.grids_view(trials, card, None, "score")
    assert "chunk dropout × input dropout" in html and "grid0-0" in figs


def test_a_page_writes_the_card_of_a_run_once_however_often_it_is_drawn() -> None:
    card = class_analysis.card_of(4)
    trials = class_analysis.with_themes(language_trials(), card)
    people = class_analysis.looks(["a"])
    cards = class_analysis.run_cards(trials, card, {}, {}, people)
    _, figs = class_analysis.curves_view(trials, card, "score", cards)
    drawn, written = (
        class_analysis.json.loads(x) for x in class_analysis.figures_and_cards(figs)
    )
    assert len(written["table"]) == len(
        trials
    )  # six runs, in six figures of two lines each
    key = "curves|regulariser"
    trace = drawn[key]["data"][written["at"][key][0]]
    # a point holds the place of its run's card, and the card is whole
    assert {written["table"][n][7] for n in trace["customdata"]} <= set(trials.ref)


def test_training_counts_the_rows_an_epoch_passes_where_a_run_logs_them() -> None:
    runs = pd.DataFrame({
        "flops_per_image": [1e6, 1e6], "n_train": [250.0, 250.0],
        "rows_per_epoch": [2400.0, None], "epochs_run": [10, 10],
    })  # fmt: skip
    assert list(class_analysis.training_flops(runs)) == [
        3 * 1e6 * 2400 * 10,
        3 * 1e6 * 250 * 10,
    ]


def curve_trials(share: bool) -> tuple[pd.DataFrame, dict[str, Look]]:
    people = class_analysis.looks(["a"])
    n = 6
    trials = (
        encoder_trials()
        .iloc[:n]
        .assign(
            ref=[f"r{i}" for i in range(n)],
            n_params=[1e3, 1e3, 4e3, 4e3, 1e6, 1e6],
            n_train=[2000.0] * 4 + [1000.0] * 2,
            losses=[([1.0, 0.5], [1.1, 0.9])] * n,
        )
    )
    if share:
        trials = trials.assign(p_per_class=[16, 100, 100, 500, 2400, 2400])
    return trials, people


def test_curves_regroup_by_data_share_and_parameters_per_image() -> None:
    card = class_analysis.card_of(3)
    trials, people = curve_trials(share=True)
    cards = class_analysis.run_cards(trials, card, {}, {}, people)
    html, figs = class_analysis.curves_view(trials, card, "score", cards)
    assert list(figs) == ["curves|n_params", "curves|per_class", "curves|per_image"]
    assert html.count("<button type='button' class='chip' data-fig='curves|") == 3
    assert (
        "panels by" in html and "data share" in html and "parameters per image" in html
    )
    assert "grouped by data share and by parameters per image" in html
    assert "id='curves' data-fig='curves|n_params'" in html
    titles = [a.text for a in figs["curves|per_class"].layout.annotations]
    assert any("under 100 per class · 1 trials" in t for t in titles)
    assert any("100 to 1000 · 3 trials" in t for t in titles)
    assert any("over 1000 · 2 trials" in t for t in titles)
    titles = [a.text for a in figs["curves|per_image"].layout.annotations]
    assert any("under 1 param per image · 2 trials" in t for t in titles)
    assert any("1 to 3 · 2 trials" in t for t in titles)
    assert any("over 3 · 2 trials" in t for t in titles)


def test_curves_without_a_data_share_have_two_groupings_and_none_without_rows() -> None:
    card = class_analysis.card_of(1)
    trials, _ = curve_trials(share=False)
    html, figs = class_analysis.curves_view(trials, card, "score", None)
    assert list(figs) == ["curves|n_params", "curves|per_image"]
    assert html.count("<button type='button' class='chip' data-fig='curves|") == 2
    html, figs = class_analysis.curves_view(
        trials.drop(columns="n_train"), card, "score", None
    )
    assert list(figs) == ["curves|n_params"] and "panels by" not in html


def test_a_run_card_says_its_parameters_per_image() -> None:
    card = class_analysis.card_of(1)
    trials, people = curve_trials(share=False)
    cards = class_analysis.run_cards(trials, card, {}, {}, people)
    assert "params per image 0.5" in cards["facts"].iloc[0]
    assert "params per image 1000" in cards["facts"].iloc[-1]
    small = trials.assign(n_train=1e4)
    assert (
        "params per image 0.1"
        in class_analysis.run_cards(small, card, {}, {}, people)["facts"].iloc[0]
    )


def test_a_login_that_joins_later_shifts_nobody_and_the_grey_is_the_teachers() -> None:
    from datetime import datetime

    def at(lesson: int, login: str, day: int) -> types.SimpleNamespace:
        return class_analysis.SimpleNamespace(
            lesson=lesson, student=login, submitted_at=datetime(2026, 11, day)
        )

    first = [at(1, "cas", 1), at(1, "ann", 2), at(1, "ben", 3), at(1, "tutor", 1)]
    before = class_analysis.looks(class_analysis.course_logins(first, "tutor"))
    assert list(before) == ["cas", "ann", "ben"]
    joined = class_analysis.course_logins([*first, at(2, "abe", 1)], "tutor")
    after = class_analysis.looks(joined)
    assert joined[-1] == "abe"
    assert all(after[k] == before[k] for k in before)
    # a login the roster misses follows the roster, with a look of its own
    with_roster = class_analysis.course_logins(first, "tutor", ["ben", "ann"])
    assert with_roster == ["ben", "ann", "cas"]
    assert class_analysis.NOBODY not in class_analysis.looks(with_roster).values()
    a = idea_attrs("dee", "an idea", [ROOT["idea_name"]])
    page = class_analysis.build_page(
        class_analysis.runs_frame(study_runs("dee", "dee-x", a, 0.7, 0.8)), 1,
        logins=["ann"], roster={"ann": "Ann"},
    )  # fmt: skip
    assert f"--c:{class_analysis.NOBODY.colour}" not in page


def test_the_receptive_field_grows_with_the_kernel_and_the_depth() -> None:
    assert class_analysis.receptive_field(9, 0, "pool") == 9
    assert class_analysis.receptive_field(9, 1, "pool") == 9 + 8 + 1
    assert class_analysis.receptive_field(9, 2, "stride") == 9 + 8 + 2 + 2 * (8 + 2)


def test_the_receptive_field_axis_has_ticks_at_one_two_and_five() -> None:
    assert class_analysis.one_two_five([12, 180]) == [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]  # fmt: skip
    assert class_analysis.one_two_five([]) == []


# ---- every block draws on the page -----------------------------------------------------


def drawn_page() -> str:
    """The demo class of lesson 1, its trials with loss curves, as a page."""
    from class_demo import demo_submissions  # ty: ignore[import-not-found]

    df = class_analysis.runs_frame(demo_submissions())
    trial = df.role == "trial"
    df.loc[trial, "losses"] = class_analysis.pd.Series(
        [([1.0, 0.5, 0.3], [1.1, 0.8, 0.7])] * int(trial.sum()), index=df.index[trial]
    )
    return class_analysis.build_page(df, 1, "made-up data", plotly="cdn")


def what_is_drawn(page: str) -> dict[str, bool]:
    """Per block the page draws, whether its figure holds anything."""
    figs = figures(page)
    return {
        "front": all(figs[k]["data"] for k in figs if k.count("|") == 2),
        "curves": bool(figs["curves|n_params"]["data"]),
        "grid": any(figs[k]["data"] for k in figs if k.startswith("grid")),
        "contrast": bool(figs["effects"]["data"]),
    }


def test_every_view_of_the_page_is_drawn_by_its_block() -> None:
    assert what_is_drawn(drawn_page()) == dict.fromkeys(
        ("front", "curves", "grid", "contrast"), True
    )


@pytest.mark.parametrize("block", ["front", "curves", "grid", "contrast"])
def test_a_block_replaced_by_a_no_op_is_caught(
    block: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        class_analysis.blocks, block, lambda *a, **k: class_analysis.go.Figure()
    )
    drawn = what_is_drawn(drawn_page())
    assert not drawn[block]
    assert all(v for k, v in drawn.items() if k != block)


# ---- over the lessons: what each student put in -------------------------------------------

LESSON1_IDEA = idea_attrs("student-a", "does depth still help", [ROOT["idea_name"]])
LESSON2_IDEA = idea_attrs("student-b", "does a gate help", [ROOT["idea_name"]])
HANDED_OUT = idea_attrs("course", "the handed-out search")


def trial(
    student: str,
    lesson: int,
    experiment: str,
    status: str = "COMPLETE",
    seconds: float = 60.0,
    idea: Mapping[str, str] | None = None,
) -> Submission:
    """One trial of `experiment`, taking `seconds` to train."""
    s = sub(
        student, experiment, "trial", "trial", 0.8, lesson=lesson, train_seconds=seconds
    )
    s = s.model_copy(update={"run": s.run.model_copy(update={"status": status})})
    return with_idea(s, idea) if idea else s


def effort_class() -> dict[int, list[Submission]]:
    """Lesson 1: `Student-A` ran three trials and one the pruner stopped in a study of
    their own (the idea is written under the login in lower case), and five trials of the
    handed-out search, each ten times as long; `student-b` ran only the handed-out search;
    the teacher ran a study. Lesson 2: `student-b` has a study of their own, `Student-A`
    has no runs."""
    study_a = "lesson1-study-a-depth"
    teacher_idea = idea_attrs("tutor", "the teacher's idea")
    return {
        1: [
            *[trial("Student-A", 1, study_a, idea=LESSON1_IDEA) for _ in range(3)],
            trial("Student-A", 1, study_a, "PRUNED", 30.0, idea=LESSON1_IDEA),
            *[trial("Student-A", 1, "lesson1-notebook", seconds=600.0, idea=HANDED_OUT) for _ in range(5)],
            *[trial("student-b", 1, "lesson1-notebook", seconds=600.0, idea=HANDED_OUT) for _ in range(5)],
            *[trial("tutor", 1, "lesson1-study-t-x", idea=teacher_idea) for _ in range(4)],
        ],
        2: [
            *[trial("student-b", 2, "lesson2-study-b-gate", seconds=120.0, idea=LESSON2_IDEA) for _ in range(2)],
            *[trial("student-b", 2, "lesson2-notebook", seconds=900.0, idea=HANDED_OUT) for _ in range(3)],
        ],
    }  # fmt: skip


def effort_row(
    effort: pd.DataFrame, student: str, lesson: int
) -> types.SimpleNamespace:
    [row] = effort[(effort.student == student) & (effort.lesson == lesson)].itertuples()
    return row


def effort_page(**kwargs: object) -> str:
    effort = class_analysis.effort_of(effort_class(), "tutor")
    return class_analysis.course_page(effort, [1, 2], plotly="cdn", **kwargs)


def chips_of(page: str) -> str:
    found = re.search(r"<nav class='chips lessons'.*?</nav>", page, re.DOTALL)
    assert found is not None
    return found.group(0)


def test_the_handed_out_search_counts_for_no_one_and_own_studies_do() -> None:
    effort = class_analysis.effort_of(effort_class(), "tutor")
    mine = effort_row(effort, "Student-A", 1)
    assert (mine.ideas, mine.finished, mine.pruned) == (1, 3, 1)
    assert mine.minutes == pytest.approx(3.5)  # 3 x 60 s and 30 s, not the 5 x 600 s
    nothing = effort_row(effort, "student-b", 1)  # ran the handed-out search only
    assert (nothing.ideas, nothing.finished, nothing.pruned, nothing.minutes) == (
        0,
        0,
        0,
        0,
    )


def test_an_idea_is_counted_for_its_author_whatever_the_case_of_the_login() -> None:
    effort = class_analysis.effort_of(effort_class(), "tutor")
    assert effort_row(effort, "Student-A", 1).ideas == 1
    assert effort_row(effort, "student-b", 2).ideas == 1
    assert effort.ideas.sum() == 2  # the handed-out idea is nobody's


def test_the_teacher_has_no_row_and_no_number() -> None:
    effort = class_analysis.effort_of(effort_class(), "tutor")
    assert "tutor" not in set(effort.student)
    assert "tutor" not in effort_page()


def test_a_student_without_runs_in_a_lesson_has_no_bar_there_and_keeps_the_picture_row() -> (
    None
):
    effort = class_analysis.effort_of(effort_class(), "tutor")
    assert effort[(effort.student == "Student-A") & (effort.lesson == 2)].empty
    ideas = figures(effort_page())["ideas"]
    lesson2 = next(t for t in ideas["data"] if t["name"] == "lesson 2")
    assert dict(zip(lesson2["y"], lesson2["x"], strict=True))["Student-A"] is None
    assert "Student-A" in ideas["layout"]["yaxis"]["tickvals"]


def test_a_student_of_the_roster_without_any_run_keeps_a_row_with_a_zero() -> None:
    page = effort_page(
        logins=["Student-A", "student-b", "student-z"], roster={"student-z": "Zed"}
    )
    figs = figures(page)
    for fig in figs.values():
        assert "Zed" in fig["layout"]["yaxis"]["ticktext"]
    text = figs["ideas"]["data"][-1]
    assert dict(zip(text["y"], text["text"], strict=True))["student-z"] == "0"


def test_each_picture_puts_the_most_on_top_of_every_lesson_and_of_one() -> None:
    figs = figures(effort_page(logins=["Student-A", "student-b", "student-z"]))
    lessons = sorted({int(k.split("|")[1]) for k in figs if "|" in k})
    assert lessons
    assert set(figs) == {
        f"{k}{s}"
        for k in ("ideas", "trials", "minutes")
        for s in ["", *(f"|{n}" for n in lessons)]
    }
    for key, fig in figs.items():
        text = fig["data"][-1]
        amount = {
            p: sum(float(x) for x in t.split(" + "))
            for p, t in zip(text["y"], text["text"], strict=True)
        }
        rows = fig["layout"]["yaxis"]["tickvals"]
        assert [amount[p] for p in rows] == sorted(amount.values(), reverse=True), key
    page = effort_page()
    assert (
        "id='effort-of'" in page and "data-of='|1'" in page and "every lesson" in page
    )


def bar_names(fig: Mapping[str, Sequence[Mapping[str, str]]]) -> list[str]:
    return [t["name"] for t in fig["data"] if t["type"] == "bar"]


def test_the_trials_picture_has_the_pruned_part_lighter_and_the_other_two_have_none() -> (
    None
):
    figs = figures(effort_page())
    assert bar_names(figs["trials"]) == ["lesson 1", "lesson 1 (stopped early)", "lesson 2", "lesson 2 (stopped early)"]  # fmt: skip
    assert (
        bar_names(figs["ideas"])
        == bar_names(figs["minutes"])
        == ["lesson 1", "lesson 2"]
    )
    colours = {
        t["name"]: t["marker"]["color"]
        for t in figs["trials"]["data"]
        if t["type"] == "bar"
    }
    assert colours["lesson 1"] != colours["lesson 1 (stopped early)"]
    assert colours["lesson 1"] != colours["lesson 2"]


def test_a_lesson_has_the_same_hue_in_the_three_pictures_and_one_legend() -> None:
    page = effort_page()
    figs = figures(page)
    hue = {
        k: {
            t["name"]: t["marker"]["color"]
            for t in f["data"]
            if t["type"] == "bar" and "early" not in t["name"]
        }
        for k, f in figs.items()
    }
    assert hue["ideas"] == hue["trials"] == hue["minutes"]
    assert all(not t.get("showlegend", True) for f in figs.values() for t in f["data"])
    assert page.count("class='legend'") == 1


def test_the_lead_says_what_is_counted_and_that_the_handed_out_search_is_left_out() -> (
    None
):
    lead = re.search(r"<p class='lead'>(.*?)</p>", effort_page(), re.DOTALL)
    assert lead is not None
    text = lead.group(1)
    assert "The handed-out search is left out of every number." in text
    assert (
        "every run of their own studies, the baseline and the final model included"
        in text
    )
    assert "ideas" in text and "trials" in text and "minutes" in text


def test_a_course_without_runs_says_so() -> None:
    page = class_analysis.course_page(class_analysis.effort_of({}, None), [])
    assert "No runs were handed in yet." in page


def test_every_lesson_page_links_the_page_over_the_lessons_as_its_last_chip() -> None:
    page = class_analysis.build_page(
        class_analysis.runs_frame(effort_class()[1]), 1, lessons=[1, 2]
    )
    chips = chips_of(page)
    assert re.findall(r"href='([^']+)'", chips) == [
        "../lesson2/index.html",
        "../course/index.html",
    ]
    assert chips.endswith("over the lessons</a></nav>")
    assert "aria-current='page'>lesson 1<" in chips


def test_the_page_over_the_lessons_has_the_same_chips_with_itself_as_the_current_one() -> (
    None
):
    page = effort_page()
    chips = chips_of(page)
    assert re.findall(r"href='([^']+)'", chips) == [
        "../lesson1/index.html",
        "../lesson2/index.html",
    ]
    assert "aria-current='page'>over the lessons<" in chips
    assert "<title>Over the lessons</title>" in page


def test_the_effort_block_replaced_by_a_no_op_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert {
        k: bool(f["data"]) for k, f in figures(effort_page()).items() if "|" not in k
    } == dict.fromkeys(("ideas", "trials", "minutes"), True)
    monkeypatch.setattr(
        class_analysis.blocks, "effort", lambda *a, **k: class_analysis.go.Figure()
    )
    assert {
        k: bool(f["data"]) for k, f in figures(effort_page()).items() if "|" not in k
    } == dict.fromkeys(("ideas", "trials", "minutes"), False)


def test_the_minutes_are_every_run_of_an_own_study_and_none_of_the_handed_out_search() -> (
    None
):
    own, handed = "lesson1-study-a-depth", "lesson1-notebook"
    runs = [
        trial("student-a", 1, own, seconds=60.0),
        *[
            with_attrs(
                sub("student-a", f"{own}-runs", r, r, 0.8, train_seconds=120.0), role=r
            )
            for r in ("baseline", "final")
        ],
        *[
            with_attrs(
                sub("student-a", f"{handed}-runs", r, r, 0.8, train_seconds=6000.0),
                role=r,
            )
            for r in ("baseline", "final")
        ],
    ]
    effort = class_analysis.effort_of({1: runs})
    assert effort_row(effort, "student-a", 1).minutes == pytest.approx(5.0)


def test_an_idea_of_an_unknown_or_empty_author_makes_no_row() -> None:
    study = "lesson1-study-a-depth"
    stranger = idea_attrs("nobody", "an idea of an unknown author")
    runs = [
        trial("student-a", 1, study, idea=LESSON1_IDEA),
        trial("student-a", 1, "lesson1-study-a-other", idea=stranger),
        trial(
            "student-a",
            1,
            "lesson1-study-a-third",
            idea={**stranger, "idea_author": ""},
        ),
    ]
    effort = class_analysis.effort_of({1: runs})
    assert list(effort.student) == ["student-a"]
    assert effort.ideas.sum() == 1


def test_one_person_spelled_in_two_cases_is_one_row_in_the_first_spelling() -> None:
    one = [trial("Student-A", 1, "lesson1-study-a-x", idea=LESSON1_IDEA)]
    two = [trial("student-a", 2, "lesson2-study-a-y", idea=LESSON1_IDEA)]
    effort = class_analysis.effort_of({1: one, 2: two})
    assert set(effort.student) == {"Student-A"}
    assert list(effort.lesson) == [1, 2]
    spelled = class_analysis.effort_of({1: one, 2: two}, logins=["student-a"])
    assert set(spelled.student) == {"student-a"}


def test_the_teacher_is_left_out_whatever_the_case_of_the_login() -> None:
    runs = [
        trial("Tutor", 1, "lesson1-study-t-x"),
        trial("student-a", 1, "lesson1-study-a-x"),
    ]
    assert list(class_analysis.effort_of({1: runs}, "tutor").student) == ["student-a"]
    subs = [
        sub("Tutor", "lesson1-notebook", "b", "baseline", 0.8),
        sub("ann", "lesson1-notebook", "b", "baseline", 0.8),
    ]
    assert class_analysis.course_logins(subs, "tutor") == ["ann"]


def test_the_legend_has_the_colours_of_the_bars_and_a_swatch_for_the_lighter_part() -> (
    None
):
    page = effort_page()
    legend = re.search(r"<p class='legend'>.*?</p>", page, re.DOTALL)
    assert legend is not None
    swatches = set(re.findall(r"background:(#[0-9a-fA-F]{6})", legend.group(0)))
    bars = {
        t["marker"]["color"]: t["name"]
        for f in figures(page).values()
        for t in f["data"]
        if t["type"] == "bar"
    }
    full = {c for c, name in bars.items() if "early" not in name}
    pale = {c for c, name in bars.items() if "early" in name}
    assert full <= swatches
    assert (
        swatches & pale
    )  # the pair for the lighter part is the first lesson's hue and its wash
    assert legend.group(0).count("<i ") == len(full) + 2


def test_the_page_over_the_lessons_says_where_its_runs_come_from() -> None:
    effort = class_analysis.effort_of(effort_class(), "tutor")
    page = class_analysis.course_page(
        effort, [1, 2], source="a/b at main", submitted=7, plotly="cdn"
    )
    assert (
        "Where these runs come from" in page
        and "7 runs submitted to a/b at main." in page
    )


def run_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> None:
    monkeypatch.setattr(class_analysis, "COURSE_ROOT", tmp_path / "course-root")
    argv = ["class_analysis.py", "--demo", "--plotly", "cdn", *extra]
    monkeypatch.setattr("sys.argv", argv)
    class_analysis.main()


def test_a_page_written_at_out_writes_nothing_else_and_has_no_chip_to_the_page_over_the_lessons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "lesson.html"
    run_main(monkeypatch, tmp_path, "--out", str(out))
    assert not (tmp_path / "course-root").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lesson.html"]
    assert "over the lessons" not in out.read_text(encoding="utf-8")


def test_a_lesson_page_built_earlier_gets_the_chip_of_a_later_lesson(
    tmp_path: Path,
) -> None:
    root = tmp_path / "class-analysis"
    for n in (1, 2):
        (root / f"lesson{n}").mkdir(parents=True)
        (root / f"lesson{n}" / "index.html").write_text(
            f"<header>{class_analysis.lesson_chips(n, [1, 2])}</header><main>lesson {n}</main>",
            encoding="utf-8",
        )
    changed = class_analysis.relink(root, [1, 2, 3])
    assert [p.parent.name for p in changed] == ["lesson1", "lesson2"]
    two = (root / "lesson2" / "index.html").read_text(encoding="utf-8")
    assert "href='../lesson3/index.html'>lesson 3</a>" in two
    assert "<span class='chip' aria-current='page'>lesson 2</span>" in two
    assert (
        two.count("<nav class='chips lessons'") == 1 and "<main>lesson 2</main>" in two
    )
    assert class_analysis.relink(root, [1, 2, 3]) == []


def test_without_out_the_page_over_the_lessons_is_written_beside_the_lesson_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_main(monkeypatch, tmp_path)
    folder = tmp_path / "course-root" / "artefacts" / "class-analysis"
    lesson = (folder / "lesson1" / "index.html").read_text(encoding="utf-8")
    assert "href='../course/index.html'>over the lessons</a>" in lesson
    assert "<title>Over the lessons</title>" in (
        folder / "course" / "index.html"
    ).read_text(encoding="utf-8")


def test_a_grid_is_named_by_its_axes_and_its_part_of_the_class() -> None:
    assert class_analysis.grid_name("depth", "width", "256") == "depth_width_256"
    assert class_analysis.grid_name("input", "width", "all") == "input_width"
    assert (
        class_analysis.grid_name("depth", "width", "dinov2-small", "all")
        == "depth_width_dinov2-small"
    )
    assert (
        class_analysis.grid_name("encoder", "width", "dinov2-small/14")
        == "encoder_width_dinov2-small-14"
    )


def test_a_grid_reads_dropout_in_bins_of_five_hundredths() -> None:
    scope = pd.DataFrame(
        {"p_dropout": [0.0, 0.03, 0.07, 0.1, 0.149, None], "experiment": ["s"] * 6}
    )
    r = class_analysis.class_range(scope, "dropout")
    assert r.order == ["0.00–0.05", "0.05–0.10", "0.10–0.15"]
    assert list(r.level) == [
        "0.00–0.05",
        "0.00–0.05",
        "0.05–0.10",
        "0.10–0.15",
        "0.10–0.15",
    ]


def test_a_grid_reads_a_width_at_its_nearest_power_of_two() -> None:
    scope = pd.DataFrame({"p_width": [57, 83, 92, 125, 16], "experiment": ["s"] * 5})
    r = class_analysis.class_range(scope, "width")
    assert r.order == ["16", "64", "128"]
    assert list(r.level) == ["64", "64", "128", "128", "16"]


def test_a_cost_falls_in_halves_of_a_power_of_ten() -> None:
    named, order = class_analysis.decades(pd.Series([1e4, 2.9e4, 3e4, 9e4, 1e5, None]))
    assert order == ["10⁴–3·10⁴", "3·10⁴–10⁵", "10⁵–3·10⁵"]
    assert list(named[:5]) == [
        "10⁴–3·10⁴",
        "10⁴–3·10⁴",
        "3·10⁴–10⁵",
        "3·10⁴–10⁵",
        "10⁵–3·10⁵",
    ]


def test_the_heatmaps_show_one_pair_at_a_time_over_every_part_first_then_per_part() -> (
    None
):
    trials = grid_trials(False)
    trials = trials.assign(
        p_per_class=[16 if k % 2 else 32 for k in range(len(trials))]
    )
    card = class_analysis.LessonCard(
        title="t", grids=(("depth", "width"),), never_pooled=("per_class",)
    )
    page, figs = class_analysis.grids_view(trials, card, None, "accuracy")
    assert sorted(k for k in figs if k.startswith("grid")) == [
        "grid0-0",
        "grid0-1",
        "grid0-2",
    ]
    assert figs["grid0-0"].layout.title.text == "depth × width"
    assert figs["grid0-1"].layout.title.text == "depth × width · data share 16"
    assert page.count("id='grid-fig'") == 1
    assert "data-axis='per_class'" in page
    assert "&quot;all&quot;: {&quot;key&quot;: &quot;grid0-0&quot;" in page
    # a part keeps the rows, columns and size of the grid over every part
    whole, part = figs["grid0-0"].layout, figs["grid0-1"].layout
    assert part.xaxis.ticktext == whole.xaxis.ticktext
    assert part.yaxis.ticktext == whole.yaxis.ticktext
    assert (part.width, part.height) == (whole.width, whole.height)


def test_a_signature_reads_as_a_line_per_layer_that_shapes_the_numbers() -> None:
    sig = "Linear(384->16) > Identity > GELU > Dropout > Linear(16->321)"
    assert class_analysis.layer_lines(sig) == [
        "Linear 384→16 · GELU · Dropout",
        "Linear 16→321",
    ]
    assert class_analysis.layer_lines(None) == []


def test_a_graph_of_a_run_is_drawn_small_with_a_label_per_block() -> None:
    node = {"input_shapes": [], "output_shape": None, "params": None, "attrs": {}}
    architecture = {
        "graph": {
            "nodes": [
                {**node, "id": 0, "kind": "input"},
                {**node, "id": 1, "kind": "Dense", "input_shapes": [[2, 384]], "output_shape": [2, 64],
                 "params": 24640, "attrs": {"activation": "gelu", "norm": "none", "dropout": 0.1}},
                {**node, "id": 2, "kind": "Conv2D", "input_shapes": [[2, 2, 16, 24]], "output_shape": [2, 8, 16, 24],
                 "params": 152, "attrs": {"kernel_size": 3}},
                {**node, "id": 3, "kind": "SparseMoE", "input_shapes": [[2, 384]], "output_shape": [2, 321],
                 "params": 9, "attrs": {"n_experts": 8, "expert": "Head", "k": 1}},
                {**node, "id": 4, "kind": "Activation", "input_shapes": [[2, 64]], "output_shape": [2, 64],
                 "params": 0, "attrs": {"activation": "gelu"}},
                {**node, "id": 5, "kind": "add"},
            ],
            "edges": [{"source": 0, "target": 1}, {"source": 1, "target": 5}],
        }
    }  # fmt: skip
    graph = class_analysis.graph_of(json.dumps(architecture))
    assert graph is not None
    assert [n["label"] for n in graph["nodes"]] == [
        "input",
        "Dense 384→64 · gelu · dropout 0.1",
        "Conv2D 2→8 · kernel 3",
        "SparseMoE 384→321 · 8 × Head · k 1",
        "Activation · gelu",
        "add",
    ]
    assert graph["edges"] == [[0, 1], [1, 5]]
    assert class_analysis.graph_of({"signature": "Linear(4->2)"}) is None


def test_the_front_under_the_heatmaps_carries_the_card_and_click_of_the_pareto_curve() -> (
    None
):
    trials = grid_trials().assign(
        flops_per_image=lambda t: 1e6 * t.p_width,
        p_skip=lambda t: t.p_depth > 1,
        ref=lambda t: [f"run{k}" for k in range(len(t))],
    )
    card = class_analysis.LessonCard(
        title="t", grids=(("depth", "width"),), own="plain"
    )
    names = {"a": "Ada"}
    cards = class_analysis.run_cards(trials, card, names, {}, {})
    page, figs = class_analysis.grids_view(trials, card, None, "accuracy", cards)
    # the page hooks the picture's cards and opens a clicked run in the panel under it
    assert "data-fig='own' data-runs" in page
    assert "<section class='run'" in page
    dots = [t for t in figs["own"].data if t.customdata is not None]
    keys = {d[7] for t in dots for d in t.customdata}
    assert keys == set(trials.ref)
    assert "Ada" in {d[0] for t in dots for d in t.customdata}


def test_every_axis_never_pooled_over_has_its_own_row_and_the_rows_combine() -> None:
    trials = grid_trials(False)
    n = len(trials)
    trials = trials.assign(
        p_per_class=[16 if k % 2 else 32 for k in range(n)],
        # one encoder only: its row is there all the same
        p_encoder=["dinov2-small"] * n,
    )
    card = class_analysis.LessonCard(
        title="t", grids=(("depth", "width"),), never_pooled=("encoder", "per_class")
    )
    page, figs = class_analysis.grids_view(trials, card, None, "accuracy")
    assert "data-axis='encoder'" in page
    assert "data-axis='per_class'" in page
    assert (
        figs["grid0-5"].layout.title.text
        == "depth × width · encoder dinov2-small · data share 32"
    )
    # each part knows how many trials it holds, for the count on its chip
    assert "&quot;dinov2-small|16&quot;" in page
    assert f"&quot;n&quot;: {n // 2}" in page


def test_the_idea_bars_start_at_the_lower_fence_so_one_low_final_does_not_squeeze_them() -> (
    None
):
    scores = [0.575, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90]
    lo, hi = class_analysis.bar_range(scores)
    assert 0.575 < lo < 0.83 and hi == 0.90
    assert class_analysis.bar_range([0.8, 0.85, 0.9]) == (0.8, 0.9)
    assert class_analysis.bar_range([]) == (0.0, 1.0)
    low = types.SimpleNamespace(final=0.575, final_n=1, final_std=float("nan"))
    assert "bar cut" in class_analysis.score_cell(low, lo, hi)
    high = types.SimpleNamespace(final=0.90, final_n=1, final_std=float("nan"))
    assert "bar cut" not in class_analysis.score_cell(high, lo, hi)


def minimised(s: Submission, cost: float) -> Submission:
    """`s` as a run of a study that minimises the measure `total_cost`, at `cost`."""
    study = s.run.study.model_copy(
        update={
            "direction": "minimize",
            "attrs": {
                **s.run.study.attrs,
                "objective": "total_cost",
                "minimised": ["total_cost", "total_cost_handed_out"],
            },
        }
    )
    attrs = {
        **s.run.attrs,
        "measures": {"total_cost": cost, "total_cost_handed_out": cost + 1},
    }
    attrs.pop("accuracy_std", None)
    run = s.run.model_copy(update={"study": study, "attrs": attrs, "value": cost})
    dumped = s.model_copy(update={"run": run}).model_dump(by_alias=True)
    return class_analysis.Submission.model_validate(dumped | {"schema": "mads-run/3"})


def cost_runs() -> list[Submission]:
    trials = [(cost / 1000, "COMPLETE", {"lr": 0.01}) for cost in (900, 700, 800)]
    runs = study_runs("alice", "alice-a", ALICE, 0.0, 0.0, trials=trials)
    costs = [1000.0, 760.0, 900.0, 700.0, 800.0]  # baseline, winner, the three trials
    return [minimised(r, c) for r, c in zip(runs, costs, strict=True)]


@pytest.mark.parametrize("metric", ["total_cost", "total_cost_handed_out"])
def test_a_minimised_measure_is_read_in_its_own_units_and_its_lowest_trial_is_best(
    metric: str,
) -> None:
    df = class_analysis.runs_frame(cost_runs(), metric)
    # the direction is data of the runs: any metric the studies name as minimised,
    # their objective or not, is read lower the better
    assert class_analysis.lower_is_better(metric, class_analysis.minimised_of(df))
    assert class_analysis.scale_of(metric) == 1.0
    assert class_analysis.unit_of(metric) == ""
    [row] = class_analysis.comparisons(df).itertuples()
    assert row.gain_pt == pytest.approx(-240.0)  # in its own units, not times 100
    assert row.best_trial == pytest.approx(700.0 + (metric != "total_cost"))
    assert row.survived == pytest.approx(240 / 300)
    # a metric of the confusion stays in points, and is better higher
    assert class_analysis.scale_of("accuracy") == 100.0
    assert not class_analysis.lower_is_better(
        "accuracy", class_analysis.minimised_of(df)
    )


def test_the_class_page_of_a_cost_puts_the_lowest_first_and_flips_the_grid() -> None:
    runs = cost_runs()
    df = class_analysis.runs_frame(runs, "total_cost_handed_out")
    trials = class_analysis.all_trials(df)
    lower = class_analysis.lower_is_better(
        "total_cost_handed_out", class_analysis.minimised_of(trials)
    )
    assert lower
    assert class_analysis.best_of(trials.score, lower) == trials.score.idxmin()
    fig = class_analysis.blocks.grid(
        trials.assign(a="x", b="y"), "a", "b", title="t", order={"a": ["x"], "b": ["y"]},
        row_label="a", col_label="b", lower_is_better=True,
    )  # fmt: skip
    assert fig.data[0].colorscale[0][1].lower() == "#b2182b"  # red is the better end

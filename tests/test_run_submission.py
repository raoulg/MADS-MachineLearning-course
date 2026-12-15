import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
import run_submission  # ty: ignore[import-not-found]
from pydantic import ValidationError
from run_submission import (  # ty: ignore[import-not-found]
    ADJECTIVES,
    ANIMALS,
    IDEA_NAME,
    Submission,
    check,
    explain,
    idea_id,
    idea_name,
    idea_words,
    read_files,
)

SubmissionFactory = Callable[[str], Submission]


def write(root: Path, sub: Submission, rel: str | None = None) -> str:
    rel = rel or sub.relpath()
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sub.dump(), encoding="utf-8")
    return rel


def test_valid_file_in_own_directory_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = write(tmp_path, submission("alice"))
    assert check(tmp_path, [rel], "alice", set()) == []


def test_write_into_another_students_directory(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = write(tmp_path, submission("bob"))
    problems = check(tmp_path, [rel], "alice", set())
    assert problems == [f"{rel}: written by alice, but this directory belongs to bob"]


def test_teacher_may_write_anywhere(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = write(tmp_path, submission("bob"))
    assert check(tmp_path, [rel], "raoulg", {"raoulg"}) == []


def test_relabelled_copy_is_caught(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    original = submission("bob")
    write(tmp_path, original)
    copy = original.model_copy(update={"student": "alice"})
    rel = write(tmp_path, copy)
    problems = check(tmp_path, [rel], "alice", set())
    assert problems == [f"{rel}: this run id is already submitted by bob"]


def test_file_naming_another_student(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("bob")
    rel = write(tmp_path, sub, f"lesson1/alice/{sub.run.run_id}.json")
    problems = check(tmp_path, [rel], "alice", set())
    assert problems == [
        f"{rel}: this file says it is bob's run; it sits in alice's directory"
    ]


def test_invalid_json(tmp_path: Path, submission: SubmissionFactory) -> None:
    rel = write(tmp_path, submission("alice"))
    (tmp_path / rel).write_text('{"schema": "mads-run/2",', encoding="utf-8")
    [problem] = check(tmp_path, [rel], "alice", set())
    assert problem.startswith(f"{rel}: not valid JSON (")
    assert problem.endswith("): submit again, do not edit by hand")


def test_path_outside_lessons(tmp_path: Path, submission: SubmissionFactory) -> None:
    rel = write(tmp_path, submission("alice"))
    (tmp_path / "README.md").write_text("hi\n", encoding="utf-8")
    files = [rel, "README.md", ".github/workflows/validate.yml"]
    problems = check(tmp_path, files, "alice", set())
    rule = (
        "outside lesson<N>/<student>/<run_id>.json; a submission changes nothing else"
    )
    assert problems == [
        f"README.md: {rule}",
        f".github/workflows/validate.yml: {rule}",
    ]


def test_deletion_in_another_students_directory(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = submission("bob").relpath()  # the file is gone from the changed tree
    problems = check(tmp_path, [rel], "alice", set())
    assert problems == [f"{rel}: deleted by alice, but this directory belongs to bob"]


def test_deleting_own_file_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = submission("alice").relpath()
    assert check(tmp_path, [rel], "alice", set()) == []


def test_symlink_is_refused(tmp_path: Path, submission: SubmissionFactory) -> None:
    sub = submission("alice")
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    path = tmp_path / sub.relpath()
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path / "secret.txt")
    [problem] = check(tmp_path, [sub.relpath()], "alice", set())
    assert "a symbolic link" in problem


def test_whole_repository_without_files(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    write(tmp_path, submission("alice"))
    write(tmp_path, submission("bob"))
    assert check(tmp_path, None, None, set()) == []


@pytest.mark.parametrize(
    "bad",
    [
        "lesson1/alice/{id}.json\u2028README.md",
        "lesson1/alice/{id}.json\r",
        "\nlesson1/alice/{id}.json",
        "lesson1/alice/{id}.json\n",
        "lesson1/alice_/{id}.json",
        "lesson1/alice/{id}.JSON",
    ],
)
def test_odd_paths_are_refused_first(
    tmp_path: Path, submission: SubmissionFactory, bad: str
) -> None:
    sub = submission("alice")
    write(tmp_path, sub)
    rel = bad.format(id=sub.run.run_id)
    [problem] = check(tmp_path, [rel], "alice", set())
    assert "outside lesson<N>/<student>/<run_id>.json" in problem
    assert not any(c in problem for c in "\n\r\u2028")


def test_files_from_is_nul_separated(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    a = submission("alice").relpath()
    listing = tmp_path / "changed.z"
    listing.write_bytes(f"{a}\0README.md\u2028{a}\0".encode())
    assert read_files(None, listing) == [a, f"README.md\u2028{a}"]
    assert read_files([f"{a}\nREADME.md"], None) == [a, "README.md"]
    assert read_files([f"{a}\u2028b"], None) == [f"{a}\u2028b"]


def test_owner_must_match_the_author_exactly(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = write(tmp_path, submission("alice"))
    problems = check(tmp_path, [rel], "Alice", set())
    assert problems == [f"{rel}: written by Alice, but this directory belongs to alice"]


def test_copy_under_a_new_run_id_is_caught(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    original = submission("bob")
    write(tmp_path, original)
    run = original.run.model_copy(update={"run_id": "f" * 32, "run_name": "mine"})
    copy = original.model_copy(update={"student": "alice", "run": run})
    rel = write(tmp_path, copy)
    problems = check(tmp_path, [rel], "alice", set())
    assert problems == [
        f"{rel}: this run is already submitted by bob, under another run id"
    ]


def invalid(tmp_path: Path, sub: Submission, **run_fields: object) -> list[str]:
    data = json.loads(sub.dump())
    data["run"].update(run_fields)
    path = tmp_path / sub.relpath()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return check(tmp_path, [sub.relpath()], sub.student, set())


FLOAT = {
    "name": "FloatDistribution",
    "attributes": {"low": 0.0001, "high": 0.01, "log": True, "step": None},
}


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("params", {"bad\nkey": 1}, "param key"),
        ("params", {"k" * 251: 1}, "param key"),
        ("params", {"lr": "x" * 1_000_001}, "limit 1000000"),
        ("params", {"lr": [1, 2]}, "params.lr"),
        ("attrs", {"role": "x" * 1_000_001}, "limit 1000000"),
        ("attrs", {"a;b": 1}, "attr key"),
        ("experiment", "Lesson1-notebook", "lesson<N>-<lowercase-name>"),
        ("experiment", "lesson1-notebook\n", "lesson<N>-<lowercase-name>"),
        ("status", "FINISHED", "status"),
        ("value", None, "a COMPLETE trial has a value"),
        ("run_id", "abc", "32-character"),
        ("distributions", {"zz": FLOAT}, "distributions for params"),
        ("params", {"lr": 0.01, "n": 1}, None),
        ("artifacts", {"/etc/x.json": {}}, "must be relative"),
        ("artifacts", {"a/../x.json": {}}, "must be relative"),
        ("artifacts", {"weights.pt": "x"}, "only"),
    ],
)
def test_content_limits(
    tmp_path: Path,
    submission: SubmissionFactory,
    field: str,
    value: object,
    expected: str | None,
) -> None:
    problems = invalid(tmp_path, submission("alice"), **{field: value})
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


def test_a_param_with_its_distribution_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    run = {"params": {"lr": 0.003}, "distributions": {"lr": FLOAT}}
    assert invalid(tmp_path, submission("alice"), **run) == []


@pytest.mark.parametrize(
    "dist",
    [
        {"name": "NormalDistribution", "attributes": {}},
        {"name": "FloatDistribution", "attributes": {"low": 0, "high": 1}},
        {"name": "CategoricalDistribution", "attributes": {"choices": ["a"], "x": 1}},
    ],
)
def test_a_malformed_distribution_is_refused(
    tmp_path: Path, submission: SubmissionFactory, dist: dict[str, object]
) -> None:
    run = {"params": {"lr": 0.003}, "distributions": {"lr": dist}}
    assert invalid(tmp_path, submission("alice"), **run) != []


def test_a_pruned_trial_without_a_value_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    run = {"status": "PRUNED", "value": None}
    assert invalid(tmp_path, submission("alice"), **run) == []


def test_a_stored_role_ablation_reads_as_control(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("alice")
    data = json.loads(sub.dump())
    data["run"]["attrs"]["role"] = "ablation"
    path = tmp_path / sub.relpath()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert run_submission.load(path).run.attrs["role"] == "control"


def test_builds_on_classmates_runs_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    refs = f"lesson1/bob/{'a' * 32},lesson2/Carol-1/{'b' * 32}"
    attrs = {"role": "final", "builds_on": refs}
    assert invalid(tmp_path, submission("alice"), attrs=attrs) == []


@pytest.mark.parametrize(
    "value",
    [
        f"lesson1/bob/{'a' * 32}.json",
        f"lesson1/bob/{'a' * 32}, lesson1/carol/{'b' * 32}",
        f"lesson1/bob/{'a' * 32},",
        f"lesson1/bob_/{'a' * 32}",
        f"lesson1/bob/{'A' * 32}",
        f"lessonX/bob/{'a' * 32}",
        f"lesson1/bob/{'a' * 32}\n",
        "",
    ],
)
def test_malformed_builds_on_is_refused(
    tmp_path: Path, submission: SubmissionFactory, value: str
) -> None:
    problems = invalid(tmp_path, submission("alice"), attrs={"builds_on": value})
    assert any("is not a submission_ref" in p for p in problems), problems


def test_builds_on_itself_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("alice")
    attrs = {
        "builds_on": f"lesson1/bob/{'a' * 32},{sub.relpath().removesuffix('.json')}"
    }
    [problem] = invalid(tmp_path, sub, attrs=attrs)
    assert problem.startswith(f"{sub.relpath()}: ")
    assert problem.endswith("attr 'builds_on' names this run itself")


def test_builds_on_itself_in_another_case_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("alice")
    attrs = {"builds_on": f"lesson1/Alice/{sub.run.run_id}"}
    [problem] = invalid(tmp_path, sub, attrs=attrs)
    assert problem.endswith("attr 'builds_on' names this run itself")


def test_explain_gives_a_model_level_error_without_a_location(
    submission: SubmissionFactory,
) -> None:
    data = json.loads(submission("alice").dump())
    data["run"]["attrs"]["builds_on"] = f"lesson1/alice/{data['run']['run_id']}"
    with pytest.raises(ValidationError) as e:
        Submission.model_validate(data)
    assert explain(e.value) == ["Value error, attr 'builds_on' names this run itself"]


def test_design_script_is_an_allowed_artifact(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    design = "import torch\n\nmodel = torch.nn.Linear(4, 2)\n"
    assert invalid(tmp_path, submission("alice"), artifacts={"design.py": design}) == []


def with_idea(
    sub: Submission,
    words: str,
    parents: Sequence[str] = (),
    author: str | None = None,
    experiment: str | None = None,
) -> Submission:
    """`sub` with a study that carries the idea `words`, built on `parents`."""
    author = author or sub.student.lower()
    id_ = idea_id(author, words, list(parents))
    data = json.loads(sub.dump())
    data["run"]["study"]["attrs"].update(
        idea=idea_words(words),
        idea_author=author,
        idea_parents=",".join(sorted(parents)),
        idea_id=id_,
        idea_name=run_submission.idea_name(id_),
    )
    if experiment:
        data["run"]["experiment"] = experiment
    return Submission.model_validate(data)


def study_attrs(tmp_path: Path, sub: Submission, **attrs: object) -> list[str]:
    """The problems of `sub` after its study attrs are changed by hand."""
    data = json.loads(sub.dump())
    for key, value in attrs.items():
        if value is None:
            del data["run"]["study"]["attrs"][key]
        else:
            data["run"]["study"]["attrs"][key] = value
    path = tmp_path / sub.relpath()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return check(tmp_path, [sub.relpath()], sub.student, set())


def test_idea_id_holds_author_words_and_parents() -> None:
    base = idea_id("alice", "does depth help on eurosat", [])
    assert base == idea_id("Alice", "Does  depth help\non EuroSAT", [])
    assert base != idea_id("bob", "does depth help on eurosat", [])
    assert base != idea_id("alice", "does width help on eurosat", [])
    assert base != idea_id("alice", "does depth help on eurosat", ["zany-heron-41"])
    assert idea_id("alice", "x", ["b-b-02", "a-a-01"]) == idea_id(
        "alice", "x", ["a-a-01", "b-b-02"]
    )


def test_idea_name_reads_three_bytes_of_the_id() -> None:
    assert idea_name("000000" + "f" * 58) == f"{ADJECTIVES[0]}-{ANIMALS[0]}-00"
    assert idea_name("01ffc8" + "0" * 58) == f"{ADJECTIVES[1]}-{ANIMALS[255]}-00"
    assert len(set(ADJECTIVES)) == 256 and len(set(ANIMALS)) == 256
    for word in (*ADJECTIVES, *ANIMALS):
        assert IDEA_NAME.fullmatch(f"{word}-{word}-07")


def test_a_study_with_its_idea_passes(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    rel = write(tmp_path, with_idea(submission("Alice"), "does depth help on eurosat"))
    assert check(tmp_path, [rel], "Alice", set()) == []


def test_an_idea_builds_on_a_published_idea(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    parent = with_idea(submission("bob"), "norm in the hidden block")
    write(tmp_path, parent)
    child = with_idea(
        submission("alice"), "depth and norm together", [parent.idea()[0]]
    )
    rel = write(tmp_path, child)
    assert check(tmp_path, [rel], "alice", set()) == []


def test_an_idea_on_two_parents_in_one_pull_request(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    first = with_idea(submission("alice"), "depth on eurosat")
    second = with_idea(submission("alice"), "norm in the hidden block")
    names = [first.idea()[0], second.idea()[0]]
    merged = with_idea(submission("alice"), "depth and norm together", names)
    rels = [write(tmp_path, sub) for sub in (first, second, merged)]
    assert check(tmp_path, rels, "alice", set()) == []


def test_an_unpublished_parent_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    child = with_idea(submission("alice"), "depth and norm together", ["zany-heron-41"])
    rel = write(tmp_path, child)
    problems = check(tmp_path, [rel], "alice", set())
    assert len(problems) == 1
    assert "builds on the idea zany-heron-41, which is not in the class" in problems[0]


def test_another_students_idea_is_refused(submission: SubmissionFactory) -> None:
    with pytest.raises(ValidationError, match="'idea_author' is 'bob'"):
        with_idea(submission("alice"), "does depth help on eurosat", author="bob")


def test_the_course_is_the_author_of_a_handed_out_study_only(
    submission: SubmissionFactory,
) -> None:
    handed_out = with_idea(
        submission("alice"), "lesson 1 as handed out", author="course"
    )
    assert handed_out.run.experiment == "lesson1-notebook-runs"
    with pytest.raises(ValidationError, match="'idea_author' is 'course'"):
        with_idea(
            submission("alice"),
            "lesson 1 as handed out",
            author="course",
            experiment="lesson1-study-alice-depth",
        )


@pytest.mark.parametrize(
    "attrs, expected",
    [
        ({"idea": "does width help on eurosat"}, "'idea_id' is not the id"),
        ({"idea_parents": "zany-heron-41"}, "'idea_id' is not the id"),
        ({"idea_name": "zany-heron-41"}, "'idea_name' is not the name"),
        ({"idea_id": None}, "missing ['idea_id']"),
        ({"idea": "Does depth help"}, "in lowercase with single spaces"),
        ({"idea": "short"}, "8 to 120 characters"),
        ({"idea_parents": "Zany-Heron-41"}, "is not the name of an idea"),
        ({"idea_parents": "zany-heron-41\n"}, "is not the name of an idea"),
        ({"idea_parents": "b-b-02,a-a-01"}, "sorted, each name once"),
        ({"idea_author": "Alice"}, "a GitHub login in lowercase"),
        ({"idea_name": 7}, "are text"),
    ],
)
def test_an_idea_edited_by_hand_is_refused(
    tmp_path: Path,
    submission: SubmissionFactory,
    attrs: dict[str, object],
    expected: str,
) -> None:
    sub = with_idea(submission("alice"), "does depth help on eurosat")
    problems = study_attrs(tmp_path, sub, **attrs)
    assert len(problems) == 1 and expected in problems[0]


def test_one_name_stands_for_one_idea(
    tmp_path: Path, submission: SubmissionFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("run_submission.idea_name", lambda id_: "zany-heron-41")
    write(tmp_path, with_idea(submission("bob"), "norm in the hidden block"))
    rel = write(tmp_path, with_idea(submission("alice"), "depth on eurosat"))
    problems = check(tmp_path, [rel], "alice", set())
    assert len(problems) == 1
    assert "zany-heron-41 already stands for another idea" in problems[0]


LOG_RANGE = {"low": 0.001, "high": 0.1, "log": True, "step": None}


@pytest.mark.parametrize(
    "run_fields, expected",
    [
        ({"value": float("nan")}, "value"),
        ({"value": float("inf")}, "value"),
        ({"intermediate": [{"step": 10**30, "value": 0.5}]}, "intermediate.0.step"),
        ({"intermediate": [{"step": 0, "value": float("nan")}]}, "intermediate.0"),
        ({"start_time": -1}, "start_time"),
        ({"end_time": 2**63}, "end_time"),
        ({"params": {"lr": 10**400}}, "param 'lr' is a finite number"),
        ({"artifacts": {"notes.txt": {"a": 1}}}, "a file that is not .json is text"),
        ({"artifacts": {"C:evil.txt": "x"}}, "only letters, digits"),
        ({"artifacts": {"a b.txt": "x"}}, "only letters, digits"),
        ({"study": {"direction": "minimize", "attrs": {}}}, "is to maximize it"),
        (
            {
                "distributions": {
                    "lr": {"name": "FloatDistribution", "attributes": LOG_RANGE}
                }
            },
            "",
        ),
        (
            {
                "params": {"lr": 5.0},
                "distributions": {
                    "lr": {"name": "FloatDistribution", "attributes": LOG_RANGE}
                },
            },
            "param 'lr' is not a value of the distribution",
        ),
        (
            {
                "params": {"norm": "group"},
                "distributions": {
                    "norm": {
                        "name": "CategoricalDistribution",
                        "attributes": {"choices": ["none", "batch"]},
                    }
                },
            },
            "param 'norm' is not a value of the distribution",
        ),
    ],
)
def test_what_optuna_would_refuse_is_refused(
    tmp_path: Path,
    submission: SubmissionFactory,
    run_fields: dict[str, object],
    expected: str,
) -> None:
    problems = invalid(tmp_path, submission("alice"), **run_fields)
    if not expected:
        assert problems == []
    else:
        assert problems and all(expected in p for p in problems), problems


@pytest.mark.parametrize(
    "attributes",
    [
        {"low": "x", "high": [1], "log": "no", "step": {}},
        {"low": 0.1, "high": 0.001, "log": False, "step": None},
        {"low": 0.0, "high": 1.0, "log": True, "step": None},
        {"low": 0.1, "high": 1.0, "log": True, "step": 0.1},
        {"low": 0.1, "high": float("inf"), "log": False, "step": None},
        {"low": 0.1, "high": 1.0, "log": False, "step": 0},
    ],
)
def test_a_range_optuna_cannot_build_is_refused(
    tmp_path: Path, submission: SubmissionFactory, attributes: dict[str, object]
) -> None:
    dist = {"lr": {"name": "FloatDistribution", "attributes": attributes}}
    assert invalid(tmp_path, submission("alice"), distributions=dist)


def test_an_int_param_follows_its_step(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    attributes = {"low": 32, "high": 128, "log": False, "step": 32}
    dist = {"width": {"name": "IntDistribution", "attributes": attributes}}
    sub = submission("alice")
    assert invalid(tmp_path, sub, params={"width": 96}, distributions=dist) == []
    assert invalid(tmp_path, sub, params={"width": 100}, distributions=dist)
    assert invalid(tmp_path, sub, params={"width": 96.0}, distributions=dist)


def raw_problems(tmp_path: Path, sub: Submission, text: str) -> list[str]:
    path = tmp_path / sub.relpath()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return check(tmp_path, [sub.relpath()], sub.student, set())


def test_a_key_that_is_there_twice_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("alice")
    text = sub.dump().replace('"lesson": 1,', '"lesson": 1, "lesson": 1,', 1)
    problems = raw_problems(tmp_path, sub, text)
    assert len(problems) == 1 and "a key is there twice" in problems[0]


def test_a_lone_surrogate_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    sub = submission("alice")
    text = sub.dump().replace('"baseline"', '"\\udfff"', 1)
    problems = raw_problems(tmp_path, sub, text)
    assert len(problems) == 1 and "not valid JSON" in problems[0]


@pytest.mark.parametrize("depth", [300, 100_000])
def test_deep_nesting_is_a_problem_not_a_crash(
    tmp_path: Path, submission: SubmissionFactory, depth: int
) -> None:
    sub = submission("alice")
    nested = "[" * depth + "]" * depth
    text = sub.dump().replace('"dataset": "dtd"', f'"dataset": {nested}', 1)
    problems = raw_problems(tmp_path, sub, text)
    assert len(problems) == 1 and "nested too deep" in problems[0]


def test_a_key_outside_ascii_is_refused(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    problems = invalid(tmp_path, submission("alice"), attrs={"аccuracy": 1})
    assert len(problems) == 1 and "attr key" in problems[0]


def test_a_newline_in_a_key_stays_on_its_line(
    tmp_path: Path, submission: SubmissionFactory
) -> None:
    key = "x\n::warning::injected"
    problems = invalid(tmp_path, submission("alice"), params={key: [1]})
    assert problems and all("\n" not in p for p in problems)


def with_metrics(
    s: Submission,
    metrics: Mapping[str, object],
    objective: str | None = None,
    value: float | None = None,
    std: Mapping[str, object] | None = None,
) -> Submission:
    attrs = {**s.run.attrs, "metrics": metrics}
    if std is not None:
        attrs["metrics_std"] = std
    study_attrs = {**s.run.study.attrs}
    if objective is not None:
        study_attrs["objective"] = objective
    study = s.run.study.model_copy(update={"attrs": study_attrs})
    run = s.run.model_copy(
        update={
            "attrs": attrs,
            "study": study,
            "value": s.run.value if value is None else value,
        }
    )
    return Submission.model_validate(
        s.model_copy(update={"run": run}).model_dump(by_alias=True)
    )


METRICS = {
    "accuracy": 0.9,
    "macro_recall": 0.5,
    "recall": {"N": 1.0, "F": 0.0},
    "precision": {"N": 0.9, "F": 0.0},
    "f1": {"N": 0.95, "F": 0.0},
}


def test_a_run_on_macro_recall_names_its_objective_and_reads_every_metric(
    submission: SubmissionFactory,
) -> None:
    s = with_metrics(submission("alice"), METRICS, objective="macro_recall", value=0.5)
    assert s.objective() == "macro_recall"
    assert s.metric("accuracy") == 0.9
    assert s.metric("recall/F") == 0.0
    assert s.metric("recall/Q") is None
    assert "recall/F" in s.metric_names()


def test_a_run_without_metrics_is_on_accuracy(submission: SubmissionFactory) -> None:
    s = submission("alice")
    assert s.objective() == "accuracy"
    assert s.metric("accuracy") == s.run.value
    assert s.metric("macro_recall") is None


@pytest.mark.parametrize(
    "metrics, objective, value, problem",
    [
        ({**METRICS, "loss": 0.3}, None, 0.9, "unknown metrics"),
        ({**METRICS, "accuracy": 1.5}, None, 1.5, "between 0 and 1"),
        ({**METRICS, "recall": {"<b>": 0.5}}, None, 0.9, "class name"),
        ({**METRICS, "recall": [0.5]}, None, 0.9, "mapping of class"),
        (METRICS, "loss", 0.9, "'objective'"),
        (METRICS, "macro_recall", 0.9, "is not the objective macro_recall"),
    ],
)
def test_the_check_refuses_metrics_it_cannot_read(
    submission: SubmissionFactory,
    metrics: Mapping[str, object],
    objective: str | None,
    value: float,
    problem: str,
) -> None:
    with pytest.raises(ValidationError, match=problem):
        with_metrics(submission("alice"), metrics, objective=objective, value=value)


def test_a_spread_is_at_least_zero(submission: SubmissionFactory) -> None:
    std = {**METRICS, "accuracy": -0.1}
    with pytest.raises(ValidationError, match="at least 0"):
        with_metrics(submission("alice"), METRICS, value=0.9, std=std)


def with_confusion(s: Submission, confusion: object) -> Submission:
    run = s.run.model_copy(update={"attrs": {**s.run.attrs, "confusion": confusion}})
    return Submission.model_validate(
        s.model_copy(update={"run": run}).model_dump(by_alias=True)
    )


def test_a_run_carries_its_confusion(submission: SubmissionFactory) -> None:
    confusion = {"classes": ["N", "F"], "counts": [[9, 1], [3, 7]]}
    assert (
        with_confusion(submission("alice"), confusion).run.attrs["confusion"]
        == confusion
    )


# Class names as the mix of lesson 3 writes them: `domain/class`, up to 83 characters.
MIX_CLASSES = [
    "dtd/banded",
    "gtsrb/red and white triangle with person digging / construction / road work warning",
    "bloodmnist/immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
]


def test_a_run_of_321_classes_fits(submission: SubmissionFactory) -> None:
    classes = [*MIX_CLASSES, *(f"mix/class {i}" for i in range(321 - len(MIX_CLASSES)))]
    n = len(classes)
    counts = [[100 if i == j else 1 for j in range(n)] for i in range(n)]
    per_class = {c: 0.123456789 for c in classes}
    metrics = {**METRICS, "recall": per_class, "precision": per_class, "f1": per_class}
    s = with_metrics(submission("alice"), metrics, value=0.9, std=metrics)
    s = with_confusion(s, {"classes": classes, "counts": counts})
    assert s.metric(f"recall/{MIX_CLASSES[1]}") == pytest.approx(0.123456789)
    assert len(s.dump()) < 2_000_000


@pytest.mark.parametrize(
    "confusion, problem",
    [
        ([[9, 1], [3, 7]], "mapping of 'classes' and 'counts'"),
        ({"classes": ["N", "<b>"], "counts": [[1, 0], [0, 1]]}, "class names"),
        ({"classes": ["N", "F"], "counts": [[1, 0]]}, "2 x 2 whole numbers"),
        ({"classes": ["N", "F"], "counts": [[1, 0.5], [0, 1]]}, "2 x 2 whole numbers"),
        ({"classes": ["N", "F"], "counts": [[1, -1], [0, 1]]}, "2 x 2 whole numbers"),
    ],
)
def test_the_check_refuses_a_confusion_it_cannot_read(
    submission: SubmissionFactory, confusion: object, problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        with_confusion(submission("alice"), confusion)


def with_measures(
    s: Submission,
    measures: dict[str, float],
    objective: str,
    value: float,
    minimised: Sequence[str] = ("total_cost",),
    std: dict[str, float] | None = None,
    schema: str | None = None,
) -> Submission:
    """`s` as a run of a lesson 6 study: with `measures`, the study naming `minimised`
    as better lower and minimising its objective when it is one of them."""
    attrs = {**s.run.attrs, "metrics": METRICS, "measures": measures}
    for name, spread in (std or {}).items():
        attrs[f"{name}_std"] = spread
    direction = "minimize" if objective in minimised else "maximize"
    study = s.run.study.model_copy(
        update={
            "direction": direction,
            "attrs": {
                **s.run.study.attrs,
                "objective": objective,
                "minimised": list(minimised),
            },
        }
    )
    run = s.run.model_copy(
        update={
            "attrs": attrs,
            "study": study,
            "value": value,
            "experiment": "lesson6-study-alice-cost",
        }
    )
    dumped = s.model_copy(update={"run": run}).model_dump(by_alias=True)
    dumped["schema"] = schema or "mads-run/3"
    return Submission.model_validate(dumped)


def test_a_run_on_a_measure_minimises_it_and_reads_it_beside_the_metrics(
    submission: SubmissionFactory,
) -> None:
    s = with_measures(
        submission("alice"), {"total_cost": 812.0, "referred": 0.04}, "total_cost",
        812.0, std={"total_cost": 3.0, "referred": 0.0},
    )  # fmt: skip
    assert s.run.study.direction == "minimize"
    assert s.minimised() == ["total_cost"]
    assert s.metric("total_cost") == 812.0
    assert s.metric("accuracy") == 0.9
    # a measure's spread is its `<name>_std`, beside the metrics' `metrics_std`
    assert s.spread("total_cost") == 3.0
    assert s.metric_names()[-2:] == ["total_cost", "referred"]


def test_a_run_with_measures_is_schema_3_and_one_without_stays_2(
    submission: SubmissionFactory,
) -> None:
    plain = submission("alice")
    assert plain.schema_ == "mads-run/2"
    assert Submission.model_validate(plain.model_dump(by_alias=True)) == plain
    with pytest.raises(ValidationError, match="is schema 'mads-run/3'"):
        with_measures(
            plain, {"total_cost": 812.0}, "total_cost", 812.0, schema="mads-run/2"
        )
    as_three = plain.model_dump(by_alias=True) | {"schema": "mads-run/3"}
    assert Submission.model_validate(as_three).schema_ == "mads-run/3"


def test_a_handed_out_study_may_minimise_a_measure(
    submission: SubmissionFactory,
) -> None:
    s = with_measures(submission("alice"), {"total_cost": 812.0}, "total_cost", 812.0)
    run = s.run.model_copy(update={"experiment": "lesson6-notebook"})
    dumped = s.model_copy(update={"run": run}).model_dump(by_alias=True)
    assert Submission.model_validate(dumped).run.study.direction == "minimize"


@pytest.mark.parametrize(
    "measures, objective, value, minimised, problem",
    [
        ({"total_cost": 812.0}, "total_cost", 700.0, ["total_cost"], "is not the objective"),
        ({"referred": 0.1}, "total_cost", 812.0, ["total_cost"], "nor a measure this run"),
        ({"Total Cost": 1.0}, "accuracy", 0.9, [], "is no measure"),
        ({"accuracy": 0.9}, "accuracy", 0.9, [], "is no measure"),
        ({"total_cost": float("inf")}, "accuracy", 0.9, [], "finite"),
        ({"total_cost": 812.0}, "accuracy", 0.9, ["accuracy"], "is no measure"),
        ({"total_cost": 812.0}, "total cost", 812.0, ["total cost"], "'objective'"),
    ],
)  # fmt: skip
def test_the_check_refuses_measures_it_cannot_read(
    submission: SubmissionFactory,
    measures: dict[str, float],
    objective: str,
    value: float,
    minimised: list[str],
    problem: str,
) -> None:
    with pytest.raises(ValidationError, match=problem):
        with_measures(submission("alice"), measures, objective, value, minimised)


def test_the_direction_follows_the_minimised_measures(
    submission: SubmissionFactory,
) -> None:
    s = with_measures(submission("alice"), {"total_cost": 812.0}, "total_cost", 812.0)
    study = s.run.study.model_copy(update={"direction": "maximize"})
    dumped = s.model_copy(
        update={"run": s.run.model_copy(update={"study": study})}
    ).model_dump(by_alias=True)
    with pytest.raises(ValidationError, match="is to minimize it"):
        Submission.model_validate(dumped)

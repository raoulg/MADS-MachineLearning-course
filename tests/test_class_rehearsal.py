"""The plan, the edit of a student's study and the guards of `scripts/class_rehearsal.py`; nothing
here trains or downloads."""

import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import class_rehearsal as rehearsal  # ty: ignore[import-not-found]  (scripts/ is on sys.path, see conftest.py)
import pytest
import submit_runs  # ty: ignore[import-not-found]
from gitworld import FAKE_GH, gitconfig, make_world  # ty: ignore[import-not-found]
from run_submission import (  # ty: ignore[import-not-found]
    MAX_CHANGED_FILES,
    Submission,
    idea_id,
    idea_name,
)

from hpo.exercise import Questions
from hpo.record import Idea
from hpo.search import Choice, Float, Int

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / rehearsal.STUDY_FILE
ANSWERS = ROOT / rehearsal.ANSWERS_FILE


def test_the_plan_is_a_dag_whose_rounds_name_earlier_parents() -> None:
    plan = rehearsal.PLAN
    rehearsal.check_plan(plan)
    by_key = {p.key: p for p in plan}
    assert sorted(by_key) == ["a1", "b1", "b2", "c1", "c2", "d1", "h0"]
    assert sorted({p.student for p in plan if p.round > 0}) == ["a", "b", "c", "d"]
    edges = sorted((parent, p.key) for p in plan for parent in p.builds_on)
    assert edges == [
        ("a1", "b1"),
        ("b1", "c2"),
        ("b2", "c1"),
        ("c1", "c2"),
        ("c1", "d1"),
        ("h0", "a1"),
        ("h0", "b2"),
    ]
    for p in plan:
        assert all(by_key[parent].round < p.round for parent in p.builds_on)


def test_round_0_is_the_teacher_publishing_what_the_lesson_hands_out() -> None:
    [h0] = [p for p in rehearsal.PLAN if p.round == 0]
    assert h0.handed_out and h0.student == rehearsal.TEACHER and not h0.builds_on
    assert h0.hands_in == "lesson1-notebook*"
    assert {p.hands_in for p in rehearsal.PLAN if p.round > 0} == {"lesson1-study*"}
    assert [p.key for p in rehearsal.PLAN if p.round == 1] == ["a1", "b2"]
    assert all(p.builds_on == ("h0",) for p in rehearsal.PLAN if p.round == 1)


@pytest.mark.parametrize(
    ("key", "change", "says"),
    [
        ("b1", {"builds_on": ("c1",)}, "a parent is of an earlier round"),  # same round
        ("a1", {"builds_on": ("d1",)}, "a parent is of an earlier round"),  # later
        ("b1", {"builds_on": ("zz",)}, "not planned"),
        ("a1", {"builds_on": ()}, "builds on nothing"),
        ("h0", {"builds_on": ("a1",)}, "round 0 is the teacher's"),
        ("a1", {"round": 0}, "round 0 is the teacher's"),
    ],
)
def test_a_plan_that_names_no_earlier_study_is_refused(
    key: str, change: dict[str, tuple[str, ...] | int], says: str
) -> None:
    plan = tuple(
        dataclasses.replace(p, **change) if p.key == key else p for p in rehearsal.PLAN
    )
    with pytest.raises(rehearsal.Stop, match=says):
        rehearsal.check_plan(plan)


def test_a_child_searches_what_its_parents_changed_and_its_own() -> None:
    handed_out = rehearsal.handed_out_space(STUDY.read_text(encoding="utf-8"))
    c2 = rehearsal.space_of("c2", rehearsal.PLAN, handed_out)
    assert c2["n_hidden_layers"] == "Int(1, 3)"  # from a1, through b1
    assert c2["dropout"] == "Float(0.0, 0.7)"  # from c1
    assert c2["skip"] == "Choice(['add', 'highway'])"  # its own, over both parents
    assert c2["epochs"] == "HARNESS.epochs"  # as handed out
    for p in rehearsal.PLAN:
        assert rehearsal.space_of(p.key, rehearsal.PLAN, handed_out).keys() == (
            handed_out.keys()
        )


def load_study(exercises: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """`study.py` of the exercises folder `exercises`, loaded as the package it is."""
    # the placeholder login of notebooktester, so an idea never asks gh who you are
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    package = "rehearsal_exercises"
    spec = importlib.util.spec_from_file_location(
        package, exercises / "__init__.py", submodule_search_locations=[str(exercises)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, package, module)
    spec.loader.exec_module(module)
    for name in ("designs", "data", "harness", "study"):
        monkeypatch.delitem(sys.modules, f"{package}.{name}", raising=False)
    return importlib.import_module(f"{package}.study")


@pytest.mark.parametrize(
    "builds_on", [(), ("blissful-bee-18",), ("blissful-bee-18", "zany-heron-41")]
)
def test_the_edited_study_runs_on_the_answers_and_the_space_of_the_student(
    builds_on: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exercises = tmp_path / "exercises"
    shutil.copytree(
        STUDY.parent, exercises, ignore=shutil.ignore_patterns("__pycache__")
    )
    text = STUDY.read_text(encoding="utf-8")
    space = rehearsal.handed_out_space(text) | {
        "hidden_dim": "Int(256, 2048, log=True)",
        "dropout": "Float(0.0, 0.7)",
        "norm": "Choice(['none', 'layer'])",
        "skip": "'highway'",
    }
    answers = rehearsal.Answers(
        study="c-skip-or-highway",
        idea="skip or highway on a wide head",
        builds_on=builds_on,
        expects="both together beat either alone",
        space=space,
        minutes=1.5,
    )
    (exercises / "study.py").write_text(
        rehearsal.edit_study(text, answers), encoding="utf-8"
    )
    handed_out = ANSWERS.read_text(encoding="utf-8")
    (exercises / "study.toml").write_text(
        rehearsal.edit_answers(handed_out, answers), encoding="utf-8"
    )
    study = load_study(exercises, monkeypatch)
    questions = Questions.read(exercises / "study.toml", lesson=1)

    assert questions.study == "c-skip-or-highway"
    assert questions.idea.words == "skip or highway on a wide head"
    root = Idea.handed_out(1).name
    assert questions.idea.parents == (tuple(sorted(builds_on)) or (root,))
    assert questions.expects == "both together beat either alone"
    assert questions.minutes == 1.5
    assert questions.objective == "accuracy"  # a key the student left alone
    assert study.SPACE["hidden_dim"] == Int(256, 2048, log=True)
    assert study.SPACE["dropout"] == Float(0.0, 0.7)
    assert study.SPACE["norm"] == Choice(["none", "layer"])
    assert study.SPACE["skip"] == "highway"
    assert list(study.SPACE) == list(space)
    # the questions above the answers stay
    assert "# What do you expect to happen, and why?" in (
        exercises / "study.toml"
    ).read_text(encoding="utf-8")


def test_an_edit_of_a_study_file_without_a_question_is_refused() -> None:
    answers = rehearsal.Answers("a-x", "words of an idea", (), "expects", {}, 1)
    text = ANSWERS.read_text(encoding="utf-8").replace("minutes = ", "budget = ")
    with pytest.raises(rehearsal.Stop, match="minutes"):
        rehearsal.edit_answers(text, answers)
    without_space = STUDY.read_text(encoding="utf-8").replace("SPACE = ", "AXES = ")
    with pytest.raises(rehearsal.Stop, match="SPACE"):
        rehearsal.edit_study(without_space, answers)


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def git_env(config: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(config.parent),
        "GIT_CONFIG_GLOBAL": str(config),
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def test_the_guard_refuses_a_rewrite_outside_the_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    text = rehearsal.sandbox_gitconfig(sandbox, ["a", "b"])
    (sandbox / "gitconfig").write_text(text, encoding="utf-8")
    rehearsal.check_rewrite(git_env(sandbox / "gitconfig"), sandbox)

    with_system = git_env(sandbox / "gitconfig")
    del with_system["GIT_CONFIG_NOSYSTEM"]
    with pytest.raises(rehearsal.Stop, match="GIT_CONFIG_NOSYSTEM"):
        rehearsal.check_rewrite(with_system, sandbox)

    (tmp_path / "gitconfig").write_text(text, encoding="utf-8")
    with pytest.raises(rehearsal.Stop, match="not a file inside"):
        rehearsal.check_rewrite(git_env(tmp_path / "gitconfig"), sandbox)

    (sandbox / "gitconfig").write_text(
        gitconfig(sandbox), encoding="utf-8"
    )  # rewrites, allows https
    with pytest.raises(rehearsal.Stop, match="lets git use https"):
        rehearsal.check_rewrite(git_env(sandbox / "gitconfig"), sandbox)

    (sandbox / "gitconfig").write_text("[user]\n  name = x\n", encoding="utf-8")
    with pytest.raises(rehearsal.Stop, match="does not rewrite"):
        rehearsal.check_rewrite(git_env(sandbox / "gitconfig"), sandbox)


def test_a_remote_on_github_passes_only_where_git_cannot_fetch_it(
    tmp_path: Path,
) -> None:
    sandbox = tmp_path / "sandbox"
    repo = sandbox / "students/a/course"
    repo.mkdir(parents=True)
    config = sandbox / "gitconfig"
    config.write_text("[user]\n  name = x\n", encoding="utf-8")
    env = git_env(config)
    subprocess.run(["git", "init", "--quiet", str(repo)], env=env, check=True)
    subprocess.run(
        ["git", "-C", str(repo), "remote", "add", "origin", rehearsal.COURSE_REPO],
        env=env, check=True,
    )  # fmt: skip
    assert rehearsal.repositories(sandbox) == [repo]
    with pytest.raises(rehearsal.Stop, match="lets git use https"):
        rehearsal.check_remotes([repo], env)

    config.write_text(rehearsal.sandbox_gitconfig(sandbox, ["a"]), encoding="utf-8")
    rehearsal.check_remotes([repo], env)
    # a normal shell reads none of the sandbox's config, until the clone holds it
    with pytest.raises(rehearsal.Stop, match="lets git use https"):
        rehearsal.check_remotes([repo], rehearsal.plain_env(env))
    rehearsal.pin(repo, config, env)
    rehearsal.check_remotes([repo], rehearsal.plain_env(env))


def test_a_pinned_fork_clone_reaches_the_sandbox_in_a_plain_shell(
    tmp_path: Path,
) -> None:
    sandbox = tmp_path / "sandbox"
    repo = sandbox / "students/a/mads-runs"
    repo.mkdir(parents=True)
    config = sandbox / "gitconfig"
    config.write_text(rehearsal.sandbox_gitconfig(sandbox, ["a"]), encoding="utf-8")
    env = git_env(config)
    subprocess.run(["git", "init", "--quiet", str(repo)], env=env, check=True)
    url = "https://github.com/a/mads-ml-runs-2026-11.git"
    subprocess.run(
        ["git", "-C", str(repo), "remote", "add", "origin", url], env=env, check=True
    )
    rehearsal.pin(repo, config, env)
    plain = rehearsal.plain_env(env)
    got = rehearsal.git_out(["ls-remote", "--get-url", "origin"], repo, plain)
    assert got == f"file://{sandbox}/gh-root/a/mads-ml-runs-2026-11.git"


def test_the_sandbox_env_finds_the_fake_gh_before_a_real_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = executable(tmp_path / "elsewhere/gh", "#!/bin/sh\necho real\n")
    monkeypatch.setenv("PATH", f"{real.parent}:/usr/bin:/bin")
    r = rehearsal.Rehearsal(tmp_path / "sandbox", tmp_path / "studies.db", 1)
    executable(r.fake, FAKE_GH)
    rehearsal.check_gh(r.env("a")["PATH"], r.fake)


def with_idea_on(sub: Submission, parent: str) -> Submission:
    """`sub` with a study idea of its student that builds on `parent`."""
    words = "an idea on something unpublished"
    id_ = idea_id(sub.student, words, [parent])
    attrs = {
        **sub.run.study.attrs,
        "idea": words, "idea_author": sub.student, "idea_parents": parent,
        "idea_id": id_, "idea_name": idea_name(id_),
    }  # fmt: skip
    study = sub.run.study.model_copy(update={"attrs": attrs})
    return sub.model_copy(update={"run": sub.run.model_copy(update={"study": study})})


@pytest.fixture
def rehearsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> rehearsal.Rehearsal:
    """A rehearsal over a git world whose class repository is the rehearsal's, its
    validator and workflow those of this checkout's commit."""
    world = make_world(tmp_path, monkeypatch, upstream=rehearsal.CLASS_REPO)
    r = rehearsal.Rehearsal(tmp_path, tmp_path / "studies.db", 1)
    r.world = world
    r.head = rehearsal.git_out(["rev-parse", "HEAD"], ROOT, dict(os.environ))
    return r


def pull_requests(r: rehearsal.Rehearsal) -> list[dict]:
    return json.loads((r.sandbox / "gh-prs.json").read_text(encoding="utf-8"))


def test_the_check_merges_a_valid_pull_request_and_stops_an_invalid_one(
    rehearsed: rehearsal.Rehearsal, submission: Callable[..., Submission]
) -> None:
    world = rehearsed.world
    good = submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [good])
    [pr] = pull_requests(rehearsed)
    rehearsed.check_and_merge(pr["url"], "good")
    assert world.on_upstream() == [good.relpath()]
    assert pull_requests(rehearsed)[0]["state"] == "merged"

    bad = with_idea_on(submission("alice"), "missing-idea-01")
    submit_runs.submit(world.clone, 1, "alice", [good, bad])
    url = pull_requests(rehearsed)[-1]["url"]
    with pytest.raises(rehearsal.Stop, match="missing-idea-01, which is not in the"):
        rehearsed.check_and_merge(url, "bad")
    assert world.on_upstream() == [good.relpath()]
    assert pull_requests(rehearsed)[-1]["state"] == "open"


@pytest.mark.parametrize(
    "change", [{"base": "develop"}, {"repo": "someone/mads-ml-runs-2026-11"}]
)
def test_a_pull_request_off_main_of_the_class_repository_is_refused(
    rehearsed: rehearsal.Rehearsal,
    submission: Callable[..., Submission],
    change: dict[str, str],
) -> None:
    submit_runs.submit(rehearsed.world.clone, 1, "alice", [submission("alice")])
    [pr] = pull_requests(rehearsed)
    (rehearsed.sandbox / "gh-prs.json").write_text(
        json.dumps([{**pr, **change}]), encoding="utf-8"
    )
    with pytest.raises(rehearsal.Stop, match="not raoulg/mads-ml-runs-2026-11:main"):
        rehearsed.check_and_merge(pr["url"], "x")
    assert rehearsed.world.on_upstream() == []


def outcome(key: str, idea: str, parents: tuple[str, ...]) -> rehearsal.Outcome:
    planned = next(p for p in rehearsal.PLAN if p.key == key)
    return rehearsal.Outcome(planned, parents, idea)


def test_the_closing_check_stops_when_the_parents_differ_from_the_plan() -> None:
    outcomes = {
        "h0": outcome("h0", "root-idea-01", ()),
        "a1": outcome("a1", "first-idea-02", ("root-idea-01",)),
    }
    held = [
        ("root-idea-01", "course", "lesson 1 as handed out", []),
        ("first-idea-02", "a", "words", ["root-idea-01"]),
    ]
    rehearsal.check_ideas(outcomes, held)
    with pytest.raises(rehearsal.Stop, match="differ from the plan"):
        rehearsal.check_ideas(outcomes, [held[0], (*held[1][:3], [])])
    with pytest.raises(rehearsal.Stop, match="differ from the plan"):
        rehearsal.check_ideas(outcomes, held[:1])


def test_a_submitted_path_of_this_machine_is_found() -> None:
    texts = {
        "lesson1/a/x.json": '{"remote": "https://github.com/raoulg/x.git"}',
        "lesson1/a/y.json": f'{{"remote": "{Path.home()}/code/course"}}',
        "lesson1/a/z.json": '{"remote": "/Users/someone/course"}',
    }
    assert rehearsal.local_paths(texts) == ["lesson1/a/y.json", "lesson1/a/z.json"]


def test_a_study_planned_over_the_check_s_file_limit_is_warned_about() -> None:
    seconds, repeats = 3.25, 3
    short = rehearsal.run_files(1, seconds, repeats)
    long = rehearsal.run_files(300, seconds, repeats)
    assert short < MAX_CHANGED_FILES < long
    assert rehearsal.file_warnings(rehearsal.PLAN, short, 128) == {}
    warned = rehearsal.file_warnings(rehearsal.PLAN, long, 128)
    assert sorted(warned) == ["a1", "b1", "b2", "c1", "c2", "d1"]
    assert str(MAX_CHANGED_FILES) in warned["a1"]
    assert list(
        rehearsal.file_warnings(rehearsal.PLAN, short, MAX_CHANGED_FILES + 1)
    ) == ["h0"]


def test_a_step_output_is_read_as_github_writes_it(tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.write_text(
        "problems<<EOF_1\nline one\nline=two\nEOF_1\nstatus=1\n", encoding="utf-8"
    )
    assert rehearsal.outputs_of(output) == {
        "problems": "line one\nline=two",
        "status": "1",
    }

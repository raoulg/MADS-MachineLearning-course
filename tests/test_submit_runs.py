"""The git part of submit_runs, against the git world of `gitworld.py`."""

import json
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import optuna
import pytest
import submit_runs  # ty: ignore[import-not-found]
from gitworld import World, gitconfig, run  # ty: ignore[import-not-found]  (conftest puts scripts/ on sys.path)
from optuna.artifacts import FileSystemArtifactStore, upload_artifact
from run_submission import Submission  # ty: ignore[import-not-found]

MakeSubmission = Callable[..., Submission]


def test_submit_cycle(
    world: World, submission: MakeSubmission, capsys: pytest.CaptureFixture[str]
) -> None:
    first = [submission("alice"), submission("alice")]

    submit_runs.submit(world.clone, 1, "alice", first)
    [create] = world.creates()
    assert create[create.index("--repo") + 1] == "class/runs"
    assert create[create.index("--base") + 1] == "main"
    assert create[create.index("--head") + 1] == "alice:lesson1"
    assert create[create.index("--title") + 1] == "lesson 1: alice"
    assert world.files_in_pr() == sorted(s.relpath() for s in first)
    assert (
        "pull request: https://github.com/class/runs/pull/1" in capsys.readouterr().out
    )

    tip = world.fork_tip()
    submit_runs.submit(world.clone, 1, "alice", first)
    assert world.fork_tip() == tip
    assert len(world.creates()) == 1

    second = [*first, submission("alice")]
    submit_runs.submit(world.clone, 1, "alice", second)
    changed = run(
        "git", "--git-dir", str(world.fork), "diff", "--name-only", tip, "lesson1"
    ).split()
    assert changed == [second[-1].relpath()]
    assert len(world.creates()) == 1

    world.squash_merge()
    submit_runs.submit(world.clone, 1, "alice", second)
    assert "nothing new" in capsys.readouterr().out
    assert len(world.creates()) == 1

    third = [*second, submission("alice")]
    submit_runs.submit(world.clone, 1, "alice", third)
    assert world.files_in_pr() == [third[-1].relpath()]
    assert len(world.creates()) == 2


def test_a_pull_request_over_the_check_s_limit_stops_before_it_writes(
    world: World, submission: MakeSubmission, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(submit_runs, "MAX_CHANGED_FILES", 2)
    two = [submission("alice"), submission("alice")]
    submit_runs.submit(world.clone, 1, "alice", two)
    tip = world.fork_tip()

    # the two that wait for merging and one more make three files in the pull request
    with pytest.raises(SystemExit, match="3 runs would go into one pull request"):
        submit_runs.submit(world.clone, 1, "alice", [*two, submission("alice")])
    assert world.fork_tip() == tip
    assert world.files_in_pr() == sorted(s.relpath() for s in two)


def test_already_on_upstream_is_not_written_again(
    world: World, submission: MakeSubmission
) -> None:
    mine = submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [mine])
    # the same run reaches main another way, submitted at another moment
    elsewhere = submission("alice")
    earlier = datetime(2026, 10, 1, tzinfo=UTC)
    world.teacher_push(elsewhere.model_copy(update={"submitted_at": earlier}))
    tip = world.fork_tip()

    submit_runs.submit(world.clone, 1, "alice", [mine, elsewhere])
    assert world.fork_tip() == tip
    assert world.files_in_pr() == [mine.relpath()]


def test_a_run_the_class_rewrote_after_the_squash_takes_the_class_version(
    world: World, submission: MakeSubmission
) -> None:
    submitted = submission("alice")
    attrs = {**submitted.run.attrs, "note": "dropped by the class later"}
    submitted = submitted.model_copy(
        update={"run": submitted.run.model_copy(update={"attrs": attrs})}
    )
    submit_runs.submit(world.clone, 1, "alice", [submitted])
    world.squash_merge()
    # the class repository rewrites the merged file; the branch still holds the old one
    rewritten = make_rewritten(submitted)
    world.teacher_push(rewritten)

    later = submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [rewritten, later])
    assert world.files_in_pr() == [later.relpath()]
    branch_file = world.clone / rewritten.relpath()
    assert branch_file.read_text(encoding="utf-8") == rewritten.dump()


def make_rewritten(sub: Submission) -> Submission:
    """`sub` as the class repository rewrites it: the attr `note` left out."""
    attrs = {k: v for k, v in sub.run.attrs.items() if k != "note"}
    return sub.model_copy(update={"run": sub.run.model_copy(update={"attrs": attrs})})


def test_two_lessons_get_two_pull_requests(
    world: World, submission: MakeSubmission
) -> None:
    submit_runs.submit(world.clone, 1, "alice", [submission("alice", lesson=1)])
    submit_runs.submit(world.clone, 2, "alice", [submission("alice", lesson=2)])
    heads = [c[c.index("--head") + 1] for c in world.creates()]
    assert heads == ["alice:lesson1", "alice:lesson2"]
    assert len(world.files_in_pr("lesson2")) == 1


def test_a_pull_request_from_someone_elses_branch_is_not_ours(
    world: World, submission: MakeSubmission
) -> None:
    world.state.write_text(
        json.dumps(
            [
                {
                    "url": "https://github.com/class/runs/pull/7",
                    "repo": "class/runs",
                    "base": "main",
                    "head_owner": "class",
                    "head_branch": "lesson1",
                    "author": "alice",
                    "state": "open",
                }
            ]
        ),
        encoding="utf-8",
    )
    submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    assert len(world.creates()) == 1


def test_a_second_clone_and_a_lagging_branch(
    world: World, submission: MakeSubmission, capsys: pytest.CaptureFixture[str]
) -> None:
    x, y, z = submission("alice"), submission("alice"), submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [x])

    again = world.clone_fork(world.tmp / "re-clone")  # the student clones the fork anew
    submit_runs.submit(again, 1, "alice", [x, y])
    assert len(world.creates()) == 1
    assert (
        "pull request: https://github.com/class/runs/pull/1" in capsys.readouterr().out
    )

    # the first clone's lesson1 lacks y; the fork's commits are merged in, not lost
    submit_runs.submit(world.clone, 1, "alice", [x, y, z])
    assert world.files_in_pr() == sorted(s.relpath() for s in (x, y, z))
    assert len(world.creates()) == 1


def test_fork_branch_deleted_after_the_merge(
    world: World, submission: MakeSubmission
) -> None:
    x, y = submission("alice"), submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [x])
    world.squash_merge()
    run("git", "--git-dir", str(world.fork), "branch", "-D", "lesson1")

    submit_runs.submit(world.clone, 1, "alice", [x, y])
    assert world.files_in_pr() == [y.relpath()]
    assert len(world.creates()) == 2


def test_a_run_deleted_locally_leaves_the_pull_request(
    world: World, submission: MakeSubmission, capsys: pytest.CaptureFixture[str]
) -> None:
    x, y = submission("alice"), submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [x, y])
    submit_runs.submit(world.clone, 1, "alice", [x], prune=True)
    assert world.files_in_pr() == [x.relpath()]
    out = capsys.readouterr().out
    assert "removed 1 run(s)" in out and y.relpath() in out

    world.squash_merge()
    z = submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [z], prune=True)  # x is on main
    assert world.files_in_pr() == [z.relpath()]
    assert world.on_upstream() == [x.relpath()]


def test_without_prune_nothing_is_removed(
    world: World, submission: MakeSubmission
) -> None:
    x, y = submission("alice"), submission("alice")
    submit_runs.submit(world.clone, 1, "alice", [x, y])
    submit_runs.submit(world.clone, 1, "alice", [x])
    assert world.files_in_pr() == sorted([x.relpath(), y.relpath()])


def test_commit_without_a_git_identity(
    world: World,
    submission: MakeSubmission,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bare = tmp_path / "gitconfig-no-user"
    bare.write_text(gitconfig(tmp_path, user=False), encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(bare))
    submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    author = run("git", "--git-dir", str(world.fork), "log", "-1", "--format=%an <%ae>",
                 "lesson1")  # fmt: skip
    assert author == "alice <alice@users.noreply.github.com>"


def test_untracked_files_outside_lessons_do_not_block(
    world: World, submission: MakeSubmission
) -> None:
    (world.clone / "notes.txt").write_text("mine\n", encoding="utf-8")
    submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    assert len(world.creates()) == 1

    stray = world.clone / "lesson1/alice" / ("e" * 32 + ".json")
    stray.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    assert "uncommitted changes" in str(e.value)


def test_no_pr_pushes_and_stops(
    world: World, submission: MakeSubmission, capsys: pytest.CaptureFixture[str]
) -> None:
    submit_runs.submit(world.clone, 1, "alice", [submission("alice")], open_pr=False)
    assert world.fork_tip()
    assert world.gh_calls() == []
    assert (
        "https://github.com/class/runs/compare/main...alice:lesson1"
        in capsys.readouterr().out
    )


def test_without_gh_it_pushes_and_gives_the_compare_url(
    world: World,
    submission: MakeSubmission,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(submit_runs, "gh_available", lambda: False)
    submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    assert world.fork_tip()
    assert world.gh_calls() == []
    out = capsys.readouterr().out
    assert "`gh` is not installed" in out
    assert "https://github.com/class/runs/compare/main...alice:lesson1" in out


def test_clone_without_upstream(world: World, submission: MakeSubmission) -> None:
    run("git", "remote", "remove", "upstream", cwd=world.clone)
    with pytest.raises(SystemExit) as e:
        submit_runs.submit(world.clone, 1, "alice", [submission("alice")])
    assert "remote add upstream" in str(e.value)
    assert "fetch upstream" in str(e.value)


def test_logins_that_disagree_stop(world: World) -> None:
    with pytest.raises(SystemExit) as e:
        submit_runs.resolve_login("bob", world.clone)
    assert "--student says bob" in str(e.value)
    assert "gh api user says alice" in str(e.value)


def test_login_takes_gh_spelling(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_GH_LOGIN", "Alice")
    assert submit_runs.resolve_login("alice", world.clone) == "Alice"
    assert submit_runs.resolve_login(None, world.clone) == "Alice"


def test_github_slug() -> None:
    assert submit_runs.github_slug("git@github.com:alice/mads-runs.git") == (
        "alice/mads-runs"
    )
    assert submit_runs.github_slug("https://tok@github.com/alice/mads-runs") == (
        "alice/mads-runs"
    )
    assert submit_runs.github_slug("/tmp/fork.git") is None


def test_list_shows_the_outcome_of_a_run_over_repeats(tmp_path: Path) -> None:
    store, _ = local_store(
        tmp_path,
        [("lesson1-notebook-runs", "base", {"n_repeats": 5, "accuracy_std": 0.0123})],
    )
    [found] = submit_runs.select_runs(store, 1, None, None)
    assert submit_runs.summarize(found) == "accuracy=0.5 ± 0.012 (n=5)"


def local_store(
    tmp_path: Path,
    trials: Sequence[
        tuple[str, str, dict[str, object]]
        | tuple[str, str, dict[str, object], dict[str, str]]
    ],
) -> tuple[submit_runs.Store, dict[str, str]]:
    """A student's Optuna store with `trials`, (study, name, attrs) each, complete, with
    the value 0.5 and a design script; the store and the run id by name."""
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    path = tmp_path / "studies.db"
    artifacts = FileSystemArtifactStore(str(tmp_path / "artifacts"))
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    storage = f"sqlite:///{path}"
    ids = {}
    for study_name, name, attrs, *extra in trials:
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="maximize",
            load_if_exists=True,
        )
        trial = study.ask()
        ids[name] = str(attrs.get("run_id") or uuid.uuid4().hex)
        for key, value in {
            "run_id": ids[name],
            "name": name,
            "role": "final",
            **attrs,
        }.items():
            trial.set_user_attr(key, value)
        files = {"design.py": "model = 1\n", **(extra[0] if extra else {})}
        for filename, text in files.items():
            folder = tmp_path / "upload" / uuid.uuid4().hex
            folder.mkdir(parents=True)
            (folder / filename).write_text(text, encoding="utf-8")
            upload_artifact(
                artifact_store=artifacts,
                file_path=str(folder / filename),
                study_or_trial=trial,
            )
        study.tell(trial, 0.5)
    return submit_runs.Store(path), ids


def submit_main(
    monkeypatch: pytest.MonkeyPatch, world: World, store: submit_runs.Store, *extra: str
) -> list[str]:
    """`submit_runs.py --lesson 1` without pushing; the files it wrote on lesson1."""
    argv = ["submit_runs.py", "--lesson", "1", "--student", "alice", "--no-push"]
    argv += ["--runs-repo", str(world.clone), "--store", str(store.path), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    submit_runs.main()
    return run("git", "ls-files", "lesson1", cwd=world.clone).split()


def test_runs_imported_from_the_class_are_not_submitted(
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store, ids = local_store(
        tmp_path,
        [
            ("lesson1-notebook", "mine", {}),
            (
                "lesson1-notebook",
                "bob:baseline",
                {"submission_ref": f"lesson1/bob/{'a' * 32}"},
            ),
            ("lesson1-notebook", "carol:baseline", {"source_run_id": "b" * 32}),
        ],
    )
    written = submit_main(monkeypatch, world, store)

    out = capsys.readouterr().out
    assert "not submitted: 2 run(s) imported from the class repository" in out
    assert written == [f"lesson1/alice/{ids['mine']}.json"]
    data = json.loads((world.clone / written[0]).read_text(encoding="utf-8"))
    assert data["run"]["artifacts"] == {"design.py": "model = 1\n"}
    assert data["schema"] == "mads-run/2"
    assert data["run"]["experiment"] == "lesson1-notebook"
    assert data["run"]["status"] == "COMPLETE"
    assert data["run"]["value"] == 0.5


def test_a_trial_without_a_run_id_is_left_out_with_a_line(
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store, ids = local_store(tmp_path, [("lesson1-notebook", "mine", {})])
    study = optuna.load_study(
        study_name="lesson1-notebook", storage=f"sqlite:///{store.path}"
    )
    plain = study.ask()
    study.tell(plain, 0.4)
    written = submit_main(monkeypatch, world, store)
    assert written == [f"lesson1/alice/{ids['mine']}.json"]
    assert "1 trial(s) without a run_id" in capsys.readouterr().out


def test_a_pruned_trial_is_submitted_with_the_epochs_it_ran(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = local_store(tmp_path, [])
    study = optuna.create_study(
        study_name="lesson1-study-sam-x",
        storage=f"sqlite:///{store.path}",
        direction="maximize",
    )
    trial = study.ask(
        {"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)}
    )
    trial.set_user_attr("run_id", "c" * 32)
    trial.report(0.3, 0)
    trial.report(0.4, 1)
    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    [path] = submit_main(monkeypatch, world, store)
    data = json.loads((world.clone / path).read_text(encoding="utf-8"))["run"]
    assert data["status"] == "PRUNED"
    assert data["value"] == 0.4  # a pruned trial's value is its last reported one
    assert data["intermediate"] == [
        {"step": 0, "value": 0.3},
        {"step": 1, "value": 0.4},
    ]
    assert data["distributions"]["lr"]["name"] == "FloatDistribution"
    assert list(data["params"]) == ["lr"]


def test_an_artifact_over_the_limit_is_left_out_with_a_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, ids = local_store(
        tmp_path, [("lesson1-notebook", "big", {}, {"notes.txt": "x" * 256_001})]
    )
    [found] = submit_runs.select_runs(store, 1, None, None)
    assert submit_runs.read_artifacts(store, found) == {"design.py": "model = 1\n"}
    out = capsys.readouterr().out
    assert (
        f"left out of {ids['big'][:8]}: the artifact notes.txt is 256001 bytes" in out
    )


def test_by_default_only_the_notebook_and_the_study_studies(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, ids = local_store(
        tmp_path,
        [
            ("lesson1-notebook", "handed-out", {}),
            ("lesson1-notebook-runs", "baseline", {}),
            ("lesson1-study-sam-depth", "mine", {}),
            ("lesson1-study-sam-depth-runs", "winner", {}),
            ("lesson1-search", "notebook-04", {}),
            ("lesson2-notebook", "other-lesson", {}),
        ],
    )
    path = {name: f"lesson1/alice/{rid}.json" for name, rid in ids.items()}
    written = submit_main(monkeypatch, world, store)
    assert written == sorted(
        path[n] for n in ("handed-out", "baseline", "mine", "winner")
    )

    written = submit_main(monkeypatch, world, store, "--experiment", "lesson1-search")
    assert path["notebook-04"] in written
    assert path["other-lesson"] not in written


def test_git_paths_takes_more_paths_than_a_windows_command_line(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    paths = [f"lesson4/student/run-{i:05d}-{'x' * 40}.json" for i in range(700)]
    (tmp_path / "lesson4" / "student").mkdir(parents=True)
    for path in paths:
        (tmp_path / path).write_text("{}", encoding="utf-8")
    assert sum(len(p) + 1 for p in paths) > 32_767  # the Windows limit on one command
    submit_runs.git_paths(tmp_path, "add", paths=paths)
    staged = submit_runs.git(tmp_path, "diff", "--cached", "--name-only").stdout.split()
    assert sorted(staged) == sorted(paths)

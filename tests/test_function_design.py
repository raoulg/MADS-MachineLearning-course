"""A design written as a function, and the answers a study reads from its study file."""

from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from hpo.exercise import Data, FunctionDesign, Questions, StudyFile
from hpo.record import Idea
from hpo.search import Space

ROOT = Path(__file__).resolve().parents[1]


class Config(BaseModel):
    width: int = 4
    hidden: bool = False
    norm: bool = False


def head(config: Config, dim: int, n_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, config.width),
        nn.ReLU() if config.hidden else nn.Identity(),
        nn.Linear(config.width, n_classes),
    )


def data(**dims: int) -> Data:
    """Data of three classes with the sizes `dims`, and nothing to train on."""
    nothing: Any = DataLoader(TensorDataset(torch.zeros(2, 5), torch.zeros(2)))
    return Data(nothing, nothing, ["a", "b", "c"], torch.zeros(2, 5), dims)


def test_the_options_are_the_bool_fields_of_the_config() -> None:
    design = FunctionDesign(head)
    assert design.choices() == ["width", "hidden", "norm"]
    assert design.options() == ["hidden", "norm"]
    assert len(list(design.combinations())) == 4


def test_a_space_without_an_option_of_the_design_is_refused() -> None:
    design = FunctionDesign(head)
    space = Space({"width": 4, "hidden": False, "lr": 1e-3})
    with pytest.raises(ValueError, match="no axis 'norm'"):
        space.check(design.options(), design.choices(), ["lr"])


def test_a_model_takes_its_choices_from_the_config_and_its_sizes_from_the_data() -> (
    None
):
    model = FunctionDesign(head).model({"width": 6, "lr": 1e-3}, data(dim=5, other=9))
    sizes = [
        (m.in_features, m.out_features)
        for m in model.modules()
        if isinstance(m, nn.Linear)
    ]
    assert sizes == [(5, 6), (6, 3)]


def test_a_size_the_data_does_not_give_is_named() -> None:
    with pytest.raises(ValueError, match=r"head asks for \['dim'\]"):
        FunctionDesign(head).model({}, data(other=9))


def test_a_builder_without_a_pydantic_config_is_refused() -> None:
    def loose(config: dict, dim: int) -> nn.Module:
        return nn.Linear(dim, 2)

    with pytest.raises(TypeError, match="first parameter of loose is its config"):
        FunctionDesign(loose)


ANSWERED = """
study = "sam-depth"
idea = "does depth still help"
builds_on = ""
expects = "up, because a deeper head bends more"
objective = "macro_f1"
minutes = 5
"""


def test_a_study_file_gives_the_questions_of_a_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NOTEBOOKTESTER_RUNNING", raising=False)
    path = tmp_path / "study.toml"
    path.write_text(ANSWERED, encoding="utf-8")
    questions = Questions.read(path, lesson=4)
    assert (questions.study, questions.objective, questions.minutes) == (
        "sam-depth",
        "macro_f1",
        5,
    )
    assert questions.idea.words == "does depth still help"
    # an idea that names no parent builds on the lesson as handed out
    assert questions.idea.parents == (Idea.handed_out(4).name,)


def test_a_study_file_with_an_empty_question_does_not_start_a_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "study.toml"
    path.write_text(ANSWERED.replace('"sam-depth"', '""'), encoding="utf-8")
    monkeypatch.delenv("NOTEBOOKTESTER_RUNNING", raising=False)
    with pytest.raises(SystemExit, match="no answer yet for study"):
        Questions.read(path, lesson=4)
    # under notebooktester the placeholder stands in, so a notebook can run the study
    monkeypatch.setenv("NOTEBOOKTESTER_RUNNING", "1")
    assert Questions.read(path, lesson=4).study == "name-your-study"


def test_a_study_file_with_a_key_it_does_not_know_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "study.toml"
    path.write_text(ANSWERED + "minuts = 3\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="minuts"):
        Questions.read(path, lesson=4)


@pytest.mark.parametrize(
    "lesson",
    [
        "1_representation_and_head",
        "2_kernels_state_and_gates",
        "3_scaling_and_search",
        "4_language",
        "6_uncertainty",
    ],
)
def test_the_handed_out_study_file_is_read_and_still_asks_its_questions(
    lesson: str,
) -> None:
    said = StudyFile.read(ROOT / "notebooks" / lesson / "exercises" / "study.toml")
    assert said.unanswered() == ["study", "idea", "expects"]
    assert said.minutes > 0

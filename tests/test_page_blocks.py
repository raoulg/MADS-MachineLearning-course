"""The blocks of hpo.page and what they read: each takes a frame of runs and gives a
figure with the title it was handed."""

import math
from functools import partial

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from hpo.page import blocks
from hpo.page.look import HUES, NOBODY, SYMBOLS, lesson_colour, looks, wash
from hpo.page.read import (
    LEAST,
    best_cell,
    cells,
    levels,
    moved,
    pareto,
)


def runs_of_two_searches() -> pd.DataFrame:
    """Two searches: one varied the gate and the depth, the other only the depth."""
    return pd.DataFrame({
        "experiment": ["a"] * 8 + ["b"] * 4,
        "student": ["ann"] * 8 + ["ben"] * 4,
        "score": [0.60, 0.61, 0.62, 0.70, 0.71, 0.72, 0.80, 0.81, 0.5, 0.5, 0.6, 0.6],
        "flops": [1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7e6, 8e6, 1e5, 2e5, 3e5, 4e5],
        "p_gate": pd.Series([False] * 3 + [True] * 3 + [False, True] + [False] * 4, dtype=object),
        "p_depth": [1, 1, 2, 2, 1, 2, 2, 1, 1, 1, 2, 2],
    })  # fmt: skip


# ---- what the blocks read ---------------------------------------------------------------


def test_the_front_keeps_the_cheapest_way_to_each_score() -> None:
    points = pd.DataFrame({"cost": [1, 2, 3, 4, 5], "score": [0.5, 0.4, 0.7, 0.6, 0.8]})
    assert list(pareto(points, "cost").score) == [0.5, 0.7, 0.8]


def test_an_axis_falls_in_levels_by_what_it_holds() -> None:
    named, order = levels(pd.Series([True, False, None], dtype=object))
    assert order == ["off", "on"] and named.isna().iloc[2]
    _, order = levels(pd.Series([3, 5, 9, 3]))
    assert order == ["3", "5", "9"]
    # many values over a wide span fall at their nearest power of two
    _, order = levels(pd.Series([8, 9, 15, 17, 31, 33, 60, 70, 120]))
    assert order == ["8", "16", "32", "64", "128"]
    # many values over a narrow span fall in ranges
    _, order = levels(pd.Series(np.linspace(0.1, 0.5, 20)))
    assert len(order) == 5


def test_a_grid_holds_every_cell_and_counts_runs_and_people() -> None:
    runs = runs_of_two_searches()
    runs = runs.assign(gate=levels(runs.p_gate)[0], depth=levels(runs.p_depth)[0])
    table = cells(
        runs, "gate", "depth", {"gate": ["off", "on", "never"], "depth": ["1", "2"]}
    )
    assert len(table) == 6
    at = table.set_index(["row", "col"])
    assert at.loc[("off", "1"), "n"] == 4 and at.loc[("off", "1"), "people"] == 2
    assert at.loc[("never", "2"), "n"] == 0 and math.isnan(
        at.loc[("never", "2"), "median"]
    )
    assert best_cell(table) == ("off", "2")  # the "on" cells hold two runs each
    assert best_cell(table, least=99) is None


def test_a_choice_moved_is_read_per_search_from_off_and_a_number_from_low_to_high() -> (
    None
):
    found = moved(runs_of_two_searches(), "gate")
    # search b held the gate off: it has no row
    [row] = found.to_dict("records")
    assert (row["search"], row["start"], row["to"]) == ("a", "off", "on")
    assert row["moved"] == pytest.approx(0.715 - 0.615)
    assert row["enough"]
    depth = moved(runs_of_two_searches(), "depth").set_index("search")
    assert (depth.loc["b", "start"], depth.loc["b", "to"]) == ("1", "2")
    assert depth.loc["b", "moved"] == pytest.approx(0.1)


def test_a_student_keeps_a_look_whoever_else_ran() -> None:
    course = ["ann", "ben", "cas", "dee", "eve", "fay", "gus"]
    every = looks(course)
    assert every["ann"].colour == HUES[0] and every["ann"].symbol == SYMBOLS[0]
    # the seventh login comes round to the first hue with another marker
    assert every["gus"].colour == HUES[0] and every["gus"].symbol != SYMBOLS[0]
    assert len(set(every.values())) == len(course)
    assert NOBODY not in every.values()


# ---- the blocks ---------------------------------------------------------------------------


def test_the_front_draws_one_trace_per_student_the_line_and_their_strips() -> None:
    runs = runs_of_two_searches()
    people = looks(["ann", "ben"])
    fig = blocks.front(
        runs, title="where", cost="flops", cost_label="FLOPs", looks=people,
        names={"ann": "Ann"}, baseline=(0.65, 0.01), strips=runs,
    )  # fmt: skip
    assert fig.layout.title.text == "where"
    dots = [t for t in fig.data if t.meta in people and t.yaxis != "y2"]
    assert {t.meta for t in dots} == {"ann", "ben"}
    assert {t.name for t in dots} == {"Ann", "ben"}
    line = [t for t in fig.data if t.line.shape == "hv"]
    assert len(line) == 1 and len(line[0].x) == len(pareto(runs, "flops"))
    strips = [t for t in fig.data if t.yaxis == "y2"]
    assert len(strips) == 2 and list(fig.layout.yaxis2.ticktext) == ["Ann", "ben"]
    assert any(s.type == "rect" for s in fig.layout.shapes)  # the baseline band


def test_a_baseline_under_the_scores_is_a_line_of_text() -> None:
    fig = blocks.front(
        runs_of_two_searches(), title="t", cost="flops", cost_label="FLOPs",
        baseline=(0.30, 0.01), colour="p_depth",
    )  # fmt: skip
    assert not fig.layout.shapes
    assert any("under this axis" in a.text for a in fig.layout.annotations)


def test_the_curves_draw_every_run_in_a_panel_per_size_with_its_count() -> None:
    runs = pd.DataFrame({
        "n_params": [10] * 3 + [1000] * 2,
        "losses": [([1.0, 0.5], [1.1, 0.9]), ([0.8, 0.4, 0.2], [0.9, 0.7, 0.8]), ([0.6], [0.7])]
        + [([1.0, 0.5], [1.1, 0.9])] * 2,
    })  # fmt: skip
    fig = blocks.curves(
        runs, title="learn", groups=[(0, 100, "small"), (100, math.inf, "big"), (1e6, math.inf, "huge")]
    )  # fmt: skip
    titles = [a.text for a in fig.layout.annotations if "runs" in a.text]
    assert titles[:3] == ["small · 3 runs", "big · 2 runs", "huge · 0 runs"]
    assert "no runs of this size" in titles
    small = [t for t in fig.data if t.xaxis == "x" and not t.showlegend]
    # a line per run: the test loss of the three small runs, and their train loss
    test = [t for t in small if t.name == "test loss"]
    assert [list(t.y) for t in test] == [[1.1, 0.9], [0.9, 0.7, 0.8], [0.7]]
    assert [list(t.x) for t in test] == [[1, 2], [1, 2, 3], [1]]
    train = [t for t in small if t.name == "train loss"]
    assert [list(t.y) for t in train] == [[1.0, 0.5], [0.8, 0.4, 0.2], [0.6]]
    assert test[0].line.color != train[0].line.color
    assert [t.name for t in fig.data if t.showlegend] == ["train loss", "test loss"]
    trials = blocks.curves(
        runs, title="learn", groups=[(0, 100, "small")], noun="trials"
    )
    assert trials.layout.annotations[0].text == "small · 3 trials"


def test_a_curve_carries_the_card_of_its_run_at_every_point() -> None:
    runs = pd.DataFrame({
        "n_params": [10, 10], "score": [0.7, 0.8], "flops": [1e6, 2e6], "student": ["ann", "ben"],
        "losses": [([1.0, 0.5], [1.1, 0.9]), ([0.8, 0.4, 0.2], [0.9, 0.7, 0.8])],
    })  # fmt: skip
    fig = blocks.curves(
        runs, title="t", groups=[(0, 100, "small")], cost="flops",
        label=pd.Series(["Ann", "Ben"]), detail=pd.Series(["wide", "deep"]),
        key=pd.Series(["r0", "r1"]), people=looks(["ann", "ben"]),
    )  # fmt: skip
    lines = [t for t in fig.data if t.customdata is not None]
    assert len(lines) == 4  # a train and a test line per run
    ben = [t for t in lines if t.customdata[0][7] == "r1"]
    assert len(ben) == 2 and all(len(t.customdata) == len(t.x) == 3 for t in ben)
    label, detail, _, colour, _, score, cost, key = ben[0].customdata[0]
    assert (label, detail, score, cost, key) == ("Ben", "deep", 0.8, 2e6, "r1")
    assert colour == looks(["ann", "ben"])["ben"].colour
    plain_ = blocks.curves(runs, title="t", groups=[(0, 100, "small")])
    assert all(t.customdata is None for t in plain_.data)


def test_a_full_panel_draws_some_of_its_runs_over_the_whole_range_of_scores() -> None:
    runs = pd.DataFrame({
        "n_params": [10] * 9, "score": [k / 10 for k in range(9)],
        "losses": [([1.0, 0.5], [1.1, float(k)]) for k in range(9)],
    })  # fmt: skip
    fig = blocks.curves(
        runs, title="t", groups=[(0, 100, "small")], most=3, noun="trials"
    )
    assert fig.layout.annotations[0].text == "small · 3 of 9 trials"
    test = [t for t in fig.data if t.name == "test loss" and t.x[0] is not None]
    assert [t.y[-1] for t in test] == [
        0.0,
        4.0,
        8.0,
    ]  # the lowest, the middle, the highest


def test_a_contrast_dot_carries_the_best_run_of_the_higher_side() -> None:
    runs = runs_of_two_searches()
    keyed = pd.Series([f"r{i}" for i in range(len(runs))], index=runs.index)
    fig = blocks.contrast(
        runs, ["depth"], title="moved", looks=looks(["ann", "ben"]),
        detail=pd.Series("an idea", index=runs.index), key=keyed,
    )  # fmt: skip
    dots = [t for t in fig.data if t.customdata is not None]
    assert dots
    for t in dots:
        for card in t.customdata:
            assert card[7] in set(keyed) and card[1] == "an idea"
            assert runs.score[keyed[keyed == card[7]].index[0]] == card[5]
            assert "depth" in card[2] and "moved" in card[2]
    nokey = blocks.contrast(
        runs, ["depth"], title="moved", detail=pd.Series("x", index=runs.index)
    )
    assert all(c[7] == "" for t in nokey.data for c in t.customdata)


def test_the_loss_axis_of_the_curves_passes_a_run_that_blew_up() -> None:
    calm = [([1.0, 0.5], [1.0, 0.6])] * 200
    runs = pd.DataFrame(
        {"n_params": [10] * 201, "losses": [*calm, ([900.0, 800.0], [900.0, 800.0])]}
    )
    fig = blocks.curves(runs, title="learn", groups=[(0, 100, "small")])
    assert fig.layout.yaxis.range[1] < 2


def test_a_block_names_the_columns_a_frame_lacks() -> None:
    runs = runs_of_two_searches().drop(columns="student")
    with pytest.raises(ValueError, match="front needs the columns score, flops, student; this frame has no student"):  # fmt: skip
        blocks.front(runs, title="t", cost="flops", cost_label="FLOPs")
    with pytest.raises(ValueError, match="curves needs the columns losses, n_params; this frame has no losses, n_params"):  # fmt: skip
        blocks.curves(runs, title="t", groups=[(0, 1, "all")])
    with pytest.raises(
        ValueError, match="grid needs .* this frame has no gate, student"
    ):
        blocks.grid(runs, "gate", "p_depth", title="t", order={"gate": [], "p_depth": []},
                    row_label="gate", col_label="depth")  # fmt: skip
    with pytest.raises(ValueError, match="contrast needs the columns score, search; this frame has no search"):  # fmt: skip
        blocks.contrast(runs, ["depth"], title="t", search="search")


def test_the_grid_marks_its_best_cell_and_hatches_what_nobody_tried() -> None:
    runs = runs_of_two_searches()
    runs = runs.assign(gate=levels(runs.p_gate)[0], depth=levels(runs.p_depth)[0])
    fig = blocks.grid(
        runs, "gate", "depth", title="two", order={"gate": ["off", "on", "never"], "depth": ["1", "2"]},
        row_label="gate", col_label="depth", baseline=0.5,
    )  # fmt: skip
    [text] = [t for t in fig.data if t.type == "scatter" and t.mode == "text"]
    assert list(text.text).count("not tried") == 2
    assert any(t.type == "scatter" and t.fill == "toself" for t in fig.data)
    [frame] = fig.layout.shapes
    assert (frame.x0 + frame.x1) / 2 == pytest.approx(1)  # depth 2
    assert (frame.y0 + frame.y1) / 2 == pytest.approx(0)  # gate off


def test_a_grid_of_one_column_is_wide_enough_for_its_title() -> None:
    runs = runs_of_two_searches()
    runs = runs.assign(gate=levels(runs.p_gate)[0], depth=levels(runs.p_depth)[0])
    title = "dropout × FLOPs of training · data share 2048"
    fig = blocks.grid(
        runs, "gate", "depth", title=title, order={"gate": ["off", "on"], "depth": ["1"]},
        row_label="gate", col_label="depth",
    )  # fmt: skip
    assert fig.layout.width >= blocks.TITLE_EM * len(title)


def test_the_contrast_draws_a_dot_per_search_and_the_handed_out_one_apart() -> None:
    runs = runs_of_two_searches()
    fig = blocks.contrast(
        runs, ["gate", "depth"], title="moved", looks=looks(["ann", "ben"]),
        distinct={"a": "the handed-out search"}, band=0.5,
    )  # fmt: skip
    by = {t.meta: t for t in fig.data}
    assert list(by["a"].marker.symbol) == ["diamond", "diamond"]
    assert by["a"].name == "the handed-out search"
    assert list(by["ben"].y) == ["depth up"]
    open_ = runs.assign(experiment="c").iloc[:4]
    few = blocks.contrast(open_, ["depth"], title="few")
    assert all(s.endswith("-open") for s in few.data[0].marker.symbol)
    assert len(open_) < 2 * LEAST


def test_the_contrast_names_a_search_split_in_parts_once_in_the_legend() -> None:
    runs = runs_of_two_searches()
    fig = blocks.contrast(
        runs, ["gate", "depth"], title="moved",
        distinct={s: "the handed-out search" for s in runs.experiment.unique()},
    )  # fmt: skip
    named = [t for t in fig.data if t.name == "the handed-out search"]
    assert len(named) == runs.experiment.nunique() > 1
    assert sum(t.showlegend is not False for t in named) == 1


def test_the_chain_and_the_space_take_their_title() -> None:
    ideas = pd.DataFrame(
        {"label": ["a", "b"], "final": [0.6, 0.7], "final_std": [0.01, 0.02]}
    )
    assert blocks.chain(ideas, title="chain").layout.title.text == "chain"
    fig = blocks.space(runs_of_two_searches(), ["gate", "depth"], title="space")
    assert [d.label for d in fig.data[0].dimensions] == ["gate", "depth", "score"]


@pytest.mark.parametrize(
    "name", ["front", "curves", "grid", "contrast", "chain", "space"]
)
def test_a_block_without_runs_says_so_under_its_title(name: str) -> None:
    empty = pd.DataFrame({
        "score": [], "flops": [], "losses": [], "n_params": [], "experiment": [],
        "student": [], "final": [], "label": [], "p_depth": [], "a": [], "b": [],
    })  # fmt: skip
    call = {
        "front": lambda: blocks.front(empty, title="x", cost="flops", cost_label="FLOPs"),
        "curves": lambda: blocks.curves(empty, title="x", groups=[(0, 1, "all")]),
        "grid": lambda: blocks.grid(empty, "a", "b", title="x", order={"a": [], "b": []},
                                    row_label="a", col_label="b"),
        "contrast": lambda: blocks.contrast(empty, ["depth"], title="x"),
        "chain": lambda: blocks.chain(empty, title="x"),
        "space": lambda: blocks.space(empty, ["depth"], title="x"),
    }[name]  # fmt: skip
    fig = call()
    assert fig.layout.title.text == "x"
    assert fig.layout.annotations and not fig.data


# ---- what a reader sees -------------------------------------------------------------------


def test_a_grid_cell_says_its_median_above_the_baseline_its_runs_and_its_students() -> (
    None
):
    runs = pd.DataFrame({
        "depth": ["1"] * 3 + ["2"] * 3, "width": ["8"] * 6,
        "score": [0.70, 0.72, 0.74, 0.60, 0.61, 0.62],
        "student": ["ann", "ann", "ben", "ann", "ann", "ann"],
    })  # fmt: skip
    fig = blocks.grid(
        runs, "depth", "width", title="t", order={"depth": ["1", "2"], "width": ["8"]},
        row_label="depth", col_label="width", baseline=0.70,
    )  # fmt: skip
    [text] = [t for t in fig.data if t.type == "scatter" and t.mode == "text"]
    assert list(text.text) == [
        "<b>+2.0</b><br><span style='font-size:10.5px'>n 3 · 2 students</span>",
        "<b>−9.0</b><br><span style='font-size:10.5px'>n 3 · 1 student</span>",
    ]


def test_a_contrast_dot_stands_at_the_points_the_choice_moved() -> None:
    fig = blocks.contrast(runs_of_two_searches(), ["gate"], title="moved")
    [dots] = fig.data[:1]
    assert list(dots.y) == ["gate on"]
    assert list(dots.x) == pytest.approx([100 * (0.715 - 0.615)])


def test_the_front_draws_each_run_where_it_lies_and_the_cheapest_way_through_them() -> (
    None
):
    runs = runs_of_two_searches()
    fig = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", looks=looks(["ann", "ben"])
    )
    by = {t.meta: t for t in fig.data if t.meta}
    ann = runs[runs.student == "ann"]
    assert list(by["ann"].x) == list(ann.flops) and list(by["ann"].y) == list(ann.score)
    [line] = [t for t in fig.data if t.line.shape == "hv"]
    # ben's cheap runs first, then each of ann's that beats every cheaper one: ann's
    # cheapest run only ties ben's best and stays off
    assert list(zip(line.x, line.y, strict=True)) == [
        (1e5, 0.5), (3e5, 0.6), (2e6, 0.61), (3e6, 0.62), (4e6, 0.70),
        (5e6, 0.71), (6e6, 0.72), (7e6, 0.80), (8e6, 0.81),
    ]  # fmt: skip


def test_the_front_by_a_choice_draws_the_cheapest_way_to_each_score_per_level() -> None:
    runs = pd.DataFrame(
        {
            "flops": [1e5, 2e5, 3e5, 4e5, 1e5, 2e5, 3e5],
            "score": [0.50, 0.45, 0.60, 0.55, 0.40, 0.70, 0.65],
            "kernel": [3, 3, 3, 3, 5, 5, 5],
        }
    )
    fig = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", colour="kernel", colour_label="kernel size"
    )  # fmt: skip
    steps = {t.name: t for t in fig.data if t.line.shape == "hv"}
    # a level's line passes the runs a cheaper run of the same level already beats; it
    # rises from the foot of the axis and runs on to its right edge
    three = list(zip(steps["kernel size 3"].x, steps["kernel size 3"].y, strict=True))
    five = list(zip(steps["kernel size 5"].x, steps["kernel size 5"].y, strict=True))
    assert three[1:-1] == [(1e5, 0.50), (3e5, 0.60)]
    assert five[1:-1] == [(1e5, 0.40), (2e5, 0.70)]
    low = fig.layout.yaxis.range[0]
    assert three[0] == (1e5, low) and five[0] == (1e5, low)
    assert three[-1][1] == 0.60 and three[-1][0] == 10 ** fig.layout.xaxis.range[1]
    assert steps["kernel size 3"].line.color != steps["kernel size 5"].line.color
    dots = [t for t in fig.data if t.mode == "markers"]
    assert sorted(len(t.x) for t in dots) == [3, 4]


def test_a_level_with_one_run_has_a_front_of_a_corner() -> None:
    runs = pd.DataFrame(
        {"flops": [1e5, 2e5, 3e5], "score": [0.5, 0.6, 0.7], "depth": ["1", "1", "7"]}
    )
    fig = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", colour="depth"
    )
    seven = next(t for t in fig.data if t.mode == "lines" and t.meta == "7")
    assert len(seven.x) == 3 and seven.x[0] == seven.x[1] == 3e5 and seven.x[2] > 3e5


def test_the_dots_of_a_level_lie_on_top_of_the_lines_of_the_front() -> None:
    runs = pd.DataFrame(
        {
            "flops": [1e5, 2e5, 3e5, 4e5],
            "score": [0.5, 0.6, 0.55, 0.7],
            "kernel": ["3", "3", "5", "5"],
        }
    )
    fig = blocks.front(
        runs.iloc[:2], title="t", cost="flops", cost_label="FLOPs", colour="kernel",
        context=runs.iloc[2:], order=["3", "5"],
    )  # fmt: skip
    assert fig.data[-1].mode == "markers" and fig.data[-1].legendgroup


def test_a_level_keeps_its_colour_on_a_part_that_lacks_the_levels_before_it() -> None:
    runs = pd.DataFrame(
        {
            "flops": [1e5, 2e5, 3e5, 4e5],
            "score": [0.50, 0.60, 0.55, 0.70],
            "kernel": ["3", "3", "5", "5"],
        }
    )
    hue = {}
    for part in (runs, runs[runs.kernel == "5"]):
        fig = blocks.front(
            part, title="t", cost="flops", cost_label="FLOPs", colour="kernel",
            colour_label="kernel size", order=["3", "5"],
        )  # fmt: skip
        steps = {
            t.name: t.line.color for t in fig.data if t.line.shape == "hv" and t.name
        }
        hue.setdefault("kernel size 5", set()).add(steps["kernel size 5"])
    assert len(hue["kernel size 5"]) == 1


# ---- effort -----------------------------------------------------------------------------


def effort_runs() -> pd.DataFrame:
    """Three students over two lessons; `student-c` has runs in lesson 2 only."""
    return pd.DataFrame({
        "student": ["student-b", "student-a", "student-b", "student-c"],
        "lesson": [1, 1, 2, 2],
        "ideas": [2, 1, 3, 4],
        "finished": [10, 5, 7, 6],
        "pruned": [4, 0, 1, 2],
    })  # fmt: skip


def bars(fig: go.Figure) -> list[go.Bar]:
    return [t for t in fig.data if t.type == "bar"]


def ends(fig: go.Figure) -> dict[str, str]:
    """The number at the end of each row, by row."""
    text = fig.data[-1]
    return dict(zip(text.y, text.text, strict=True))


def test_effort_has_a_bar_per_lesson_in_the_lessons_own_hue() -> None:
    fig = blocks.effort(effort_runs(), title="t", value="ideas")
    assert [b.name for b in bars(fig)] == ["lesson 1", "lesson 2"]
    assert [b.marker.color for b in bars(fig)] == [lesson_colour(1), lesson_colour(2)]
    assert lesson_colour(1) != lesson_colour(2)
    assert fig.layout.barmode == "stack"


def test_effort_rows_are_alphabetical_by_shown_name_and_the_same_in_every_call() -> (
    None
):
    names = {"student-a": "Zoe", "student-b": "Ann", "student-c": "Mia"}
    figs = [
        blocks.effort(effort_runs(), title="t", value=v, light=light, names=names)
        for v, light in (("ideas", None), ("finished", "pruned"), ("ideas", None))
    ]
    for fig in figs:
        assert list(fig.layout.yaxis.ticktext) == ["Ann", "Mia", "Zoe"]
        assert list(fig.layout.yaxis.tickvals) == [
            "student-b",
            "student-c",
            "student-a",
        ]
        assert list(fig.layout.yaxis.categoryarray) == [
            "student-a",
            "student-c",
            "student-b",
        ]


def test_effort_order_does_not_follow_the_amounts() -> None:
    runs = effort_runs().assign(ideas=[99, 1, 1, 1])
    fig = blocks.effort(runs, title="t", value="ideas")
    assert list(fig.layout.yaxis.tickvals) == ["student-a", "student-b", "student-c"]


def test_effort_by_amount_puts_the_largest_end_number_on_top_and_names_among_equals() -> (
    None
):
    runs = pd.DataFrame({
        "student": ["student-a", "student-b", "student-c", "student-d"],
        "lesson": [1, 1, 1, 1],
        "finished": [5, 9, 3, 1],
        "pruned": [0, 0, 2, 8],
    })  # fmt: skip
    fig = blocks.effort(
        runs, title="t", value="finished", light="pruned", by_amount=True
    )
    # the end number counts the lighter part too: 9, 9, 5, 5
    assert list(fig.layout.yaxis.tickvals) == [
        "student-b",
        "student-d",
        "student-a",
        "student-c",
    ]
    # the first row is drawn at the top
    assert list(fig.layout.yaxis.categoryarray)[-1] == "student-b"


def test_effort_a_student_without_runs_in_a_lesson_has_no_bar_there_but_keeps_the_row() -> (
    None
):
    fig = blocks.effort(effort_runs(), title="t", value="ideas")
    lesson1 = bars(fig)[0]
    by_row = dict(zip(lesson1.y, lesson1.x, strict=True))
    assert by_row["student-c"] is None
    assert by_row["student-b"] == 2
    assert "student-c" in list(fig.layout.yaxis.tickvals)


def test_effort_a_student_on_the_list_without_any_run_keeps_a_row_with_a_zero() -> None:
    fig = blocks.effort(effort_runs(), title="t", value="ideas", people=["student-d"])
    assert "student-d" in list(fig.layout.yaxis.tickvals)
    assert ends(fig)["student-d"] == "0"


def test_effort_ends_each_row_with_the_sum_over_the_lessons() -> None:
    fig = blocks.effort(effort_runs(), title="t", value="ideas")
    assert ends(fig) == {"student-a": "1", "student-b": "5", "student-c": "4"}


def test_effort_draws_the_light_part_in_a_lighter_shade_of_the_same_lesson() -> None:
    fig = blocks.effort(effort_runs(), title="t", value="finished", light="pruned")
    full, pale = bars(fig)[0], bars(fig)[1]
    assert full.marker.color == lesson_colour(1)
    assert pale.marker.color == wash(lesson_colour(1)) != full.marker.color
    assert pale.legendgroup == full.legendgroup
    assert ends(fig)["student-b"] == "17 + 5"


def test_wash_moves_a_colour_towards_the_paper() -> None:
    assert wash("#000000", 0) == "#000000"
    assert wash("#0072B2", 1) == "#f2f3ef"


def test_effort_names_a_missing_column() -> None:
    with pytest.raises(ValueError, match="effort needs the columns.*pruned"):
        blocks.effort(effort_runs().drop(columns="pruned"), title="t", value="finished", light="pruned")  # fmt: skip


def test_effort_title_is_the_callers() -> None:
    assert (
        blocks.effort(effort_runs(), title="Ideas", value="ideas").layout.title.text
        == "Ideas"
    )


def test_the_seven_lessons_have_seven_different_hues() -> None:
    colours = [lesson_colour(n) for n in range(1, 8)]
    assert len(set(colours)) == 7
    assert "#F0E442" not in colours  # the pale yellow does not read on the paper


def test_effort_drops_a_zero_light_part_from_the_end_number() -> None:
    runs = effort_runs().assign(pruned=[4, 0, 1, 0])
    fig = blocks.effort(runs, title="t", value="finished", light="pruned")
    assert ends(fig)["student-a"] == "5"


def test_effort_shows_one_decimal_under_one() -> None:
    runs = effort_runs().assign(ideas=[0.5, 0.0, 0.25, 12.0])
    got = ends(blocks.effort(runs, title="t", value="ideas"))
    assert (
        got["student-b"] == "0.8"
        and got["student-a"] == "0"
        and got["student-c"] == "12"
    )


def test_effort_takes_a_lesson_as_a_float_and_adds_up_rows_of_the_same_student_and_lesson() -> (
    None
):
    runs = pd.DataFrame({
        "student": ["student-a", "student-a", "student-a"],
        "lesson": [1.0, 1.0, 2.0],
        "ideas": [2, 3, 4],
    })  # fmt: skip
    fig = blocks.effort(runs, title="t", value="ideas")
    assert [b.name for b in bars(fig)] == ["lesson 1", "lesson 2"]
    assert list(bars(fig)[0].x) == [5]
    assert ends(fig) == {"student-a": "9"}


def test_effort_leaves_the_end_label_room_in_the_right_margin() -> None:
    short = blocks.effort(effort_runs(), title="t", value="ideas")
    big = effort_runs().assign(ideas=[2000000, 1, 3, 4])
    long = blocks.effort(big, title="t", value="ideas")
    assert long.layout.margin.r > short.layout.margin.r


def test_a_part_against_the_rest_keeps_the_axes_and_draws_both_lines() -> None:
    runs = runs_of_two_searches()
    part, rest = runs[runs.student == "ann"], runs[runs.student != "ann"]
    whole = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", looks=looks(["ann", "ben"])
    )
    fig = blocks.front(
        part, title="t", cost="flops", cost_label="FLOPs", looks=looks(["ann", "ben"]),
        context=rest, part_label="data share 128",
    )  # fmt: skip
    grey = next(t for t in fig.data if t.name == "the rest of the class")
    assert list(grey.x) == list(rest.flops) and list(grey.y) == list(rest.score)
    assert list(fig.layout.yaxis.range) == list(whole.layout.yaxis.range)
    assert list(fig.layout.xaxis.range) == list(whole.layout.xaxis.range)
    [cls] = [t for t in fig.data if t.name == "the cheapest way, whole class"]
    assert list(zip(cls.x, cls.y, strict=True)) == list(
        zip(pareto(runs, "flops").flops, pareto(runs, "flops").score, strict=True)
    )
    [own] = [t for t in fig.data if t.name == "the cheapest way, data share 128"]
    assert own.line.dash == "dash"
    assert list(own.x) == list(pareto(part, "flops").flops)


def test_every_drawing_of_the_front_has_the_same_frame_whatever_it_shows() -> None:
    runs = runs_of_two_searches()
    part, rest = runs[runs.student == "ann"], runs[runs.student != "ann"]
    faces = looks(["ann", "ben"])
    front = partial(
        blocks.front, title="t", cost="flops", cost_label="FLOPs", people=faces,
        strip_rows=["ann", "ben"],
    )  # fmt: skip
    by_who = front(runs, looks=faces, strips=runs)
    by_gate = front(part, colour="p_gate", context=rest, strips=part)
    for a, b in ((by_who, by_gate),):
        assert a.layout.height == b.layout.height
        assert a.layout.margin.t == b.layout.margin.t
        assert list(a.layout.yaxis.domain) == list(b.layout.yaxis.domain)
        assert list(a.layout.yaxis2.ticktext) == list(b.layout.yaxis2.ticktext)
    # the strip of a student without runs in the part keeps its row, empty
    ben = next(t for t in by_gate.data if t.yaxis == "y2" and t.meta == "ben")
    assert len(ben.x) == 0
    # coloured by a choice, no dashed line of the part: one value is shown at a time
    assert not any(t.line.dash == "dash" for t in by_gate.data if t.mode == "lines")
    assert {t.meta for t in by_gate.data if t.mode == "lines" and t.legendgroup} == {
        "off",
        "on",
    }


def test_a_dot_of_the_front_carries_its_card_and_no_name_is_written_on_the_picture() -> (
    None
):
    runs = runs_of_two_searches()
    label = runs.student.map({"ann": "Ann", "ben": "Ben"})
    fig = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", looks=looks(["ann", "ben"]),
        label=label, detail=pd.Series("moe + width", index=runs.index),
        facts=pd.Series("data share 128 · width 32", index=runs.index),
        key=pd.Series([f"run{i}" for i in range(len(runs))], index=runs.index),
    )  # fmt: skip
    dots = next(t for t in fig.data if t.meta == "ann" and t.mode == "markers")
    card = list(dots.customdata[0])
    assert card[:3] == ["Ann", "moe + width", "data share 128 · width 32"]
    assert card[3] == looks(["ann", "ben"])["ann"].colour
    # the key a page opens the whole run by
    first = runs.index[runs.student == "ann"][0]
    assert card[7] == f"run{list(runs.index).index(first)}"
    assert not [a for a in fig.layout.annotations if a.text in ("Ann", "Ben")]
    # the dots lie on top of the line of the front
    assert fig.data[-1].mode == "markers"


def test_a_grid_cell_of_one_run_shows_its_value_and_takes_no_frame() -> None:
    runs = pd.DataFrame({
        "depth": ["1", "1", "1", "2"], "width": ["8"] * 4,
        "score": [0.70, 0.72, 0.74, 0.90], "student": ["ann", "ann", "ben", "ben"],
    })  # fmt: skip
    fig = blocks.grid(
        runs, "depth", "width", title="t", order={"depth": ["1", "2"], "width": ["8"]},
        row_label="depth", col_label="width", baseline=0.70,
    )  # fmt: skip
    [text] = [t for t in fig.data if t.type == "scatter" and t.mode == "text"]
    assert (
        list(text.text)[1]
        == "<b>+20.0</b><br><span style='font-size:10.5px'>n 1 · 1 student</span>"
    )
    [heat] = [t for t in fig.data if t.type == "heatmap" and t.xaxis != "x2"]
    assert heat.z[1][0] == pytest.approx(20.0)
    [frame] = fig.layout.shapes
    assert (frame.y0 + frame.y1) / 2 == pytest.approx(
        0
    )  # depth 1, the cell of three runs


def test_a_grid_coloured_around_a_midpoint_given_reads_its_cells_on_that_scale() -> (
    None
):
    runs = pd.DataFrame({
        "depth": ["1", "2"], "width": ["8", "8"], "score": [0.80, 0.90], "student": ["ann", "ben"],
    })  # fmt: skip
    grid = partial(
        blocks.grid, runs, "depth", "width", title="t",
        order={"depth": ["1", "2"], "width": ["8"]}, row_label="d", col_label="w",
    )  # fmt: skip
    own = grid()
    [heat] = [t for t in own.data if t.type == "heatmap" and t.xaxis != "x2"]
    assert (heat.zmin + heat.zmax) / 2 == pytest.approx(0.85)  # its own median cell
    lesson = grid(around=(0.95, 0.2))
    [heat] = [t for t in lesson.data if t.type == "heatmap" and t.xaxis != "x2"]
    assert (heat.zmin, heat.zmax) == pytest.approx((0.75, 1.15))


def test_a_grid_shows_its_colour_scale_with_a_bar_over_its_own_cells() -> None:
    runs = pd.DataFrame({
        "depth": ["1", "2"], "width": ["8", "8"], "score": [0.80, 0.90], "student": ["ann", "ben"],
    })  # fmt: skip
    fig = blocks.grid(
        runs, "depth", "width", title="t", order={"depth": ["1", "2"], "width": ["8"]},
        row_label="d", col_label="w", around=(0.95, 0.2), span=(0.75, 0.97),
    )  # fmt: skip
    [scale] = [t for t in fig.data if t.type == "heatmap" and t.xaxis == "x2"]
    assert (min(scale.y), max(scale.y)) == pytest.approx((0.75, 0.97))
    assert tuple(fig.layout.yaxis2.range) == pytest.approx((0.75, 0.97))
    # the strip keeps the colours of the grid's scale
    assert (scale.zmin, scale.zmax) == pytest.approx((0.75, 1.15))
    [bar] = [t for t in fig.data if t.type == "scatter" and t.xaxis == "x2"]
    assert list(bar.y) == pytest.approx([0.80, 0.90])


def test_a_log_axis_has_five_to_seven_ticks_at_round_marks() -> None:
    from hpo.page.read import log_ticks

    assert [blocks.power_text(t) for t in log_ticks(1.5e4, 8e5)] == [
        "2·10⁴", "5·10⁴", "10⁵", "2·10⁵", "5·10⁵",
    ]  # fmt: skip
    assert len(log_ticks(1e10, 1e13)) == 7
    assert len(log_ticks(1e2, 1e14)) <= 7


def test_the_cost_axis_of_a_front_sits_above_the_rows_of_strips() -> None:
    runs = pd.DataFrame({
        "flops": [1e4, 3e4, 1e5, 4e5], "score": [0.6, 0.7, 0.8, 0.85],
        "student": ["ann", "ann", "ben", "ben"],
    })  # fmt: skip
    fig = blocks.front(
        runs, title="t", cost="flops", cost_label="FLOPs", colour="student", strips=runs,
        strip_rows=["ann", "ben"],
    )  # fmt: skip
    assert fig.layout.xaxis.anchor == "y"
    assert fig.layout.yaxis2.domain[1] < fig.layout.yaxis.domain[0]
    assert len(fig.layout.xaxis.tickvals) >= 5


def test_a_lower_score_is_better_on_the_front_and_in_the_grid_when_asked() -> None:
    points = pd.DataFrame({"flops": [1, 2, 3, 4], "score": [900, 950, 700, 800]})
    assert list(pareto(points, "flops").score) == [900, 950]
    assert list(pareto(points, "flops", lower_is_better=True).score) == [900, 700]
    table = pd.DataFrame(
        {"row": ["a", "b"], "col": ["x", "x"], "median": [5.0, 3.0], "n": [3, 3]}
    )
    assert best_cell(table) == ("a", "x")
    assert best_cell(table, lower_is_better=True) == ("b", "x")

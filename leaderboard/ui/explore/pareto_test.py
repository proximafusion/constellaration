from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from ui.explore import pareto
from ui.explore.pareto import LGRADB, MAX, MIN, SCORE, VIOLATION, Axis


def _single(problem, objective, violation, score, user="u"):
    return {
        "problem_type": problem,
        "objective": objective,
        "feasibility": violation,
        "score": score,
        "objectives": [],
        "feasibilities": [],
        "user": user,
        "submission_time": "t",
    }


def _mhd(designs, score, user="u"):
    """designs: list of (lgradb, aspect, violation)."""
    return {
        "problem_type": "mhd_stable",
        "objective": 0.0,
        "feasibility": float(np.mean([d[2] for d in designs])),
        "score": score,
        "objectives": [
            [{"value": g, "minimize": False}, {"value": a, "minimize": True}]
            for g, a, _ in designs
        ],
        "feasibilities": [v for _, _, v in designs],
        "user": user,
        "submission_time": "t",
    }


@pytest.mark.parametrize(
    ("maximize", "expected"),
    [
        ((False, False), [True, True, False]),
        ((True, True), [False, False, True]),
        ((True, False), [False, True, True]),
        ((False, True), [True, False, True]),
    ],
)
def test_pareto_mask_directions(maximize, expected):
    pts = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
    assert pareto.pareto_mask(pts, maximize).tolist() == expected


def test_pareto_mask_keeps_ties_and_handles_empty():
    pts = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    assert pareto.pareto_mask(pts, (False, False)).tolist() == [True, True, False]
    assert pareto.pareto_mask(np.zeros((0, 2)), (False, False)).tolist() == []


@pytest.mark.parametrize(
    ("lower", "upper", "kept"),
    [
        (None, None, [1, 2, 3]),
        (2, None, [2, 3]),
        (None, 2, [1, 2]),
        (2, 2, [2]),
        (3, 1, [1, 2, 3]),  # inverted: ignored
    ],
)
def test_in_bounds(lower, upper, kept):
    values = pd.Series([1.0, 2.0, 3.0])
    assert values[pareto.in_bounds(values, lower, upper)].tolist() == kept


@pytest.mark.parametrize("problem", pareto.PROBLEMS)
def test_every_metric_reads(problem):
    if problem == "mhd_stable":
        frame = pd.DataFrame([_mhd([(5.0, 8.0, 0.0), (6.0, 10.0, 0.1)], 0.3)])
    else:
        frame = pd.DataFrame([_single(problem, 1.5, 0.0, 0.7)])
    for x in pareto.METRICS[problem]:
        for y in pareto.METRICS[problem]:
            got = pareto.points(frame, problem, x, y)
            assert len(got) >= 1, (x, y)
            assert not got[["x", "y"]].isna().to_numpy().any()


def test_single_objective_points_and_other_problems_ignored():
    frame = pd.DataFrame(
        [
            _single("geometrical", 4.0, 0.0, 0.5),
            _single("geometrical", 3.0, 0.2, 0.0),
            _single("max_beta", 0.05, 0.0, 0.05),
        ]
    )
    got = pareto.points(frame, "geometrical", VIOLATION, "Max elongation")
    assert got[["x", "y", "feasible"]].to_numpy().tolist() == [
        [0.0, 4.0, True],
        [0.2, 3.0, False],
    ]


def test_mhd_both_per_design_gives_a_point_per_design():
    frame = pd.DataFrame([_mhd([(5.0, 8.0, 0.0), (6.0, 10.0, 0.1)], 0.3)])
    got = pareto.points(frame, "mhd_stable", "Aspect ratio", LGRADB)
    assert got[["x", "y", "feasible"]].to_numpy().tolist() == [
        [8.0, 5.0, True],
        [10.0, 6.0, False],
    ]


def test_mhd_with_score_gives_best_feasible_value_per_entry():
    frame = pd.DataFrame(
        [
            _mhd([(5.0, 8.0, 0.0), (7.0, 9.0, 0.0), (9.0, 7.0, 0.5)], 0.3),
            _mhd([(4.0, 6.0, 0.5)], 0.0),  # no feasible design
        ]
    )
    got = pareto.points(frame, "mhd_stable", SCORE, LGRADB)
    assert got[["x", "y", "feasible"]].to_numpy().tolist() == [
        [0.3, 7.0, True],
        [0.0, 4.0, False],
    ]


def _front(figure):
    (trace,) = [t for t in pareto.traces(figure) if t.name == "Pareto front"]
    return sorted(zip(trace.x, trace.y))


def test_flipping_direction_changes_front():
    frame = pd.DataFrame(
        [
            _single("simple_to_build", 1.0, -0.1, 0.1),
            _single("simple_to_build", 2.0, -0.2, 0.2),
        ]
    )
    minmin = pareto.pareto_figure(
        frame, "simple_to_build", Axis(VIOLATION, MIN), Axis(LGRADB, MIN)
    )
    maxmax = pareto.pareto_figure(
        frame, "simple_to_build", Axis(VIOLATION, MIN), Axis(LGRADB, MAX)
    )
    # Min/min: neither dominates; min violation + max L∇B: (-0.2, 2) dominates.
    assert _front(minmin) == [(-0.2, 2.0), (-0.1, 1.0)]
    assert _front(maxmax) == [(-0.2, 2.0)]


def test_infeasible_points_are_not_on_front():
    frame = pd.DataFrame(
        [
            _single("max_beta", 0.05, 0.0, 0.05),
            _single("max_beta", 0.10, 0.3, 0.0),
        ]
    )
    fig = pareto.pareto_figure(
        frame, "max_beta", Axis(VIOLATION, MIN), Axis("Volume-averaged β", MAX)
    )
    assert _front(fig) == [(0.0, 0.05)]
    assert {t.name for t in pareto.traces(fig)} == {
        "Feasible",
        "Infeasible",
        "Pareto front",
    }


def test_filter_applies_before_front():
    frame = pd.DataFrame(
        [
            _single("geometrical", 2.0, 0.0, 0.5),
            _single("geometrical", 3.0, 0.0, 0.4),
        ]
    )
    fig = pareto.pareto_figure(
        frame,
        "geometrical",
        Axis(VIOLATION, MIN),
        Axis("Max elongation", MIN, lower=2.5),
    )
    assert _front(fig) == [(0.0, 3.0)]


def test_filter_removing_everything_shows_message():
    frame = pd.DataFrame([_single("geometrical", 2.0, 0.0, 0.5)])
    fig = pareto.pareto_figure(
        frame,
        "geometrical",
        Axis(VIOLATION, MIN, upper=-1),
        Axis("Max elongation", MIN),
    )
    assert not pareto.traces(fig)
    assert "No results" in cast(Any, fig).layout.annotations[0].text


def test_empty_frame_shows_message():
    fig = pareto.pareto_figure(
        pd.DataFrame(), "geometrical", Axis(VIOLATION, MIN), Axis(SCORE, MAX)
    )
    assert not pareto.traces(fig)


def test_defaults_are_registered_metrics():
    for problem, (x, y) in pareto.DEFAULT_AXES.items():
        assert {x, y} <= set(pareto.METRICS[problem])


def test_infeasible_drawn_first_and_translucent():
    frame = pd.DataFrame(
        [
            _single("max_beta", 0.05, 0.0, 0.05),
            _single("max_beta", 0.10, 0.3, 0.0),
        ]
    )
    fig = pareto.pareto_figure(
        frame, "max_beta", Axis(VIOLATION, MIN), Axis("Volume-averaged β", MAX)
    )
    names = [t.name for t in pareto.traces(fig)]
    assert names.index("Infeasible") < names.index("Feasible")
    infeasible = pareto.traces(fig)[names.index("Infeasible")]
    assert infeasible.marker.opacity < 1


def test_axis_ranges_and_empty():
    frame = pd.DataFrame(
        [
            _single("geometrical", 2.0, -0.5, 0.5),
            _single("geometrical", 3.0, 0.1, 0.4),
        ]
    )
    assert pareto.axis_ranges(frame, "geometrical", VIOLATION, "Max elongation") == (
        (-0.5, 0.1),
        (2.0, 3.0),
    )
    assert pareto.axis_ranges(frame, "max_beta", VIOLATION, SCORE) is None


def test_infeasible_hidden_by_default_and_colours():
    frame = pd.DataFrame(
        [
            _single("max_beta", 0.05, 0.0, 0.05),
            _single("max_beta", 0.10, 0.3, 0.0),
        ]
    )
    fig = pareto.pareto_figure(
        frame, "max_beta", Axis(VIOLATION, MIN), Axis("Volume-averaged β", MAX)
    )
    traces = {t.name: t for t in pareto.traces(fig)}
    assert traces["Infeasible"].visible == "legendonly"
    assert traces["Feasible"].visible is True
    assert traces["Feasible"].marker.color == pareto.FEASIBLE_COLOR
    assert traces["Infeasible"].marker.color == pareto.INFEASIBLE_COLOR


def test_matches_is_partial_and_case_insensitive():
    users = pd.Series(["Alice", "bob", None, "alicia"])
    assert pareto.matches(users, "ALI").tolist() == [True, False, False, True]
    assert pareto.matches(users, "  ").tolist() == [False] * 4
    assert pareto.matches(users, None).tolist() == [False] * 4


def _search_frame():
    return pd.DataFrame(
        [
            _single("max_beta", 0.08, 0.0, 0.08, user="other"),
            _single("max_beta", 0.05, -0.1, 0.05, user="Me"),
            _single("max_beta", 0.04, -0.2, 0.04, user="me2"),
            _single("max_beta", 0.20, 0.3, 0.0, user="me"),  # infeasible
        ]
    )


def _search_fig(query):
    return pareto.pareto_figure(
        _search_frame(),
        "max_beta",
        Axis(VIOLATION, MIN),
        Axis("Volume-averaged β", MAX),
        highlight=query,
    )


def test_empty_search_adds_no_traces():
    names = [t.name for t in pareto.traces(_search_fig(""))]
    assert names == ["Infeasible", "Feasible", "Pareto front"]


def test_search_draws_its_own_front_and_keeps_everyones():
    traces = {t.name: t for t in pareto.traces(_search_fig("me"))}
    # Everyone: (0, 0.08), (-0.1, 0.05), (-0.2, 0.04) are all non-dominated.
    assert sorted(zip(traces["Pareto front"].x, traces["Pareto front"].y)) == [
        (-0.2, 0.04),
        (-0.1, 0.05),
        (0.0, 0.08),
    ]
    own = traces["Pareto front (me)"]
    assert sorted(zip(own.x, own.y)) == [(-0.2, 0.04), (-0.1, 0.05)]
    assert own.line.dash == "dash"


def test_search_with_no_match_adds_nothing():
    names = [t.name for t in pareto.traces(_search_fig("nobody"))]
    assert names == ["Infeasible", "Feasible", "Pareto front"]


def test_search_trace_order_and_visibility():
    fig = _search_fig("me")
    assert [t.name for t in pareto.traces(fig)] == [
        "Infeasible",
        "Feasible",
        "Infeasible (me)",
        "Feasible (me)",
        "Pareto front",
        "Pareto front (me)",
    ]
    traces = {t.name: t for t in pareto.traces(fig)}
    assert traces["Infeasible (me)"].visible == "legendonly"
    assert traces["Feasible (me)"].visible is True
    assert sorted(traces["Feasible (me)"].x) == [-0.2, -0.1]
    assert list(traces["Infeasible (me)"].x) == [0.3]
    assert traces["Feasible (me)"].marker.color == pareto.FEASIBLE_COLOR
    assert traces["Infeasible (me)"].marker.color == pareto.INFEASIBLE_COLOR
    assert traces["Feasible (me)"].marker.line.width <= 1.5
    assert traces["Pareto front (me)"].line.width <= 1.5


def test_filter_versions_keeps_selected_versions():
    frame = pd.DataFrame({"evaluator_version": ["1.0", "2.0", None, "3.0"]})
    kept = pareto.filter_versions(frame, ["2.0", "unknown"])
    assert list(kept["evaluator_version"].fillna("unknown")) == ["2.0", "unknown"]


def test_filter_versions_with_no_selection_keeps_everything():
    frame = pd.DataFrame({"evaluator_version": ["1.0", "2.0"]})
    assert len(pareto.filter_versions(frame, [])) == 2
    assert len(pareto.filter_versions(frame, None)) == 2


def test_version_choices_include_current():
    frame = pd.DataFrame({"evaluator_version": ["1.0", None, "1.0"]})
    assert set(pareto.version_choices(frame, current="2.0")) == {
        "1.0",
        "2.0",
        "unknown",
    }

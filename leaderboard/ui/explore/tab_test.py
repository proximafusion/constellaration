import gradio as gr
import pandas as pd
import pytest
from ui.explore import boundary, pareto, tab


def test_explore_tab_builds_without_loading_data(monkeypatch):
    def fail(*_a, **_k):
        pytest.fail("the Explore tab loaded data while the app was built")

    monkeypatch.setattr(boundary, "load_results", fail)
    monkeypatch.setattr(pareto, "load_results", fail)
    with gr.Blocks():
        tab.explore_tab()


def _first_visit(demo):
    return next(
        fn.fn
        for fn in demo.fns.values()
        if any(t == "select" for _, t in fn.targets) and fn.fn is not None
    )


def test_first_visit_fills_picker(monkeypatch):
    monkeypatch.setattr(boundary, "result_ids", lambda: ["a", "b"])
    with gr.Blocks() as demo:
        tab.explore_tab()
    update = _first_visit(demo)()
    assert update["choices"] == ["a", "b"]
    assert update["value"] == "a"


def test_first_visit_with_no_results(monkeypatch):
    monkeypatch.setattr(boundary, "result_ids", list)
    with gr.Blocks() as demo:
        tab.explore_tab()
    update = _first_visit(demo)()
    assert update["value"] is None


def test_explore_has_all_sub_tabs():
    with gr.Blocks() as demo:
        tab.explore_tab()
    labels = {b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert {"Boundary visualizer", "Pareto front", "Score history"} <= labels


def test_draw_pareto_warns_on_inverted_bounds(monkeypatch):
    monkeypatch.setattr(pareto, "leaderboard_results", pd.DataFrame)
    warnings = []
    monkeypatch.setattr(gr, "Warning", warnings.append)
    tab.draw_pareto(
        "geometrical", pareto.VIOLATION, "Min", 3, 1, "Score", "Max", None, None
    )
    assert warnings
    assert "X" in warnings[0]


def test_draw_pareto_skips_metrics_of_another_problem(monkeypatch):
    monkeypatch.setattr(pareto, "leaderboard_results", pd.DataFrame)
    out = tab.draw_pareto(
        "geometrical", "Aspect ratio", "Min", None, None, "Score", "Max", None, None
    )
    assert not hasattr(out, "data")


def test_boundary_endpoint_accepts_entries_before_first_visit():
    # The picker starts empty; API callers pass a result file directly.
    with gr.Blocks() as demo:
        tab.explore_tab()
    picker = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Dropdown) and b.label == "Choose a leaderboard entry"
    )
    assert picker.preprocess("x_eval0") == "x_eval0"


def test_pareto_front_is_the_first_sub_tab():
    with gr.Blocks() as demo:
        tab.explore_tab()
    labels = [b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)]
    assert labels.index("Pareto front") < labels.index("Boundary visualizer")


def test_reset_bounds_spans_the_data(monkeypatch):
    frame = pd.DataFrame(
        [
            {
                "problem_type": "geometrical",
                "objective": 2.0,
                "feasibility": -0.5,
                "score": 0.5,
                "user": "u",
                "submission_time": "t",
            },
            {
                "problem_type": "geometrical",
                "objective": 3.0,
                "feasibility": 0.1,
                "score": 0.4,
                "user": "u",
                "submission_time": "t",
            },
        ]
    )
    monkeypatch.setattr(pareto, "leaderboard_results", lambda: frame)
    x_lo, x_hi, y_lo, y_hi = tab.reset_bounds(
        "geometrical", pareto.VIOLATION, "Max elongation"
    )
    assert (x_lo["minimum"], x_lo["maximum"], x_lo["value"]) == (-0.5, 0.1, -0.5)
    assert x_hi["value"] == 0.1
    assert (y_lo["value"], y_hi["value"]) == (2.0, 3.0)
    assert y_lo["step"] == 0.01


def test_bound_sliders_round_outward_to_2dp():
    lower, upper = tab._bound_sliders(1.23456, 7.891)
    assert (lower["minimum"], lower["maximum"]) == (1.23, 7.9)
    assert (lower["value"], upper["value"]) == (1.23, 7.9)
    # Values already on 2DP stay put; a single value still gets width.
    assert tab._bound_sliders(0.1, 0.1)[1]["maximum"] == 0.11


def test_reset_bounds_with_no_data(monkeypatch):
    monkeypatch.setattr(pareto, "leaderboard_results", pd.DataFrame)
    updates = tab.reset_bounds("max_beta", pareto.VIOLATION, pareto.SCORE)
    assert [u["value"] for u in updates] == [0, 1, 0, 1]


def test_sliders_redraw_on_release_not_on_move():
    with gr.Blocks() as demo:
        tab.explore_tab()
    sliders = {b._id for b in demo.blocks.values() if isinstance(b, gr.Slider)}
    triggers = {
        t for fn in demo.fns.values() for block, t in fn.targets if block in sliders
    }
    assert triggers == {"release"}


def test_pareto_defaults_to_mhd_stable_aspect_ratio_vs_lgradb():
    with gr.Blocks() as demo:
        tab.explore_tab()
    dropdowns = {
        b.label: b.value for b in demo.blocks.values() if isinstance(b, gr.Dropdown)
    }
    assert dropdowns["Problem"] == "mhd_stable"
    assert dropdowns["X axis"] == "Aspect ratio"
    assert dropdowns["Y axis"] == pareto.LGRADB


def test_draw_pareto_tells_when_search_matches_nobody(monkeypatch):
    frame = pd.DataFrame(
        [
            {
                "problem_type": "geometrical",
                "objective": 2.0,
                "feasibility": 0.0,
                "score": 0.5,
                "user": "alice",
                "submission_time": "t",
            }
        ]
    )
    monkeypatch.setattr(pareto, "leaderboard_results", lambda: frame)
    infos = []
    monkeypatch.setattr(gr, "Info", infos.append)
    args = ("geometrical", pareto.VIOLATION, "Min", None, None)
    args += ("Max elongation", "Min", None, None)
    tab.draw_pareto(*args, "bob")
    assert infos
    infos.clear()
    tab.draw_pareto(*args, "ALI")
    assert not infos


def test_search_box_sits_above_the_plot_and_redraws_on_submit():
    with gr.Blocks() as demo:
        tab.explore_tab()
    blocks = list(demo.blocks.values())
    search = next(b for b in blocks if getattr(b, "label", None) == "Search by user")
    plot = next(
        b for b in blocks if isinstance(b, gr.Plot) and b.label == "Pareto front"
    )
    assert search._id < plot._id
    triggers = {t for fn in demo.fns.values() for b, t in fn.targets if b == search._id}
    assert triggers == {"submit", "blur"}


def test_pareto_version_defaults_to_current():
    from version import CONSTELLARATION_VERSION

    with gr.Blocks() as demo:
        tab.explore_tab()
    version = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.CheckboxGroup) and b.label == "Version"
    )
    assert version.value == [CONSTELLARATION_VERSION]

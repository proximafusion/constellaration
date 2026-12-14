import gradio as gr
import pytest

from leaderboard.explore import boundary, tab


def test_explore_tab_builds_without_loading_data(monkeypatch):
    def fail(*_a, **_k):
        pytest.fail("the Explore tab loaded data while the app was built")

    monkeypatch.setattr(boundary, "load_results", fail)
    with gr.Blocks():
        tab.explore_tab()


def _first_visit(demo):
    return next(
        fn.fn
        for fn in demo.fns.values()
        if any(t == "select" for _, t in fn.targets) and fn.fn is not None
    )


def test_first_visit_fills_picker(monkeypatch):
    monkeypatch.setattr(boundary, "result_filenames", lambda: ["a.json", "b.json"])
    with gr.Blocks() as demo:
        tab.explore_tab()
    update = _first_visit(demo)()
    assert update["choices"] == ["a.json", "b.json"]
    assert update["value"] == "a.json"


def test_first_visit_with_no_results(monkeypatch):
    monkeypatch.setattr(boundary, "result_filenames", list)
    with gr.Blocks() as demo:
        tab.explore_tab()
    update = _first_visit(demo)()
    assert update["value"] is None


def test_boundary_endpoint_accepts_entries_before_first_visit():
    # The picker starts empty; API callers pass a result file directly.
    with gr.Blocks() as demo:
        tab.explore_tab()
    picker = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown))
    assert picker.preprocess("x_results.json") == "x_results.json"

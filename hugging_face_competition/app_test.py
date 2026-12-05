from pathlib import Path

import app
import datasets
import gradio as gr
import pandas as pd
import pytest

ROWS = [
    {
        "submission_time": "2025-06-01 10:00:00",
        "problem_type": "geometrical",
        "user": "alice",
        "score": 0.9,
        "result_filename": "a_results.json",
    },
    {
        "submission_time": "2025-06-02 10:00:00",
        "problem_type": "mhd_stable",
        "user": "bob",
        "score": 12.0,
        "result_filename": "b_results.json",
    },
    {
        "submission_time": "2025-06-03 10:00:00",
        "problem_type": "geometrical",
        "user": "test",
        "score": 1.0,
        "result_filename": "t_results.json",
    },
]


@pytest.fixture
def fake_results(monkeypatch):
    """Patch the results dataset; returns the mutable list of rows it serves."""
    rows = [dict(r) for r in ROWS]

    def load_dataset(*_args, **_kwargs):
        return datasets.Dataset.from_pandas(pd.DataFrame(rows))

    monkeypatch.setattr(app, "load_dataset", load_dataset)
    return rows


def test_requires_gradio_6():
    assert int(gr.__version__.split(".")[0]) >= 6


@pytest.mark.usefixtures("fake_results")
def test_interface_builds_and_keeps_admin_endpoint():
    demo = app.gradio_interface()
    assert "/admin_evaluate" in demo.get_api_info()["named_endpoints"]


@pytest.mark.usefixtures("fake_results")
def test_get_leaderboard_columns_and_hides_test_user():
    frame = app.get_leaderboard()
    assert list(frame.columns) == [
        "submission time",
        "problem type",
        "user",
        "score",
        "full results",
    ]
    assert not frame["user"].str.contains(">test<").any()


@pytest.mark.usefixtures("fake_results")
def test_interface_publishes_leaderboard_endpoint():
    demo = app.gradio_interface()
    assert "/leaderboard" in demo.get_api_info()["named_endpoints"]


def test_interface_builds_with_only_test_rows(fake_results):
    fake_results[:] = [r for r in fake_results if r["user"] == "test"]
    app.gradio_interface()


def _leaderboard_view(demo):
    return next(
        fn.fn
        for fn in demo.fns.values()
        if fn.api_name == "leaderboard" and fn.fn is not None
    )


def test_refresh_keeps_filters(fake_results):
    demo = app.gradio_interface()
    view = _leaderboard_view(demo)
    columns = ["submission time", "problem type", "user", "score", "full results"]
    fake_results.append(
        {
            "submission_time": "2025-06-04 10:00:00",
            "problem_type": "geometrical",
            "user": "alice",
            "score": 0.95,
            "result_filename": "a2_results.json",
        }
    )
    update, _csv = view(columns, "alice", ["geometrical"])
    shown = update["value"].data
    assert len(shown) == 2
    assert set(shown["problem type"]) == {"geometrical"}


def test_interface_builds_with_no_rows(monkeypatch):
    columns = ["submission_time", "problem_type", "user", "score", "result_filename"]
    empty = datasets.Dataset.from_pandas(pd.DataFrame(columns=pd.Index(columns)))
    monkeypatch.setattr(app, "load_dataset", lambda *_a, **_k: empty)
    app.gradio_interface()


def test_constellaration_is_imported_from_src():
    import constellaration

    src = Path(app.__file__).resolve().parent.parent / "src"
    assert Path(constellaration.__file__).resolve().is_relative_to(src)

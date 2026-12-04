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

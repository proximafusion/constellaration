from pathlib import Path

import about
import app
import datasets
import gradio as gr
import pandas as pd
import pytest
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DatasetNotFoundError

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


@pytest.fixture
def missing_results(monkeypatch):
    def missing(*_a, **_k):
        raise DatasetNotFoundError("no such dataset")

    monkeypatch.setattr(app, "load_dataset", missing)


@pytest.mark.usefixtures("missing_results")
def test_get_leaderboard_empty_when_results_dataset_missing():
    frame = app.get_leaderboard()
    assert list(frame.columns) == app.LEADERBOARD_COLUMNS
    assert frame.empty


@pytest.mark.usefixtures("missing_results")
def test_interface_builds_when_results_dataset_missing():
    app.gradio_interface()


@pytest.mark.usefixtures("missing_results")
def test_missing_results_dataset_logs_access_warning(caplog):
    with caplog.at_level("WARNING"):
        app.get_leaderboard()
    assert about.results_repo in caplog.text
    assert "HF_TOKEN" in caplog.text


def test_empty_results_dataset_is_an_empty_board_without_warning(monkeypatch, caplog):
    def empty(*_a, **_k):
        raise EmptyDatasetError("no data files")

    monkeypatch.setattr(app, "load_dataset", empty)
    with caplog.at_level("WARNING"):
        frame = app.get_leaderboard()
    assert frame.empty
    assert list(frame.columns) == app.LEADERBOARD_COLUMNS
    assert "HF_TOKEN" not in caplog.text


@pytest.mark.usefixtures("fake_results")
def test_submit_dropdown_lists_five_problems():
    demo = app.gradio_interface()
    dropdown = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Dropdown) and b.label == "Problem Type"
    )
    assert [value for _label, value in dropdown.choices] == about.PROBLEM_TYPES


def test_get_leaderboard_reads_results_under_dev_versions(tmp_path, monkeypatch):
    """A `.dev` version directory must not turn the results into a dev split."""
    folder = tmp_path / "geometrical" / "0.4.1.dev40_gebb9fdba1"
    folder.mkdir(parents=True)
    (folder / "2025-06-01T10-00-00_alice_eval0.json").write_text(
        pd.DataFrame([ROWS[0]]).to_json(orient="records", lines=True)
    )
    monkeypatch.setattr(app, "results_repo", str(tmp_path))
    frame = app.get_leaderboard()
    assert list(frame["user"].str.contains("alice")) == [True]

import json

import datasets
import gradio as gr
import pandas as pd
import pytest
from datasets.exceptions import DatasetNotFoundError
from leaderboard.explore import boundary


def _result_file(tmp_path, problem_type):
    path = tmp_path / "x_results.json"
    path.write_text(
        json.dumps({"problem_type": problem_type, "boundary_json": "{}"}),
    )
    return str(path)


def test_mhd_stable_raises_not_implemented(monkeypatch, tmp_path):
    path = _result_file(tmp_path, "mhd_stable")
    monkeypatch.setattr(boundary, "read_result_from_hub", lambda _name: path)
    with pytest.raises(gr.Error, match="mhd_stable"):
        boundary.boundary_figure("x_results.json")


def test_boundary_figure_plots_the_result_boundary(monkeypatch, tmp_path):
    path = _result_file(tmp_path, "geometrical")
    monkeypatch.setattr(boundary, "read_result_from_hub", lambda _name: path)
    monkeypatch.setattr(boundary, "load_boundary", lambda raw: ("surface", raw))
    monkeypatch.setattr(boundary, "plot_surface", lambda surface: ("figure", surface))
    assert boundary.boundary_figure("x_results.json") == (
        "figure",
        ("surface", "{}"),
    )


def test_result_filenames_lists_results(monkeypatch):
    frame = pd.DataFrame({"result_filename": ["a_results.json", "b_results.json"]})
    monkeypatch.setattr(
        boundary,
        "load_dataset",
        lambda *_a, **_k: datasets.Dataset.from_pandas(frame),
    )
    assert boundary.result_filenames() == ["a_results.json", "b_results.json"]


def test_result_filenames_empty_dataset(monkeypatch):
    frame = pd.DataFrame(columns=pd.Index(["result_filename"]))
    monkeypatch.setattr(
        boundary,
        "load_dataset",
        lambda *_a, **_k: datasets.Dataset.from_pandas(frame),
    )
    assert boundary.result_filenames() == []


def test_result_filenames_wraps_load_errors(monkeypatch):
    def fail(*_a, **_k):
        raise ConnectionError("offline")

    monkeypatch.setattr(boundary, "load_dataset", fail)
    with pytest.raises(gr.Error, match="Could not load results"):
        boundary.result_filenames()


def test_result_filenames_empty_when_dataset_missing(monkeypatch):
    def missing(*_a, **_k):
        raise DatasetNotFoundError("no such dataset")

    monkeypatch.setattr(boundary, "load_dataset", missing)
    assert boundary.result_filenames() == []

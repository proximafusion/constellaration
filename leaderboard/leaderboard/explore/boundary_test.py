import json

import datasets
import gradio as gr
import pandas as pd
import pytest
from datasets.exceptions import DatasetNotFoundError

from leaderboard.explore import boundary

BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.1]],
    "z_sin": [[0.0, 0.0, 0.1]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


def _result_file(tmp_path, problem_type, design=None):
    path = tmp_path / "x_results.json"
    design = design if design is not None else {"boundary": BOUNDARY}
    path.write_text(
        json.dumps({"problem_type": problem_type, "boundary_json": json.dumps(design)}),
    )
    return str(path)


def test_mhd_stable_plots_first_design(monkeypatch, tmp_path):
    second = dict(BOUNDARY, r_cos=[[0.0, 2.0, 0.1]])
    designs = [{"boundary": BOUNDARY}, {"boundary": second}]
    path = _result_file(tmp_path, "mhd_stable", designs)
    monkeypatch.setattr(boundary, "read_result_from_hub", lambda _name: path)
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x_results.json")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


def test_finite_beta_plots_design_boundary(monkeypatch, tmp_path):
    design = {"boundary": BOUNDARY, "pressure": {"axis_pressure": 1e4}}
    path = _result_file(tmp_path, "max_beta", design)
    monkeypatch.setattr(boundary, "read_result_from_hub", lambda _name: path)
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x_results.json")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


def test_boundary_figure_plots_the_result_boundary(monkeypatch, tmp_path):
    path = _result_file(tmp_path, "geometrical")
    monkeypatch.setattr(boundary, "read_result_from_hub", lambda _name: path)
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x_results.json")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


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

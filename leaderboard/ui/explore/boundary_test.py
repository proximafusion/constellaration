import json

import gradio as gr
import pandas as pd
import pytest
from ui.explore import boundary

BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.1]],
    "z_sin": [[0.0, 0.0, 0.1]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


def _serve_result(monkeypatch, problem_type, design=None):
    design = design if design is not None else {"boundary": BOUNDARY}
    row = {"id": "x", "problem_type": problem_type, "design_sha256": "s"}
    monkeypatch.setattr(boundary, "load_results", lambda: pd.DataFrame([row]))
    monkeypatch.setattr(boundary, "load_design", lambda _p, _s: json.dumps(design))


def test_mhd_stable_plots_first_design(monkeypatch):
    second = dict(BOUNDARY, r_cos=[[0.0, 2.0, 0.1]])
    designs = [{"boundary": BOUNDARY}, {"boundary": second}]
    _serve_result(monkeypatch, "mhd_stable", designs)
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


def test_finite_beta_plots_design_boundary(monkeypatch):
    design = {"boundary": BOUNDARY, "pressure": {"axis_pressure": 1e4}}
    _serve_result(monkeypatch, "max_beta", design)
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


def test_boundary_figure_plots_the_result_boundary(monkeypatch):
    _serve_result(monkeypatch, "geometrical")
    plotted = []
    monkeypatch.setattr(boundary, "plot_surface", plotted.append)
    boundary.boundary_figure("x")
    (surface,) = plotted
    assert surface.r_cos.tolist() == BOUNDARY["r_cos"]


def test_result_ids_lists_results(monkeypatch):
    frame = pd.DataFrame(
        {
            "user": ["alice", "test", "bob"],
            "id": ["a", "t", "b"],
        }
    )
    monkeypatch.setattr(
        boundary,
        "load_results",
        lambda: frame,
    )
    assert boundary.result_ids() == ["a", "b"]


def test_result_ids_empty_dataset(monkeypatch):
    frame = pd.DataFrame(columns=pd.Index(["user", "id"]))
    monkeypatch.setattr(
        boundary,
        "load_results",
        lambda: frame,
    )
    assert boundary.result_ids() == []


def test_result_ids_wraps_load_errors(monkeypatch):
    def fail(*_a, **_k):
        raise ConnectionError("offline")

    monkeypatch.setattr(boundary, "load_results", fail)
    with pytest.raises(gr.Error, match="Could not load results"):
        boundary.result_ids()

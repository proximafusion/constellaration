"""The Boundary view: a leaderboard entry's plasma boundary in 3D."""

import json
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go
from evaluation import load_designs
from utils import load_results, read_result_from_hub

from constellaration.utils.visualization import plot_surface


def result_filenames() -> list[str]:
    """Every result file on the leaderboard, in dataset order."""
    try:
        frame = load_results()
    except Exception as e:
        raise gr.Error(f"Could not load results: {e}") from e
    if "result_filename" not in frame.columns:
        return []
    return frame.loc[frame["user"] != "test", "result_filename"].tolist()


def boundary_figure(result_filename: str) -> go.Figure:
    """The boundary of one result, drawn as a 3D surface.

    For mhd_stable, which takes a list of Designs, the first one is drawn.
    """
    data = json.loads(Path(read_result_from_hub(result_filename)).read_text())
    designs = load_designs(data["problem_type"], data["boundary_json"])
    return plot_surface(designs[0].boundary)

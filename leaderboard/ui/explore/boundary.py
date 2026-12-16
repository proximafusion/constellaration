"""The Boundary view: a leaderboard entry's plasma boundary in 3D."""

import gradio as gr
import plotly.graph_objects as go
from designs import load_design
from evaluation import load_designs
from utils import load_results

from constellaration.utils.visualization import plot_surface


def result_ids() -> list[str]:
    """Every result on the leaderboard, in dataset order."""
    try:
        frame = load_results()
    except Exception as e:
        raise gr.Error(f"Could not load results: {e}") from e
    if "id" not in frame.columns:
        return []
    return frame.loc[frame["user"] != "test", "id"].tolist()


def boundary_figure(result_id: str) -> go.Figure:
    """The boundary of one result, drawn as a 3D surface.

    For mhd_stable, which takes a list of Designs, the first one is drawn.
    """
    frame = load_results()
    [row] = frame.loc[frame["id"] == result_id].to_dict("records")
    design_json = load_design(row["problem_type"], row["design_sha256"])
    designs = load_designs(row["problem_type"], design_json)
    return plot_surface(designs[0].boundary)

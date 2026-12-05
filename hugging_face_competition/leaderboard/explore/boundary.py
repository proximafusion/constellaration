"""The Boundary view: a leaderboard entry's plasma boundary in 3D."""

import json
from pathlib import Path
from typing import cast

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from about import results_repo
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from evaluation import load_designs
from utils import read_result_from_hub

from constellaration.utils.visualization import plot_surface


def result_filenames() -> list[str]:
    """Every result file in the results dataset, in dataset order."""
    try:
        ds = load_dataset(results_repo, split="train", download_mode="force_redownload")
    except (DatasetNotFoundError, FileNotFoundError):
        # Missing, or private and HF_TOKEN can't read it (logged by the app).
        return []
    except Exception as e:
        raise gr.Error(f"Could not load results: {e}") from e
    frame = cast(pd.DataFrame, ds.to_pandas())
    if "result_filename" not in frame.columns:
        return []
    return frame["result_filename"].tolist()


def boundary_figure(result_filename: str) -> go.Figure:
    """The boundary of one result, drawn as a 3D surface.

    For mhd_stable, which takes a list of Designs, the first one is drawn.
    """
    data = json.loads(Path(read_result_from_hub(result_filename)).read_text())
    designs = load_designs(data["problem_type"], data["boundary_json"])
    return plot_surface(designs[0].boundary)

"""The Score history view: every boundary's metric across evaluator versions.

A boundary is a user's design for a problem (user, problem, design hash): the
key backfills re-run old designs under. Each version keeps the boundary's best
result, as backfills do. Every boundary of the problem is a faint line; the
highlighted entries' boundaries are drawn in colour on top.
"""

from typing import cast

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from packaging.version import InvalidVersion, Version
from ui.explore import pareto
from utils import latest_evaluations, load_results

_COLUMNS = ["boundary", "user", "version", "value", "feasible", "score", "id"]


def _version_order(version: str) -> tuple:
    """Parsed versions first, in version order; the rest after, as strings."""
    try:
        return (0, Version(version), "")
    except InvalidVersion:
        return (1, Version("0"), version)


def boundary_key(row) -> str:
    return f"{row['user']}/{row['design_sha256']}"


def results(problem: str) -> pd.DataFrame:
    """The problem's results, without test users."""
    try:
        frame = load_results()
    except Exception as e:
        raise gr.Error(f"Could not load results: {e}") from e
    if "problem_type" not in frame.columns:
        return frame
    keep = (frame["problem_type"] == problem) & (frame["user"] != "test")
    return cast(pd.DataFrame, frame[keep])


def history_points(frame: pd.DataFrame, problem: str, metric: str) -> pd.DataFrame:
    """One row per boundary and version, versions in order within a boundary.

    Columns: boundary, user, version, value, feasible, score, id.
    """
    rows = frame[frame["problem_type"] == problem] if len(frame) else frame
    rows = cast(pd.DataFrame, rows)
    out = []
    for _, r in latest_evaluations(rows).iterrows():
        value, feasible = pareto.entry_value(r, problem, metric)
        out.append(
            {
                "boundary": boundary_key(r),
                "user": r["user"],
                "version": str(r.get("evaluator_version") or "unknown"),
                "value": value,
                "feasible": feasible,
                "score": float(cast(float, r["score"])),
                "id": r["id"],
            }
        )
    data = pd.DataFrame(out, columns=pd.Index(_COLUMNS))
    best = data.sort_values("score").drop_duplicates(
        ["boundary", "version"], keep="last"
    )
    order = best["version"].map(_version_order)
    best = best.assign(_order=order).sort_values(["boundary", "_order"], kind="stable")
    return best.drop(columns="_order").reset_index(drop=True)


def _versions(data: pd.DataFrame) -> list[str]:
    return sorted(data["version"].unique(), key=_version_order)


def history_figure(
    frame: pd.DataFrame, problem: str, metric: str, highlight: list[str] | None = None
) -> go.Figure:
    """Every boundary of `problem` as a faint line; highlighted entries' in colour."""
    data = history_points(frame, problem, metric).dropna(subset=["value"])
    if data.empty:
        return pareto._empty("No results for this problem yet.")
    ids = frame.set_index("id")
    picked = [i for i in highlight or [] if i in ids.index]
    picked_boundaries = {boundary_key(ids.loc[i]): i for i in picked}
    figure = go.Figure()
    # One trace for every faint line, split by None gaps: fast with many lines.
    xs, ys, texts = [], [], []
    for key, line in data.groupby("boundary", sort=False):
        if key in picked_boundaries:
            continue
        xs += [*line["version"], None]
        ys += [*line["value"], None]
        texts += [*line["id"], None]
    figure.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            text=texts,
            mode="lines+markers",
            line={"color": "rgba(128,128,128,0.3)", "width": 1},
            marker={"color": "rgba(128,128,128,0.4)", "size": 4},
            name="All boundaries",
            hovertemplate="%{text}<br>%{x}: %{y}<extra></extra>",
        )
    )
    for key, result_id in picked_boundaries.items():
        line = data[data["boundary"] == key]
        figure.add_trace(
            go.Scatter(
                x=line["version"],
                y=line["value"],
                text=line["id"],
                mode="lines+markers",
                line={"width": 3},
                marker={
                    "size": 10,
                    "symbol": ["circle" if f else "x" for f in line["feasible"]],
                },
                name=result_id,
                hovertemplate="%{text}<br>%{x}: %{y}<extra></extra>",
            )
        )
    figure.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=_versions(data),
        title="Evaluator version",
    )
    figure.update_yaxes(title=metric)
    figure.update_layout(legend={"orientation": "h", "y": -0.2})
    return figure

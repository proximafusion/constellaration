"""The Pareto front view: leaderboard results plotted on two chosen metrics.

Each problem exposes the metrics its results store (`METRICS`). A metric is
either per entry (one value per result) or per design (one value per design of
an mhd_stable entry). When both axes are per-design, every design is a point;
otherwise every entry is, and per-design metrics become the entry's best value
over its feasible designs (over all of them if none is feasible).

The front is the set of feasible, non-dominated points after filtering, under
the directions chosen for each axis.
"""

import math
from dataclasses import dataclass
from typing import Any, cast

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from utils import latest_evaluations, load_results

MAX = "Max"
MIN = "Min"


@dataclass(frozen=True)
class Metric:
    label: str
    maximize: bool
    per_design: bool = False

    @property
    def default_direction(self) -> str:
        return MAX if self.maximize else MIN


@dataclass(frozen=True)
class Axis:
    metric: str
    direction: str
    lower: float | None = None
    upper: float | None = None


VIOLATION = "Constraint violation"
SCORE = "Score"
LGRADB = "L∇B (min normalized magnetic gradient scale length)"

_ENTRY_VIOLATION = Metric(VIOLATION, maximize=False)
_SCORE = Metric(SCORE, maximize=True)

METRICS: dict[str, dict[str, Metric]] = {
    "geometrical": {
        "Max elongation": Metric("Max elongation", maximize=False),
        VIOLATION: _ENTRY_VIOLATION,
        SCORE: _SCORE,
    },
    "simple_to_build": {
        LGRADB: Metric(LGRADB, maximize=True),
        VIOLATION: _ENTRY_VIOLATION,
        SCORE: _SCORE,
    },
    "max_beta": {
        "Volume-averaged β": Metric("Volume-averaged β", maximize=True),
        VIOLATION: _ENTRY_VIOLATION,
        SCORE: _SCORE,
    },
    "simple_to_build_finite_beta": {
        LGRADB: Metric(LGRADB, maximize=True),
        VIOLATION: _ENTRY_VIOLATION,
        SCORE: _SCORE,
    },
    "mhd_stable": {
        LGRADB: Metric(LGRADB, maximize=True, per_design=True),
        "Aspect ratio": Metric("Aspect ratio", maximize=False, per_design=True),
        VIOLATION: Metric(VIOLATION, maximize=False, per_design=True),
        SCORE: _SCORE,
    },
}

# Default (x, y) per problem.
DEFAULT_AXES: dict[str, tuple[str, str]] = {
    "geometrical": (VIOLATION, "Max elongation"),
    "simple_to_build": (VIOLATION, LGRADB),
    "max_beta": (VIOLATION, "Volume-averaged β"),
    "simple_to_build_finite_beta": (VIOLATION, LGRADB),
    "mhd_stable": ("Aspect ratio", LGRADB),
}

PROBLEMS = list(METRICS)
DEFAULT_PROBLEM = "mhd_stable"

# Readable on both the white and the navy page; the plot opts out of the dark
# theme's trace recolouring (PLOT_OWN_COLORS_CLASS) so these keep their meaning.
FEASIBLE_COLOR = "#3B82F6"
INFEASIBLE_COLOR = "#E5484D"
FRONT_COLOR = "#6293A0"
MATCH_FRONT_COLOR = "#143F5F"
MATCH_OUTLINE_COLOR = "#00102E"


def pareto_mask(points: np.ndarray, maximize: tuple[bool, bool]) -> np.ndarray:
    """Which rows of an (n, 2) array no other row dominates.

    A row dominates another when it is at least as good on both axes and better
    on one. Duplicate rows don't dominate each other, so both stay on the front.
    """
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    signs = np.array([-1.0 if m else 1.0 for m in maximize])
    costs = points * signs  # lower is better on every axis
    no_worse = np.all(costs[:, None, :] <= costs[None, :, :], axis=2)
    better = np.any(costs[:, None, :] < costs[None, :, :], axis=2)
    dominates = no_worse & better  # [i, j]: i dominates j
    return ~dominates.any(axis=0)


def in_bounds(
    values: pd.Series,
    lower: float | None,
    upper: float | None,
) -> pd.Series:
    """Inclusive bounds; a missing bound doesn't filter. Inverted bounds are
    ignored (the caller warns)."""
    if lower is not None and upper is not None and lower > upper:
        return pd.Series(True, index=values.index)
    keep = pd.Series(True, index=values.index)
    if lower is not None:
        keep &= values >= lower
    if upper is not None:
        keep &= values <= upper
    return keep


def axis_ranges(
    frame: pd.DataFrame, problem: str, x: str, y: str
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The (min, max) of the plotted x and y values, or None with no points."""
    data = points(frame, problem, x, y)
    if data.empty:
        return None
    return (
        (_to_float(data["x"].min()), _to_float(data["x"].max())),
        (_to_float(data["y"].min()), _to_float(data["y"].max())),
    )


def _to_float(value: Any) -> float:
    """float() of a pandas scalar; pandas-stubs types these too broadly."""
    return float(value)


def _single_values(row: pd.Series, metric: str) -> float:
    if metric == SCORE:
        return _to_float(row["score"])
    if metric == VIOLATION:
        return _to_float(row["feasibility"])
    return _to_float(row["objective"])


def _design_values(row: pd.Series) -> pd.DataFrame:
    """Per-design metrics of one mhd_stable row."""
    objectives = row.get("objectives")
    violations = row.get("feasibilities")
    objectives = [] if objectives is None else list(objectives)
    violations = [] if violations is None else list(violations)
    records = []
    for objective, violation in zip(objectives, violations):
        lgradb, aspect = (o["value"] for o in objective)
        records.append({LGRADB: lgradb, "Aspect ratio": aspect, VIOLATION: violation})
    return pd.DataFrame(records, columns=pd.Index([LGRADB, "Aspect ratio", VIOLATION]))


def entry_value(row: pd.Series, problem: str, metric: str) -> tuple[float, bool]:
    """One entry's value of `metric`, and whether the entry is feasible.

    For mhd_stable, a per-design metric is the best value over the feasible
    designs (over all of them if none is feasible).
    """
    if problem != "mhd_stable":
        return _single_values(row, metric), _to_float(row["feasibility"]) <= 0
    designs = _design_values(row)
    feasible = designs[VIOLATION] <= 0
    any_feasible = bool(feasible.any())
    if metric == SCORE:
        return _to_float(row["score"]), any_feasible
    pool = designs[feasible] if any_feasible else designs
    if len(pool) == 0:
        return math.nan, any_feasible
    best = (
        pool[metric].max() if METRICS[problem][metric].maximize else pool[metric].min()
    )
    return _to_float(best), any_feasible


def points(frame: pd.DataFrame, problem: str, x: str, y: str) -> pd.DataFrame:
    """One row per plotted point: columns x, y, feasible, user, time."""
    metrics = METRICS[problem]
    rows = frame[frame["problem_type"] == problem] if len(frame) else frame
    per_design = metrics[x].per_design and metrics[y].per_design
    out = []
    for _, row in rows.iterrows():
        meta = {"user": row.get("user"), "time": row.get("submission_time")}
        if problem == "mhd_stable" and per_design:
            designs = _design_values(row)
            feasible = designs[VIOLATION] <= 0
            for (_, d), f in zip(designs.iterrows(), feasible):
                out.append({"x": d[x], "y": d[y], "feasible": bool(f), **meta})
            continue
        x_value, feasible = entry_value(row, problem, x)
        y_value, _ = entry_value(row, problem, y)
        out.append({"x": x_value, "y": y_value, "feasible": feasible, **meta})
    result = pd.DataFrame(out, columns=pd.Index(["x", "y", "feasible", "user", "time"]))
    return result.dropna(subset=["x", "y"]).reset_index(drop=True)


def _empty(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def matches(users: pd.Series, query: str | None) -> pd.Series:
    """Which users contain `query`, ignoring case. An empty query matches none."""
    query = (query or "").strip().lower()
    if not query:
        return pd.Series(False, index=users.index)
    return users.fillna("").astype(str).str.lower().str.contains(query, regex=False)


def _front_trace(
    data: pd.DataFrame, maximize: tuple[bool, bool], name: str, line: dict
) -> go.Scatter | None:
    """The step line through the feasible, non-dominated rows of `data`."""
    feasible = cast(pd.DataFrame, data[data["feasible"].astype(bool)])
    if feasible.empty:
        return None
    mask = pareto_mask(feasible[["x", "y"]].to_numpy(), maximize)
    front = cast(pd.DataFrame, feasible[mask])
    # Corners of the step line sit on points both neighbours dominate, so the
    # line bounds the region the front attains.
    front = front.sort_values("x")
    return go.Scatter(
        x=front["x"],
        y=front["y"],
        mode="lines",
        line={"shape": "vh" if maximize[0] else "hv", **line},
        name=name,
        hoverinfo="skip",
    )


def pareto_figure(
    frame: pd.DataFrame,
    problem: str,
    x: Axis,
    y: Axis,
    highlight: str | None = None,
) -> go.Figure:
    """Scatter the problem's results on two axes and draw their Pareto front.

    With `highlight`, points whose user contains it are outlined on top, and
    their own front is drawn next to everyone's.
    """
    data = points(frame, problem, x.metric, y.metric)
    keep = in_bounds(cast(pd.Series, data["x"]), x.lower, x.upper) & in_bounds(
        cast(pd.Series, data["y"]), y.lower, y.upper
    )
    data = cast(pd.DataFrame, data[keep]).reset_index(drop=True)
    if data.empty:
        return _empty("No results match these filters.")

    maximize = (x.direction == MAX, y.direction == MAX)
    feasible = cast(pd.Series, data["feasible"]).to_numpy(dtype=bool)

    figure = go.Figure()
    hover = (
        "%{customdata[0]}<br>%{customdata[1]}<br>"
        f"{x.metric}: %{{x:.4g}}<br>{y.metric}: %{{y:.4g}}<extra></extra>"
    )
    # Plotly draws traces in order, bottom to top: everyone's points, then the
    # search's points, then the fronts. Infeasible traces start hidden;
    # clicking their legend entry shows them.
    matched = matches(cast(pd.Series, data["user"]), highlight).to_numpy(dtype=bool)
    label = (highlight or "").strip()
    match_marker = {"size": 12, "line": {"color": MATCH_OUTLINE_COLOR, "width": 1.5}}
    for name, mask, color, opacity, visible, extra in (
        ("Infeasible", ~feasible, INFEASIBLE_COLOR, 0.4, "legendonly", {}),
        ("Feasible", feasible, FEASIBLE_COLOR, 1.0, True, {}),
        (
            f"Infeasible ({label})",
            matched & ~feasible,
            INFEASIBLE_COLOR,
            1.0,
            "legendonly",
            match_marker,
        ),
        (
            f"Feasible ({label})",
            matched & feasible,
            FEASIBLE_COLOR,
            1.0,
            True,
            match_marker,
        ),
    ):
        subset = cast(pd.DataFrame, data[mask])
        if subset.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=subset["x"],
                y=subset["y"],
                mode="markers",
                name=name,
                visible=visible,
                marker={"color": color, "size": 9, "opacity": opacity, **extra},
                customdata=subset[["user", "time"]].to_numpy(),
                hovertemplate=hover,
            )
        )
    for trace in (
        _front_trace(data, maximize, "Pareto front", {"color": FRONT_COLOR}),
        _front_trace(
            cast(pd.DataFrame, data[matched]),
            maximize,
            f"Pareto front ({label})",
            {"color": MATCH_FRONT_COLOR, "dash": "dash", "width": 1.5},
        )
        if matched.any()
        else None,
    ):
        if trace is not None:
            figure.add_trace(trace)
    figure.update_layout(
        xaxis_title=f"{x.metric} ({x.direction.lower()})",
        yaxis_title=f"{y.metric} ({y.direction.lower()})",
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def traces(figure: go.Figure) -> list[Any]:
    """The figure's traces (plotly's stubs type `figure.data` loosely)."""
    return list(cast(Any, figure).data)


def leaderboard_results() -> pd.DataFrame:
    """The latest evaluation of every non-test submission."""
    try:
        frame = load_results()
    except Exception as e:
        raise gr.Error(f"Could not load results: {e}") from e
    if frame.empty or "problem_type" not in frame.columns:
        return frame
    return latest_evaluations(cast(pd.DataFrame, frame[frame["user"] != "test"]))


UNKNOWN_VERSION = "unknown"


def _versions(frame: pd.DataFrame) -> pd.Series:
    """Each row's evaluator version, as the Leaderboard tab shows it."""
    if "evaluator_version" not in frame.columns:
        return pd.Series(UNKNOWN_VERSION, index=frame.index)
    versions = cast(pd.Series, frame["evaluator_version"])
    return versions.fillna(UNKNOWN_VERSION).astype(str)


def filter_versions(frame: pd.DataFrame, versions: list[str] | None) -> pd.DataFrame:
    """Rows scored on one of `versions`; every row when none are selected."""
    if not versions:
        return frame
    return cast(pd.DataFrame, frame[_versions(frame).isin(versions)])


def version_choices(frame: pd.DataFrame, current: str) -> list[str]:
    """The versions in `frame` plus `current`, newest-looking first."""
    return sorted(set(_versions(frame)) | {current}, reverse=True)

"""The Explore tab's layout and events.

Nothing here touches the results dataset while the app is built: the Boundary
picker and the Pareto front are filled when the Explore tab is first selected.
To add a visualization, add a module next to `boundary.py` and a sub-tab below;
give its plots `elem_classes=[PLOT_CLASS]` so they follow dark mode.
"""

import math
from dataclasses import dataclass
from typing import Any

import gradio as gr
from ui.display.theme import PLOT_CLASS, PLOT_OWN_COLORS_CLASS
from ui.explore import boundary, history, pareto
from version import CONSTELLARATION_VERSION


def explore_tab() -> gr.Tab:
    """Render the Explore tab in the current Blocks context and return it."""
    with gr.Tab("🔍 Explore") as explore:
        front = _pareto_tab()
        with gr.Tab("Boundary visualizer"), gr.Row():
            with gr.Column():
                # Filled on first visit; custom values let `/boundary` API
                # callers pass any result file before that.
                picker = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="Choose a leaderboard entry",
                    allow_custom_value=True,
                )
                reload_button = gr.Button(value="Reload")
            with gr.Column():
                plot = gr.Plot(
                    label="Boundary", show_label=False, elem_classes=[PLOT_CLASS]
                )
        with gr.Tab("Score history"):
            history_plot = gr.Plot(
                label="Score history", show_label=False, elem_classes=[PLOT_CLASS]
            )
            with gr.Row():
                history_problem = gr.Dropdown(
                    choices=pareto.PROBLEMS,
                    value=pareto.DEFAULT_PROBLEM,
                    label="Problem",
                )
                metric = gr.Dropdown(
                    choices=list(pareto.METRICS[pareto.DEFAULT_PROBLEM]),
                    value=pareto.SCORE,
                    label="Metric",
                )
                history_reload = gr.Button(value="Reload")
            highlight = gr.Dropdown(
                choices=[],
                value=[],
                multiselect=True,
                allow_custom_value=True,
                label="Highlight entries",
            )

    def first_visit():
        names = boundary.result_ids()
        return gr.update(choices=names, value=names[0] if names else None)

    def draw(result_id):
        if not result_id:
            return None
        return boundary.boundary_figure(result_id)

    # Selecting a value fires the picker's change event, which draws it.
    def change_history_problem(problem):
        entries = history.results(problem)
        ids = entries["id"].tolist() if "id" in entries.columns else []
        return (
            gr.update(choices=list(pareto.METRICS[problem]), value=pareto.SCORE),
            gr.update(choices=ids, value=[]),
        )

    def draw_history(problem, metric, highlight):
        if metric not in pareto.METRICS[problem]:
            return gr.skip()  # The problem just changed; its metrics are on the way.
        return history.history_figure(
            history.results(problem), problem, metric, highlight
        )

    explore.select(first_visit, outputs=picker, api_visibility="private")
    front.refresh(explore.select, fill=True)
    history_inputs = [history_problem, metric, highlight]
    for event in (explore.select, history_problem.change):
        event(
            change_history_problem,
            inputs=history_problem,
            outputs=[metric, highlight],
            api_visibility="private",
        ).then(
            draw_history,
            inputs=history_inputs,
            outputs=history_plot,
            api_visibility="private",
        )
    for event in (metric.input, highlight.input):
        event(
            draw_history,
            inputs=history_inputs,
            outputs=history_plot,
            api_visibility="private",
        )
    history_reload.click(
        draw_history,
        inputs=history_inputs,
        outputs=history_plot,
        api_name="score_history",
    )
    picker.change(draw, inputs=picker, outputs=plot, api_name="boundary")
    reload_button.click(draw, inputs=picker, outputs=plot, api_visibility="private")
    return explore


@dataclass
class _Pareto:
    inputs: list[Any]
    plot: gr.Plot
    draw: Any
    refresh: Any


def _axis_controls(name: str, metrics: dict[str, pareto.Metric], default: str):
    with gr.Group():
        with gr.Row():
            metric = gr.Dropdown(
                choices=list(metrics), value=default, label=f"{name} axis"
            )
            direction = gr.Radio(
                choices=[pareto.MAX, pareto.MIN],
                value=metrics[default].default_direction,
                label="Direction",
            )
        # Ranges are set from the data on first visit and on every metric change.
        lower = gr.Slider(label="Lower bound", interactive=True)
        upper = gr.Slider(label="Upper bound", interactive=True)
    return metric, direction, lower, upper


def draw_pareto(
    problem,
    x_metric,
    x_dir,
    x_lo,
    x_hi,
    y_metric,
    y_dir,
    y_lo,
    y_hi,
    search="",
    versions=None,
):
    """The Pareto figure for the controls' values."""
    axes = []
    for name, (metric, direction, lower, upper) in (
        ("X", (x_metric, x_dir, x_lo, x_hi)),
        ("Y", (y_metric, y_dir, y_lo, y_hi)),
    ):
        if metric not in pareto.METRICS[problem]:
            return gr.skip()  # The problem just changed; new metrics are on the way.
        if lower is not None and upper is not None and lower > upper:
            gr.Warning(f"{name} lower bound is above its upper bound; not filtering.")
        axes.append(pareto.Axis(metric, direction, lower, upper))
    results = pareto.filter_versions(pareto.leaderboard_results(), versions)
    figure = pareto.pareto_figure(results, problem, *axes, highlight=search)
    searched = (search or "").strip()
    if searched and not any(
        (t.name or "").endswith(f"({searched})") for t in pareto.traces(figure)
    ):
        gr.Info(f"No results from a user matching '{searched}'.")
    return figure


# Bounds move in steps of 0.01, so they print to 2 decimal places.
STEP = 0.01


def _bound_sliders(low: float, high: float) -> tuple[dict, dict]:
    """Lower and upper sliders over [low, high] rounded outward to 2DP, set to
    the full range."""
    low = math.floor(round(low / STEP, 6)) * STEP
    high = math.ceil(round(high / STEP, 6)) * STEP
    low, high = round(low, 2), round(high, 2)
    if high <= low:  # One distinct value: give the sliders some width.
        high = round(low + STEP, 2)
    return (
        gr.update(minimum=low, maximum=high, step=STEP, value=low),
        gr.update(minimum=low, maximum=high, step=STEP, value=high),
    )


def reset_bounds(problem, x_metric, y_metric, versions=None):
    """Bound sliders spanning the data, set to the full range (no filter)."""
    metrics = pareto.METRICS[problem]
    if x_metric not in metrics or y_metric not in metrics:
        return (gr.skip(),) * 4
    results = pareto.filter_versions(pareto.leaderboard_results(), versions)
    ranges = pareto.axis_ranges(results, problem, x_metric, y_metric)
    if ranges is None:
        return _bound_sliders(0, 1) * 2
    (x_lo, x_hi), (y_lo, y_hi) = ranges
    return (*_bound_sliders(x_lo, x_hi), *_bound_sliders(y_lo, y_hi))


def _pareto_tab() -> _Pareto:
    first = pareto.DEFAULT_PROBLEM
    metrics = pareto.METRICS[first]
    default_x, default_y = pareto.DEFAULT_AXES[first]
    with gr.Tab("Pareto front"):
        search = gr.Textbox(
            label="Search by user",
            placeholder="Highlight a user's results and their own Pareto front",
        )
        # Plot full width on top; controls below so the plot gets the room.
        plot = gr.Plot(
            label="Pareto front",
            show_label=False,
            elem_classes=[PLOT_CLASS, PLOT_OWN_COLORS_CLASS],
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=200):
                problem = gr.Dropdown(
                    choices=pareto.PROBLEMS, value=first, label="Problem"
                )
                # Choices are filled from the data on first visit and reload.
                # A checkbox group like the Leaderboard's filter: Gradio's
                # multiselect dropdown arrow doesn't open its list.
                version = gr.CheckboxGroup(
                    choices=[CONSTELLARATION_VERSION],
                    value=[CONSTELLARATION_VERSION],
                    label="Version",
                    info="None selected shows all versions",
                )
                reload_button = gr.Button(value="Reload")
            with gr.Column(scale=2):
                x = _axis_controls("X", metrics, default_x)
            with gr.Column(scale=2):
                y = _axis_controls("Y", metrics, default_y)
    inputs = [problem, *x, *y, search, version]
    bounds = [x[2], x[3], y[2], y[3]]

    def change_problem(problem):
        choices = list(pareto.METRICS[problem])
        default_x, default_y = pareto.DEFAULT_AXES[problem]
        return (
            gr.update(choices=choices, value=default_x),
            gr.update(choices=choices, value=default_y),
        )

    def change_direction(problem, metric):
        found = pareto.METRICS[problem].get(metric)
        return found.default_direction if found else gr.skip()

    def fill_versions(selected):
        choices = pareto.version_choices(
            pareto.leaderboard_results(), CONSTELLARATION_VERSION
        )
        return gr.update(choices=choices, value=selected)

    def refresh(event, fill=False):
        """Reset the bound sliders to the data, then redraw."""
        if fill:
            event = event(
                fill_versions,
                inputs=version,
                outputs=version,
                api_visibility="private",
            ).then
        event(
            reset_bounds,
            inputs=[problem, x[0], y[0], version],
            outputs=bounds,
            api_visibility="private",
        ).then(draw_pareto, inputs=inputs, outputs=plot, api_visibility="private")

    problem.change(
        change_problem, inputs=problem, outputs=[x[0], y[0]], api_visibility="private"
    )
    for metric, direction, lower, upper in (x, y):
        metric.change(
            change_direction,
            inputs=[problem, metric],
            outputs=direction,
            api_visibility="private",
        )
        refresh(metric.change)
        direction.change(
            draw_pareto, inputs=inputs, outputs=plot, api_visibility="private"
        )
        # Redraw only once a slider is let go (or its box is edited).
        for slider in (lower, upper):
            slider.release(
                draw_pareto, inputs=inputs, outputs=plot, api_visibility="private"
            )
    # Enter or leaving the box, not every keystroke.
    search.submit(draw_pareto, inputs=inputs, outputs=plot, api_visibility="private")
    search.blur(draw_pareto, inputs=inputs, outputs=plot, api_visibility="private")
    refresh(version.input)
    refresh(reload_button.click, fill=True)
    return _Pareto(inputs, plot, draw_pareto, refresh)

"""The Explore tab's layout and events.

Nothing here touches the results dataset while the app is built: the Boundary
picker is filled when the Explore tab is first selected. To add a
visualization, add a module next to `boundary.py` and a sub-tab below; give its
plots `elem_classes=[PLOT_CLASS]` so they follow dark mode.
"""

import gradio as gr

from leaderboard.display.theme import PLOT_CLASS
from leaderboard.explore import boundary


def explore_tab() -> gr.Tab:
    """Render the Explore tab in the current Blocks context and return it."""
    with gr.Tab("🔍 Explore") as explore:
        with gr.Tab("Boundary"):
            with gr.Row():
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

    def first_visit():
        names = boundary.result_filenames()
        return gr.update(choices=names, value=names[0] if names else None)

    def draw(result_filename):
        if not result_filename:
            return None
        return boundary.boundary_figure(result_filename)

    # Selecting a value fires the picker's change event, which draws it.
    explore.select(first_visit, outputs=picker, api_visibility="private")
    picker.change(draw, inputs=picker, outputs=plot, api_name="boundary")
    reload_button.click(draw, inputs=picker, outputs=plot, api_visibility="private")
    return explore

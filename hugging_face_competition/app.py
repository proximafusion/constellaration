import json
import threading
from pathlib import Path

import gradio as gr
import pandas as pd
from about import PROBLEM_TYPES, results_repo
from datasets import load_dataset
from evaluation import evaluate_problem, load_boundary
from gradio_leaderboard import Leaderboard
from huggingface_hub import HfApi
from submit import submit_boundary
from utils import (
    make_boundary_clickable,
    make_user_clickable,
    read_result_from_hub,
    read_submission_from_hub,
    write_results,
)
from visualize import make_visual


def evaluate_boundary(filename):
    print(filename)
    local_path = read_submission_from_hub(filename)
    with Path(local_path).open("r") as f:
        raw = f.read()
        data_dict = json.loads(raw)

    try:
        result = evaluate_problem(data_dict["problem_type"], local_path)
    except Exception as e:
        raise gr.Error(
            f"Evaluation failed: {e}. No results written to results dataset."
        )

    write_results(data_dict, result)
    return


_admin_eval_lock = threading.Lock()

DATASET_URL = "https://huggingface.co/datasets/proxima-fusion/constellaration"


def admin_evaluate(filename, hf_token):
    # Re-run evaluation for an existing submission.
    # Restricted to proxima-fusion org admins.
    try:
        orgs = HfApi(token=hf_token).whoami()["orgs"]
    except Exception:
        raise gr.Error("Invalid token.")
    if not any(
        o["name"] == "proxima-fusion" and o.get("roleInOrg") == "admin" for o in orgs
    ):
        raise gr.Error("Not authorized.")
    read_submission_from_hub(filename)  # fail fast if the file does not exist

    def run():
        with _admin_eval_lock:
            try:
                evaluate_boundary(filename)
                print(f"Admin evaluation finished: {filename}")
            except Exception as e:
                print(f"Admin evaluation failed for {filename}: {e}")

    threading.Thread(target=run, daemon=True).start()
    return f"Evaluation started for {filename}"


def get_leaderboard() -> pd.DataFrame:
    ds = load_dataset(results_repo, split="train", download_mode="force_redownload")
    full_df = pd.DataFrame(ds)
    full_df["full results"] = (
        full_df["result_filename"]
        .apply(lambda x: make_boundary_clickable(x))
        .astype(str)
    )

    full_df = full_df.rename(
        columns={"submission_time": "submission time", "problem_type": "problem type"},
    )
    columns = ["submission time", "problem type", "user", "score", "full results"]
    to_show = pd.DataFrame(full_df.loc[full_df["user"] != "test", columns])
    to_show["user"] = (
        to_show["user"].apply(lambda x: make_user_clickable(x)).astype(str)
    )

    return to_show


def show_output_box(message):
    return gr.update(value=message, visible=True)


def gradio_interface() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown("## Welcome to the ConStellaration Boundary Leaderboard!")
        with gr.Tabs(elem_classes="tab-buttons"):
            with gr.TabItem("🚀 Leaderboard", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown("# Boundary Design Leaderboard")

                leaderboard_table = Leaderboard(
                    value=get_leaderboard(),
                    datatype=["date", "str", "html", "number", "html"],
                    select_columns=[
                        "submission time",
                        "problem type",
                        "user",
                        "score",
                        "full results",
                    ],
                    search_columns=["submission time", "score", "user"],
                    # hide_columns=["result_filename", "submission_filename",
                    #     "objective", "minimize_objective", "boundary_json",
                    #     "evaluated"],
                    filter_columns=["problem type"],
                    render=True,
                )
                leaderboard_timer = gr.Timer(60)
                leaderboard_timer.tick(get_leaderboard, outputs=leaderboard_table)
                demo.load(get_leaderboard, outputs=leaderboard_table)

                gr.Markdown(
                    "For the `geometrical` and `simple_to_build`, the scores are "
                    "bounded between 0.0 and 1.0, where 1.0 is the best possible "
                    "score. For the `mhd_stable` multi-objective problem, the score "
                    "is unbounded with a undefined maximum score."
                )

            with gr.TabItem("❔About", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown(
                    f"""
                    ## About This Challenge

                    **Welcome to the ConStellaration Leaderboard**, a community-driven
                    effort to accelerate fusion energy research using machine learning.

                    In collaboration with [Proxima
                    Fusion](https://www.proximafusion.com/), we're inviting the ML and
                    physics communities to optimize plasma configurations for
                    stellarators—a class of fusion reactors that offer steady-state
                    operation and strong stability advantages over tokamaks.

                    This leaderboard tracks submissions to a series of open benchmark
                    tasks focused on:

                    - **Geometrically optimized stellarators**
                    - **Simple-to-build quasi-isodynamic (QI) stellarators**
                    - **Multi-objective, MHD-stable QI stellarators**

                    Participants are encouraged to build surrogate models, optimize
                    plasma boundaries, and explore differentiable design pipelines that
                    could replace or accelerate slow traditional solvers like VMEC++.

                    ### Why It Matters

                    Fusion promises clean, abundant, zero-carbon energy. But designing
                    stellarators is computationally intense and geometrically complex.
                    With open datasets, reference baselines, and your contributions, we
                    can reimagine this process as fast, iterative, and ML-native.

                    ### How to Participate

                    - Clone the [ConStellaration dataset]({DATASET_URL})
                    - Build or train your model on the provided QI equilibria
                    - Submit your predicted boundaries and results here to benchmark
                      against others
                    - Join the discussion and help expand the frontier of fusion
                      optimization

                    Let's bring fusion down to Earth—together.

                """
                )

                # dropdown = gr.Dropdown(choices=filenames, label="Choose a file")
                # plot_output = gr.Plot()

            with gr.TabItem("🔍 Visualize", elem_id="boundary-benchmark-tab-table"):
                ds = load_dataset(
                    results_repo, split="train", download_mode="force_redownload"
                )
                full_df = pd.DataFrame(ds)
                filenames = full_df["result_filename"].to_list()
                with gr.Row():
                    with gr.Column():
                        dropdown = gr.Dropdown(
                            choices=filenames,
                            label="Choose a leaderboard entry",
                            value=filenames[0],
                        )
                        rld_btn = gr.Button(value="Reload")

                    with gr.Column():
                        plot = gr.Plot()

                def get_boundary_vis(selected_file):
                    local_path = read_result_from_hub(selected_file)
                    with Path(local_path).open("r") as f:
                        raw = f.read()
                        data_dict = json.loads(raw)
                        boundary_json = data_dict["boundary_json"]

                    if data_dict["problem_type"] == "mhd_stable":
                        raise gr.Error(
                            "Sorry this isn't implemented for mhd_stable "
                            "submissions yet!"
                        )
                    else:
                        boundary = load_boundary(boundary_json)

                    vis = make_visual(boundary)
                    return vis

                demo.load(get_boundary_vis, dropdown, plot)
                rld_btn.click(get_boundary_vis, dropdown, plot)

            with gr.TabItem("✉️ Submit", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown(
                    """
                # Plasma Boundary Evaluation Submission
                Upload your plasma boundary JSON and select the problem type to get your
                score.
                """
                )
                filename = gr.State(value=None)
                eval_state = gr.State(value=None)
                user_state = gr.State(value=None)

                # gr.LoginButton()

                with gr.Row():
                    with gr.Column():
                        problem_type = gr.Dropdown(PROBLEM_TYPES, label="Problem Type")
                        username_input = gr.Textbox(
                            label="Username",
                            placeholder="Enter your Hugging Face username",
                            info="This will be displayed on the leaderboard.",
                        )
                    with gr.Column():
                        boundary_file = gr.File(label="Boundary JSON File (.json)")

                username_input.change(
                    fn=lambda x: x if x.strip() else None,
                    inputs=username_input,
                    outputs=user_state,
                )

                submit_btn = gr.Button("Evaluate")
                message = gr.Textbox(label="Status", lines=1, visible=False)
                # help message
                gr.Markdown(
                    "If you have issues with submission or using the leaderboard, "
                    "please start a discussion in the Community tab of this Space."
                )

                submit_btn.click(
                    submit_boundary,
                    inputs=[problem_type, boundary_file, user_state],
                    outputs=[message, filename],
                ).then(
                    fn=show_output_box,
                    inputs=[message],
                    outputs=[message],
                ).then(
                    fn=evaluate_boundary, inputs=[filename], outputs=[eval_state]
                )

                admin_filename = gr.Textbox(visible=False)
                admin_token = gr.Textbox(visible=False)
                admin_output = gr.Textbox(visible=False)
                admin_btn = gr.Button(visible=False)
                admin_btn.click(
                    admin_evaluate,
                    inputs=[admin_filename, admin_token],
                    outputs=[admin_output],
                    api_name="admin_evaluate",
                )

    return demo


if __name__ == "__main__":
    gradio_interface().launch()

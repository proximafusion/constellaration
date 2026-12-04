# ruff: noqa: E402
# isort: off
import sys
from pathlib import Path

# The Space doesn't install constellaration; it runs this file from the repo
# root, so import the package from src/.
SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# isort: on
import json
import logging
import threading
from typing import cast

import gradio as gr
import pandas as pd
from about import PROBLEM_TYPES, results_repo
from datasets import load_dataset
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DatasetNotFoundError
from evaluation import evaluate_problem
from huggingface_hub import HfApi
from leaderboard.display.formatting import make_results_link, make_user_link
from leaderboard.display.leaderboard import ColumnFilter, Leaderboard, SelectColumns
from leaderboard.display.theme import CSS, THEME, header_html
from leaderboard.explore.tab import explore_tab
from submit import submit_boundary
from utils import read_submission_from_hub, write_results

logger = logging.getLogger(__name__)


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


LEADERBOARD_COLUMNS = [
    "submission time",
    "problem type",
    "user",
    "score",
    "full results",
]

HEADER_LINKS = [
    ("Dataset", DATASET_URL),
    ("GitHub", "https://github.com/proximafusion/constellaration"),
    ("Paper", "https://arxiv.org/abs/2506.19583"),
]


def get_leaderboard() -> pd.DataFrame:
    try:
        # Explicit data_files: otherwise `datasets` infers splits from path names,
        # and a `.dev` version directory makes every result a validation row.
        ds = load_dataset(
            results_repo,
            data_files="**/*.json",
            split="train",
            download_mode="force_redownload",
        )
    except EmptyDatasetError:
        # The dataset exists but holds no results yet.
        return pd.DataFrame(columns=pd.Index(LEADERBOARD_COLUMNS))
    except (DatasetNotFoundError, FileNotFoundError):
        # Missing, or private and HF_TOKEN can't read it: show an empty board.
        logger.warning(
            "Results dataset %s not found or not readable; check that HF_TOKEN "
            "has read access to it. Showing an empty leaderboard.",
            results_repo,
        )
        return pd.DataFrame(columns=pd.Index(LEADERBOARD_COLUMNS))
    # `to_pandas` keeps the columns of an empty dataset; `pd.DataFrame` doesn't.
    full_df = cast(pd.DataFrame, ds.to_pandas())
    if "result_filename" not in full_df.columns:
        return pd.DataFrame(columns=pd.Index(LEADERBOARD_COLUMNS))
    full_df["full results"] = (
        full_df["result_filename"]
        .apply(lambda x: make_results_link(results_repo, x))
        .astype(str)
    )

    full_df = full_df.rename(
        columns={"submission_time": "submission time", "problem_type": "problem type"},
    )
    to_show = pd.DataFrame(full_df.loc[full_df["user"] != "test", LEADERBOARD_COLUMNS])
    to_show["user"] = to_show["user"].apply(lambda x: make_user_link(x)).astype(str)

    return to_show


def show_output_box(message):
    return gr.update(value=message, visible=True)


def gradio_interface() -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.HTML(
            header_html(
                "ConStellaration",
                "Leaderboard V2",
                logo_url="https://huggingface.co/proxima-fusion",
                links=HEADER_LINKS,
            )
        )
        with gr.Tabs(elem_classes="tab-buttons"):
            with gr.TabItem("🚀 Leaderboard", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown("# Boundary Design Leaderboard V2")

                Leaderboard(
                    value=get_leaderboard(),
                    frame_fn=get_leaderboard,
                    datatype=["date", "str", "html", "number", "html"],
                    select_columns=SelectColumns(
                        default_selection=LEADERBOARD_COLUMNS,
                        cant_deselect=["user", "score"],
                    ),
                    search_columns=["submission time", "user", "score"],
                    filter_columns=[ColumnFilter("problem type")],
                    highlight_columns=["score"],
                    highlight_group_by="problem type",
                    label="Leaderboard",
                    reload_on=[demo.load, gr.Timer(60).tick],
                )

                gr.Markdown(
                    "Scores for `geometrical`, `simple_to_build`, `max_beta` and "
                    "`simple_to_build_finite_beta` lie between 0 and 1, where 1 is "
                    "best. The `mhd_stable` score is unbounded."
                )

            with gr.TabItem("❔About", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown(
                    f"""
                    ## About This Challenge

                    **Welcome to the ConStellaration Leaderboard V2**, a
                    community-driven effort to accelerate fusion energy research
                    using machine learning.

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
                    - **Maximum-beta QI stellarators**
                    - **Simple-to-build finite-beta QI stellarators**

                    Participants are encouraged to build surrogate models, optimize
                    plasma boundaries, and explore differentiable design pipelines that
                    could replace or accelerate slow traditional solvers like VMEC++.

                    ### Why It Matters

                    Fusion promises clean, abundant, zero-carbon energy. But designing
                    stellarators is computationally intense and geometrically complex.
                    With open datasets, reference baselines, and your contributions, we
                    can reimagine this process as fast, iterative, and ML-native.

                    ### How to Participate

                    - Clone the [ConStellaration V2 dataset]({DATASET_URL})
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

            explore_tab()

            with gr.TabItem("✉️ Submit", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown(
                    """
                # Design Evaluation Submission
                Upload your Design JSON and select the problem type to get your
                score.

                A submission is a Design: `{"boundary": {...}, "pressure": {...}}`.
                For `geometrical` and `simple_to_build`, submit one Design without
                `pressure` (vacuum); for `mhd_stable`, a JSON list of them.
                `max_beta` and `simple_to_build_finite_beta` need a `pressure`
                profile (`IntegratedBernsteinProfile`). See
                [`problems.py`](https://github.com/proximafusion/constellaration/blob/main/src/constellaration/problems.py).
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
                        boundary_file = gr.File(label="Design JSON file (.json)")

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
    gradio_interface().launch(theme=THEME, css=CSS)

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
import logging
import os
import threading
import time
from functools import partial
from typing import Callable

import about
import gradio as gr
import pandas as pd
from about import PROBLEM_TYPES, results_repo
from huggingface_hub import HfApi
from huggingface_hub.utils.tqdm import disable_progress_bars
from parquet_store import requests_hub
from queue_hub import Hub, QueueBusy, guarded_commit
from queue_store import QUEUED
from queue_views import (
    evaluation_queue_frame,
    my_submissions_frame,
    submission_queue_frame,
)
from submit import submit_design
from ui.display.formatting import make_results_link, make_user_link
from ui.display.leaderboard import ColumnFilter, Leaderboard, SelectColumns
from ui.display.theme import CSS, THEME, header_html
from ui.explore.tab import explore_tab
from utils import backfill_rows, load_results
from version import CONSTELLARATION_VERSION
from worker import BACKFILL_ENABLED, WORKER_ID, new_status, run_forever

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.ERROR)  # logs every request
disable_progress_bars()

logger = logging.getLogger(__name__)


DATASET_URL = "https://huggingface.co/datasets/proxima-fusion/constellaration"

SNAPSHOT_TTL = 30.0
# The cached submissions snapshot: "snapshot" -> (monotonic time, snapshot).
SNAPSHOT_CACHE: dict[str, tuple[float, dict[str, dict]]] = {}


def queue_snapshot(
    cache: dict[str, tuple[float, dict[str, dict]]] = SNAPSHOT_CACHE,
    make_hub: Callable[[], Hub] = requests_hub,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, dict]:
    """The submissions snapshot at head, cached for SNAPSHOT_TTL seconds."""
    now = clock()
    cached = cache.get("snapshot")
    if cached is not None and now - cached[0] < SNAPSHOT_TTL:
        return cached[1]
    hub = make_hub()
    snapshot = hub.read(hub.head())
    cache["snapshot"] = (now, snapshot)
    return snapshot


def decide_requeue(
    snapshot: dict[str, dict], filename: str
) -> tuple[dict[str, dict], None]:
    if filename not in snapshot:
        raise gr.Error("No such submission.")
    record = snapshot[filename]
    updated = {
        **record,
        "status": QUEUED,
        "evaluation": record["evaluation"] + 1,
        "promoted_at": None,
        "started_at": None,
        "finished_at": None,
        "error": None,
        "worker_id": None,
        "claim_id": None,
    }
    return {filename: updated}, None


def requeue(
    filename: str,
    hub: Hub,
    cache: dict[str, tuple[float, dict[str, dict]]] = SNAPSHOT_CACHE,
) -> str:
    """Put an existing submission back in the submission queue."""
    try:
        guarded_commit(
            hub, partial(decide_requeue, filename=filename), f"Requeue {filename}"
        )
    except QueueBusy as e:
        raise gr.Error("The queue is busy; please try again.") from e
    cache.clear()
    return f"Requeued {filename}"


def _caller_token(request: gr.Request, oauth_token: gr.OAuthToken | None) -> str | None:
    """The caller's HF token: their Space login, else their API bearer token.

    `gradio_client.Client(space, hf_token=...)` sends the bearer header.
    """
    if oauth_token is not None:
        return oauth_token.token
    scheme, _, token = (request.headers.get("authorization") or "").partition(" ")
    return token if scheme.lower() == "bearer" and token else None


def admin_evaluate(
    filename: str, request: gr.Request, oauth_token: gr.OAuthToken | None
):
    """Re-run evaluation for an existing submission.

    Restricted to proxima-fusion org admins, identified by their own token
    rather than a token passed as an input.
    """
    token = _caller_token(request, oauth_token)
    if token is None:
        raise gr.Error("Log in, or call the API with your HF token.")
    try:
        orgs = HfApi(token=token).whoami()["orgs"]
    except Exception:
        raise gr.Error("Invalid token.")
    if not any(
        o["name"] == "proxima-fusion" and o.get("roleInOrg") == "admin" for o in orgs
    ):
        raise gr.Error("Not authorized.")
    return requeue(filename, requests_hub())


def submit(
    problem_type,
    design_file,
    profile: gr.OAuthProfile | None,
    cache: dict[str, tuple[float, dict[str, dict]]] = SNAPSHOT_CACHE,
) -> dict:
    message = submit_design(problem_type, design_file, profile)
    cache.clear()  # so My submissions shows the new record
    return show_output_box(message)


def my_submissions(profile: gr.OAuthProfile | None):
    user = profile.username if profile is not None else None
    return my_submissions_frame(queue_snapshot(), user)


def disable_button() -> dict:
    return gr.update(interactive=False)


def enable_button() -> dict:
    return gr.update(interactive=True)


def queue_frames():
    snapshot = queue_snapshot()
    return evaluation_queue_frame(snapshot), submission_queue_frame(snapshot)


LEADERBOARD_COLUMNS = [
    "submission time",
    "problem type",
    "user",
    "score",
    "version",
    "full results",
]

HEADER_LINKS = [
    ("Dataset", DATASET_URL),
    ("GitHub", "https://github.com/proximafusion/constellaration"),
    ("Paper", "https://arxiv.org/abs/2506.19583"),
]


def get_leaderboard() -> pd.DataFrame:
    full_df = load_results().copy()  # shared cache: don't change it in place
    if "id" not in full_df.columns:
        return pd.DataFrame(columns=pd.Index(LEADERBOARD_COLUMNS))
    full_df["full results"] = [
        make_results_link(results_repo, problem, result)
        for problem, result in zip(full_df["problem_type"], full_df["id"])
    ]
    # The constellaration version the evaluator scored with.
    if "evaluator_version" not in full_df.columns:
        full_df["evaluator_version"] = None
    full_df["version"] = full_df["evaluator_version"].fillna("unknown").astype(str)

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
                    datatype=["date", "str", "html", "number", "str", "html"],
                    select_columns=SelectColumns(
                        default_selection=LEADERBOARD_COLUMNS,
                        cant_deselect=["user", "score"],
                    ),
                    search_columns=["submission time", "user", "score"],
                    filter_columns=[
                        ColumnFilter("problem type"),
                        ColumnFilter("version", default=[CONSTELLARATION_VERSION]),
                    ],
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

            with gr.TabItem("⏳ Queue", elem_id="boundary-benchmark-tab-table"):
                gr.Markdown("## Evaluation queue")
                evaluation_queue = gr.Dataframe(interactive=False)
                gr.Markdown("## Submission queue")
                submission_queue = gr.Dataframe(interactive=False)
                queue_refresh = gr.Button("Refresh")
                queue_refresh.click(
                    queue_frames, outputs=[evaluation_queue, submission_queue]
                )
                demo.load(queue_frames, outputs=[evaluation_queue, submission_queue])

            with gr.TabItem("✉️ Submit", elem_id="boundary-benchmark-tab-table"):
                max_designs = about.MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS
                gr.Markdown(
                    f"""
                # Design Evaluation Submission
                Upload your Design JSON and select the problem type to get your
                score.

                A submission is a Design:
                `{{"boundary": {{...}}, "pressure": {{...}}}}`.
                For `geometrical` and `simple_to_build`, submit one Design without
                `pressure` (vacuum); for `mhd_stable`, a JSON list of them.
                If an `mhd_stable` list holds more than {max_designs}
                Designs, they are ordered by aspect ratio and only
                {max_designs} are evaluated, sampled evenly over the
                range of aspect ratios. `max_beta` and
                `simple_to_build_finite_beta` need a `pressure` profile
                (`IntegratedBernsteinProfile`). See
                [`problems.py`](https://github.com/proximafusion/constellaration/blob/main/src/constellaration/problems.py).
                """
                )
                gr.LoginButton()

                with gr.Row():
                    with gr.Column():
                        problem_type = gr.Dropdown(PROBLEM_TYPES, label="Problem Type")
                    with gr.Column():
                        design_file = gr.File(label="Design JSON file (.json)")

                submit_btn = gr.Button("Submit")
                message = gr.Textbox(label="Status", lines=1, visible=False)
                # help message
                gr.Markdown(
                    "If you have issues with submission or using the leaderboard, "
                    "please start a discussion in the Community tab of this Space."
                )

                gr.Markdown("## My submissions")
                mine = gr.Dataframe(label="My submissions", interactive=False)
                mine_refresh = gr.Button("Refresh")
                mine_refresh.click(my_submissions, outputs=[mine])
                demo.load(my_submissions, outputs=[mine])

                submit_btn.click(disable_button, outputs=[submit_btn]).then(
                    submit, inputs=[problem_type, design_file], outputs=[message]
                ).then(enable_button, outputs=[submit_btn]).then(
                    my_submissions, outputs=[mine]
                )

                admin_filename = gr.Textbox(visible=False)
                admin_output = gr.Textbox(visible=False)
                admin_btn = gr.Button(visible=False)
                admin_btn.click(
                    admin_evaluate,
                    inputs=[admin_filename],
                    outputs=[admin_output],
                    api_name="admin_evaluate",
                )

    return demo


def runner_status_markdown(status: dict) -> str:
    return (
        "# ConStellaration evaluator\n\n"
        f"- constellaration version: {CONSTELLARATION_VERSION}\n"
        f"- Last poll: {status['last_poll'] or '—'}\n"
        f"- Evaluating: {status['current'] or '—'}\n"
        f"- Last evaluated: {status['last_outcome'] or '—'}\n"
    )


def runner_interface(status: dict) -> gr.Blocks:
    with gr.Blocks() as demo:
        text = gr.Markdown(runner_status_markdown(status))
        gr.Timer(10).tick(partial(runner_status_markdown, status), outputs=[text])
    return demo


def main() -> None:
    if os.environ.get("CONSTELLARATION_ROLE") == "runner":
        status = new_status()
        threading.Thread(
            target=run_forever,
            args=(requests_hub(), WORKER_ID, status),
            kwargs={"results": backfill_rows if BACKFILL_ENABLED else None},
            daemon=True,
        ).start()
        runner_interface(status).launch(theme=THEME, css=CSS)
    else:
        gradio_interface().launch(theme=THEME, css=CSS)


if __name__ == "__main__":
    main()

import functools
import pathlib
from datetime import datetime
from typing import BinaryIO

import gradio as gr
from about import (
    MAX_EVAL_PER_PROBLEM,
    MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS,
    too_many_designs,
)
from designs import design_sha256
from evaluation import check_submission
from parquet_store import requests_hub
from queue_hub import Hub, QueueBusy, guarded_commit
from queue_store import (
    PENDING,
    QUEUED,
    STALE_AFTER,
    find_duplicate,
    new_record,
    now_iso,
    queue_position,
    slots_used,
)
from version import CONSTELLARATION_VERSION


def _read_design(problem_type: str, design_file: BinaryIO) -> str:
    file_path = design_file.name
    if not file_path:
        raise gr.Error("Uploaded file object does not have a valid file path.")
    # Reject a bad file here, before anything is written.
    try:
        design_json = pathlib.Path(file_path).read_bytes().decode("utf-8")
        check_submission(problem_type, design_json)
    except UnicodeDecodeError as e:
        raise gr.Error("The file is not UTF-8 text.") from e
    except ValueError as e:
        raise gr.Error(str(e)) from e
    return design_json


def sampling_warning(problem_type: str, design_json: str) -> str | None:
    """The warning for a submission that will be sampled down, or None."""
    if not too_many_designs(problem_type, design_json):
        return None
    n = MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS
    return (
        f"This submission lists more than {n} Designs. Only {n} of them will be "
        "evaluated, sampled evenly over the range of their aspect ratios."
    )


class DuplicateSubmission(Exception):
    """The user already submitted this design for this problem and version."""


def place_submission(
    snapshot: dict[str, dict],
    problem_type: str,
    user: str,
    version: str,
    design_json: str,
) -> tuple[dict[str, dict], int | None]:
    """The record to add for this submission, and its queue position.

    The position is None when the record goes straight to the evaluation queue.
    Raises DuplicateSubmission if the snapshot already holds this design.
    """
    sha = design_sha256(design_json)
    if find_duplicate(snapshot, user, problem_type, version, sha):
        raise DuplicateSubmission
    record = new_record(problem_type, user, version, sha, now_iso())
    # The timestamp names the record; never overwrite another submission.
    while record["id"] in snapshot:
        record = new_record(problem_type, user, version, sha, now_iso())
    path = record["id"]
    # The commit stores the design once, by its hash, and drops it from the row.
    record["design_json"] = design_json
    has_queued = any(
        r["user"] == user
        and r["problem_type"] == problem_type
        and r["status"] == QUEUED
        for r in snapshot.values()
    )
    now = datetime.fromisoformat(record["submission_time"])
    used = slots_used(snapshot, user, problem_type, now, STALE_AFTER)
    if not has_queued and used < MAX_EVAL_PER_PROBLEM:
        record["status"] = PENDING
        record["promoted_at"] = record["submission_time"]
        return {path: record}, None
    return {path: record}, queue_position({**snapshot, path: record}, path)


def submit_design(
    problem_type: str,
    design_file: BinaryIO,
    profile: gr.OAuthProfile | None,
    hub: Hub | None = None,
) -> str:
    if profile is None:
        raise gr.Error("Log in to submit.")
    user = profile.username
    design_json = _read_design(problem_type, design_file)
    decide = functools.partial(
        place_submission,
        problem_type=problem_type,
        user=user,
        version=CONSTELLARATION_VERSION,
        design_json=design_json,
    )
    try:
        position = guarded_commit(
            hub or requests_hub(),
            decide,
            f"Add submission for {problem_type} by {user}",
        )
    except QueueBusy as e:
        raise gr.Error("The queue is busy; please try again.") from e
    except DuplicateSubmission as e:
        raise gr.Error(
            f"You already submitted this design for {problem_type} "
            "on this leaderboard version."
        ) from e
    warning = sampling_warning(problem_type, design_json)
    if warning is not None:
        gr.Warning(warning)
    if position is None:
        message = "Submitted: evaluating soon."
    else:
        message = f"Submitted: position {position} in your queue for {problem_type}."
    return message if warning is None else f"{message} {warning}"

import functools
import pathlib
from datetime import datetime
from typing import BinaryIO

import gradio as gr
from about import API, requests_repo
from about import MAX_EVAL_PER_PROBLEM
from evaluation import check_submission
from queue_hub import Hub, QueueBusy, guarded_commit, submissions_hub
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


def _read_boundary(problem_type: str, boundary_file: BinaryIO) -> str:
    file_path = boundary_file.name
    if not file_path:
        raise gr.Error("Uploaded file object does not have a valid file path.")
    # Reject a bad file here, before anything is written.
    try:
        boundary_json = pathlib.Path(file_path).read_bytes().decode("utf-8")
        check_submission(problem_type, boundary_json)
    except UnicodeDecodeError as e:
        raise gr.Error("The file is not UTF-8 text.") from e
    except ValueError as e:
        raise gr.Error(str(e)) from e
    return boundary_json


class DuplicateSubmission(Exception):
    """The user already submitted this boundary for this problem and version."""


def place_submission(
    snapshot: dict[str, dict],
    problem_type: str,
    user: str,
    version: str,
    boundary_json: str,
) -> tuple[dict[str, dict], int | None]:
    """The record to add for this submission, and its queue position.

    The position is None when the record goes straight to the evaluation queue.
    Raises DuplicateSubmission if the snapshot already holds this boundary.
    """
    record = new_record(problem_type, user, version, boundary_json, now_iso())
    if find_duplicate(snapshot, user, problem_type, version, record["boundary_sha256"]):
        raise DuplicateSubmission
    # The timestamp names the file; never overwrite another submission.
    while record["submission_filename"] in snapshot:
        record = new_record(problem_type, user, version, boundary_json, now_iso())
    path = record["submission_filename"]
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


def submit_boundary(
    problem_type: str,
    boundary_file: BinaryIO,
    profile: gr.OAuthProfile | None,
    hub: Hub | None = None,
) -> str:
    if profile is None:
        raise gr.Error("Log in to submit.")
    user = profile.username
    boundary_json = _read_boundary(problem_type, boundary_file)
    decide = functools.partial(
        place_submission,
        problem_type=problem_type,
        user=user,
        version=CONSTELLARATION_VERSION,
        boundary_json=boundary_json,
    )
    try:
        position = guarded_commit(
            hub or submissions_hub(),
            decide,
            f"Add submission for {problem_type} by {user}",
        )
    except QueueBusy as e:
        raise gr.Error("The queue is busy; please try again.") from e
    except DuplicateSubmission as e:
        raise gr.Error(
            f"You already submitted this boundary for {problem_type} "
            "on this leaderboard version."
        ) from e
    if position is None:
        return "Submitted: evaluating soon."
    return f"Submitted: position {position} in your queue for {problem_type}."

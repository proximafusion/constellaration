import json
import pathlib
import tempfile
from datetime import UTC, datetime
from typing import BinaryIO

import gradio as gr
from about import API, requests_repo
from evaluation import check_submission


def submit_boundary(
    problem_type: str,
    boundary_file: BinaryIO,
    user_state,
) -> tuple[str, pathlib.Path]:
    # profile: gr.OAuthProfile | None
    # user_state = profile.username

    # error handling
    # if profile.username is None:
    if user_state is None:
        raise gr.Error("You must submit your username to submit a file.")

    file_path = boundary_file.name

    if not file_path:
        raise gr.Error("Uploaded file object does not have a valid file path.")

    path_obj = pathlib.Path(file_path)
    # Reject a bad file here, before anything is uploaded.
    try:
        check_submission(problem_type, path_obj.read_bytes().decode("utf-8"))
    except UnicodeDecodeError as e:
        raise gr.Error("The file is not UTF-8 text.") from e
    except ValueError as e:
        raise gr.Error(str(e)) from e
    # Naive UTC, as `utcnow()` gave: the timestamp is part of the file name.
    timestamp = datetime.now(UTC).replace(tzinfo=None).isoformat()

    with (
        path_obj.open("rb") as f_in,
        tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp_boundary,
    ):
        file_content = f_in.read()
        tmp_boundary.write(file_content)
        tmp_boundary_path = pathlib.Path(tmp_boundary.name)

        # write to dataset
        filename = f"{problem_type}/{timestamp.replace(':', '-')}_{problem_type}.json"
        record = {
            "submission_filename": filename,
            "submission_time": timestamp,
            "problem_type": problem_type,
            "boundary_json": file_content.decode("utf-8"),
            "evaluated": False,
            "user": user_state,
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            json.dump(record, tmp)
            tmp.flush()
            tmp_name = tmp.name

        API.upload_file(
            path_or_fileobj=tmp_name,
            path_in_repo=filename,
            repo_id=requests_repo,
            repo_type="dataset",
            commit_message=f"Add submission for {problem_type} at {timestamp}",
        )
        pathlib.Path(tmp_name).unlink()

    tmp_boundary_path.unlink()

    return (
        "✅ Your submission has been received! Sit tight and your scores will "
        "appear on the leaderboard shortly.",
        pathlib.Path(filename),
    )

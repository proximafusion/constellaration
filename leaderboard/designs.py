"""Designs, stored once each in the requests repo, named by their hash."""

import hashlib
from functools import cache
from pathlib import Path

import about


def design_sha256(design_json: str) -> str:
    return hashlib.sha256(design_json.encode("utf-8")).hexdigest()


def design_path(problem_type: str, sha: str) -> str:
    return f"designs/{problem_type}/{sha}.json"


@cache
def load_design(problem_type: str, sha: str) -> str:
    """The design, as uploaded. A path names its content, so any revision has it."""
    local = about.API.hf_hub_download(
        repo_id=about.requests_repo,
        filename=design_path(problem_type, sha),
        repo_type="dataset",
    )
    return Path(local).read_text(encoding="utf-8")

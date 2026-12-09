"""Access to the submissions dataset, and compare-and-swap commits on it."""

import json
import logging
import os
import random
import time
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple, TypeVar

import about
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from queue_store import REQUIRED_FIELDS

logger = logging.getLogger(__name__)

CAS_RETRIES = int(os.environ.get("CONSTELLARATION_CAS_RETRIES", "5"))

T = TypeVar("T")


class Conflict(Exception):
    """The commit's parent is no longer the dataset head."""


class QueueBusy(Exception):
    """A guarded commit kept conflicting past its retry limit."""


class Hub(NamedTuple):
    """Access to a dataset: its head sha, its records at a sha, and commits."""

    head: Callable[[], str]
    read: Callable[[str], dict[str, dict]]
    commit: Callable[[dict[str, dict], str, str], str]


def hf_head(api: HfApi, repo_id: str) -> str:
    sha = api.repo_info(repo_id, repo_type="dataset").sha
    assert sha is not None
    return sha


def _load(api: HfApi, repo_id: str, path: str, sha: str) -> dict | None:
    local = hf_hub_download(
        repo_id=repo_id,
        filename=path,
        repo_type="dataset",
        revision=sha,
        token=api.token,
    )
    try:
        with Path(local).open(encoding="utf-8") as f:
            record = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        logger.warning("Skipping %s: not valid UTF-8 JSON", path)
        return None
    if not isinstance(record, dict):
        logger.warning("Skipping %s: not a JSON object", path)
        return None
    missing = [k for k in REQUIRED_FIELDS if k not in record]
    if missing:
        logger.warning("Skipping %s: missing %s", path, ", ".join(missing))
        return None
    return record


def hf_read(
    api: HfApi, repo_id: str, cache: dict[str, tuple[str, dict | None]], sha: str
) -> dict[str, dict]:
    """The valid records at `sha`, downloading only blobs not in `cache`.

    `cache` maps path -> (blob_id, record or None) and is updated in place.
    """
    entries = api.list_repo_tree(
        repo_id, repo_type="dataset", revision=sha, recursive=True
    )
    blobs = {
        e.path: e.blob_id
        for e in entries
        if isinstance(e, RepoFile) and e.path.endswith(".json")
    }
    for path in [p for p in cache if p not in blobs]:
        del cache[path]
    for path, blob_id in blobs.items():
        cached = cache.get(path)
        if cached is None or cached[0] != blob_id:
            cache[path] = (blob_id, _load(api, repo_id, path, sha))
    return {p: rec for p, (_, rec) in cache.items() if rec is not None}


def hf_commit(
    api: HfApi, repo_id: str, files: dict[str, dict], parent: str, message: str
) -> str:
    operations = [
        CommitOperationAdd(path, json.dumps(record, indent=4).encode())
        for path, record in files.items()
    ]
    try:
        info = api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=message,
            parent_commit=parent,
        )
    except HfHubHTTPError as e:
        status = e.response.status_code if e.response is not None else None
        if status in (409, 412):
            raise Conflict(str(e)) from e
        raise
    return info.oid


def hf_hub(api: HfApi, repo_id: str) -> Hub:
    cache: dict[str, tuple[str, dict | None]] = {}
    return Hub(
        head=partial(hf_head, api, repo_id),
        read=partial(hf_read, api, repo_id, cache),
        commit=partial(hf_commit, api, repo_id),
    )


def guarded_commit(
    hub: Hub,
    decide: Callable[[dict[str, dict]], tuple[dict[str, dict], T] | None],
    message: str,
    retries: int = CAS_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> T | None:
    """Commit what `decide` returns for the snapshot at head, iff head is unchanged.

    Re-reads and re-decides on conflict, up to `retries` times, then raises
    QueueBusy. Returns None without writing if `decide` returns None.
    """
    for attempt in range(retries + 1):
        sha = hub.head()
        decision = decide(hub.read(sha))
        if decision is None:
            return None
        files, result = decision
        try:
            hub.commit(files, sha, message)
            return result
        except Conflict:
            if attempt < retries:
                sleep(random.uniform(0, 0.5 * 2**attempt))
    raise QueueBusy(message)


def requests_hub() -> Hub:
    return hf_hub(about.API, about.requests_repo)

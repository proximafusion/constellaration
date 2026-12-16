"""A dataset stored as one Parquet file per problem, behind the Hub interface."""

import io
import threading
from functools import cache, partial

import about
import pyarrow as pa
import pyarrow.parquet as pq
from designs import design_path
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from queue_hub import Conflict, Hub, hf_head
from schemas import REQUEST_SCHEMA, RESULT_SCHEMA

# problem -> (blob id, rows by id)
Files = dict[str, tuple[str, dict[str, dict]]]


class _State:
    """The files read last, and the sha they were read at."""

    def __init__(self) -> None:
        self.sha: str | None = None
        self.files: Files = {}
        # Sessions share a store: read and build commits one at a time.
        self.lock = threading.RLock()


def _problem(path: str) -> str | None:
    if "/" in path or not path.endswith(".parquet"):
        return None
    return path.removesuffix(".parquet")


def _rows(api: HfApi, repo_id: str, schema: pa.Schema, path: str, sha: str):
    """The rows of one file. Raises if it can't be read: a commit built on a
    failed read would overwrite the file with only its own rows."""
    local = api.hf_hub_download(
        repo_id=repo_id, filename=path, repo_type="dataset", revision=sha
    )
    rows = pq.read_table(local, schema=schema).to_pylist()
    return {row["id"]: row for row in rows}


def read(
    api: HfApi, repo_id: str, schema: pa.Schema, state: _State, sha: str
) -> dict[str, dict]:
    """Every row at `sha`, downloading only files whose blob changed."""
    with state.lock:
        return _read(api, repo_id, schema, state, sha)


def _read(
    api: HfApi, repo_id: str, schema: pa.Schema, state: _State, sha: str
) -> dict[str, dict]:
    entries = api.list_repo_tree(
        repo_id, repo_type="dataset", revision=sha, recursive=False
    )
    blobs = {
        problem: e.blob_id
        for e in entries
        if isinstance(e, RepoFile) and (problem := _problem(e.path)) is not None
    }
    files: Files = {}
    for problem, blob_id in blobs.items():
        cached = state.files.get(problem)
        if cached is not None and cached[0] == blob_id:
            files[problem] = cached
        else:
            path = f"{problem}.parquet"
            files[problem] = (blob_id, _rows(api, repo_id, schema, path, sha))
    state.sha, state.files = sha, files
    return {i: row for _, rows in files.values() for i, row in rows.items()}


def _parquet(rows: dict[str, dict], schema: pa.Schema) -> bytes:
    table = pa.Table.from_pylist([rows[i] for i in sorted(rows)], schema=schema)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def commit(
    api: HfApi,
    repo_id: str,
    schema: pa.Schema,
    state: _State,
    changes: dict[str, dict],
    parent: str,
    message: str,
) -> str:
    """Upsert `changes` by id onto the rows at `parent`, iff it is still head.

    A row carrying `design_json` also writes that design, once, by its hash.
    """
    by_problem: dict[str, dict[str, dict]] = {}
    designs: list[CommitOperationAdd] = []
    for i, row in changes.items():
        if "design_json" in row:
            row = dict(row)
            path = design_path(row["problem_type"], row["design_sha256"])
            designs.append(CommitOperationAdd(path, row.pop("design_json").encode()))
        by_problem.setdefault(row["problem_type"], {})[i] = row
    with state.lock:
        if state.sha != parent:
            _read(api, repo_id, schema, state, parent)
        operations = [
            CommitOperationAdd(
                f"{problem}.parquet",
                _parquet({**state.files.get(problem, ("", {}))[1], **rows}, schema),
            )
            for problem, rows in by_problem.items()
        ] + designs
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


def store(api: HfApi, repo_id: str, schema: pa.Schema) -> Hub:
    state = _State()
    return Hub(
        head=partial(hf_head, api, repo_id),
        read=partial(read, api, repo_id, schema, state),
        commit=partial(commit, api, repo_id, schema, state),
    )


@cache
def requests_hub() -> Hub:
    return store(about.API, about.requests_repo, REQUEST_SCHEMA)


@cache
def results_hub() -> Hub:
    return store(about.API, about.results_repo, RESULT_SCHEMA)

import hashlib
import io
from typing import cast
from unittest.mock import MagicMock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from about import PROBLEM_TYPES
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from parquet_store import store
from queue_hub import Conflict
from schemas import REQUEST_SCHEMA, RESULT_SCHEMA

REQUEST_ROW = {
    "id": "geometrical/1.0/2025-01-01T00-00-00_alice",
    "submission_time": "2025-01-01T00:00:00",
    "problem_type": "geometrical",
    "user": "alice",
    "constellaration_version": "1.0",
    "design_sha256": "abc",
    "status": "QUEUED",
    "promoted_at": None,
    "started_at": None,
    "finished_at": None,
    "error": None,
    "evaluation": 0,
    "worker_id": None,
    "claim_id": None,
    "resubmitted_from": None,
}

RESULT_ROW = {
    "id": "mhd_stable/1.0/2025-01-01T00-00-00_alice_eval0",
    "request_id": "mhd_stable/1.0/2025-01-01T00-00-00_alice",
    "submission_time": "2025-01-01T00:00:00",
    "problem_type": "mhd_stable",
    "user": "alice",
    "constellaration_version": "1.0",
    "design_sha256": "def",
    "evaluation": 0,
    "resubmitted_from": None,
    "objective": 0.0,
    "minimize_objective": True,
    "feasibility": 0.25,
    "score": 0.5,
    "evaluator_version": "1.0",
    "objectives": [[{"value": 1.5, "minimize": True}]],
    "feasibilities": [0.25],
    "mirrored_from_repo": None,
    "mirrored_from_revision": None,
    "mirrored_from_filename": None,
}


class FakeApi:
    """A dataset repo in memory: one sha per commit, files by path."""

    def __init__(self, schema: pa.Schema, tmp_path):
        self.tmp_path = tmp_path
        self.commits: list[dict[str, bytes]] = [
            {f"{p}.parquet": _empty(schema) for p in PROBLEM_TYPES}
        ]
        self.fail_status: int | None = None

    def sha(self) -> str:
        return str(len(self.commits) - 1)

    def repo_info(self, *_args, **_kwargs):
        return type("Info", (), {"sha": self.sha()})

    def list_repo_tree(self, *_args, revision, **_kwargs):
        return [
            RepoFile(path=p, size=len(c), oid=hashlib.sha1(c).hexdigest())
            for p, c in self.commits[int(revision)].items()
        ]

    def hf_hub_download(self, *, filename, revision, **_kwargs):
        path = self.tmp_path / f"{revision}-{filename}"
        path.write_bytes(self.commits[int(revision)][filename])
        return str(path)

    def create_commit(self, *, operations, **_kwargs):
        if self.fail_status is not None:
            response = MagicMock(status_code=self.fail_status)
            raise HfHubHTTPError("rejected", response=response)
        files = dict(self.commits[-1])
        files.update({op.path_in_repo: op.path_or_fileobj for op in operations})
        self.commits.append(files)
        return type("Info", (), {"oid": self.sha()})


def _empty(schema: pa.Schema) -> bytes:
    buf = io.BytesIO()
    pq.write_table(schema.empty_table(), buf)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("schema", "row"), [(REQUEST_SCHEMA, REQUEST_ROW), (RESULT_SCHEMA, RESULT_ROW)]
)
def test_commit_then_read_round_trips_rows(tmp_path, schema, row):
    hub = store(cast(HfApi, FakeApi(schema, tmp_path)), "org/repo", schema)
    hub.commit({row["id"]: row}, hub.head(), "add")
    assert hub.read(hub.head()) == {row["id"]: row}


@pytest.mark.parametrize("status", [409, 412])
def test_rejected_parent_raises_conflict(tmp_path, status):
    api = FakeApi(REQUEST_SCHEMA, tmp_path)
    api.fail_status = status
    hub = store(cast(HfApi, api), "org/repo", REQUEST_SCHEMA)
    with pytest.raises(Conflict):
        hub.commit({REQUEST_ROW["id"]: REQUEST_ROW}, hub.head(), "add")


def test_a_failed_download_raises_and_is_retried(tmp_path):
    api = FakeApi(REQUEST_SCHEMA, tmp_path)
    hub = store(cast(HfApi, api), "org/repo", REQUEST_SCHEMA)
    hub.commit({REQUEST_ROW["id"]: REQUEST_ROW}, hub.head(), "add")
    download = api.hf_hub_download
    api.hf_hub_download = MagicMock(side_effect=OSError("offline"))
    other = store(cast(HfApi, api), "org/repo", REQUEST_SCHEMA)
    with pytest.raises(OSError, match="offline"):
        other.read(other.head())
    api.hf_hub_download = download
    assert other.read(other.head()) == {REQUEST_ROW["id"]: REQUEST_ROW}


def test_a_design_is_stored_once_by_hash(tmp_path):
    api = FakeApi(REQUEST_SCHEMA, tmp_path)
    hub = store(cast(HfApi, api), "org/repo", REQUEST_SCHEMA)
    hub.commit({REQUEST_ROW["id"]: {**REQUEST_ROW, "design_json": "{}"}}, "0", "add")
    assert api.commits[-1]["designs/geometrical/abc.json"] == b"{}"
    assert hub.read(hub.head()) == {REQUEST_ROW["id"]: REQUEST_ROW}

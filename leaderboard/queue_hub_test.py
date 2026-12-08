import hashlib
import json
import logging
from functools import partial
from unittest.mock import MagicMock

import pytest
import queue_hub
import queue_store
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile, RepoFolder
from queue_hub import Conflict, QueueBusy, guarded_commit, hf_hub

QUEUED_A = {"a.json": {"status": "QUEUED"}}
PENDING_OTHER = {"other.json": {"status": "PENDING"}}


def _no_sleep(_seconds: float) -> None:
    pass


def _write(files: dict[str, dict], result, _snapshot: dict[str, dict]):
    return files, result


def _abort(_snapshot: dict[str, dict]) -> None:
    return None


def _recording_write(
    seen: list[set[str]], files: dict[str, dict], result, snapshot: dict[str, dict]
):
    seen.append(set(snapshot))
    return files, result


def test_commits_when_decide_returns_files(hub, hub_state):
    assert guarded_commit(hub, partial(_write, QUEUED_A, 1), "m") == 1
    assert hub_state["files"]["a.json"]["status"] == "QUEUED"
    assert hub_state["messages"] == ["m"]


def test_abort_on_none_writes_nothing(hub, hub_state):
    head = hub.head()
    assert guarded_commit(hub, _abort, "m") is None
    assert hub.head() == head
    assert hub_state["files"] == {}


def test_retries_and_redecides_on_conflict(hub, hub_state):
    hub_state["conflicts"].append(PENDING_OTHER)
    seen: list[set[str]] = []
    decide = partial(_recording_write, seen, QUEUED_A, "ok")
    assert guarded_commit(hub, decide, "m", sleep=_no_sleep) == "ok"
    assert seen == [set(), {"other.json"}]
    assert set(hub_state["files"]) == {"a.json", "other.json"}


def test_queue_busy_after_retry_limit(hub, hub_state):
    hub_state["always_conflict"] = True
    seen: list[set[str]] = []
    decide = partial(_recording_write, seen, QUEUED_A, "ok")
    with pytest.raises(QueueBusy):
        guarded_commit(hub, decide, "m", retries=3, sleep=_no_sleep)
    assert len(seen) == 4
    assert "a.json" not in hub_state["files"]


@pytest.mark.parametrize("status", [409, 412])
def test_hf_hub_maps_conflict_statuses_to_conflict(status):
    api = MagicMock()
    response = MagicMock(status_code=status)
    api.create_commit.side_effect = HfHubHTTPError("stale", response=response)
    with pytest.raises(Conflict):
        hf_hub(api, "org/repo").commit(QUEUED_A, "sha0", "m")
    assert api.create_commit.call_args.kwargs["parent_commit"] == "sha0"


def _full(user: str = "alice") -> dict:
    return queue_store.new_record(
        "geometrical", user, "1.0", "{}", "2025-01-01T00:00:00"
    )


def _fake_download(tmp_path, contents, downloads, filename, revision, **_kwargs):
    downloads.append(filename)
    path = tmp_path / f"{revision}-{filename}"
    path.write_bytes(contents[filename])
    return str(path)


def _fake_tree(contents, *_args, **_kwargs):
    return [
        RepoFile(path=p, size=len(c), oid=hashlib.sha1(c).hexdigest())
        for p, c in contents.items()
    ] + [RepoFile(path="README.md", size=1, oid="r"), RepoFolder(path="d", oid="t")]


def _fake_repo(tmp_path, monkeypatch, contents: dict[str, bytes]):
    """A fake api + download serving `contents` (mutable), recording downloads."""
    downloads: list[str] = []
    monkeypatch.setattr(
        queue_hub,
        "hf_hub_download",
        partial(_fake_download, tmp_path, contents, downloads),
    )
    api = MagicMock()
    api.list_repo_tree.side_effect = partial(_fake_tree, contents)
    return api, downloads


def test_hf_hub_read_skips_malformed_record(tmp_path, monkeypatch, caplog):
    good = _full()
    missing = {k: v for k, v in _full("bob").items() if k != "claim_id"}
    contents = {
        "good.json": json.dumps(good).encode(),
        "bad.json": b"{not json",
        "nostatus.json": b'{"user": "x"}',
        "statusonly.json": b'{"status": "QUEUED"}',
        "missing.json": json.dumps(missing).encode(),
        "latin1.json": b'{"user": "\xe9"}',
        "list.json": b"[1, 2]",
    }
    api, _ = _fake_repo(tmp_path, monkeypatch, contents)
    with caplog.at_level(logging.WARNING):
        snapshot = hf_hub(api, "org/repo").read("sha0")
    assert snapshot == {"good.json": good}
    for name in set(contents) - {"good.json"}:
        assert name in caplog.text


def test_hf_hub_read_downloads_only_changed_blobs(tmp_path, monkeypatch):
    contents = {
        "a.json": json.dumps(_full("a")).encode(),
        "b.json": json.dumps(_full("b")).encode(),
        "c.json": json.dumps(_full("c")).encode(),
    }
    api, downloads = _fake_repo(tmp_path, monkeypatch, contents)
    hub = hf_hub(api, "org/repo")
    hub.read("sha0")
    assert sorted(downloads) == ["a.json", "b.json", "c.json"]
    downloads.clear()
    changed = _full("a") | {"status": "PENDING"}
    contents["a.json"] = json.dumps(changed).encode()
    del contents["c.json"]
    snapshot = hub.read("sha1")
    assert downloads == ["a.json"]
    assert snapshot == {"a.json": changed, "b.json": _full("b")}
    kwargs = api.list_repo_tree.call_args.kwargs
    assert kwargs["revision"] == "sha1"
    assert kwargs["recursive"] is True

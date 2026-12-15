from functools import partial

import pytest
from queue_hub import QueueBusy, guarded_commit

QUEUED_A = {"a": {"status": "QUEUED"}}
PENDING_OTHER = {"other": {"status": "PENDING"}}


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
    assert hub_state["files"]["a"]["status"] == "QUEUED"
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
    assert seen == [set(), {"other"}]
    assert set(hub_state["files"]) == {"a", "other"}


def test_queue_busy_after_retry_limit(hub, hub_state):
    hub_state["always_conflict"] = True
    seen: list[set[str]] = []
    decide = partial(_recording_write, seen, QUEUED_A, "ok")
    with pytest.raises(QueueBusy):
        guarded_commit(hub, decide, "m", retries=3, sleep=_no_sleep)
    assert len(seen) == 4
    assert "a" not in hub_state["files"]

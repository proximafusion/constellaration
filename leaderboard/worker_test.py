import json
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import submit
import worker
from about import MAX_EVAL_PER_PROBLEM
from queue_hub import guarded_commit
from queue_store import (
    BACKFILL,
    FAILED,
    FINISHED,
    PENDING,
    QUEUED,
    RUNNING,
    STALE_AFTER,
    new_record,
    slots_used,
)
from submit_test import _upload_n

T0 = datetime(2026, 12, 3, 12, 0, 0)
LATER = T0 + timedelta(hours=1)


def _add(hub, i, status=QUEUED, user="alice", problem="geometrical", **fields):
    ts = (T0 + timedelta(seconds=i)).isoformat()
    record = new_record(problem, user, "1.0", f'{{"i": {i}}}', ts)
    record["status"] = status
    if status in (PENDING, RUNNING):
        record["promoted_at"] = ts
    record.update(fields)
    path = record["submission_filename"]
    hub.commit({path: record}, hub.head(), "seed")
    return path


def _fixed(now: datetime) -> datetime:
    return now


def _new_calls(fail: Exception | None = None) -> dict:
    return {"fail": fail, "log": [], "written": []}


def _fake_evaluate(calls: dict, problem_type: str, input_file: str) -> dict:
    calls["log"].append(("evaluate", problem_type, input_file))
    if calls["fail"] is not None:
        exc, calls["fail"] = calls["fail"], None
        raise exc
    return {"score": 1.0}


def _fake_write(calls: dict, record: dict, result) -> str:  # noqa: ARG001
    calls["log"].append(("write", record["submission_filename"]))
    calls["written"].append(dict(record))
    return "result.json"


def _run_once(hub, calls, worker_id="w1", now=LATER, evaluate=None, status=None):
    return worker.run_once(
        hub,
        worker_id,
        worker.new_status() if status is None else status,
        evaluate=evaluate or partial(_fake_evaluate, calls),
        write=partial(_fake_write, calls),
        clock=partial(_fixed, now),
    )


def _claim(hub, worker_id="w1", now=LATER):
    return worker.claim(hub, worker_id, partial(_fixed, now))


def _promote(hub, now=LATER):
    return worker.promote(hub, partial(_fixed, now))


def _logging_commit(commit, log, files, parent, message):
    for r in files.values():
        log.append(("commit", r["status"]))
    return commit(files, parent, message)


def _hooked_read(read, hooks: list, sha: str) -> dict[str, dict]:
    """Read, then run the next pending hook (a concurrent actor)."""
    snapshot = read(sha)
    if hooks:
        hooks.pop(0)()
    return snapshot


def _append_claim(claims: list, hub, worker_id: str) -> None:
    claims.append(_claim(hub, worker_id))


def test_promotes_before_claiming(hub, hub_state):
    path = _add(hub, 0)
    calls = _new_calls()
    assert _run_once(hub, calls) == FINISHED
    assert calls["written"][0]["submission_filename"] == path
    assert hub_state["files"][path]["status"] == FINISHED


def test_claims_oldest_promoted_at(hub):
    _add(hub, 0, PENDING, promoted_at=(T0 + timedelta(minutes=5)).isoformat())
    older = _add(hub, 1, PENDING, promoted_at=T0.isoformat())
    claimed = _claim(hub)
    assert claimed is not None
    assert claimed[0] == older


def test_claim_sets_running_fields(hub, hub_state):
    path = _add(hub, 0, PENDING)
    claimed = _claim(hub)
    assert claimed is not None
    record = hub_state["files"][path]
    assert record["status"] == RUNNING
    assert record["started_at"] == LATER.isoformat()
    assert record["worker_id"] == "w1"
    assert record["claim_id"]
    assert record["claim_id"] == claimed[1]["claim_id"]


def test_success_writes_result_then_finished(hub, hub_state):
    path = _add(hub, 0, PENDING)
    calls = _new_calls()
    logged = hub._replace(commit=partial(_logging_commit, hub.commit, calls["log"]))
    assert _run_once(logged, calls) == FINISHED
    kinds = [c[0] if c[0] != "commit" else c[1] for c in calls["log"]]
    assert kinds == [RUNNING, "evaluate", "write", FINISHED]
    assert hub_state["files"][path]["finished_at"] == LATER.isoformat()


def test_exception_marks_failed_and_frees_slot(hub, hub_state):
    for i in range(MAX_EVAL_PER_PROBLEM):
        _add(hub, i, PENDING)
    queued = _add(hub, 10)
    calls = _new_calls(fail=RuntimeError("VMEC failed"))
    assert _run_once(hub, calls) == FAILED
    failed = [r for r in hub_state["files"].values() if r["status"] == FAILED]
    assert len(failed) == 1
    assert failed[0]["error"] == "VMEC failed"
    assert calls["written"] == []
    assert _promote(hub) == 1
    assert hub_state["files"][queued]["status"] == PENDING


def test_stale_running_is_reclaimed(hub, hub_state):
    path = _add(
        hub, 0, RUNNING, started_at=T0.isoformat(), worker_id="dead", claim_id="old"
    )
    later = T0 + timedelta(seconds=STALE_AFTER + 1)
    assert _run_once(hub, _new_calls(), worker_id="w2", now=later) == FINISHED
    assert hub_state["files"][path]["worker_id"] == "w2"
    assert hub_state["files"][path]["status"] == FINISHED


def test_fresh_running_is_not_reclaimed(hub):
    _add(hub, 0, RUNNING, started_at=T0.isoformat(), claim_id="old")
    assert _claim(hub) is None


def _requeue(path: str, snapshot: dict[str, dict]):
    old = snapshot[path]
    record = {
        **old,
        "status": QUEUED,
        "claim_id": None,
        "promoted_at": None,
        "evaluation": old["evaluation"] + 1,
    }
    return {path: record}, None


def _requeuing_evaluate(hub, path, problem_type, input_file):  # noqa: ARG001
    guarded_commit(hub, partial(_requeue, path), "admin requeue")
    return {"score": 1.0}


def test_lost_claim_drops_finish(hub, hub_state):
    path = _add(hub, 0, PENDING)
    status = worker.new_status()
    evaluate = partial(_requeuing_evaluate, hub, path)
    calls = _new_calls()
    outcome = _run_once(hub, calls, evaluate=evaluate, status=status)
    assert outcome == worker.LOST
    assert calls["written"] == []  # no result published for a lost claim
    assert status["last_outcome"] == worker.LOST
    assert hub_state["files"][path]["status"] == QUEUED


def test_result_uses_evaluation(hub):
    _add(hub, 0, PENDING, evaluation=1)
    calls = _new_calls()
    _run_once(hub, calls)
    assert calls["written"][0]["evaluation"] == 1
    assert calls["written"][0]["status"] == RUNNING


def _recording_evaluate(seen: dict, problem_type, input_file):  # noqa: ARG001
    seen.update(json.loads(Path(input_file).read_text()))
    return {}


def test_evaluate_reads_record_file(hub, hub_state):
    path = _add(hub, 0, PENDING)
    seen: dict = {}
    _run_once(hub, _new_calls(), evaluate=partial(_recording_evaluate, seen))
    assert seen["design_json"] == hub_state["files"][path]["design_json"]


def test_two_workers_claim_each_record_once(hub, hub_state):
    for i in range(3):
        _add(hub, i, PENDING)
    claims: list = []
    hooks = [partial(_append_claim, claims, hub, "B")]
    a_hub = hub._replace(read=partial(_hooked_read, hub.read, hooks))
    claims.append(_claim(a_hub, "A"))
    claims.append(_claim(a_hub, "A"))
    assert _claim(a_hub, "A") is None
    paths = [c[0] for c in claims if c is not None]
    assert len(paths) == 3
    assert len(set(paths)) == 3
    assert {r["worker_id"] for r in hub_state["files"].values()} == {"A", "B"}


def _checked_commit(commit, hub_state, files, parent, message):
    sha = commit(files, parent, message)
    used = slots_used(hub_state["files"], "alice", "geometrical", T0, STALE_AFTER)
    assert used <= MAX_EVAL_PER_PROBLEM
    return sha


def _submit(hub, tmp_path, profile, i):
    submit.submit_design("geometrical", _upload_n(tmp_path, i), profile, hub)


def test_slots_never_exceed_five_under_concurrency(hub, hub_state, tmp_path):
    profile = cast(Any, SimpleNamespace(username="alice"))
    checked = hub._replace(commit=partial(_checked_commit, hub.commit, hub_state))
    hooks: list = []
    worker_hub = checked._replace(read=partial(_hooked_read, checked.read, hooks))
    for n in range(8):
        hooks.append(partial(_submit, checked, tmp_path, profile, 2 * n))
        _promote(worker_hub)
        _submit(checked, tmp_path, profile, 2 * n + 1)
    _promote(worker_hub)
    assert (
        slots_used(hub_state["files"], "alice", "geometrical", T0, STALE_AFTER)
        == MAX_EVAL_PER_PROBLEM
    )


class Stop(Exception):
    pass


def _stopping_sleep(slept: list, n: int, seconds: float) -> None:
    slept.append(seconds)
    if len(slept) >= n:
        raise Stop


def _flaky_head(head, failures: list) -> str:
    if failures:
        raise failures.pop(0)
    return head()


def _run_forever(hub, calls, status, slept, n):
    worker.run_forever(
        hub,
        "w1",
        status,
        sleep=partial(_stopping_sleep, slept, n),
        evaluate=partial(_fake_evaluate, calls),
        write=partial(_fake_write, calls),
        clock=partial(_fixed, LATER),
    )


def test_hub_error_does_not_kill_loop(hub):
    _add(hub, 0, PENDING)
    calls = _new_calls()
    flaky = hub._replace(
        head=partial(_flaky_head, hub.head, [ConnectionError("hub down")])
    )
    status = worker.new_status()
    slept: list = []
    with pytest.raises(Stop):
        _run_forever(flaky, calls, status, slept, 2)
    assert slept == [worker.RUNNER_INTERVAL, worker.RUNNER_INTERVAL]
    assert len(calls["written"]) == 1
    assert status["last_outcome"] == FINISHED


def test_empty_queue_sleeps_interval(hub):
    status = worker.new_status()
    slept: list = []
    with pytest.raises(Stop):
        _run_forever(hub, _new_calls(), status, slept, 1)
    assert slept == [worker.RUNNER_INTERVAL]
    assert status["last_poll"] == LATER.isoformat()
    assert status["current"] is None


def test_claims_pending_before_backfill(hub, hub_state):
    backfill = _add(hub, 0, status=BACKFILL, promoted_at=T0.isoformat())
    pending = _add(hub, 1, status=PENDING, user="bob")
    assert slots_used(hub_state["files"], "alice", "geometrical", LATER, 0) == 0
    claims = [_claim(hub), _claim(hub)]
    assert [c[0] for c in claims if c is not None] == [pending, backfill]


def test_idle_worker_backfills_an_old_design(hub, hub_state):
    old = {
        "user": "alice",
        "problem_type": "geometrical",
        "score": 0.9,
        "design_json": '{"i": 0}',
        "evaluator_version": "0.9",
        "submission_time": T0.isoformat(),
        "submission_filename": "geometrical/0.9/old_alice.json",
    }
    calls = _new_calls()
    outcome = worker.run_once(
        hub,
        "w1",
        worker.new_status(),
        evaluate=partial(_fake_evaluate, calls),
        write=partial(_fake_write, calls),
        clock=partial(_fixed, LATER),
        results=lambda: [old],
    )
    assert outcome == FINISHED
    [record] = hub_state["files"].values()
    assert record["resubmitted_from"] == old["submission_filename"]
    assert record["user"] == "alice"
    assert record["design_json"] == old["design_json"]


def test_idle_worker_backfills_while_another_worker_runs(hub, hub_state):
    running = _add(hub, 0, status=RUNNING, user="bob", claim_id="other")
    old = {
        "user": "alice",
        "problem_type": "geometrical",
        "score": 0.9,
        "design_json": '{"old": 1}',
        "evaluator_version": "0.9",
        "submission_time": T0.isoformat(),
        "submission_filename": "geometrical/0.9/old_alice.json",
    }
    path = worker.backfill(hub, lambda: [old], partial(_fixed, LATER))
    assert path is not None
    assert hub_state["files"][path]["status"] == BACKFILL
    assert hub_state["files"][running]["status"] == RUNNING

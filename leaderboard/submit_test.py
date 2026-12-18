import json
import types
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any, cast

import gradio as gr
import pytest
import queue_hub
import submit
from queue_store import FAILED, FINISHED, PENDING, request_id

VACUUM = {
    "boundary": {
        "r_cos": [[0.0, 1.0, 0.1]],
        "z_sin": [[0.0, 0.0, 0.1]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
}

PROFILE = cast(Any, types.SimpleNamespace(username="alice"))


def _upload(tmp_path, content: bytes):
    path = tmp_path / "design.json"
    path.write_bytes(content)
    # gradio passes an object with the upload's path in `.name`.
    return cast(Any, types.SimpleNamespace(name=str(path)))


def _design_json(i: int) -> str:
    """A valid, distinct Design per `i`."""
    design = json.loads(json.dumps(VACUUM))
    design["boundary"]["r_cos"][0][2] = 0.1 + i * 0.001
    return json.dumps(design)


def _upload_n(tmp_path, i: int):
    path = tmp_path / f"design{i}.json"
    path.write_text(_design_json(i))
    return cast(Any, types.SimpleNamespace(name=str(path)))


def _matches(match: dict, record: dict) -> bool:
    return all(record[k] == v for k, v in match.items())


def _records(hub_state, **match):
    return list(filter(partial(_matches, match), hub_state["files"].values()))


def _submit(hub, tmp_path, i: int, problem: str = "geometrical") -> str:
    return submit.submit_design(problem, _upload_n(tmp_path, i), PROFILE, hub)


def _busy(*_args, **_kwargs):
    raise queue_hub.QueueBusy("busy")


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (json.dumps([VACUUM]).encode(), "takes one Design object"),
        (b"\xff\xfe\x00", "UTF-8"),
        (b"", "Not a valid Design"),
    ],
    ids=["invalid_design", "non_utf8", "empty"],
)
def test_bad_file_rejected_before_upload(tmp_path, hub, hub_state, content, error):
    with pytest.raises(gr.Error, match=error):
        submit.submit_design("geometrical", _upload(tmp_path, content), PROFILE, hub)
    assert hub_state["files"] == {}


def test_valid_design_stored_as_record(tmp_path, hub, hub_state, design_store):
    text = json.dumps(VACUUM)
    submit.submit_design("geometrical", _upload(tmp_path, text.encode()), PROFILE, hub)
    (record,) = hub_state["files"].values()
    assert design_store[("geometrical", record["design_sha256"])] == text
    assert "design_json" not in record
    assert record["problem_type"] == "geometrical"
    assert record["user"] == "alice"


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_submission_time_is_naive_utc_without_deprecated_utcnow(
    tmp_path, hub, hub_state
):
    submit.submit_design(
        "geometrical", _upload(tmp_path, json.dumps(VACUUM).encode()), PROFILE, hub
    )
    (record,) = hub_state["files"].values()
    stamp = datetime.fromisoformat(record["submission_time"])
    # No UTC offset: the timestamp is part of the file name.
    assert stamp.tzinfo is None
    assert abs(datetime.now(UTC).replace(tzinfo=None) - stamp) < timedelta(minutes=1)
    assert "+" not in record["id"]


def test_not_logged_in_rejected(tmp_path, hub, hub_state):
    with pytest.raises(gr.Error, match="Log in to submit."):
        submit.submit_design(
            "geometrical", _upload(tmp_path, json.dumps(VACUUM).encode()), None, hub
        )
    assert hub_state["files"] == {}


def test_first_five_pending_then_queued_with_positions(tmp_path, hub, hub_state):
    msgs = [_submit(hub, tmp_path, i) for i in range(20)]
    assert len(hub_state["files"]) == 20
    statuses = [r["status"] for r in hub_state["files"].values()]
    assert statuses.count("PENDING") == 5
    assert statuses.count("QUEUED") == 15
    assert all(r["promoted_at"] for r in _records(hub_state, status="PENDING"))
    assert all(r["promoted_at"] is None for r in _records(hub_state, status="QUEUED"))
    assert msgs[4] == "Submitted: evaluating soon."
    assert msgs[5] == "Submitted: position 1 in your queue for geometrical."
    assert msgs[19] == "Submitted: position 15 in your queue for geometrical."


def test_other_problem_has_own_slots(tmp_path, hub, hub_state):
    for i in range(5):
        _submit(hub, tmp_path, i)
    msg = _submit(hub, tmp_path, 9, "simple_to_build")
    assert msg == "Submitted: evaluating soon."
    (record,) = _records(hub_state, problem_type="simple_to_build")
    assert record["status"] == "PENDING"


def test_duplicate_rejected_including_failed(tmp_path, hub, hub_state):
    _submit(hub, tmp_path, 0)
    (path,) = hub_state["files"]
    hub_state["files"][path]["status"] = FAILED
    with pytest.raises(
        gr.Error,
        match="You already submitted this design for geometrical on this "
        "leaderboard version.",
    ):
        _submit(hub, tmp_path, 0)
    assert len(hub_state["files"]) == 1


def test_same_design_new_version_accepted(tmp_path, hub, hub_state, monkeypatch):
    _submit(hub, tmp_path, 0)
    monkeypatch.setattr(submit, "CONSTELLARATION_VERSION", "9.9.9")
    _submit(hub, tmp_path, 0)
    assert len(hub_state["files"]) == 2


def test_concurrent_duplicate_produces_one_record(tmp_path, hub, hub_state):
    # A concurrent submit of the same design lands between read and commit.
    concurrent, _ = submit.place_submission(
        {}, "geometrical", "alice", submit.CONSTELLARATION_VERSION, _design_json(0)
    )
    hub_state["conflicts"].append(concurrent)
    with pytest.raises(gr.Error, match="You already submitted this design"):
        _submit(hub, tmp_path, 0)
    assert len(hub_state["files"]) == 1


def test_queued_when_older_queued_exists_even_with_free_slot(tmp_path, hub, hub_state):
    for i in range(6):
        _submit(hub, tmp_path, i)
    # An evaluation finishes, freeing a slot before the runner promotes.
    pending = next(p for p, r in hub_state["files"].items() if r["status"] == PENDING)
    hub_state["files"][pending]["status"] = FINISHED
    msg = _submit(hub, tmp_path, 6)
    assert msg == "Submitted: position 2 in your queue for geometrical."


def test_queue_busy_message(tmp_path, monkeypatch, hub):
    monkeypatch.setattr(submit, "guarded_commit", _busy)
    with pytest.raises(gr.Error, match="The queue is busy; please try again."):
        _submit(hub, tmp_path, 0)


def test_record_path_and_version(tmp_path, hub, hub_state, monkeypatch):
    monkeypatch.setattr(submit, "CONSTELLARATION_VERSION", "1.2+dev/x")
    _submit(hub, tmp_path, 0)
    ((path, record),) = hub_state["files"].items()
    stamp = record["submission_time"].replace(":", "-")
    assert path == request_id("geometrical", "1.2+dev/x", stamp, "alice")
    assert path.startswith("geometrical/1.2_dev_x/")
    assert record["id"] == path
    assert record["constellaration_version"] == "1.2+dev/x"


def test_place_submission_is_a_plain_function_of_the_snapshot():
    design_json = json.dumps(VACUUM)
    files, position = submit.place_submission(
        {}, "geometrical", "alice", "1.0", design_json
    )
    (record,) = files.values()
    assert record["status"] == "PENDING"
    assert position is None
    with pytest.raises(submit.DuplicateSubmission):
        submit.place_submission(files, "geometrical", "alice", "1.0", design_json)


def test_submit_warns_when_mhd_stable_will_be_sampled(hub, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(submit.gr, "Warning", warnings.append)
    many = "[" + ", ".join(_design_json(i) for i in range(21)) + "]"
    msg = submit.submit_design(
        "mhd_stable", _upload(tmp_path, many.encode()), PROFILE, hub
    )
    assert len(warnings) == 1
    assert "Only 20 of them will be evaluated" in warnings[0]
    assert warnings[0] in msg


def test_submit_does_not_warn_for_twenty_designs(hub, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(submit.gr, "Warning", warnings.append)
    enough = "[" + ", ".join(_design_json(i) for i in range(20)) + "]"
    submit.submit_design("mhd_stable", _upload(tmp_path, enough.encode()), PROFILE, hub)
    assert warnings == []

from queue_store import BACKFILL, FAILED, FINISHED, PENDING, QUEUED, RUNNING
from queue_views import (
    evaluation_queue_frame,
    my_submissions_frame,
    submission_queue_frame,
)


def _rec(user, status, submitted, promoted=None, problem="geometrical", error=None):
    return {
        "user": user,
        "problem_type": problem,
        "constellaration_version": "1.0",
        "status": status,
        "submission_time": submitted,
        "promoted_at": promoted,
        "started_at": None,
        "finished_at": None,
        "error": error,
    }


SNAP = {
    "a": _rec("alice", PENDING, "2025-01-01T00:00:00", "2025-01-03T00:00:00"),
    "b": _rec("bob", RUNNING, "2025-01-02T00:00:00", "2025-01-02T12:00:00"),
    "c": _rec("bob", QUEUED, "2025-01-05T00:00:00"),
    "d": _rec("alice", QUEUED, "2025-01-06T00:00:00", problem="mhd_stable"),
    "e": _rec("alice", QUEUED, "2025-01-04T00:00:00", problem="mhd_stable"),
    "f": _rec("alice", FAILED, "2024-12-01T00:00:00", error="VMEC failed"),
    "g": _rec("bob", FINISHED, "2024-12-02T00:00:00"),
}


def test_evaluation_queue_frame_order_and_columns():
    frame = evaluation_queue_frame(SNAP)
    assert list(frame.columns) == [
        "user",
        "problem",
        "version",
        "status",
        "submitted at",
        "promoted at",
        "started at",
    ]
    assert list(frame["user"]) == ["bob", "alice"]
    assert list(frame["status"]) == [RUNNING, PENDING]


def test_submission_queue_frame_only_queued():
    frame = submission_queue_frame(SNAP)
    assert list(frame.columns) == ["user", "problem", "version", "submitted at"]
    assert list(frame["submitted at"]) == [
        "2025-01-04T00:00:00",
        "2025-01-06T00:00:00",
        "2025-01-05T00:00:00",
    ]


def test_my_submissions_only_owner_with_errors():
    frame = my_submissions_frame(SNAP, "alice")
    assert list(frame.columns) == [
        "problem",
        "version",
        "status",
        "submitted at",
        "finished at",
        "error",
    ]
    assert set(frame["error"].dropna()) == {"VMEC failed"}
    assert "bob" not in frame.to_string()
    assert list(frame["submitted at"]) == sorted(frame["submitted at"], reverse=True)
    assert len(frame) == 4


def test_my_submissions_empty_when_logged_out():
    frame = my_submissions_frame(SNAP, None)
    assert frame.empty
    assert "error" in frame.columns


def test_evaluation_queue_lists_backfills_last():
    backfill = _rec("carol", BACKFILL, "2025-01-01T00:00:00", "2025-01-01T00:00:00")
    frame = evaluation_queue_frame({**SNAP, "h": backfill})
    assert list(frame["status"]) == [RUNNING, PENDING, BACKFILL]

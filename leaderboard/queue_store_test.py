import json
from datetime import datetime, timedelta

import pytest
from about import MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS
from queue_store import (
    BACKFILL,
    FAILED,
    FINISHED,
    PENDING,
    QUEUED,
    RUNNING,
    find_duplicate,
    is_stale,
    new_record,
    next_backfill,
    next_claim,
    promotions,
    queue_position,
    request_id,
    result_id,
    safe_version,
    slots_used,
)

NOW = datetime(2026, 1, 10, 12, 0, 0)
STALE = 172800


def snap(*pairs):
    return dict(pairs)


def test_safe_version():
    assert safe_version("0.4.1.dev18+g55e1bdc5b") == "0.4.1.dev18_g55e1bdc5b"


def test_paths():
    p = request_id("geometrical", "1.0+g1", "2026-12-03T10-00-00", "alice")
    assert p == "geometrical/1.0_g1/2026-12-03T10-00-00_alice"
    assert result_id(p, 2) == "geometrical/1.0_g1/2026-12-03T10-00-00_alice_eval2"


@pytest.mark.parametrize(
    ("extra_seconds", "expected"),
    [(0, False), (1, True)],  # 0: exactly 172800 s later
)
def test_stale_boundary(make_record, extra_seconds, expected):
    r = make_record(
        "a", "g", RUNNING, "2026-01-01T00:00:00", started="2026-01-01T00:00:00"
    )[1]
    t = datetime(2026, 1, 3) + timedelta(seconds=extra_seconds)
    assert is_stale(r, t, STALE) is expected


def test_only_running_records_are_stale(make_record):
    r = make_record(
        "a", "g", PENDING, "2026-01-01T00:00:00", promoted="2026-01-01T00:00:00"
    )[1]
    assert not is_stale(r, NOW, STALE)


def test_slots_count_pending_and_running_per_user_and_problem(make_record):
    s = snap(
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:01", promoted="2026-01-01T00:00:01"
        ),
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:02", promoted="2026-01-01T00:00:02"
        ),
        make_record(
            "a",
            "g",
            RUNNING,
            "2026-01-01T00:00:03",
            promoted="2026-01-01T00:00:03",
            started="2025-01-01T00:00:00",
        ),  # stale, still counts
        make_record("a", "g", QUEUED, "2026-01-01T00:00:04"),
        make_record("a", "g", FINISHED, "2026-01-01T00:00:05"),
        make_record("a", "g", FAILED, "2026-01-01T00:00:06"),
        make_record(
            "a", "h", PENDING, "2026-01-01T00:00:07", promoted="2026-01-01T00:00:07"
        ),
        make_record(
            "b", "g", PENDING, "2026-01-01T00:00:08", promoted="2026-01-01T00:00:08"
        ),
    )
    assert slots_used(s, "a", "g", NOW, STALE) == 3


def test_promotions_fill_free_slots_oldest_first_never_above_limit(make_record):
    s = snap(
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:01", promoted="2026-01-01T00:00:01"
        ),
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:02", promoted="2026-01-01T00:00:02"
        ),
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:03", promoted="2026-01-01T00:00:03"
        ),
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:04", promoted="2026-01-01T00:00:04"
        ),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:30"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:10"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:20"),
    )
    assert promotions(s, 5) == ["g/v/2026-01-01T00-00-10_a"]


def test_promotions_fill_all_free_slots_in_submission_order(make_record):
    s = snap(
        make_record("a", "g", QUEUED, "2026-01-01T00:00:30"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:10"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:20"),
    )
    assert promotions(s, 2) == [
        "g/v/2026-01-01T00-00-10_a",
        "g/v/2026-01-01T00-00-20_a",
    ]


def test_promotions_are_per_problem_and_per_user(make_record):
    s = snap(
        *[
            make_record(
                "a",
                "g",
                PENDING,
                f"2026-01-01T00:00:0{i}",
                promoted=f"2026-01-01T00:00:0{i}",
            )
            for i in range(5)
        ],
        make_record("a", "g", QUEUED, "2026-01-01T00:01:00"),
        make_record("a", "h", QUEUED, "2026-01-01T00:02:00"),
        make_record("a", "h", QUEUED, "2026-01-01T00:03:00"),
        make_record("b", "g", QUEUED, "2026-01-01T00:04:00"),
    )
    assert sorted(promotions(s, 5)) == sorted(
        [
            "h/v/2026-01-01T00-02-00_a",
            "h/v/2026-01-01T00-03-00_a",
            "g/v/2026-01-01T00-04-00_b",
        ]
    )


def test_next_claim_oldest_promoted_at_and_includes_stale(make_record):
    s = snap(
        make_record(
            "a", "g", PENDING, "2026-01-01T00:00:01", promoted="2026-01-09T00:00:00"
        ),
        make_record(
            "b",
            "g",
            RUNNING,
            "2026-01-01T00:00:02",
            promoted="2026-01-02T00:00:00",
            started="2026-01-02T00:00:00",
        ),  # stale at NOW
        make_record(
            "c",
            "g",
            RUNNING,
            "2026-01-01T00:00:03",
            promoted="2026-01-01T00:00:00",
            started="2026-01-09T11:00:00",
        ),  # fresh
    )
    assert next_claim(s, NOW, STALE) == "g/v/2026-01-01T00-00-02_b"


def test_next_claim_none_when_nothing_claimable(make_record):
    s = snap(make_record("a", "g", QUEUED, "2026-01-01T00:00:01"))
    assert next_claim(s, NOW, STALE) is None


@pytest.mark.parametrize(
    ("user", "problem", "version", "expected"),
    [
        ("a", "g", "1.0", "g/1.0/2026-01-01T00-00-01_a"),
        ("a", "g", "2.0", None),
        ("b", "g", "1.0", None),
        ("a", "h", "1.0", None),
    ],
)
def test_duplicate_within_version_including_failed(
    make_record, user, problem, version, expected
):
    s = snap(
        make_record("a", "g", FAILED, "2026-01-01T00:00:01", sha="abc", version="1.0")
    )
    assert find_duplicate(s, user, problem, version, "abc") == expected


def test_queue_position(make_record):
    s = snap(
        make_record("a", "g", QUEUED, "2026-01-01T00:00:01"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:02"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:03"),
        make_record("a", "h", QUEUED, "2026-01-01T00:00:00"),
    )
    assert queue_position(s, "g/v/2026-01-01T00-00-03_a") == 3


def test_new_record_fields():
    r = new_record("g", "alice", "v", "abc", "2026-12-03T10:00:00")
    assert r["status"] == QUEUED
    assert r["evaluation"] == 0
    assert r["claim_id"] is None
    assert r["submission_time"] == "2026-12-03T10:00:00"
    assert r["id"] == "g/v/2026-12-03T10-00-00_alice"
    assert r["design_sha256"] == "abc"


def _result(user, score, design, submitted, version="old", problem="geometrical"):
    return {
        "user": user,
        "problem_type": problem,
        "score": score,
        "design_sha256": design,
        "evaluator_version": version,
        "submission_time": submitted,
        "request_id": f"{problem}/{version}/{submitted}_{user}",
    }


def _backfill_order(snapshot, results):
    """The designs `next_backfill` picks, in order, finishing each one."""
    picked = []
    for i in range(10):
        record = next_backfill(snapshot, results, "new", NOW + timedelta(seconds=i))
        if record is None:
            return picked
        assert record["status"] == BACKFILL
        picked.append(record["design_sha256"])
        snapshot[record["id"]] = {**record, "status": FINISHED}
    raise AssertionError("next_backfill never ran out")


def test_next_backfill_takes_each_users_best_first():
    results = [
        _result("alice", 0.5, "a2", "2026-01-01T00:00:00"),
        _result("alice", 0.9, "a1", "2026-01-03T00:00:00"),
        _result("bob", 0.7, "b1", "2026-01-02T00:00:00"),
        _result("bob", 0.6, "c1", "2026-01-04T00:00:00", problem="max_beta"),
    ]
    # Rank 1 of every user and problem, oldest first; then rank 2.
    assert _backfill_order({}, results) == ["b1", "a1", "c1", "a2"]


def test_next_backfill_skips_what_was_tried_on_the_current_version(make_record):
    results = [
        _result("alice", 0.9, "tried", "2026-01-01T00:00:00"),
        _result("alice", 0.8, "twice", "2026-01-02T00:00:00"),
        _result("alice", 0.7, "twice", "2026-01-03T00:00:00"),
        _result("alice", 0.6, "current", "2026-01-04T00:00:00", version="new"),
        _result("test", 0.5, "test user", "2026-01-05T00:00:00"),
    ]
    path, failed = make_record(
        "alice",
        "geometrical",
        FAILED,
        "2026-01-06T00:00:00",
        sha="tried",
        version="new",
    )
    assert _backfill_order({path: failed}, results) == ["twice"]


@pytest.mark.parametrize("status", [QUEUED, PENDING, BACKFILL])
def test_next_backfill_waits_for_other_work(make_record, status):
    path, record = make_record("bob", "geometrical", status, "2026-01-06T00:00:00")
    results = [_result("alice", 0.9, "a1", "2026-01-01T00:00:00")]
    assert next_backfill({path: record}, results, "new", NOW) is None


def test_next_backfill_is_not_blocked_by_a_running_record(make_record):
    path, running = make_record("bob", "geometrical", RUNNING, "2026-01-06T00:00:00")
    results = [_result("alice", 0.9, "a1", "2026-01-01T00:00:00")]
    record = next_backfill({path: running}, results, "new", NOW)
    assert record is not None
    assert record["design_sha256"] == "a1"


def test_next_backfill_keeps_mhd_stable_with_too_many_designs(design_store):
    many, enough = "many", "enough"
    design_store[("mhd_stable", many)] = json.dumps(
        [{}] * (MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS + 1)
    )
    design_store[("mhd_stable", enough)] = json.dumps(
        [{}] * MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS
    )
    results = [
        _result("alice", 0.9, many, "2026-01-01T00:00:00", problem="mhd_stable"),
        _result("alice", 0.8, enough, "2026-01-02T00:00:00", problem="mhd_stable"),
        _result("bob", 0.7, many, "2026-01-03T00:00:00"),
    ]
    assert _backfill_order({}, results) == [many, many, enough]

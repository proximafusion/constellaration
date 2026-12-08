import hashlib
from datetime import datetime, timedelta

import pytest
from queue_store import (
    FAILED,
    FINISHED,
    PENDING,
    QUEUED,
    RUNNING,
    find_duplicate,
    is_stale,
    new_record,
    next_claim,
    promotions,
    queue_position,
    result_path,
    safe_version,
    slots_used,
    submission_path,
)

NOW = datetime(2026, 1, 10, 12, 0, 0)
STALE = 172800


def snap(*pairs):
    return dict(pairs)


def test_safe_version():
    assert safe_version("0.4.1.dev18+g55e1bdc5b") == "0.4.1.dev18_g55e1bdc5b"


def test_paths():
    p = submission_path("geometrical", "1.0+g1", "2026-12-03T10-00-00", "alice")
    assert p == "geometrical/1.0_g1/2026-12-03T10-00-00_alice.json"
    assert (
        result_path(p, 2) == "geometrical/1.0_g1/2026-12-03T10-00-00_alice_eval2.json"
    )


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
    assert promotions(s, 5) == ["g/v/2026-01-01T00-00-10_a.json"]


def test_promotions_fill_all_free_slots_in_submission_order(make_record):
    s = snap(
        make_record("a", "g", QUEUED, "2026-01-01T00:00:30"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:10"),
        make_record("a", "g", QUEUED, "2026-01-01T00:00:20"),
    )
    assert promotions(s, 2) == [
        "g/v/2026-01-01T00-00-10_a.json",
        "g/v/2026-01-01T00-00-20_a.json",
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
            "h/v/2026-01-01T00-02-00_a.json",
            "h/v/2026-01-01T00-03-00_a.json",
            "g/v/2026-01-01T00-04-00_b.json",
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
    assert next_claim(s, NOW, STALE) == "g/v/2026-01-01T00-00-02_b.json"


def test_next_claim_none_when_nothing_claimable(make_record):
    s = snap(make_record("a", "g", QUEUED, "2026-01-01T00:00:01"))
    assert next_claim(s, NOW, STALE) is None


@pytest.mark.parametrize(
    ("user", "problem", "version", "expected"),
    [
        ("a", "g", "1.0", "g/1.0/2026-01-01T00-00-01_a.json"),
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
    assert queue_position(s, "g/v/2026-01-01T00-00-03_a.json") == 3


def test_new_record_fields():
    r = new_record("g", "alice", "v", '{"x": 1}', "2026-12-03T10:00:00")
    assert r["status"] == QUEUED
    assert r["evaluation"] == 0
    assert r["claim_id"] is None
    assert r["submission_time"] == "2026-12-03T10:00:00"
    assert r["submission_filename"] == "g/v/2026-12-03T10-00-00_alice.json"
    assert r["boundary_sha256"] == hashlib.sha256(b'{"x": 1}').hexdigest()

"""Pure rules for the submission and evaluation queues. No Hub access."""

import hashlib
import os
import posixpath
import re
from datetime import UTC, datetime
from functools import partial

QUEUED = "QUEUED"
PENDING = "PENDING"
RUNNING = "RUNNING"
FINISHED = "FINISHED"
FAILED = "FAILED"

STALE_AFTER: float = float(os.environ.get("CONSTELLARATION_STALE_AFTER", "172800"))

_UNSAFE_VERSION_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def now_iso() -> str:
    return datetime.now(UTC).replace(tzinfo=None).isoformat()


def safe_version(version: str) -> str:
    return _UNSAFE_VERSION_CHARS.sub("_", version)


def submission_path(problem_type: str, version: str, timestamp: str, user: str) -> str:
    """`timestamp` must already have `:` replaced by `-`."""
    return f"{problem_type}/{safe_version(version)}/{timestamp}_{user}.json"


def result_path(submission_filename: str, evaluation: int) -> str:
    directory = posixpath.dirname(submission_filename)
    stem = posixpath.basename(submission_filename).removesuffix(".json")
    return f"{directory}/{stem}_eval{evaluation}.json"


# Keys every queue record must have; records without them are skipped on read.
REQUIRED_FIELDS = (
    "submission_filename",
    "submission_time",
    "problem_type",
    "user",
    "constellaration_version",
    "boundary_sha256",
    "status",
    "promoted_at",
    "started_at",
    "evaluation",
    "claim_id",
)


def new_record(
    problem_type: str,
    user: str,
    version: str,
    boundary_json: str,
    timestamp: str,
) -> dict:
    return {
        "submission_filename": submission_path(
            problem_type, version, timestamp.replace(":", "-"), user
        ),
        "submission_time": timestamp,
        "problem_type": problem_type,
        "user": user,
        "constellaration_version": version,
        "boundary_json": boundary_json,
        "boundary_sha256": hashlib.sha256(boundary_json.encode("utf-8")).hexdigest(),
        "status": QUEUED,
        "promoted_at": None,
        "started_at": None,
        "finished_at": None,
        "error": None,
        "evaluation": 0,
        "worker_id": None,
        "claim_id": None,
    }


def is_stale(record: dict, now: datetime, stale_after: float) -> bool:
    if record["status"] != RUNNING or not record["started_at"]:
        return False
    started = datetime.fromisoformat(record["started_at"])
    return (now - started).total_seconds() > stale_after


def _slots(snapshot: dict[str, dict], user: str, problem_type: str) -> int:
    return sum(
        1
        for r in snapshot.values()
        if r["user"] == user
        and r["problem_type"] == problem_type
        and r["status"] in (PENDING, RUNNING)
    )


def slots_used(
    snapshot: dict[str, dict],
    user: str,
    problem_type: str,
    now: datetime,
    stale_after: float,
) -> int:
    # A stale RUNNING record keeps its slot until it finishes or fails, so
    # `now` and `stale_after` do not change the count.
    del now, stale_after
    return _slots(snapshot, user, problem_type)


def find_duplicate(
    snapshot: dict[str, dict],
    user: str,
    problem_type: str,
    version: str,
    boundary_sha256: str,
) -> str | None:
    for path, r in snapshot.items():
        if (
            r["user"] == user
            and r["problem_type"] == problem_type
            and r["constellaration_version"] == version
            and r["boundary_sha256"] == boundary_sha256
        ):
            return path
    return None


def _queue_order(snapshot: dict[str, dict], path: str) -> tuple[str, str]:
    return (snapshot[path]["submission_time"], path)


def _queued_for(snapshot: dict[str, dict], user: str, problem_type: str) -> list[str]:
    paths = [
        p
        for p, r in snapshot.items()
        if r["user"] == user
        and r["problem_type"] == problem_type
        and r["status"] == QUEUED
    ]
    return sorted(paths, key=partial(_queue_order, snapshot))


def queue_position(snapshot: dict[str, dict], path: str) -> int:
    record = snapshot[path]
    queued = _queued_for(snapshot, record["user"], record["problem_type"])
    return queued.index(path) + 1


def promotions(snapshot: dict[str, dict], limit: int) -> list[str]:
    pairs = {
        (r["user"], r["problem_type"])
        for r in snapshot.values()
        if r["status"] == QUEUED
    }
    result: list[str] = []
    for user, problem_type in sorted(pairs):
        free = limit - _slots(snapshot, user, problem_type)
        result.extend(_queued_for(snapshot, user, problem_type)[: max(free, 0)])
    return result


def next_claim(
    snapshot: dict[str, dict], now: datetime, stale_after: float
) -> str | None:
    candidates = [
        (r["promoted_at"], p)
        for p, r in snapshot.items()
        if r["promoted_at"] is not None
        and (r["status"] == PENDING or is_stale(r, now, stale_after))
    ]
    if not candidates:
        return None
    return min(candidates)[1]

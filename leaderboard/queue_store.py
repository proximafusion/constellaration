"""Pure rules for the submission and evaluation queues. No Hub access."""

import hashlib
import os
import posixpath
import re
from datetime import UTC, datetime
from functools import partial
from operator import itemgetter

from about import too_many_designs

QUEUED = "QUEUED"
PENDING = "PENDING"
RUNNING = "RUNNING"
FINISHED = "FINISHED"
FAILED = "FAILED"
# An old design re-run on the current version when nothing else is waiting. It
# waits behind every PENDING record and takes none of its user's slots.
BACKFILL = "BACKFILL"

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
    "design_sha256",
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
    design_json: str,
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
        "design_json": design_json,
        "design_sha256": hashlib.sha256(design_json.encode("utf-8")).hexdigest(),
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
    design_sha256: str,
) -> str | None:
    for path, r in snapshot.items():
        if (
            r["user"] == user
            and r["problem_type"] == problem_type
            and r["constellaration_version"] == version
            and r["design_sha256"] == design_sha256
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
    if candidates:
        return min(candidates)[1]
    backfills = [
        (r["submission_time"], p)
        for p, r in snapshot.items()
        if r["status"] == BACKFILL
    ]
    return min(backfills)[1] if backfills else None


def _design_sha256(design_json: str) -> str:
    return hashlib.sha256(design_json.encode("utf-8")).hexdigest()


def _old_designs(results: list[dict], version: str) -> dict[tuple, dict]:
    """Results scored on another version, by (user, problem, design hash).

    A design submitted more than once is kept once, with its best score. One
    with more than `MAX_DESIGNS` Designs is left out: it would now be rejected.
    """
    best: dict[tuple, dict] = {}
    for result in results:
        if result.get("evaluator_version") == version or result["user"] == "test":
            continue
        if too_many_designs(result["problem_type"], result["design_json"]):
            continue
        key = (
            result["user"],
            result["problem_type"],
            _design_sha256(result["design_json"]),
        )
        if key not in best or result["score"] > best[key]["score"]:
            best[key] = result
    return best


def nothing_waiting(snapshot: dict[str, dict]) -> bool:
    """Whether no record is waiting to be promoted or claimed.

    RUNNING records don't count: a worker only polls when it is evaluating
    nothing, so a record running elsewhere must not keep it idle.
    """
    waiting = (QUEUED, PENDING, BACKFILL)
    return all(r["status"] not in waiting for r in snapshot.values())


def next_backfill(
    snapshot: dict[str, dict], results: list[dict], version: str, now: datetime
) -> dict | None:
    """The BACKFILL record to add, or None while other work is waiting.

    Every user's best design on each problem goes first, then their second
    best, and so on; within a rank, the oldest submission first.
    """
    if not nothing_waiting(snapshot):
        return None
    tried = {
        (r["user"], r["problem_type"], r["design_sha256"])
        for r in snapshot.values()
        if r["constellaration_version"] == version
    }
    # Rank among all of a user's old designs, tried or not, so a rank stays
    # put as the designs above it are done.
    by_owner: dict[tuple[str, str], list[tuple[tuple, dict]]] = {}
    for key, result in _old_designs(results, version).items():
        by_owner.setdefault(key[:2], []).append((key, result))
    ranked: list[tuple[int, str, str, dict]] = []
    for owned in by_owner.values():
        owned.sort(key=lambda pair: pair[1]["score"], reverse=True)
        ranked.extend(
            (rank, r["submission_time"], r["submission_filename"], r)
            for rank, (key, r) in enumerate(owned)
            if key not in tried
        )
    if not ranked:
        return None
    best = min(ranked, key=itemgetter(0, 1, 2))[3]
    timestamp = now.isoformat()
    record = new_record(
        best["problem_type"], best["user"], version, best["design_json"], timestamp
    )
    if record["submission_filename"] in snapshot:  # same user, same instant
        return None
    record.update(
        status=BACKFILL,
        promoted_at=timestamp,  # lets a stale claim on it be taken over
        resubmitted_from=best["submission_filename"],
    )
    return record

"""Tables of the queues, built from a submissions snapshot."""

from operator import itemgetter

import pandas as pd
from queue_store import BACKFILL, PENDING, QUEUED, RUNNING

EVALUATION_QUEUE_COLUMNS = [
    "user",
    "problem",
    "version",
    "status",
    "submitted at",
    "promoted at",
    "started at",
]
SUBMISSION_QUEUE_COLUMNS = ["user", "problem", "version", "submitted at"]
MY_SUBMISSIONS_COLUMNS = [
    "problem",
    "version",
    "status",
    "submitted at",
    "finished at",
    "error",
]


def _row(record: dict) -> dict:
    return {
        "user": record["user"],
        "problem": record["problem_type"],
        "version": record["constellaration_version"],
        "status": record["status"],
        "submitted at": record["submission_time"],
        "promoted at": record.get("promoted_at"),
        "started at": record.get("started_at"),
        "finished at": record.get("finished_at"),
        "error": record.get("error"),
    }


def _is_backfill(record: dict) -> bool:
    return record["status"] == BACKFILL


def _promoted_key(record: dict) -> str:
    return record["promoted_at"] or ""


_submission_key = itemgetter("user", "problem_type", "submission_time")
_submitted_key = itemgetter("submission_time")


def _frame(records: list[dict], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([_row(r) for r in records], columns=pd.Index(columns))


def evaluation_queue_frame(snapshot: dict[str, dict]) -> pd.DataFrame:
    active = (PENDING, RUNNING, BACKFILL)
    records = [r for r in snapshot.values() if r["status"] in active]
    records.sort(key=_promoted_key)
    records.sort(key=_is_backfill)  # stable: backfills last, as they are claimed
    return _frame(records, EVALUATION_QUEUE_COLUMNS)


def submission_queue_frame(snapshot: dict[str, dict]) -> pd.DataFrame:
    records = [r for r in snapshot.values() if r["status"] == QUEUED]
    records.sort(key=_submission_key)
    return _frame(records, SUBMISSION_QUEUE_COLUMNS)


def my_submissions_frame(snapshot: dict[str, dict], user: str | None) -> pd.DataFrame:
    if user is None:
        return _frame([], MY_SUBMISSIONS_COLUMNS)
    records = [r for r in snapshot.values() if r["user"] == user]
    records.sort(key=_submitted_key, reverse=True)
    return _frame(records, MY_SUBMISSIONS_COLUMNS)

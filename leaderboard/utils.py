import logging
import threading
import time
from collections.abc import Callable
from functools import partial
from typing import NamedTuple, cast

import about
import pandas as pd
import pydantic
from about import results_repo
from parquet_store import results_hub
from queue_hub import Hub, guarded_commit
from queue_store import result_id
from schemas import RESULT_SCHEMA
from version import CONSTELLARATION_VERSION

logger = logging.getLogger(__name__)

# How often to ask the Hub whether the results dataset has changed.
RESULTS_HEAD_TTL = 30.0


class CachedResults(NamedTuple):
    checked: float
    sha: str | None
    frame: pd.DataFrame


# The cached results frame, shared by every session: "results" -> CachedResults.
RESULTS_CACHE: dict[str, CachedResults] = {}
_RESULTS_LOCK = threading.Lock()


def results_head() -> str | None:
    """The results dataset's head sha, or None if the Hub can't tell us."""
    try:
        return about.API.repo_info(results_repo, repo_type="dataset").sha
    except Exception:
        logger.warning("Could not read the head of %s", results_repo, exc_info=True)
        return None


def _result_rows(sha: str | None) -> list[dict]:
    hub = results_hub()
    return list(hub.read(sha or hub.head()).values())


def _download_results(sha: str | None) -> pd.DataFrame | None:
    """The results at `sha`, or None if they could not be read."""
    try:
        rows = _result_rows(sha)
    except Exception:
        logger.warning(
            "Could not read the results dataset %s; check that HF_TOKEN has read "
            "access to it. Showing an empty leaderboard.",
            results_repo,
            exc_info=True,
        )
        return None
    frame = pd.DataFrame(rows, columns=pd.Index(RESULT_SCHEMA.names))
    return latest_evaluations(frame)


BACKFILL_COLUMNS = [
    "user",
    "problem_type",
    "score",
    "design_sha256",
    "evaluator_version",
    "submission_time",
    "request_id",
]


def backfill_rows() -> list[dict]:
    """The leaderboard's results as rows for `queue_store.next_backfill`."""
    frame = load_results()
    if not set(BACKFILL_COLUMNS) - {"evaluator_version"} <= set(frame.columns):
        return []
    frame = frame.reindex(columns=BACKFILL_COLUMNS)
    frame = frame.dropna(subset=["score", "design_sha256"])
    frame["evaluator_version"] = frame["evaluator_version"].astype(object)
    frame = frame.where(frame.notna(), None)
    return cast(list[dict], frame.to_dict("records"))


def latest_evaluations(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one result per submission: its highest evaluation.

    A worker that lost its claim can still publish an older evaluation.
    """
    ordered = frame.sort_values(["evaluation", "id"], kind="stable")
    latest = ordered.drop_duplicates("request_id", keep="last")
    return cast(pd.DataFrame, latest.sort_index())


def load_results(
    cache: dict[str, CachedResults] = RESULTS_CACHE,
    head: Callable[[], str | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> pd.DataFrame:
    """Every result in the results dataset, one row per result file.

    Downloads only when the dataset's head sha has changed, checking it at most
    every RESULTS_HEAD_TTL seconds. If the head is unknown, downloads every
    time. The frame is shared: copy it before changing it.
    """
    head = results_head if head is None else head
    with _RESULTS_LOCK:
        now = clock()
        cached = cache.get("results")
        if (
            cached is not None and now - cached.checked < RESULTS_HEAD_TTL
        ) and cached.sha is not None:
            return cached.frame
        sha = head()
        if cached is not None and sha is not None and sha == cached.sha:
            cache["results"] = cached._replace(checked=now)
            return cached.frame
        frame = _download_results(sha)
        if frame is None:  # cached without a sha, so the next call retries
            frame = pd.DataFrame(columns=pd.Index(RESULT_SCHEMA.names))
            sha = None
        cache["results"] = CachedResults(now, sha, frame)
        return frame


QUEUE_FIELDS = {
    "status",
    "promoted_at",
    "started_at",
    "finished_at",
    "error",
    "worker_id",
    "claim_id",
    "design_json",
}


def result_row(record: dict, result, evaluator_version: str) -> dict:
    """The results-dataset row for evaluating the queue `record`."""
    if isinstance(result, pydantic.BaseModel):
        result = result.model_dump()
    row = {k: v for k, v in record.items() if k not in QUEUE_FIELDS | {"id"}}
    row.update(result)
    row["id"] = result_id(record["id"], record["evaluation"])
    row["request_id"] = record["id"]
    row["evaluator_version"] = evaluator_version
    if "objective" in result:  # one design
        row["objectives"] = []
        row["feasibilities"] = []
    else:  # several designs: per-design values, plus their mean feasibility
        row["objectives"] = [
            [{"value": value, "minimize": minimize} for value, minimize in design]
            for design in result["objectives"]
        ]
        row["feasibilities"] = list(result["feasibility"])
        row["objective"] = 0.0
        row["minimize_objective"] = True
        row["feasibility"] = sum(row["feasibilities"]) / len(row["feasibilities"])
    return row


def decide_result(
    snapshot: dict[str, dict], row: dict
) -> tuple[dict[str, dict], str] | None:
    """Add `row` unless a result with its id is already there."""
    if row["id"] in snapshot:
        return None
    return {row["id"]: row}, row["id"]


def write_results(
    record: dict,
    result,
    evaluator_version: str = CONSTELLARATION_VERSION,
    hub: Hub | None = None,
) -> str:
    """Publish the result of evaluating `record`. Returns the result id."""
    row = result_row(record, result, evaluator_version)
    guarded_commit(
        hub or results_hub(),
        partial(decide_result, row=row),
        f"Add result {row['id']}",
    )
    return row["id"]

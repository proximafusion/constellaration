"""The evaluator: promotes queued submissions, claims one, scores it."""

import logging
import os
import socket
import time
import uuid
from datetime import UTC, datetime
from functools import partial
from typing import Callable

import designs
from about import MAX_EVAL_PER_PROBLEM
from evaluation import evaluate_problem, subsample_designs
from parquet_store import requests_hub
from queue_hub import Hub, guarded_commit
from queue_store import (
    FAILED,
    FINISHED,
    PENDING,
    RUNNING,
    STALE_AFTER,
    next_backfill,
    next_claim,
    nothing_waiting,
    promotions,
)
from utils import backfill_rows, write_results
from version import CONSTELLARATION_VERSION

logger = logging.getLogger(__name__)

RUNNER_INTERVAL = float(os.environ.get("CONSTELLARATION_RUNNER_INTERVAL", "60"))
WORKER_ID = os.environ.get(
    "CONSTELLARATION_WORKER_ID", f"{socket.gethostname()}-{os.getpid()}"
)
LOST = "LOST"
# Re-run old designs on the current version when nothing else is waiting.
BACKFILL_ENABLED = os.environ.get("CONSTELLARATION_BACKFILL", "1") != "0"


def _utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def new_status() -> dict:
    """The worker's status, read by the status page and updated in place."""
    return {"last_poll": None, "current": None, "last_outcome": None}


def decide_promotion(
    snapshot: dict[str, dict], clock: Callable[[], datetime]
) -> tuple[dict[str, dict], int] | None:
    paths = promotions(snapshot, MAX_EVAL_PER_PROBLEM)
    if not paths:
        return None
    now = clock().isoformat()
    files = {p: {**snapshot[p], "status": PENDING, "promoted_at": now} for p in paths}
    return files, len(paths)


def decide_claim(
    snapshot: dict[str, dict], worker_id: str, clock: Callable[[], datetime]
) -> tuple[dict[str, dict], tuple[str, dict]] | None:
    now = clock()
    path = next_claim(snapshot, now, STALE_AFTER)
    if path is None:
        return None
    record = {
        **snapshot[path],
        "status": RUNNING,
        "started_at": now.isoformat(),
        "worker_id": worker_id,
        "claim_id": uuid.uuid4().hex,
    }
    return {path: record}, (path, record)


def decide_finish(
    snapshot: dict[str, dict],
    path: str,
    claim_id: str,
    fields: dict,
    clock: Callable[[], datetime],
) -> tuple[dict[str, dict], bool] | None:
    record = snapshot.get(path)
    if record is None or record["status"] != RUNNING or record["claim_id"] != claim_id:
        return None
    finished = {**record, **fields, "finished_at": clock().isoformat()}
    return {path: finished}, True


def decide_backfill(
    snapshot: dict[str, dict],
    results: Callable[[], list[dict]],
    clock: Callable[[], datetime],
) -> tuple[dict[str, dict], str] | None:
    if not nothing_waiting(snapshot):  # don't load results while work waits
        return None
    record = next_backfill(snapshot, results(), CONSTELLARATION_VERSION, clock())
    if record is None:
        return None
    path = record["id"]
    return {path: record}, path


def backfill(
    hub: Hub, results: Callable[[], list[dict]], clock: Callable[[], datetime]
) -> str | None:
    """Add one BACKFILL record if nothing is waiting. Never raises."""
    decide = partial(decide_backfill, results=results, clock=clock)
    try:
        path = guarded_commit(hub, decide, "Backfill an old design")
        if path is not None:
            logger.info("Queued backfill %s", path)
        return path
    except Exception:  # never let backfilling stop real evaluations
        logger.exception("Backfill failed")
        return None


def promote(hub: Hub, clock: Callable[[], datetime] = _utcnow) -> int:
    decide = partial(decide_promotion, clock=clock)
    count = guarded_commit(hub, decide, "Promote queued submissions") or 0
    if count:
        logger.info("Promoted %d submissions", count)
    return count


def claim(
    hub: Hub, worker_id: str, clock: Callable[[], datetime] = _utcnow
) -> tuple[str, dict] | None:
    decide = partial(decide_claim, worker_id=worker_id, clock=clock)
    return guarded_commit(hub, decide, f"Claim by {worker_id}")


def finish(
    hub: Hub,
    path: str,
    claim_id: str,
    fields: dict,
    clock: Callable[[], datetime] = _utcnow,
) -> bool:
    """Record `fields` on `path` iff this worker still holds claim `claim_id`."""
    decide = partial(
        decide_finish, path=path, claim_id=claim_id, fields=fields, clock=clock
    )
    return bool(guarded_commit(hub, decide, f"{fields['status']} {path}"))


def holds_claim(hub: Hub, path: str, claim_id: str) -> bool:
    """Whether `path` is still running under claim `claim_id`."""
    record = hub.read(hub.head()).get(path)
    return (
        record is not None
        and record["status"] == RUNNING
        and record["claim_id"] == claim_id
    )


def evaluate_record(record: dict, evaluate: Callable = evaluate_problem):
    """Score a record; over-long multi-design lists are sampled to MAX_DESIGNS."""
    problem = record["problem_type"]
    design = designs.load_design(problem, record["design_sha256"])
    return evaluate(problem, subsample_designs(problem, design))


def run_once(
    hub: Hub,
    worker_id: str,
    status: dict,
    evaluate: Callable = evaluate_problem,
    write: Callable = write_results,
    clock: Callable[[], datetime] = _utcnow,
    results: Callable[[], list[dict]] | None = None,
) -> str | None:
    """One poll. With `results`, backfills from them first if nothing waits."""
    status["last_poll"] = clock().isoformat()
    promote(hub, clock)
    if results is not None:
        backfill(hub, results, clock)
    claimed = claim(hub, worker_id, clock)
    if claimed is None:
        logger.debug("Queue empty")
        return None
    path, record = claimed
    claimed_at = time.monotonic()
    logger.info(
        "Claimed %s (%s, claim %s)",
        path,
        record["problem_type"],
        record["claim_id"],
    )
    status["current"] = path
    try:
        fields: dict | None
        try:
            result = evaluate_record(record, evaluate)
            # Evaluating can take hours: don't publish if the claim was lost
            # meanwhile. A small window remains between this check and finish().
            if holds_claim(hub, path, record["claim_id"]):
                write(record, result)
                fields = {"status": FINISHED}
            else:
                fields = None
        except Exception as e:  # any failure of this submission
            logger.exception("Evaluating %s failed", path)
            fields = {"status": FAILED, "error": str(e)}
        outcome = (
            fields["status"]
            if fields is not None
            and finish(hub, path, record["claim_id"], fields, clock)
            else LOST
        )
    finally:
        status["current"] = None
    if outcome == LOST:
        logger.warning("Lost the claim on %s; dropping its outcome", path)
    logger.info(
        "Finished %s: %s in %.1fs", path, outcome, time.monotonic() - claimed_at
    )
    status["last_outcome"] = outcome
    return outcome


def run_forever(
    hub: Hub,
    worker_id: str,
    status: dict,
    sleep: Callable[[float], None] = time.sleep,
    evaluate: Callable = evaluate_problem,
    write: Callable = write_results,
    clock: Callable[[], datetime] = _utcnow,
    results: Callable[[], list[dict]] | None = None,
) -> None:
    while True:
        try:
            outcome = run_once(hub, worker_id, status, evaluate, write, clock, results)
        except Exception:
            logger.exception("Worker loop error")
            outcome = None
        if outcome is None:
            sleep(RUNNER_INTERVAL)


if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.ERROR)
    run_forever(
        requests_hub(),
        WORKER_ID,
        new_status(),
        results=backfill_rows if BACKFILL_ENABLED else None,
    )

import logging
import threading
import time
from collections.abc import Callable
from functools import partial
from typing import NamedTuple, cast

import about
import pandas as pd
import pydantic
from about import requests_repo, results_repo
from datasets import Features, Value, load_dataset
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub import hf_hub_download
from parquet_store import results_hub
from queue_hub import Hub, guarded_commit
from queue_store import result_id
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


RESULT_FEATURES = Features(
    {
        "submission_filename": Value("string"),
        "submission_time": Value("string"),
        "problem_type": Value("string"),
        "user": Value("string"),
        "constellaration_version": Value("string"),
        "design_json": Value("string"),
        "evaluation": Value("int64"),
        "resubmitted_from": Value("string"),
        "objective": Value("float64"),
        "minimize_objective": Value("bool"),
        "feasibility": Value("float64"),
        "score": Value("float64"),
        "evaluator_version": Value("string"),
        "result_filename": Value("string"),
        "objectives": Value("string"),
        "feasibilities": Value("string"),
        "mirrored_from_repo": Value("string"),
        "mirrored_from_revision": Value("string"),
        "mirrored_from_filename": Value("string"),
    }
)


def _download_results(sha: str | None) -> pd.DataFrame:
    try:
        # Explicit data_files: otherwise `datasets` infers splits from path names,
        # and a `.dev` version directory makes every result a validation row.
        ds = load_dataset(
            results_repo,
            data_files="**/*.json",
            split="train",
            revision=sha,
            features=RESULT_FEATURES,
        )
    except EmptyDatasetError:
        # The dataset exists but holds no results yet.
        return pd.DataFrame()
    except (DatasetNotFoundError, FileNotFoundError):
        logger.warning(
            "Results dataset %s not found or not readable; check that HF_TOKEN "
            "has read access to it. Showing an empty leaderboard.",
            results_repo,
        )
        return pd.DataFrame()
    # `to_pandas` keeps the columns of an empty dataset; `pd.DataFrame` doesn't.
    return latest_evaluations(cast(pd.DataFrame, ds.to_pandas()))


BACKFILL_COLUMNS = [
    "user",
    "problem_type",
    "score",
    "design_json",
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
    frame = frame.dropna(subset=["score", "design_json"])
    frame["evaluator_version"] = frame["evaluator_version"].astype(object)
    frame = frame.where(frame.notna(), None)
    return cast(list[dict], frame.to_dict("records"))


def latest_evaluations(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one result per submission: its highest evaluation.

    A worker that lost its claim can still publish an older evaluation.
    """
    if not {"submission_filename", "evaluation", "result_filename"} <= set(
        frame.columns
    ):
        return frame
    ordered = frame.sort_values(["evaluation", "result_filename"], kind="stable")
    latest = ordered.drop_duplicates("submission_filename", keep="last")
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
        cache["results"] = CachedResults(now, sha, frame)
        return frame


def read_result_from_hub(filename):
    local_path = hf_hub_download(
        repo_id=results_repo,
        repo_type="dataset",
        filename=filename,
    )
    return local_path


def read_submission_from_hub(filename):
    local_path = hf_hub_download(
        repo_id=requests_repo,
        repo_type="dataset",
        filename=filename,
    )
    return local_path


QUEUE_FIELDS = {
    "status",
    "promoted_at",
    "started_at",
    "finished_at",
    "error",
    "worker_id",
    "claim_id",
    "design_sha256",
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

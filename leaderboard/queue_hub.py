"""The Hub interface to a dataset, and compare-and-swap commits on it."""

import logging
import os
import random
import time
from collections.abc import Callable
from typing import NamedTuple, TypeVar

logger = logging.getLogger(__name__)

CAS_RETRIES = int(os.environ.get("CONSTELLARATION_CAS_RETRIES", "5"))

T = TypeVar("T")


class Conflict(Exception):
    """The commit's parent is no longer the dataset head."""


class QueueBusy(Exception):
    """A guarded commit kept conflicting past its retry limit."""


class Hub(NamedTuple):
    """Access to a dataset: its head sha, its records at a sha, and commits."""

    head: Callable[[], str]
    read: Callable[[str], dict[str, dict]]
    commit: Callable[[dict[str, dict], str, str], str]


def hf_head(api, repo_id: str) -> str:
    sha = api.repo_info(repo_id, repo_type="dataset").sha
    assert sha is not None
    return sha


def guarded_commit(
    hub: Hub,
    decide: Callable[[dict[str, dict]], tuple[dict[str, dict], T] | None],
    message: str,
    retries: int = CAS_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> T | None:
    """Commit what `decide` returns for the snapshot at head, iff head is unchanged.

    Re-reads and re-decides on conflict, up to `retries` times, then raises
    QueueBusy. Returns None without writing if `decide` returns None.
    """
    for attempt in range(retries + 1):
        sha = hub.head()
        decision = decide(hub.read(sha))
        if decision is None:
            return None
        files, result = decision
        try:
            hub.commit(files, sha, message)
            return result
        except Conflict:
            if attempt < retries:
                sleep(random.uniform(0, 0.5 * 2**attempt))
    raise QueueBusy(message)

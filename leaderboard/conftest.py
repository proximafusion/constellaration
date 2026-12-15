"""Make the Space's flat modules importable, as `python app.py` does."""

import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from functools import partial  # noqa: E402

import pytest  # noqa: E402
from queue_hub import Conflict, Hub  # noqa: E402


def build_record(
    user,
    problem,
    status,
    submitted,
    promoted=None,
    started=None,
    sha="x",
    version="v",
):
    """Return `(path, record)` for a minimal queue record."""
    path = f"{problem}/{version}/{submitted.replace(':', '-')}_{user}"
    return path, {
        "id": path,
        "submission_time": submitted,
        "problem_type": problem,
        "user": user,
        "constellaration_version": version,
        "design_sha256": sha,
        "status": status,
        "promoted_at": promoted,
        "started_at": started,
        "evaluation": 0,
    }


@pytest.fixture
def make_record():
    return build_record


# The designs committed through memory hubs: (problem, sha) -> design_json.
DESIGNS: dict[tuple[str, str], str] = {}


@pytest.fixture(autouse=True)
def design_store(monkeypatch):
    """Serve `designs.load_design` from what memory hubs committed."""
    import designs

    DESIGNS.clear()
    monkeypatch.setattr(designs, "load_design", lambda p, sha: DESIGNS[(p, sha)])
    return DESIGNS


def memory_head(state: dict) -> str:
    return state["sha"]


def memory_read(state: dict, sha: str) -> dict[str, dict]:  # noqa: ARG001
    return {path: dict(record) for path, record in state["files"].items()}


def _apply(state: dict, files: dict[str, dict], message: str) -> str:
    for path, record in files.items():
        record = dict(record)
        if "design_json" in record:  # stored once, by hash, as the real store does
            key = (record["problem_type"], record["design_sha256"])
            DESIGNS[key] = record.pop("design_json")
        state["files"][path] = record
    state["messages"].append(message)
    state["sha"] = str(int(state["sha"]) + 1)
    return state["sha"]


def memory_commit(
    state: dict, files: dict[str, dict], parent: str, message: str
) -> str:
    """Commit iff `parent` is head. Pending `conflicts` (files dicts) are
    applied first as foreign commits, making this commit conflict."""
    if state.get("always_conflict"):
        raise Conflict("always conflicting")
    if state["conflicts"]:
        _apply(state, state["conflicts"].pop(0), "concurrent")
    if parent != state["sha"]:
        raise Conflict(f"{parent} is not head {state['sha']}")
    return _apply(state, files, message)


def memory_hub(state: dict) -> Hub:
    return Hub(
        head=partial(memory_head, state),
        read=partial(memory_read, state),
        commit=partial(memory_commit, state),
    )


@pytest.fixture
def hub_state() -> dict:
    return {"sha": "0", "files": {}, "conflicts": [], "messages": []}


@pytest.fixture
def hub(hub_state) -> Hub:
    return memory_hub(hub_state)


@pytest.fixture(autouse=True)
def no_results_head(monkeypatch):
    """Tests never ask the Hub for the results dataset's head."""
    import utils

    monkeypatch.setattr(utils, "results_head", lambda: None)

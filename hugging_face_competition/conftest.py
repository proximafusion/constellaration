"""Make the Space's flat modules importable, as `python app.py` does."""

import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pytest  # noqa: E402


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
    path = f"{problem}/{version}/{submitted.replace(':', '-')}_{user}.json"
    return path, {
        "submission_filename": path,
        "submission_time": submitted,
        "problem_type": problem,
        "user": user,
        "constellaration_version": version,
        "boundary_sha256": sha,
        "status": status,
        "promoted_at": promoted,
        "started_at": started,
        "evaluation": 0,
    }


@pytest.fixture
def make_record():
    return build_record

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import datasets
import pandas as pd
import pytest
import utils
from queue_store import new_record

from constellaration import problems

SCALAR_RESULT = {"objective": 0.5, "feasibility": 0.0, "score": 0.9}
QUEUE_FIELDS = [
    "status",
    "promoted_at",
    "started_at",
    "finished_at",
    "error",
    "worker_id",
    "claim_id",
    "design_sha256",
    "evaluated",
]


def record_upload(uploads: dict, *, path_or_fileobj, path_in_repo, **_kwargs) -> None:
    """Stand-in for HfApi.upload_file: keep each uploaded file's JSON content."""
    uploads["contents"].append(json.loads(Path(path_or_fileobj).read_text()))
    uploads["paths"].append(path_in_repo)


@pytest.fixture
def uploads() -> dict:
    return {"contents": [], "paths": []}


@pytest.fixture
def recording_api(uploads):
    return SimpleNamespace(upload_file=partial(record_upload, uploads))


def build_queue_record(evaluation: int = 2) -> dict:
    rec = new_record("geometrical", "alice", "1.0+g1", "{}", "2026-12-03T10:00:00")
    return rec | {"evaluation": evaluation}


def test_result_path_and_versions(recording_api, uploads):
    path = utils.write_results(
        build_queue_record(), SCALAR_RESULT, "2.0", api=recording_api
    )
    assert path == "geometrical/1.0_g1/2026-12-03T10-00-00_alice_eval2.json"
    assert uploads["paths"] == [path]
    uploaded = uploads["contents"][0]
    assert uploaded["constellaration_version"] == "1.0+g1"
    assert uploaded["evaluator_version"] == "2.0"
    assert uploaded["result_filename"] == path


@pytest.mark.parametrize("field", QUEUE_FIELDS)
def test_result_has_no_queue_field(recording_api, uploads, field):
    utils.write_results(build_queue_record(), SCALAR_RESULT, "2.0", api=recording_api)
    assert field not in uploads["contents"][0]


def test_result_keeps_submission_fields(recording_api, uploads):
    utils.write_results(build_queue_record(), SCALAR_RESULT, "2.0", api=recording_api)
    uploaded = uploads["contents"][0]
    assert uploaded["user"] == "alice"
    assert uploaded["evaluation"] == 2


def test_evaluation_object_is_recorded(recording_api, uploads):
    result = problems.EvaluationSingleObjective(
        objective=0.5, minimize_objective=True, feasibility=0.0, score=0.9
    )
    utils.write_results(build_queue_record(), result, "2.0", api=recording_api)
    uploaded = uploads["contents"][0]
    assert uploaded["objective"] == 0.5
    assert uploaded["minimize_objective"] is True
    assert uploaded["score"] == 0.9


def test_list_feasibility_is_averaged_when_no_objective(recording_api, uploads):
    utils.write_results(
        build_queue_record(),
        {"objectives": [1.0, 2.0], "feasibility": [0.0, 0.5], "score": 0.1},
        "2.0",
        api=recording_api,
    )
    uploaded = uploads["contents"][0]
    assert uploaded["objective"] == 0.0
    assert uploaded["minimize_objective"] is True
    assert uploaded["feasibility"] == 0.25
    assert json.loads(uploaded["objectives"]) == [1.0, 2.0]


def test_get_user_is_removed():
    assert not hasattr(utils, "get_user")


def test_load_results_downloads_only_when_the_dataset_changes(monkeypatch):
    loads = []

    def load_dataset(*_args, revision, **_kwargs):
        loads.append(revision)
        return datasets.Dataset.from_pandas(pd.DataFrame({"user": [revision]}))

    monkeypatch.setattr(utils, "load_dataset", load_dataset)
    head = {"sha": "a"}
    now = {"t": 0.0}
    load = partial(
        utils.load_results, cache={}, head=lambda: head["sha"], clock=lambda: now["t"]
    )
    load()
    now["t"] = 100.0
    assert list(load()["user"]) == ["a"]
    head["sha"] = "b"
    now["t"] = 110.0  # within the head-check interval: still the cached frame
    assert list(load()["user"]) == ["a"]
    now["t"] = 200.0
    assert list(load()["user"]) == ["b"]
    assert loads == ["a", "b"]


def test_load_results_keeps_the_latest_evaluation_per_submission(monkeypatch):
    rows = pd.DataFrame(
        {
            "submission_filename": ["a.json", "a.json", "b.json"],
            "evaluation": [1, 0, 0],
            "result_filename": ["a_eval1.json", "a_eval0.json", "b_eval0.json"],
        }
    )
    monkeypatch.setattr(
        utils, "load_dataset", lambda *_a, **_k: datasets.Dataset.from_pandas(rows)
    )
    frame = utils.load_results(cache={}, head=lambda: None)
    assert sorted(frame["result_filename"]) == ["a_eval1.json", "b_eval0.json"]


def test_backfill_rows_keeps_scored_designs(monkeypatch):
    rows = pd.DataFrame(
        {
            "user": ["a", "b"],
            "problem_type": ["geometrical", "geometrical"],
            "score": [0.5, None],
            "design_json": ["{}", "{}"],
            "submission_time": ["t1", "t2"],
            "submission_filename": ["a.json", "b.json"],
        }
    )
    monkeypatch.setattr(utils, "load_results", lambda: rows)
    [row] = utils.backfill_rows()
    assert row["user"] == "a"
    assert row["evaluator_version"] is None


def test_download_results_accepts_files_with_different_columns(tmp_path, monkeypatch):
    """A later file with an extra column must not break the schema of earlier ones."""
    plain = tmp_path / "geometrical" / "0.4.0"
    later = tmp_path / "geometrical" / "0.4.1"
    plain.mkdir(parents=True)
    later.mkdir(parents=True)
    for name in ["a", "b", "c"]:
        record = {"submission_filename": f"{name}.json", "user": name, "score": 1.0}
        (plain / f"{name}_eval0.json").write_text(json.dumps(record))
    backfill = {
        "submission_filename": "d.json",
        "user": "d",
        "resubmitted_from": "a.json",
    }
    (later / "d_eval0.json").write_text(json.dumps(backfill))
    monkeypatch.setattr(utils, "results_repo", str(tmp_path))
    frame = utils._download_results(None).set_index("user")
    assert sorted(frame.index) == ["a", "b", "c", "d"]
    assert frame.loc["d", "resubmitted_from"] == "a.json"
    assert pd.isna(frame.loc["a", "resubmitted_from"])

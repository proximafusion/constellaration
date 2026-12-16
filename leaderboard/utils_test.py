import json
from functools import partial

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


def build_queue_record(evaluation: int = 2) -> dict:
    rec = new_record("geometrical", "alice", "1.0+g1", "{}", "2026-12-03T10:00:00")
    return rec | {"evaluation": evaluation}


def _written(hub_state) -> dict:
    [row] = hub_state["files"].values()
    return row


def test_result_id_and_versions(hub, hub_state):
    result_id = utils.write_results(build_queue_record(), SCALAR_RESULT, "2.0", hub)
    assert result_id == "geometrical/1.0_g1/2026-12-03T10-00-00_alice_eval2"
    row = _written(hub_state)
    assert row["id"] == result_id
    assert row["request_id"] == "geometrical/1.0_g1/2026-12-03T10-00-00_alice"
    assert row["constellaration_version"] == "1.0+g1"
    assert row["evaluator_version"] == "2.0"


@pytest.mark.parametrize("field", QUEUE_FIELDS)
def test_result_has_no_queue_field(hub, hub_state, field):
    utils.write_results(build_queue_record(), SCALAR_RESULT, "2.0", hub)
    assert field not in _written(hub_state)


def test_result_keeps_submission_fields(hub, hub_state):
    utils.write_results(build_queue_record(), SCALAR_RESULT, "2.0", hub)
    row = _written(hub_state)
    assert row["user"] == "alice"
    assert row["evaluation"] == 2


def test_evaluation_object_is_recorded(hub, hub_state):
    result = problems.EvaluationSingleObjective(
        objective=0.5, minimize_objective=True, feasibility=0.0, score=0.9
    )
    utils.write_results(build_queue_record(), result, "2.0", hub)
    row = _written(hub_state)
    assert row["objective"] == 0.5
    assert row["minimize_objective"] is True
    assert row["score"] == 0.9
    assert row["objectives"] == []
    assert row["feasibilities"] == []


def test_multi_objective_result_keeps_per_design_values(hub, hub_state):
    result = problems.EvaluationMultiObjective(
        objectives=[[(1.0, True)], [(2.0, False)]], feasibility=[0.0, 0.5], score=0.1
    )
    utils.write_results(build_queue_record(), result, "2.0", hub)
    row = _written(hub_state)
    assert row["objective"] == 0.0
    assert row["minimize_objective"] is True
    assert row["feasibility"] == 0.25
    assert row["feasibilities"] == [0.0, 0.5]
    assert row["objectives"] == [
        [{"value": 1.0, "minimize": True}],
        [{"value": 2.0, "minimize": False}],
    ]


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
            "request_id": ["a", "b"],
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


def test_decide_result_skips_an_existing_id():
    row = {"id": "geometrical/v/t_alice_eval0"}
    assert utils.decide_result({row["id"]: row}, row) is None
    assert utils.decide_result({}, row) == ({row["id"]: row}, row["id"])

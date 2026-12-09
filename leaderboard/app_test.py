from functools import partial
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import about
import app
import datasets
import gradio as gr
import gradio.oauth
import pandas as pd
import pytest
import utils
from datasets.data_files import EmptyDatasetError
from datasets.exceptions import DatasetNotFoundError
from queue_store import FINISHED, PENDING, QUEUED
from worker import new_status

MOCK_OAUTH_INFO = {
    "access_token": "mock-oauth-token",
    "token_type": "bearer",
    "expires_in": 3600,
    "scope": "openid profile",
    "userinfo": {"preferred_username": "alice", "name": "Alice"},
}


def mock_oauth_info() -> dict:
    return MOCK_OAUTH_INFO


@pytest.fixture(autouse=True)
def no_hf_login(monkeypatch):
    """Outside a Space, gradio mocks OAuth with the machine's HF login.

    CI has no login, so give gradio a fixed profile instead.
    """
    monkeypatch.setattr(gradio.oauth, "_get_mocked_oauth_info", mock_oauth_info)


ROWS = [
    {
        "submission_time": "2025-06-01 10:00:00",
        "problem_type": "geometrical",
        "user": "alice",
        "score": 0.9,
        "result_filename": "a_results.json",
    },
    {
        "submission_time": "2025-06-02 10:00:00",
        "problem_type": "mhd_stable",
        "user": "bob",
        "score": 12.0,
        "result_filename": "b_results.json",
    },
    {
        "submission_time": "2025-06-03 10:00:00",
        "problem_type": "geometrical",
        "user": "test",
        "score": 1.0,
        "result_filename": "t_results.json",
    },
]


@pytest.fixture
def fake_results(monkeypatch):
    """Patch the results dataset; returns the mutable list of rows it serves."""
    rows = [dict(r) for r in ROWS]

    def load_dataset(*_args, **_kwargs):
        return datasets.Dataset.from_pandas(pd.DataFrame(rows))

    monkeypatch.setattr(utils, "load_dataset", load_dataset)
    return rows


def test_requires_gradio_6():
    assert int(gr.__version__.split(".")[0]) >= 6


@pytest.mark.usefixtures("fake_results")
def test_interface_builds_and_keeps_admin_endpoint():
    demo = app.gradio_interface()
    assert "/admin_evaluate" in demo.get_api_info()["named_endpoints"]


@pytest.mark.usefixtures("fake_results")
def test_get_leaderboard_columns_and_hides_test_user():
    frame = app.get_leaderboard()
    assert list(frame.columns) == [
        "submission time",
        "problem type",
        "user",
        "score",
        "version",
        "full results",
    ]
    assert set(frame["version"]) == {"unknown"}
    assert not frame["user"].str.contains(">test<").any()


@pytest.mark.usefixtures("fake_results")
def test_interface_publishes_leaderboard_endpoint():
    demo = app.gradio_interface()
    assert "/leaderboard" in demo.get_api_info()["named_endpoints"]


def test_interface_builds_with_only_test_rows(fake_results):
    fake_results[:] = [r for r in fake_results if r["user"] == "test"]
    app.gradio_interface()


def _leaderboard_view(demo):
    return next(
        fn.fn
        for fn in demo.fns.values()
        if fn.api_name == "leaderboard" and fn.fn is not None
    )


def test_refresh_keeps_filters(fake_results):
    demo = app.gradio_interface()
    view = _leaderboard_view(demo)
    columns = app.LEADERBOARD_COLUMNS
    fake_results.append(
        {
            "submission_time": "2025-06-04 10:00:00",
            "problem_type": "geometrical",
            "user": "alice",
            "score": 0.95,
            "result_filename": "a2_results.json",
        }
    )
    update, _csv = view(columns, "alice", ["geometrical"])
    shown = update["value"].data
    assert len(shown) == 2
    assert set(shown["problem type"]) == {"geometrical"}


def test_interface_builds_with_no_rows(monkeypatch):
    columns = ["submission_time", "problem_type", "user", "score", "result_filename"]
    empty = datasets.Dataset.from_pandas(pd.DataFrame(columns=pd.Index(columns)))
    monkeypatch.setattr(utils, "load_dataset", lambda *_a, **_k: empty)
    app.gradio_interface()


def test_constellaration_is_imported_from_src():
    import constellaration

    src = Path(app.__file__).resolve().parent.parent / "src"
    assert Path(constellaration.__file__).resolve().is_relative_to(src)


@pytest.fixture
def missing_results(monkeypatch):
    def missing(*_a, **_k):
        raise DatasetNotFoundError("no such dataset")

    monkeypatch.setattr(utils, "load_dataset", missing)


@pytest.mark.usefixtures("missing_results")
def test_get_leaderboard_empty_when_results_dataset_missing():
    frame = app.get_leaderboard()
    assert list(frame.columns) == app.LEADERBOARD_COLUMNS
    assert frame.empty


@pytest.mark.usefixtures("missing_results")
def test_interface_builds_when_results_dataset_missing():
    app.gradio_interface()


@pytest.mark.usefixtures("missing_results")
def test_missing_results_dataset_logs_access_warning(caplog):
    with caplog.at_level("WARNING"):
        app.get_leaderboard()
    assert about.results_repo in caplog.text
    assert "HF_TOKEN" in caplog.text


def test_empty_results_dataset_is_an_empty_board_without_warning(monkeypatch, caplog):
    def empty(*_a, **_k):
        raise EmptyDatasetError("no data files")

    monkeypatch.setattr(utils, "load_dataset", empty)
    with caplog.at_level("WARNING"):
        frame = app.get_leaderboard()
    assert frame.empty
    assert list(frame.columns) == app.LEADERBOARD_COLUMNS
    assert "HF_TOKEN" not in caplog.text


@pytest.mark.usefixtures("fake_results")
def test_submit_dropdown_lists_five_problems():
    demo = app.gradio_interface()
    dropdown = next(
        b
        for b in demo.blocks.values()
        if isinstance(b, gr.Dropdown) and b.label == "Problem Type"
    )
    assert [value for _label, value in dropdown.choices] == about.PROBLEM_TYPES


REQUEUE_BASE = {
    "user": "alice",
    "problem_type": "geometrical",
    "submission_time": "2025-01-01T00:00:00",
    "promoted_at": "x",
    "started_at": "x",
    "finished_at": "x",
    "error": "x",
    "worker_id": "w",
    "claim_id": "c",
    "evaluation": 0,
}


def test_requeue_resets_fields_and_ignores_limit(hub, hub_state):
    hub_state["files"]["done.json"] = {**REQUEUE_BASE, "status": FINISHED}
    for i in range(about.MAX_EVAL_PER_PROBLEM):
        hub_state["files"][f"p{i}.json"] = {**REQUEUE_BASE, "status": PENDING}
    assert app.requeue("done.json", hub, {}) == "Requeued done.json"
    record = hub_state["files"]["done.json"]
    assert record["status"] == QUEUED
    assert record["evaluation"] == 1
    assert record["submission_time"] == "2025-01-01T00:00:00"
    for key in ("promoted_at", "started_at", "finished_at", "error"):
        assert record[key] is None
    assert record["worker_id"] is None
    assert record["claim_id"] is None
    assert hub_state["messages"] == ["Requeue done.json"]


def test_requeue_missing_submission_is_an_error(hub, hub_state):
    with pytest.raises(gr.Error):
        app.requeue("nope.json", hub, {})
    assert hub_state["files"] == {}


def test_requeue_busy_queue_is_an_error(hub, hub_state):
    hub_state["files"]["done.json"] = {**REQUEUE_BASE, "status": FINISHED}
    hub_state["always_conflict"] = True
    with pytest.raises(gr.Error, match="busy"):
        app.requeue("done.json", hub, {})


@pytest.mark.usefixtures("fake_results")
def test_interface_has_login_and_no_username_box():
    demo = app.gradio_interface()
    blocks = list(demo.blocks.values())
    assert any(isinstance(b, gr.LoginButton) for b in blocks)
    assert not any(isinstance(b, gr.Textbox) and b.label == "Username" for b in blocks)


def test_submit_chain_does_not_evaluate():
    assert not hasattr(app, "evaluate_boundary")
    assert "evaluate_boundary" not in Path(app.__file__).read_text()


def test_runner_role_builds_status_page():
    status = new_status()
    demo = app.runner_interface(status)
    text = app.runner_status_markdown(status)
    assert isinstance(demo, gr.Blocks)
    assert "Last evaluated" in text
    assert f"constellaration version: {app.CONSTELLARATION_VERSION}" in text


def counting_read(reads: list, read, sha: str) -> dict[str, dict]:
    reads.append(sha)
    return read(sha)


def test_snapshot_is_cached_for_30_seconds(hub):
    reads: list = []
    counted = hub._replace(read=partial(counting_read, reads, hub.read))
    clock = iter([1000.0, 1000.0, 1031.0])
    cache: dict = {}
    snapshot = partial(app.queue_snapshot, cache, partial(itemgetter(0), [counted]))
    snapshot(partial(next, clock))
    snapshot(partial(next, clock))
    assert len(reads) == 1
    snapshot(partial(next, clock))
    assert len(reads) == 2


def test_requeue_clears_snapshot_cache(hub, hub_state):
    hub_state["files"]["done.json"] = {"status": "FINISHED", "evaluation": 0}
    cache = {"snapshot": (0.0, {})}
    app.requeue("done.json", hub, cache)
    assert cache == {}


def returns_queued(*_args) -> str:
    return "queued"


def raises_gr_error(*_args):
    raise gr.Error("no")


def test_submit_clears_snapshot_cache(monkeypatch):
    monkeypatch.setattr(app, "submit_design", returns_queued)
    cache = {"snapshot": (0.0, {})}
    app.submit("geometrical", None, None, cache)
    assert cache == {}


def test_failed_submit_keeps_snapshot_cache(monkeypatch):
    monkeypatch.setattr(app, "submit_design", raises_gr_error)
    cache = {"snapshot": (0.0, {})}
    with pytest.raises(gr.Error):
        app.submit("geometrical", None, None, cache)
    assert "snapshot" in cache


def test_get_leaderboard_reads_results_under_dev_versions(tmp_path, monkeypatch):
    """A `.dev` version directory must not turn the results into a dev split."""
    folder = tmp_path / "geometrical" / "0.4.1.dev40_gebb9fdba1"
    folder.mkdir(parents=True)
    (folder / "2025-06-01T10-00-00_alice_eval0.json").write_text(
        pd.DataFrame([ROWS[0]]).to_json(orient="records", lines=True)
    )
    monkeypatch.setattr(utils, "results_repo", str(tmp_path))
    frame = app.get_leaderboard()
    assert list(frame["user"].str.contains("alice")) == [True]


ADMIN_ORGS = [{"name": "proxima-fusion", "roleInOrg": "admin"}]


def _whoami_by_token(orgs_of: dict, token: str) -> SimpleNamespace:
    return SimpleNamespace(whoami=lambda: {"orgs": orgs_of[token]})


@pytest.fixture
def admin_hub(monkeypatch):
    orgs_of = {"admin-token": ADMIN_ORGS, "user-token": []}
    monkeypatch.setattr(app, "HfApi", lambda token: _whoami_by_token(orgs_of, token))
    monkeypatch.setattr(app, "requests_hub", lambda: "hub")
    monkeypatch.setattr(app, "requeue", lambda filename, _hub: f"Requeued {filename}")


def _bearer(token: str) -> gr.Request:
    headers = {"authorization": f"Bearer {token}"}
    return cast(gr.Request, SimpleNamespace(headers=headers))


@pytest.mark.usefixtures("admin_hub")
def test_admin_evaluate_takes_the_callers_bearer_token():
    assert app.admin_evaluate("f.json", _bearer("admin-token"), None) == (
        "Requeued f.json"
    )
    with pytest.raises(gr.Error, match="Not authorized"):
        app.admin_evaluate("f.json", _bearer("user-token"), None)


@pytest.mark.usefixtures("fake_results")
def test_admin_endpoint_takes_only_a_filename():
    demo = app.gradio_interface()
    params = demo.get_api_info()["named_endpoints"]["/admin_evaluate"]["parameters"]
    assert [p["parameter_name"] for p in params] == ["filename"]

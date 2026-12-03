import json
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import gradio as gr
import pytest
import submit

VACUUM = {
    "boundary": {
        "r_cos": [[0.0, 1.0, 0.1]],
        "z_sin": [[0.0, 0.0, 0.1]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
}


class _RecordingApi:
    def __init__(self):
        self.uploads = []

    def upload_file(self, path_or_fileobj, **kwargs):
        with Path(path_or_fileobj).open() as f:
            self.uploads.append((json.load(f), kwargs))


@pytest.fixture
def api(monkeypatch):
    recording = _RecordingApi()
    monkeypatch.setattr(submit, "API", recording)
    return recording


def _upload(tmp_path, content: bytes):
    path = tmp_path / "design.json"
    path.write_bytes(content)
    # gradio passes an object with the upload's path in `.name`.
    return cast(Any, types.SimpleNamespace(name=str(path)))


def test_invalid_design_rejected_before_upload(tmp_path, api):
    file = _upload(tmp_path, json.dumps([VACUUM]).encode())
    with pytest.raises(gr.Error, match="takes one Design object"):
        submit.submit_boundary("geometrical", file, "alice")
    assert api.uploads == []


def test_non_utf8_file_rejected_before_upload(tmp_path, api):
    file = _upload(tmp_path, b"\xff\xfe\x00")
    with pytest.raises(gr.Error, match="UTF-8"):
        submit.submit_boundary("geometrical", file, "alice")
    assert api.uploads == []


def test_empty_file_rejected_before_upload(tmp_path, api):
    file = _upload(tmp_path, b"")
    with pytest.raises(gr.Error, match="Not a valid Design"):
        submit.submit_boundary("geometrical", file, "alice")
    assert api.uploads == []


def test_valid_design_uploaded_as_record(tmp_path, api):
    text = json.dumps(VACUUM)
    submit.submit_boundary("geometrical", _upload(tmp_path, text.encode()), "alice")
    assert len(api.uploads) == 1
    record, _kwargs = api.uploads[0]
    assert record["boundary_json"] == text
    assert record["problem_type"] == "geometrical"


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_submission_time_is_naive_utc_without_deprecated_utcnow(tmp_path, api):
    submit.submit_boundary(
        "geometrical", _upload(tmp_path, json.dumps(VACUUM).encode()), "alice"
    )
    record, _kwargs = api.uploads[0]
    stamp = datetime.fromisoformat(record["submission_time"])
    # Same format as before: no UTC offset, so file names stay unchanged.
    assert stamp.tzinfo is None
    assert abs(datetime.now(UTC).replace(tzinfo=None) - stamp) < timedelta(minutes=1)
    assert "+" not in record["submission_filename"]

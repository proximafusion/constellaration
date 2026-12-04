import json
import pathlib
import tempfile

import gradio as gr
from about import API, requests_repo, results_repo
import about
import pydantic
from about import results_repo
from huggingface_hub import hf_hub_download
from queue_store import result_path
from version import CONSTELLARATION_VERSION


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
    "boundary_sha256",
}


def write_results(
    record: dict,
    result,
    evaluator_version: str = CONSTELLARATION_VERSION,
    api=None,
) -> str:
    """Upload the result of evaluating `record`. Returns the result path."""
    api = about.API if api is None else api
    path = result_path(record["submission_filename"], record["evaluation"])
    if isinstance(result, pydantic.BaseModel):
        result = result.model_dump()

    out = {k: v for k, v in record.items() if k not in QUEUE_FIELDS}
    out.update(result)
    out["evaluator_version"] = evaluator_version
    out["result_filename"] = path

    out["objectives"] = json.dumps(out.get("objectives", []))
    out["feasibilities"] = json.dumps(out.get("feasibility", []))

    if "objective" not in out.keys():
        out["objective"] = 0.0
        out["minimize_objective"] = True
        out["feasibility"] = sum(out["feasibility"]) / len(out["feasibility"])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        json.dump(out, tmp)
        tmp.flush()
        tmp_name = tmp.name

    api.upload_file(
        path_or_fileobj=tmp_name,
        path_in_repo=path,
        repo_id=results_repo,
        repo_type="dataset",
        commit_message=f"Add result data for {path}",
    )

    pathlib.Path(tmp_name).unlink()
    return path

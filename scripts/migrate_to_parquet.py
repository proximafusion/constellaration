"""One-off: reset both leaderboard datasets to one Parquet file per problem.

Ports the v0.2.6 results at --results-parent, and stores their designs once,
by hash, in the requests dataset. Run once, then delete this script.

    python scripts/migrate_to_parquet.py \
        --requests-parent <sha> --results-parent <sha> [--dry-run]
"""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "leaderboard"))

import about  # noqa: E402 # pyright: ignore[reportMissingImports]
from designs import (  # noqa: E402 # pyright: ignore[reportMissingImports]
    design_path,
    design_sha256,
)
from schemas import (  # noqa: E402 # pyright: ignore[reportMissingImports]
    REQUEST_SCHEMA,
    RESULT_SCHEMA,
)

PORTED_VERSION = "0.2.6"


def card(repo: str) -> str:
    configs = "\n".join(
        f"  - config_name: {p}\n    data_files:\n      - split: train\n"
        f"        path: {p}.parquet"
        for p in about.PROBLEM_TYPES
    )
    return (
        f"---\nconfigs:\n{configs}\n---\n\n"
        f"# ConStellaration leaderboard {repo}\n\n"
        "One table per problem. Written by the leaderboard; do not edit by hand.\n"
    )


def _objectives(raw: str) -> list:
    value = json.loads(raw or "[]")
    if not isinstance(value, list):
        return []
    return [[{"value": v, "minimize": m} for v, m in design] for design in value]


def _feasibilities(raw: str, objectives: list) -> list:
    value = json.loads(raw or "[]")
    return value if objectives and isinstance(value, list) else []


def ported_row(path: str, old: dict) -> dict:
    """The new results row for the old result file at `path`."""
    result_id = path.removesuffix(".json")
    objectives = _objectives(old.get("objectives", "[]"))
    row = {name: old.get(name) for name in RESULT_SCHEMA.names}
    row.update(
        id=result_id,
        request_id=result_id.rsplit("_eval", 1)[0],
        design_sha256=design_sha256(old["design_json"]),
        objectives=objectives,
        feasibilities=_feasibilities(old.get("feasibilities", "[]"), objectives),
    )
    return row


def ported(api: HfApi, repo_id: str, parent: str) -> tuple[list[dict], dict]:
    """The ported results rows, and their designs by design path."""
    rows, designs = [], {}
    for path in api.list_repo_files(repo_id, repo_type="dataset", revision=parent):
        if not path.endswith(".json"):
            continue
        local = hf_hub_download(
            repo_id, path, repo_type="dataset", revision=parent, token=api.token
        )
        old = json.loads(Path(local).read_text(encoding="utf-8"))
        if old.get("evaluator_version") == PORTED_VERSION:
            row = ported_row(path, old)
            rows.append(row)
            designs[design_path(row["problem_type"], row["design_sha256"])] = old[
                "design_json"
            ]
    return rows, designs


def parquet(rows: list[dict], schema: pa.Schema) -> bytes:
    table = pa.Table.from_pylist(sorted(rows, key=lambda r: r["id"]), schema=schema)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def reset(
    api: HfApi,
    repo: str,
    parent: str,
    rows: list[dict],
    schema: pa.Schema,
    extra: dict[str, str],
) -> str:
    """One commit on `parent`: the card, the five tables and `extra` files only."""
    repo_id = about.results_repo if repo == "results" else about.requests_repo
    existing = api.list_repo_files(repo_id, repo_type="dataset", revision=parent)
    operations: list = [
        CommitOperationDelete(path)
        for path in existing
        if path not in (".gitattributes", "README.md")
    ]
    operations.append(CommitOperationAdd("README.md", card(repo).encode()))
    for problem in about.PROBLEM_TYPES:
        mine = [r for r in rows if r["problem_type"] == problem]
        operations.append(
            CommitOperationAdd(f"{problem}.parquet", parquet(mine, schema))
        )
    operations += [CommitOperationAdd(p, c.encode()) for p, c in extra.items()]
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message="Store the dataset as one Parquet file per problem",
        parent_commit=parent,
    )
    return info.oid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests-parent", required=True)
    parser.add_argument("--results-parent", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = about.API
    rows, designs = ported(api, about.results_repo, args.results_parent)
    counts = Counter(r["problem_type"] for r in rows)
    print(", ".join(f"{p} {counts[p]}" for p in about.PROBLEM_TYPES))
    print(f"{len(designs)} designs")
    if args.dry_run:
        return
    # Designs first: results reference them by hash, so if the second commit
    # fails, results must not point at designs that don't exist yet.
    print(
        "requests",
        reset(api, "requests", args.requests_parent, [], REQUEST_SCHEMA, designs),
    )
    print(
        "results", reset(api, "results", args.results_parent, rows, RESULT_SCHEMA, {})
    )


if __name__ == "__main__":
    main()

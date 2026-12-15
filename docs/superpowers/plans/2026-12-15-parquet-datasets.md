# Parquet datasets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store the requests and results datasets as one Parquet file per problem, written only through CAS commits, and remove JSON storage from the leaderboard.

**Architecture:** A `ParquetStore` behind the existing `Hub` interface (`head` / `read` / `commit`) replaces the per-record JSON files. The queue logic keeps working on `{id: row}` snapshots. Results are published through `guarded_commit` like the queue. A one-off script resets both datasets and ports the v0.2.6 results.

**Tech Stack:** Python 3.12, pyarrow (already installed through `datasets`), pandas, huggingface_hub, pytest, Graphite (`gt`).

**Spec:** `docs/superpowers/specs/2026-12-15-parquet-datasets-design.md`

## Global Constraints

- No `git commit`. Each task is one stacked Graphite branch: `gt create -m "<message>"`. Fix-ups go in with `gt modify`. Nothing is submitted (`gt submit`) without the user's go-ahead.
- Files sit at the repo root: `<problem>.parquet` for each problem in `about.PROBLEM_TYPES`, plus `README.md`. No `data/` directory.
- Every write to either dataset goes through `queue_hub.guarded_commit` with `parent_commit`.
- No JSON storage code, no `.json` record paths, and no `submission_filename` or `result_filename` anywhere under `leaderboard/` once Task 4 lands.
- Tests: only what the spec's Testing section lists, plus updating existing tests. Delete tests that only covered JSON storage. No new race or edge-case tests.
- Run tests with `cd leaderboard && ../venv/bin/python -m pytest -q`.

## Review Focus

- A problem file that's empty (zero rows) must read back as no rows, not as an error. This is covered by the round-trip test in Task 1, which commits to one problem and reads all five.
- A single-objective result has empty `objectives` and `feasibilities` lists, and they must not break the Pareto tab. The Task 4 Pareto fixture includes one.
- Hub commits are refused above roughly 10 MB per file only for non-LFS files. `.parquet` is LFS-tracked by the default `.gitattributes`; Task 5 checks the reset commit keeps `.gitattributes`.
- A user resubmitting the same design after the reset has no old request to collide with. That's fine, so no test is needed.
- The old JSON-era `requeue` admin input took a filename. It now takes an `id`. Task 2 renames the label.

---

### Task 1: `ParquetStore` behind the `Hub` interface

**Files:**
- Create: `leaderboard/schemas.py`, `leaderboard/parquet_store.py`, `leaderboard/parquet_store_test.py`
- Modify: `leaderboard/queue_hub.py` (delete `_load`, `hf_read`, `hf_commit`, `hf_hub`, the `json`/`REQUIRED_FIELDS` imports; `requests_hub()` and new `results_hub()` return stores)
- Modify: `leaderboard/queue_hub_test.py` (delete the `hf_*` tests: conflict mapping moves to the new test file; malformed-JSON and blob-cache tests go)

**Interfaces:**
- Produces:
  - `schemas.REQUEST_SCHEMA: pa.Schema`, `schemas.RESULT_SCHEMA: pa.Schema`. The columns are the spec's tables, in order. `objectives` is `pa.list_(pa.list_(pa.struct([("value", pa.float64()), ("minimize", pa.bool_())])))`.
  - `parquet_store.store(api: HfApi, repo_id: str, schema: pa.Schema) -> queue_hub.Hub`
  - `queue_hub.requests_hub() -> Hub`, `queue_hub.results_hub() -> Hub`
- Behaviour, as in the spec's Components section:
  - `read(sha)` lists the root non-recursively and downloads only files whose blob id changed. A missing or unreadable file counts as empty.
  - `commit(changes, parent, message)` groups changes by `problem_type` and upserts them by `id` onto the rows read at `parent`. Each file is sorted by `id` and written with the schema. One `create_commit(..., parent_commit=parent)` writes everything, and a 409 or 412 raises `Conflict`.
  - Keep `{sha: {problem: rows}}` only for the latest read sha.

- [ ] **Step 1: Write the failing tests** in `parquet_store_test.py`, using a `FakeApi` that keeps files in a dict, gives each commit a new sha, and raises `HfHubHTTPError` with a given status when it's told to.

```python
def test_commit_then_read_round_trips_rows(fake_api):
    hub = store(fake_api, "org/results", RESULT_SCHEMA)
    row = {**RESULT_ROW, "objectives": [[{"value": 1.5, "minimize": True}]],
           "feasibilities": [0.0], "resubmitted_from": None}
    hub.commit({row["id"]: row}, hub.head(), "add")
    assert hub.read(hub.head()) == {row["id"]: row}

@pytest.mark.parametrize("status", [409, 412])
def test_rejected_parent_raises_conflict(fake_api, status):
    fake_api.fail_next_commit(status)
    hub = store(fake_api, "org/requests", REQUEST_SCHEMA)
    with pytest.raises(Conflict):
        hub.commit({REQUEST_ROW["id"]: REQUEST_ROW}, hub.head(), "add")
```

`RESULT_ROW` and `REQUEST_ROW` are full rows for `geometrical`, defined in the test file. The fake starts with all five empty files, as after Task 5.

- [ ] **Step 2: Run them.** `pytest parquet_store_test.py -q` fails with `ModuleNotFoundError: parquet_store`.
- [ ] **Step 3: Implement `schemas.py` and `parquet_store.py`.** Use `pa.Table.from_pylist(rows, schema=schema)` and `pq.write_table` into a `BytesIO`, then `CommitOperationAdd(f"{problem}.parquet", buf.getvalue())`. Read with `pq.read_table(path, schema=schema).to_pylist()`.
- [ ] **Step 4: Rewire `queue_hub.py`** and delete the `hf_*` tests from `queue_hub_test.py`.
- [ ] **Step 5: Run the tests.** `pytest parquet_store_test.py queue_hub_test.py -q` passes.
- [ ] **Step 6:** `gt create -m "leaderboard: Parquet store behind the Hub interface"`

### Task 2: Key the queue by `id`

**Files:**
- Modify: `leaderboard/queue_store.py`, `submit.py`, `worker.py`, `app.py` (`decide_requeue`, `requeue`, admin input label "Submission id"), `queue_views.py`, `conftest.py`
- Modify tests: `queue_store_test.py`, `submit_test.py`, `worker_test.py`, `app_test.py`, `queue_views_test.py`

**Interfaces:**
- Produces:
  - `queue_store.request_id(problem_type, version, timestamp, user) -> str`, which returns `f"{problem_type}/{safe_version(version)}/{timestamp}_{user}"`. It replaces `submission_path`.
  - `queue_store.result_id(request_id: str, evaluation: int) -> str`, which returns `f"{request_id}_eval{evaluation}"`. It replaces `result_path`.
  - `new_record` returns an `"id"` key instead of `"submission_filename"`, and adds `"resubmitted_from": None`.
  - `next_backfill` sets `resubmitted_from=best["request_id"]`.
  - `REQUIRED_FIELDS` is deleted, because the schema enforces the fields.
- `conftest.build_record` returns `(id, record)` with `"id"` in place of `submission_filename` and no `.json` suffix.

- [ ] **Step 1: Make the renames,** then update the test fixtures and expected keys to match. The assertions themselves don't change.
- [ ] **Step 2: Run the tests.** `pytest -q` passes, apart from `utils_test.py` and `ui/`, which belong to Tasks 3 and 4.
- [ ] **Step 3:** `gt create -m "leaderboard: key queue records by id"`

### Task 3: Publish results through `guarded_commit`

**Files:**
- Modify: `leaderboard/utils.py` (`write_results`), `leaderboard/worker.py` (`evaluate_record`), `leaderboard/evaluation.py` (`evaluate_problem`)
- Modify tests: `utils_test.py` (the write tests), `worker_test.py`, `evaluation_test.py`

**Interfaces:**
- Consumes: `results_hub()`, `guarded_commit`, `result_id`.
- Produces:
  - `utils.result_row(record: dict, result, evaluator_version: str) -> dict`. This is a `RESULT_SCHEMA` row:
    - `id` is `result_id(record["id"], record["evaluation"])`, and `request_id` is `record["id"]`.
    - Queue fields are dropped.
    - A multi-objective result keeps its `objectives` and `feasibility` lists as `objectives` and `feasibilities`, and gets `objective=0.0`, `minimize_objective=True` and `feasibility` set to the mean.
    - A single-objective result gets empty lists.
  - `utils.decide_result(snapshot: dict[str, dict], row: dict) -> tuple[dict[str, dict], str] | None`
  - `utils.write_results(record, result, evaluator_version=CONSTELLARATION_VERSION, hub: Hub | None = None) -> str`. It returns the result `id`.
  - `evaluation.evaluate_problem(problem_type: str, design_json: str)`. The record no longer goes through a temp JSON file. `worker.evaluate_record` becomes `evaluate(record["problem_type"], record["design_json"])`.

- [ ] **Step 1: Write the failing test** in `utils_test.py`:

```python
def test_decide_result_skips_an_existing_id():
    row = {"id": "geometrical/v/t_alice_eval0"}
    assert decide_result({row["id"]: row}, row) is None
    assert decide_result({}, row) == ({row["id"]: row}, row["id"])
```

- [ ] **Step 2: Run it.** `pytest utils_test.py -q -k decide_result` fails with an `ImportError`.
- [ ] **Step 3: Implement the functions,** and point the existing write tests at an in-memory `hub` fixture instead of `recording_api`/`uploads`. Assert on the committed row. Delete `test_result_path_and_versions` and `test_evaluate_reads_record_file`.
- [ ] **Step 4: Run the tests.** `pytest utils_test.py worker_test.py evaluation_test.py -q` passes.
- [ ] **Step 5:** `gt create -m "leaderboard: publish results with a guarded commit"`

### Task 4: Read results from the Parquet store

**Files:**
- Modify: `leaderboard/utils.py` (`_download_results`, `latest_evaluations`, `backfill_rows`, `BACKFILL_COLUMNS`; delete `RESULT_FEATURES`, `read_result_from_hub`, `read_submission_from_hub` and the `datasets` imports)
- Modify: `leaderboard/app.py` (`get_leaderboard`: the "full results" link), `ui/display/formatting.py` (`make_results_link`), `ui/explore/boundary.py`, `ui/explore/tab.py`, `ui/explore/pareto.py`
- Modify tests: `utils_test.py` (the load tests; delete `test_download_results_accepts_files_with_different_columns`), `app_test.py`, `ui/display/*_test.py`, `ui/explore/*_test.py`

**Interfaces:**
- Consumes: `results_hub()`.
- Produces:
  - `_download_results(sha) -> pd.DataFrame`. Build `pd.DataFrame(list(results_hub().read(sha).values()), columns=RESULT_SCHEMA.names)`, then apply `latest_evaluations`.
  - `latest_evaluations` keeps the highest `evaluation` per `request_id`, with ties broken by `id`.
  - `make_results_link(results_repo, problem_type, id)` links to `https://huggingface.co/datasets/{results_repo}/viewer/{problem_type}/train?q={quote(id)}`.
  - `boundary.result_ids() -> list[str]` and `boundary.boundary_figure(result_id) -> go.Figure` look up the row in `load_results()`.
  - `pareto._design_values` reads `row["objectives"]` and `row["feasibilities"]` as lists, using `o["value"]` instead of tuple unpacking.

- [ ] **Step 1: Update the fixtures and frames** in the affected tests to the new columns: `id`, `request_id`, and list-typed `objectives` and `feasibilities`, including one single-objective row with empty lists. Then make the code changes above.
- [ ] **Step 2: Run the full suite.** `pytest -q` passes.
- [ ] **Step 3: Confirm the JSON code is gone.** `grep -rnE "submission_filename|result_filename|load_dataset|\.json\"" leaderboard --include=*.py` prints nothing. The only exceptions are the `.json` upload label in `app.py` and the design-file fixtures under `submission_examples`.
- [ ] **Step 4:** `gt create -m "leaderboard: load results from the Parquet store"`

### Task 5: Dataset cards and the migration

**Files:**
- Create: `scripts/migrate_to_parquet.py` (removed again in Step 6)
- Modify: `leaderboard/space.evaluator.md` (`-submissions` → `-requests`)

**Interfaces:**
- Consumes: `schemas.*`, `about.PROBLEM_TYPES`.
- CLI: `python scripts/migrate_to_parquet.py --repo {requests|results} --parent <sha> [--dry-run]`

The script:
1. Builds `README.md`: a dataset card with `configs:` listing, for each problem, `config_name: <problem>` and `data_files: [{split: train, path: <problem>.parquet}]`.
2. For results only, reads every `*.json` at `--parent` with `hf_hub_download` and keeps rows with `evaluator_version == "0.2.6"`. It maps each row as the spec's Migration section says: `id` is the old `result_filename` without `.json`; `request_id` is `id` with `_eval\d+$` removed; it parses `objectives` and `feasibilities` from JSON into the schema's shapes, turning `[v, m]` pairs into `{"value": v, "minimize": m}`; and it drops the filename columns.
3. Prints the row counts per problem.
4. Unless `--dry-run` is set, makes one `create_commit(parent_commit=--parent)` that deletes every file except `.gitattributes` and adds `README.md` and the five Parquet files.

- [ ] **Step 1: Write the script and fix the evaluator README,** then `gt create -m "leaderboard: migration script to Parquet datasets"`.
- [ ] **Step 2: Dry run.** Pin the shas with `repo_info(...).sha`, then run `--repo results --parent <sha> --dry-run`. It should print `geometrical 82, simple_to_build 60, mhd_stable 71, max_beta 0, simple_to_build_finite_beta 0`.
- [ ] **Step 3: Stop and ask the user** to pause the evaluator Space and deploy the stack, following the spec's Cutover section.
- [ ] **Step 4: Migrate.** With the user's go-ahead, run the results repo, then the requests repo, without `--dry-run`. Check that each dataset's file list is `.gitattributes`, `README.md` and the five `.parquet` files.
- [ ] **Step 5: Manual check.** The viewer shows five configs on both datasets; the leaderboard loads with v0.2.6 hidden by the current-version filter; a test submission reaches a result; backfill picks up a v0.2.6 design.
- [ ] **Step 6: Delete the script.** `git rm scripts/migrate_to_parquet.py`, then `gt create -m "leaderboard: remove the one-off migration script"`.

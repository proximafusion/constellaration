# Parquet storage for the requests and results datasets

## Goal

Make queue reads and leaderboard loads fast, and make the Hugging Face
dataset viewer useful to both outside participants and the team.

Today both `proxima-fusion/constellaration-bench-v2-requests` and
`proxima-fusion/constellaration-bench-v2-results` store one JSON file per
record, under `<problem>/<version>/...`. Every read lists the tree and
downloads files one by one (~270 requests, ~440 results). The viewer shows a
single flat table.

## Decisions

- Storage stays on Hugging Face datasets only. No external database.
- One Parquet file per problem, at the repo root. No `data/` directory.
- One viewer config per problem, each with a single `train` split. The
  version is a column.
- Every write, to either dataset, is a compare-and-swap commit
  (`parent_commit`), retried through `guarded_commit`.
- JSON storage is removed from the code base. No JSON readers, no fallback,
  no compatibility columns.
- Both datasets are reset. Only results with `evaluator_version == "0.2.6"`
  are ported. All `0.4.1.dev*` results and all requests are dropped.

## Layout

Both repos:

```
README.md                          # card with a `configs:` block
geometrical.parquet
simple_to_build.parquet
mhd_stable.parquet
max_beta.parquet
simple_to_build_finite_beta.parquet
```

The `README.md` card declares one config per problem in `about.PROBLEM_TYPES`,
each mapping its `train` split to `<problem>.parquet`. All five files always
exist. A problem with no rows has an empty file with the full schema.

## Schema

Both schemas are explicit `pyarrow` schemas in one module, `schemas.py`. Rows
are keyed by `id`. Within a file, rows are sorted by `id`.

### Requests

| column | type | notes |
|---|---|---|
| `id` | string | `<problem>/<safe version>/<timestamp with - for :>_<user>` |
| `submission_time` | string | ISO timestamp |
| `problem_type` | string | |
| `user` | string | |
| `constellaration_version` | string | |
| `design_json` | string | the submitted design, as uploaded |
| `design_sha256` | string | |
| `status` | string | QUEUED, PENDING, RUNNING, FINISHED, FAILED, BACKFILL |
| `promoted_at` | string, nullable | |
| `started_at` | string, nullable | |
| `finished_at` | string, nullable | |
| `error` | string, nullable | |
| `evaluation` | int64 | |
| `worker_id` | string, nullable | |
| `claim_id` | string, nullable | |
| `resubmitted_from` | string, nullable | a results `request_id`, for BACKFILL records |

`submission_filename` is removed. `id` replaces it everywhere: snapshot keys,
`find_duplicate`, `requeue`, `holds_claim`, `next_backfill`.

### Results

| column | type | notes |
|---|---|---|
| `id` | string | `<request_id>_eval<evaluation>` |
| `request_id` | string | the request's `id` |
| `submission_time` | string | |
| `problem_type` | string | |
| `user` | string | |
| `constellaration_version` | string | version the design was submitted on |
| `design_json` | string | |
| `evaluation` | int64 | |
| `resubmitted_from` | string, nullable | |
| `objective` | float64 | |
| `minimize_objective` | bool | |
| `feasibility` | float64 | |
| `score` | float64 | |
| `evaluator_version` | string | |
| `objectives` | list<list<struct<value: float64, minimize: bool>>> | per design, per objective; empty for single-objective problems; was a JSON string |
| `feasibilities` | list<float64> | per design; empty for single-objective problems; was a JSON string |
| `mirrored_from_repo` | string, nullable | kept for ported rows |
| `mirrored_from_revision` | string, nullable | |
| `mirrored_from_filename` | string, nullable | |

`submission_filename` and `result_filename` are removed.

## Components

### `parquet_hub.py` (replaces the JSON parts of `queue_hub.py`)

The `Hub` interface keeps its shape: `head()`, `read(sha) -> {id: row}`,
`commit(changes, parent, message) -> sha`. `Conflict`, `QueueBusy` and
`guarded_commit` stay as they are.

A store is built per dataset from `(api, repo_id, schema)`:

- `head()`: `repo_info(...).sha`.
- `read(sha)`:
  1. List the root, non-recursively, at `sha`. Keep the `<problem>.parquet`
     entries and their blob ids.
  2. Download only the files whose blob id differs from the cache. Cache
     `{problem: (blob_id, {id: row})}`.
  3. Return the merged `{id: row}`.
  4. A missing or unreadable file counts as empty and logs a warning. A row
     that does not match the schema is skipped and logged.
- `commit(changes, parent, message)`:
  1. Group `changes` by `problem_type`.
  2. For each group, start from the rows of that file *at `parent`*, upsert
     the changes by `id`, sort by `id`, and serialise with the fixed schema.
  3. Send one `create_commit` with every touched file and
     `parent_commit=parent`.
  4. HTTP 409 or 412 raises `Conflict`.

`read` and `commit` must use rows at the same sha. The store keeps the rows
it read per sha, so that `commit` never builds a file from a newer snapshot
than its `parent`.

`requests_hub()` and a new `results_hub()` return the store for each repo.

### Concurrency

The Hub rejects a commit whose parent is not the repo head, whichever files
it touches. Two writers that read the same sha cannot both succeed. The
loser gets `Conflict`, and `guarded_commit` re-reads, re-decides and retries,
up to `CONSTELLARATION_CAS_RETRIES`, then raises `QueueBusy`. A commit
replaces whole files atomically, so a reader always sees one consistent sha.

### Write paths

| writer | dataset | decide step |
|---|---|---|
| submit, requeue (UI) | requests | `place_submission`, `decide_requeue` (unchanged apart from keys) |
| promote, claim, finish, backfill (worker) | requests | `decide_*` (unchanged apart from keys) |
| publish a result (worker) | results | new `decide_result` |

`decide_result(snapshot, row)` returns `({row["id"]: row}, row["id"])`, or
`None` if `row["id"]` is already in the snapshot. So a retried publish writes
nothing.

`write_results` builds the result row and calls
`guarded_commit(results_hub(), decide_result)`. It no longer writes a temp
file or calls `upload_file`. `run_once` keeps its order: check `holds_claim`,
write the result, then finish the request.

### Read paths

- Queue tabs: `queue_snapshot()` is unchanged and calls `requests_hub().read`.
- Leaderboard: `load_results()` keeps its head-sha cache and
  `RESULTS_HEAD_TTL`. `_download_results(sha)` becomes
  `results_hub().read(sha)` turned into a DataFrame. `load_dataset`,
  `RESULT_FEATURES` and the `**/*.json` glob go away.
- `latest_evaluations` keeps one row per `request_id`, the highest
  `evaluation`, with ties broken by `id`.
- `backfill_rows` uses `request_id` in place of `submission_filename`.
  `next_backfill` sets `resubmitted_from` to the result's `request_id`.
- `read_result_from_hub` and `read_submission_from_hub` are removed. The
  Explore and boundary views look rows up by `id` in the cached results frame
  or the queue snapshot.

## Removed

- `hf_read`, `_load`, `REQUIRED_FIELDS`-based JSON validation, and the
  `.json` suffix handling in `queue_store` (`submission_path`, `result_path`
  now build `id`s).
- `submission_filename` and `result_filename` everywhere.
- `json.dumps` of `objectives` and `feasibilities`.
- `load_dataset` and `RESULT_FEATURES` in `utils.py`.
- The `datasets:` front matter in `space.evaluator.md` still names
  `constellaration-bench-v2-submissions`. It is corrected to `-requests`.

## Migration

`scripts/migrate_to_parquet.py` is a one-off script, run once by hand with a
write token. It is the only code that reads the old JSON layout. It is added
and run in the migration PR, and deleted, with its test, in a later commit of
the same PR.

For each repo, it makes one CAS commit, with `parent_commit` set to the
pinned pre-migration sha. The commit:

- deletes every file except `.gitattributes`
- adds `README.md` with the `configs:` card
- adds the five Parquet files

Requests: all five files are empty.

Results: the script reads `results@<pinned sha>`, keeps rows with
`evaluator_version == "0.2.6"`, and maps each one:

- `id` = old `result_filename` without `.json`
- `request_id` = `id` without the trailing `_eval<N>`
- `objectives`, `feasibilities` parsed from JSON strings into the list types above
- `submission_filename`, `result_filename` dropped; every other column kept

Expected row counts: geometrical 82, simple_to_build 60, mhd_stable 71,
max_beta 0, simple_to_build_finite_beta 0. `--dry-run` prints the counts and
writes nothing.

Requests start empty. Backfill takes its candidates from results, so the
ported rows are enough to re-score v0.2.6 designs on the current version.

### Cutover

1. Pause the evaluator Space.
2. Merge and deploy the Parquet code.
3. Run the script with `--dry-run`, check the counts, then run it on results,
   then on requests.
4. Restart both Spaces.

Old code pointed at the new layout finds no `.json` files: an empty queue
and an empty leaderboard, with nothing corrupted.

Rollback: revert the reset commit on each dataset and redeploy the previous
tag.

## Testing

Only what the change needs.

- `parquet_hub`, against a fake `HfApi` backed by a local directory:
  - commit then read gives back the rows, with list and null columns intact
  - 409 and 412 raise `Conflict`
- `decide_result` returns `None` for an `id` already in the snapshot.
- Existing suites move to `id` keys and drop `submission_filename`,
  `result_filename` and JSON-string columns. Tests that only covered the JSON
  storage (`hf_read` blob caching, malformed JSON records) are deleted.
- Migration: `--dry-run` against the pinned sha, checking the counts above.
  No unit test for the script.
- After cutover, by hand: the Hub viewer shows five configs, the leaderboard
  loads, and a test submission goes through to a result.

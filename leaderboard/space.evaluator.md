---
title: ConStellaration Evaluator
emoji: ⚙️
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: leaderboard/app.py
pinned: false
datasets:
  - proxima-fusion/constellaration-bench-v2-submissions
  - proxima-fusion/constellaration-bench-v2-results
---

# ConStellaration Evaluator

This file is the Space's README: the sync workflow copies it to the root
`README.md` of the Space. Edit it here, not on the Hub.

The Space runs the same `leaderboard/app.py` as the leaderboard
with `CONSTELLARATION_ROLE=runner`. It takes queued submissions from the
submissions dataset, scores them and writes the results. It serves a status
page and has no login.

## Configuration

- `HF_TOKEN` (secret): a token with write access to the submissions and
  results datasets.
- `CONSTELLARATION_ROLE=runner`: start the worker instead of the leaderboard.
- Optional: `CONSTELLARATION_STALE_AFTER` (seconds before a running evaluation
  counts as abandoned, default `172800`), `CONSTELLARATION_RUNNER_INTERVAL`
  (seconds between polls, default `60`), `CONSTELLARATION_CAS_RETRIES`
  (retries for a commit that lost a race, default `5`) and
  `CONSTELLARATION_WORKER_ID` (default `<hostname>-<pid>`), and
  `CONSTELLARATION_BACKFILL` (`0` turns backfilling off).

## Backfilling

The leaderboard shows only results scored on the current constellaration
version. When a worker is free and no record is QUEUED, PENDING or BACKFILL, it
re-runs an old design on the current version. A record RUNNING on another
worker doesn't block this, so one long evaluation can't stall the backfill. It adds a request record with status `BACKFILL` under
the original user, with `resubmitted_from` naming the original submission.

- A BACKFILL record is claimed only when no record is PENDING, and takes none
  of its user's slots while it waits.
- Each user's best design on each problem goes first, then their second best,
  and so on; within a rank, the oldest submission first.
- A design already tried on the current version, by a backfill or by its user,
  is not re-run, whatever the outcome.

Keep this Space on persistent hardware. A restart drops the evaluation in
progress, and it is retried only after `CONSTELLARATION_STALE_AFTER`.

---
title: ConStellaration Evaluator
emoji: ⚙️
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: hugging_face_competition/app.py
pinned: false
datasets:
  - proxima-fusion/constellaration-bench-v2-submissions
  - proxima-fusion/constellaration-bench-v2-results
---

# ConStellaration Evaluator

This file is the Space's README: the sync workflow copies it to the root
`README.md` of the Space. Edit it here, not on the Hub.

The Space runs the same `hugging_face_competition/app.py` as the leaderboard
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
  `CONSTELLARATION_WORKER_ID` (default `<hostname>-<pid>`).

Keep this Space on persistent hardware. A restart drops the evaluation in
progress, and it is retried only after `CONSTELLARATION_STALE_AFTER`.

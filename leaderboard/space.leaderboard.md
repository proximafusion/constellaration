---
title: ConStellaration Design Leaderboard V2
emoji: 🔋
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: leaderboard/app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
datasets:
  - proxima-fusion/constellaration
  - proxima-fusion/constellaration-bench-v2-requests
  - proxima-fusion/constellaration-bench-v2-results
---

# ConStellaration Leaderboard

This file is the Space's README: the sync workflow copies it to the root
`README.md` of the Space. Edit it here, not on the Hub. In the same way,
`dataset.requests.md` and `dataset.results.md` are uploaded as the READMEs of
the requests and results datasets. They give the dataset viewer one config
per problem, which the "full results" links rely on.

## Layout

This Space runs `leaderboard/app.py` from the repository root on
the gradio SDK, and imports `constellaration` from `src/` (it is not
installed). With `CONSTELLARATION_ROLE=runner` the same `app.py` runs the
evaluator instead (see `space.evaluator.md`). Otherwise it serves the
leaderboard. `app.py` builds the page and wires the tabs; submission and
scoring live in `submit.py`, `evaluation.py` and `utils.py`. Every submission
is a `constellaration.problems.Design` (a boundary and an optional pressure
profile); `evaluation.py` checks it and passes each problem what it scores.

- `queue_store.py`: the pure rules of the submission and evaluation queues.
  `queue_hub.py` reads and commits the submissions dataset. `queue_views.py`
  builds the queue tables.
- `worker.py`: the evaluator loop, which runs in the evaluator Space. It
  shares this app and `version.py` (the constellaration version it scores
  with).
- `leaderboard/display/`: the leaderboard table (`leaderboard.py`, a local
  replacement for `gradio-leaderboard`), the Proxima Fusion theme and header
  (`theme.py`, `assets/logo.svg`) and cell links (`formatting.py`).
- `leaderboard/explore/`: the Explore tab (`tab.py`) and its views, such as
  the 3D boundary plot (`boundary.py`). Views load data when the tab is first
  opened, not when the app starts.

To add a visualization, add a module in `leaderboard/explore/` and a sub-tab
for it in `leaderboard/explore/tab.py`. Give its plots
`elem_classes=[PLOT_CLASS]` so they are recoloured in dark mode.

Tests sit next to the module they test, as `<module>_test.py`. Run them from
the repository root with `pytest leaderboard`.

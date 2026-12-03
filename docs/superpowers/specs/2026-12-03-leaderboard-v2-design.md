# Leaderboard v2: build from `src/`, every submission a Design, five problems

## Goal

Run the v2 leaderboard Space (`proxima-fusion/constellaration-bench-v2`) on
this repository's own `src/constellaration` instead of the PyPI pin, store v2
results in fresh datasets, and add the two finite-beta problems. Every
submission becomes a `constellaration.problems.Design`.

## Constraints

- The v1 Space and its datasets stay untouched and frozen at `0.2.6`.
- `src/constellaration` is not changed (option 1: the leaderboard adapts).
- Local development is unchanged: the venv's editable install already imports
  from `src/`.
- Stacked Graphite PRs, one per section below (sections 1-4).

## 1. Space runs from `src/` (coilstellaration approach)

The Space never builds or installs the `constellaration` package; it imports
it from `src/`, as coilstellaration does. So no version has to be computed
in the Space.

- **SDK.** The Space switches from Docker to the gradio SDK.
  `hugging_face_competition/Dockerfile` is deleted (this supersedes the
  "run the Space on Python 3.12" PR's Dockerfile change; the Python version
  moves to the front matter).
- **Front matter.** `hugging_face_competition/README.md` becomes
  `hugging_face_competition/space.leaderboard.md`, with front matter:
  `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`,
  `app_file: hugging_face_competition/app.py`, plus the existing title, emoji,
  colours and OAuth settings, and `datasets:` listing the dataset and the two
  v2 datasets. Its body keeps the Layout section. Edit this file, never the
  README on the Hub.
- **Imports.** `app.py` puts the repo root's `src/` and its own directory at
  the front of `sys.path` before any other import (as coilstellaration's
  `leaderboard/app.py` does), so `import constellaration` resolves to `src/`
  and `from about import ...` keeps working when HF runs it from the repo
  root.
- **Generated at sync time, never committed:**
  - root `README.md` ← `cat hugging_face_competition/space.leaderboard.md`
  - `requirements.txt` ← a stdlib Python step (`tomllib`) that writes
    `project.dependencies` + `project.optional-dependencies.leaderboard` from
    `pyproject.toml`, one per line, verbatim (markers kept). Not the package
    itself. Versions are as loose as `pyproject.toml`; no extra tool.
  - `packages.txt` ← the apt packages the compiled dependencies need, at least
    `cmake`, `build-essential`, `libnetcdf-dev` (the current Dockerfile's list).
- **Upload.** `huggingface/hub-sync` stays, without `subdirectory`, with
  `include`: `README.md`, `requirements.txt`, `packages.txt`, `LICENSE`,
  `src/*`, `hugging_face_competition/*`; and `exclude`:
  `hugging_face_competition/**/*_test.py`, `hugging_face_competition/conftest.py`.
- **Triggers.** The workflow also runs on `src/**` and `pyproject.toml`.
- `pyproject.toml` gets `fallback-version = "0.0.0"` under
  `[tool.hatch.version]`, as coilstellaration has, so a build without git
  history never fails.

## 2. Fresh v2 datasets

- `about.py`: `submissions_repo = "proxima-fusion/constellaration-bench-v2-submissions"`,
  `results_repo = "proxima-fusion/constellaration-bench-v2-results"`. Creating
  them on Hugging Face is a manual admin step, listed in the PR description.
- `get_leaderboard()` returns an empty frame with the five leaderboard columns
  when the results dataset is missing (load raises) or empty. The Explore
  picker is empty in the same cases (already true for an empty dataset).

## 3. Every submission is a Design

- `about.PROBLEM_TYPES` is the single list:
  `["geometrical", "simple_to_build", "mhd_stable", "max_beta", "simple_to_build_finite_beta"]`.
  `evaluation.py` and `submit.py` import it; the duplicate in `evaluation.py`
  goes.
- `about.FINITE_BETA_PROBLEMS = {"max_beta", "simple_to_build_finite_beta"}`
  and `about.MULTI_DESIGN_PROBLEMS = {"mhd_stable"}`.
- `evaluation.load_designs(problem_type: str, raw: str) -> list[Design]`:
  parses `raw` as one `Design` JSON object, or for `mhd_stable` a JSON list of
  them. Raises `ValueError` with a user-readable message on bad JSON, an
  invalid Design, a list for a single-design problem, a non-list or empty list
  for `mhd_stable`, or an unknown problem type.
- `evaluation.check_submission(problem_type: str, raw: str) -> list[Design]`:
  `load_designs`, then
  - finite-beta problem and any design with `pressure is None` → `ValueError`
    ("... requires a pressure profile");
  - other problems and any design with `pressure is not None` → `ValueError`
    ("... evaluates the boundary only; remove `pressure`").
- `submit.submit_boundary` calls `check_submission` on the uploaded file's text
  before uploading and turns `ValueError` into `gr.Error`.
- `evaluation.evaluate_problem(problem_type, input_file)` reads the record's
  `boundary_json`, calls `check_submission`, and routes:
  - `geometrical` → `GeometricalProblem().evaluate(design.boundary)`
  - `simple_to_build` → `SimpleToBuildQIStellarator().evaluate(design.boundary)`
  - `mhd_stable` → `MHDStableQIStellarator().evaluate([d.boundary for d in designs])`
  - `max_beta` → `MaximumBetaQIStellarator().evaluate(design)`
  - `simple_to_build_finite_beta` → `SimpleToBuildFiniteBetaQIStellarator().evaluate(design)`
- The record field `boundary_json` keeps its name; it now holds the Design
  JSON. `load_boundary`/`load_boundaries` are removed.
- `utils.write_results` already handles single- and multi-objective results;
  the finite-beta results are single-objective and need no change.

## 4. UI

- Submit tab: dropdown lists the five problems; file label "Design JSON file
  (.json)"; a short Markdown note: a Design is
  `{"boundary": {...}, "pressure": {...}}`; omit `pressure` (vacuum) for
  geometrical, simple_to_build and mhd_stable (a JSON list of Designs);
  `max_beta` and `simple_to_build_finite_beta` require an
  `IntegratedBernsteinProfile` pressure. Link to `problems.py` on GitHub.
- Explore → Boundary: `boundary.boundary_figure` plots `designs[0].boundary`
  for every problem (via `load_designs`), replacing the mhd_stable error.
- Leaderboard note: geometrical, simple_to_build, max_beta and
  simple_to_build_finite_beta scores lie in [0, 1] (1 best); mhd_stable is
  unbounded. About tab lists the two new problems.

## Testing

- `evaluation_test.py`: `load_designs` and `check_submission` for every
  rejection above and for the accepted shapes; `evaluate_problem` routing with
  the five problem classes patched to record what they receive.
- One test marked `slow` runs the real `GeometricalProblem` on a vacuum Design
  built from a dataset-like boundary; skipped unless `-m slow`.
- `submit_test.py`: an invalid file raises `gr.Error` and uploads nothing
  (`API.upload_file` patched).
- `boundary_test.py`: mhd_stable result plots the first design.
- `app_test.py`: after importing `app`, `constellaration.__file__` is under
  the repo's `src/`.
- Manual: run the workflow's generate step locally (the same script), install the generated
  `requirements.txt` into a fresh venv, and start
  `python hugging_face_competition/app.py` from the repo root with only that
  venv (no editable install); the app serves. `actionlint`/pre-commit pass on
  the workflow.

## Out of scope

Changing `problems.py` to accept Designs everywhere; a separate evaluator Space; a `uv.lock`; a pressure-profile plot;
migrating v1 results; creating the HF datasets.

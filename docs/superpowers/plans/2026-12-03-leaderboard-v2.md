# Leaderboard v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task is one Graphite PR in a single stack.

**Goal:** Run the v2 Space from the repo's `src/`, store results in fresh v2 datasets, make every submission a `Design`, and add the `max_beta` and `simple_to_build_finite_beta` problems.

**Architecture:** The Space uses the gradio SDK. A sync step writes the root `README.md` from `hugging_face_competition/space.leaderboard.md` and generates `requirements.txt` and `packages.txt`. `app.py` puts `src/` on `sys.path`. `evaluation.py` parses and checks `Design` JSON and routes each problem; `submit.py` rejects bad files before uploading.

**Tech Stack:** Python 3.12, gradio 6, pydantic, constellaration (`src/`), GitHub Actions, huggingface/hub-sync.

**Spec:** `docs/superpowers/specs/2026-12-03-leaderboard-v2-design.md`

## Global Constraints

- `src/constellaration` is not modified.
- v1 Space and datasets untouched. v2 datasets: `proxima-fusion/constellaration-bench-v2-submissions`, `proxima-fusion/constellaration-bench-v2-results`.
- Problem keys, in this order: `geometrical`, `simple_to_build`, `mhd_stable`, `max_beta`, `simple_to_build_finite_beta`.
- Record field `boundary_json` keeps its name; it holds the Design JSON.
- Front matter: `sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, `app_file: hugging_face_competition/app.py`.
- Version control: Graphite. Each task is one PR created with `git add <explicit paths> && gt create -m "..."` on top of the previous one; never `git commit`, never `git add -A` (the user keeps unrelated work in the tree). Review fixes: `gt modify` + `gt restack`. Do not run `gt submit`; the user submits.
- Each PR passes `venv/bin/pytest hugging_face_competition` and `venv/bin/pre-commit run --files <changed files>`.

## Review Focus

- A Design whose `pressure` is explicitly `null` on a finite-beta problem: rejected with the "requires a pressure profile" message, same as omitted. Test in Task 3.
- A file that is valid JSON but not UTF-8 text, or empty: `submit_boundary` raises `gr.Error`, uploads nothing. Test in Task 3.
- `mhd_stable` given a single Design object (not a list), or `[]`: rejected with a message naming the expected shape. Test in Task 3.
- Results dataset does not exist yet (fresh v2 launch): app builds, leaderboard empty, Explore picker empty. Test in Task 2.
- Explore on an `mhd_stable` result: plots the first design, no error. Test in Task 4.

---

### Task 1 (PR 1): Space runs from `src/` on the gradio SDK

**Files:**
- Create: `hugging_face_competition/space.leaderboard.md` (from `README.md`, via `git mv`), `.github/scripts/write_space_requirements.py`, `.github/scripts/write_space_requirements_test.py`
- Delete: `hugging_face_competition/Dockerfile`, `hugging_face_competition/requirements.txt`
- Modify: `hugging_face_competition/app.py` (top of file), `hugging_face_competition/app_test.py`, `.github/workflows/sync-leaderboard-to-hf-spaces.yml`, `pyproject.toml` (`[tool.hatch.version]`, `testpaths`), `.gitignore`

**Interfaces:**
- Produces: `write_space_requirements.requirements(pyproject_text: str) -> list[str]` and `main(repo_root: Path) -> None` (writes `repo_root/requirements.txt`).

Front matter: keep title, emoji, colours, `pinned`, OAuth keys; replace `sdk: docker` with the gradio keys from Global Constraints; add `datasets:` listing `proxima-fusion/constellaration`, the two v2 datasets. Drop the "configuration reference" line.

`app.py`, before every other import except `sys`/`pathlib`: insert `Path(__file__).resolve().parent.parent / "src"` at `sys.path[0]` if absent (comment why: the Space doesn't install the package). `app.py`'s own directory is on `sys.path` already because HF runs it as a script.

Workflow (`sync-leaderboard` job): checkout; setup-python 3.12; step "Write the Space README, requirements.txt and packages.txt": `cp hugging_face_competition/space.leaderboard.md README.md`, `python .github/scripts/write_space_requirements.py`, `printf '%s\n' build-essential cmake libnetcdf-dev > packages.txt`; `hub-sync` without `subdirectory`, without `space_sdk`, with `include` (`README.md`, `requirements.txt`, `packages.txt`, `LICENSE`, `src/*`, `hugging_face_competition/*`) and `exclude` (`hugging_face_competition/**/*_test.py`, `hugging_face_competition/conftest.py`); keep the wait step. Add `src/**`, `pyproject.toml`, `.github/scripts/write_space_requirements.py` to `paths`.

`pyproject.toml`: `fallback-version = "0.0.0"` under `[tool.hatch.version]`; `testpaths` add `.github/scripts`. `.gitignore`: `/requirements.txt`, `/packages.txt` (generated at sync; root `README.md` is tracked so not ignored).

- [ ] **Step 1: Tests.**

```python
# .github/scripts/write_space_requirements_test.py
from write_space_requirements import requirements

PYPROJECT = '''
[project]
dependencies = ["numpy>=2.1.3,<2.3", "interpax>=0.3.16; python_version >= '3.11'"]
[project.optional-dependencies]
leaderboard = ["gradio>=6.17,<7"]
test = ["pytest"]
'''

def test_requirements_are_dependencies_plus_leaderboard_extra():
    assert requirements(PYPROJECT) == [
        "numpy>=2.1.3,<2.3",
        "interpax>=0.3.16; python_version >= '3.11'",
        "gradio>=6.17,<7",
    ]
```

Plus in `app_test.py`:

```python
def test_constellaration_is_imported_from_src():
    import constellaration
    src = Path(app.__file__).resolve().parent.parent / "src"
    assert Path(constellaration.__file__).resolve().is_relative_to(src)
```

(`.github/scripts` needs a `conftest.py` that puts its directory on `sys.path`, or the test imports by path.)

- [ ] **Step 2:** Run `venv/bin/pytest .github/scripts hugging_face_competition -q`; expect the requirements test to fail on import. (The `src` test passes under the editable install; it guards the Space path.)
- [ ] **Step 3:** Implement everything above.
- [ ] **Step 4:** Tests PASS; `venv/bin/pre-commit run --files <changed>` PASS.
- [ ] **Step 5: Manual Space check.** From a clean temp copy of the repo (`git worktree add /tmp/v2space HEAD`), run the workflow's generate step, `python3.12 -m venv /tmp/v2venv && /tmp/v2venv/bin/pip install -r requirements.txt` (no `pip install .`), then `cd /tmp/v2space && /tmp/v2venv/bin/python hugging_face_competition/app.py` and confirm `curl http://127.0.0.1:7860/config` answers. Remove the worktree after.
- [ ] **Step 6:** `gt create -m "leaderboard: run the v2 Space from src on the gradio SDK"`.

### Task 2 (PR 2): Fresh v2 datasets

**Files:**
- Modify: `hugging_face_competition/about.py`, `hugging_face_competition/app.py` (`get_leaderboard`), `hugging_face_competition/leaderboard/explore/boundary.py` (`result_filenames`)
- Test: `hugging_face_competition/app_test.py`, `hugging_face_competition/leaderboard/explore/boundary_test.py`

**Interfaces:**
- Produces: `about.submissions_repo`, `about.results_repo` (v2 names); `get_leaderboard()` returns `pd.DataFrame(columns=LEADERBOARD_COLUMNS)` when loading raises or the dataset lacks `result_filename`.

`result_filenames()` returns `[]` (no error) when the dataset is missing; only other failures raise `gr.Error("Could not load results: ...")`. Missing = `datasets.exceptions.DatasetNotFoundError` or `FileNotFoundError`.

- [ ] **Step 1: Tests.**

```python
def test_v2_dataset_names():
    assert about.submissions_repo == "proxima-fusion/constellaration-bench-v2-submissions"
    assert about.results_repo == "proxima-fusion/constellaration-bench-v2-results"

def test_get_leaderboard_empty_when_results_dataset_missing(monkeypatch):
    def missing(*_a, **_k):
        raise datasets.exceptions.DatasetNotFoundError("nope")
    monkeypatch.setattr(app, "load_dataset", missing)
    assert list(app.get_leaderboard().columns) == app.LEADERBOARD_COLUMNS
    assert app.get_leaderboard().empty

def test_interface_builds_when_results_dataset_missing(monkeypatch): ...  # same patch, gradio_interface() builds
```

In `boundary_test.py`: `test_result_filenames_empty_when_dataset_missing` (patch raises `DatasetNotFoundError`, expect `[]`); keep `test_result_filenames_wraps_load_errors` (ConnectionError → `gr.Error`).

- [ ] **Step 2:** Run; expect failures.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `venv/bin/pytest hugging_face_competition` PASS; pre-commit PASS.
- [ ] **Step 5:** `gt create -m "leaderboard: use fresh v2 datasets"`.

### Task 3 (PR 3): Every submission is a Design; evaluator for five problems

**Files:**
- Modify: `hugging_face_competition/about.py`, `hugging_face_competition/evaluation.py`, `hugging_face_competition/submit.py`
- Test: `hugging_face_competition/evaluation_test.py`, `hugging_face_competition/submit_test.py`

**Interfaces:**
- Produces:
  - `about.PROBLEM_TYPES: list[str]` (five keys, order above), `about.FINITE_BETA_PROBLEMS = frozenset({"max_beta", "simple_to_build_finite_beta"})`, `about.MULTI_DESIGN_PROBLEMS = frozenset({"mhd_stable"})`
  - `evaluation.load_designs(problem_type: str, raw: str) -> list[problems.Design]`
  - `evaluation.check_submission(problem_type: str, raw: str) -> list[problems.Design]`
  - `evaluation.evaluate_problem(problem_type: str, input_file: str)` (signature unchanged)
  - `load_boundary`, `load_boundaries` and the `PROBLEM_TYPES` copy in `evaluation.py` removed.

Error messages (all `ValueError`; exact prefixes asserted by tests):
- unknown type: `Unknown problem type: {problem_type}`
- bad JSON / invalid Design: `Not a valid Design: {pydantic or json error, first line}`
- list for single: `{problem_type} takes one Design object, not a list`
- not list / empty for mhd_stable: `mhd_stable takes a non-empty JSON list of Designs`
- missing pressure: `{problem_type} requires a pressure profile`
- unexpected pressure: `{problem_type} evaluates the boundary only; remove pressure`

Routing table as in spec section 3. `submit_boundary` decodes the upload as UTF-8 (decode error → `gr.Error("The file is not UTF-8 text.")`), calls `check_submission`, maps `ValueError` → `gr.Error(str(e))`, all before `API.upload_file`. Its `problem_type` annotation becomes `str`.

- [ ] **Step 1: Tests.** Fixtures in `evaluation_test.py`:

```python
BOUNDARY = {"r_cos": [[0.0, 1.0, 0.1]], "z_sin": [[0.0, 0.0, 0.1]],
            "n_field_periods": 3, "is_stellarator_symmetric": True}
VACUUM = {"boundary": BOUNDARY}
FINITE = {"boundary": BOUNDARY, "pressure": {"axis_pressure": 1e4}}
```

Tests (one each): vacuum accepted for `geometrical`/`simple_to_build`; `[VACUUM, VACUUM]` accepted for `mhd_stable`; `FINITE` accepted for both finite-beta keys; and every error message above, including `{"boundary": BOUNDARY, "pressure": None}` on `max_beta` (→ requires pressure), `VACUUM` (object) and `[]` on `mhd_stable`, `[VACUUM]` on `geometrical`, `"{"` (bad JSON), `{"boundary": {}}` (invalid Design), `"nope"` type.

Routing: write a record JSON `{"boundary_json": json.dumps(...)}` to `tmp_path`; monkeypatch each of `problems.GeometricalProblem`, `SimpleToBuildQIStellarator`, `MHDStableQIStellarator`, `MaximumBetaQIStellarator`, `SimpleToBuildFiniteBetaQIStellarator` (on `evaluation.problems`) with a fake class whose `evaluate(x)` returns `x`; assert boundary-only problems receive a `SurfaceRZFourier`, `mhd_stable` a list of two, finite-beta a `Design` with pressure.

Slow: `@pytest.mark.slow def test_geometrical_vacuum_design_real_forward_model()` — real evaluation of `VACUUM`'s boundary returns a result with `score` in [0, 1]. Register the `slow` marker in `pyproject.toml` and add `-m "not slow"` to `addopts`.

`submit_test.py`: patch `submit.API` with an object recording `upload_file` calls; pass a `types.SimpleNamespace(name=str(path))` file: `[VACUUM]` for `geometrical` → `gr.Error` and no upload; non-UTF-8 bytes → `gr.Error` and no upload; valid `VACUUM` → one upload whose record `boundary_json` equals the file text.

- [ ] **Step 2:** Run `venv/bin/pytest hugging_face_competition/evaluation_test.py hugging_face_competition/submit_test.py -q`; expect failures.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** All tests PASS (`venv/bin/pytest hugging_face_competition`); `venv/bin/pytest hugging_face_competition -m slow` PASS; pre-commit PASS.
- [ ] **Step 5:** `gt create -m "leaderboard: accept Designs and evaluate the finite-beta problems"`.

### Task 4 (PR 4): UI for Designs and five problems

**Files:**
- Modify: `hugging_face_competition/app.py` (Submit tab, leaderboard note, About text), `hugging_face_competition/leaderboard/explore/boundary.py`, `hugging_face_competition/space.leaderboard.md` (Layout: mention Designs)
- Test: `hugging_face_competition/app_test.py`, `hugging_face_competition/leaderboard/explore/boundary_test.py`

**Interfaces:**
- Consumes: Task 3 `load_designs`, `about.PROBLEM_TYPES`.
- Produces: `boundary.boundary_figure(result_filename) -> go.Figure` plots `load_designs(problem_type, boundary_json)[0].boundary` for every problem.

Submit tab: dropdown `PROBLEM_TYPES`; file label `"Design JSON file (.json)"`; Markdown note (copy):

> A submission is a Design: `{"boundary": {...}, "pressure": {...}}`. For `geometrical` and `simple_to_build`, submit one Design without `pressure` (vacuum); for `mhd_stable`, a JSON list of them. `max_beta` and `simple_to_build_finite_beta` need a `pressure` profile (`IntegratedBernsteinProfile`). See [`problems.py`](https://github.com/proximafusion/constellaration/blob/main/src/constellaration/problems.py).

Leaderboard note: "Scores for `geometrical`, `simple_to_build`, `max_beta` and `simple_to_build_finite_beta` lie between 0 and 1, where 1 is best. The `mhd_stable` score is unbounded." About bullets add "Maximum-beta QI stellarators" and "Simple-to-build finite-beta QI stellarators".

- [ ] **Step 1: Tests.** `boundary_test.py`: replace `test_mhd_stable_raises_not_implemented` with `test_mhd_stable_plots_first_design` (result `problem_type: "mhd_stable"`, `boundary_json` a list of two Designs with different `r_cos`; patched `plot_surface` receives the first boundary). Add `test_finite_beta_plots_design_boundary`. `app_test.py`: `test_submit_dropdown_lists_five_problems` (find the `gr.Dropdown` labelled "Problem Type" in `demo.blocks`; its choices' values equal `PROBLEM_TYPES`).
- [ ] **Step 2:** Run; expect failures.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests PASS; pre-commit PASS. Start the app (`venv/bin/python hugging_face_competition/app.py` from repo root, results patched empty is fine) and screenshot the Submit tab with headless chrome: five problems, note visible.
- [ ] **Step 5:** `gt create -m "leaderboard: submit Designs and show five problems"`.

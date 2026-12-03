# Leaderboard Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task is one Graphite PR in a single stack.

**Goal:** Replace `gradio-leaderboard` in `hugging_face_competition/` with coilstellaration's local table component and theme, and restructure the app into `leaderboard/display` and `leaderboard/explore`.

**Architecture:** A `leaderboard/` package next to the Space's flat scripts. `display/` holds the ported table, theme and link formatting. `explore/` holds the Explore tab, which loads its sub-tabs lazily. `app.py` only wires tabs. Imports stay Space-root relative (`from about import ...`, `from leaderboard.display.leaderboard import ...`).

**Tech Stack:** Python 3.10+, gradio 6, pandas, plotly, datasets, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-leaderboard-port-design.md`

**Source to port from:** `../coilstellaration/leaderboard/src/display/{leaderboard.py,css_html_js.py,formatting.py,assets/logo.svg}`, `src/explore/tab.py` (lazy-load pattern), `tests/display/test_leaderboard.py`.

## Global Constraints

- Submission, evaluation and the `admin_evaluate` endpoint (`api_name="admin_evaluate"`) behave exactly as today.
- Space pins `constellaration==0.2.6`; no UI code in `src/constellaration/`.
- Dockerfile unchanged; app starts with `python app.py` from `hugging_face_competition/`.
- Table columns: `submission time`, `problem type`, `user`, `score`, `full results`; `user` and `score` cannot be deselected.
- Search over `submission time`, `user`, `score`; checkbox filter on `problem type`.
- Highest `score` per problem type is highlighted; scores show with 3 decimals.
- Rows with `user == "test"` stay hidden.
- Header: title "ConStellaration Leaderboard"; logo links to `https://huggingface.co/proxima-fusion`; links Dataset `https://huggingface.co/datasets/proxima-fusion/constellaration`, GitHub `https://github.com/proximafusion/constellaration`, Paper `https://arxiv.org/abs/2506.19583`.
- Tests live next to the module as `<module>_test.py`; run with `pytest hugging_face_competition`.
- gradio: the ported component uses gradio 6 APIs (`api_visibility`, `show_row_numbers`). Pin `gradio>=6.17,<7` in both `requirements.txt` and the `leaderboard` extra (venv currently has 5.50). `gradio-leaderboard` requires `gradio<6`, so it is removed in the same PR as the bump. Verified: the rest of the app builds unchanged on gradio 6.33 with all endpoints present.
- Version control: Graphite. Each task is one stacked PR, created with `gt create` on top of the previous one; never `git commit` directly. Start from an up-to-date trunk (`gt sync`). After a review fix, amend with `gt modify` and restack with `gt restack`. Submit the whole stack once at the end with `gt submit --stack`. Every PR must pass `pytest` and `pre-commit` on its own.

## Review Focus

- Empty results dataset (fresh Space or all rows `user == "test"`): app builds, table empty, filter has no choices, Explore dropdown empty without raising. Test in Task 4 and Task 5.
- `score` NaN/missing for a row: shown blank, not highlighted, does not break highlighting of other rows in its group. Test in Task 2.
- Two problem types with very different score ranges (`mhd_stable` unbounded): each type's own maximum is highlighted, not just the global one. Test in Task 2.
- Search text containing regex characters (`(`, `+`): literal match, no exception. Test in Task 2 (ported `search_rows` already uses `regex=False`; pin it).
- Periodic refresh while a user has filters set: refreshed table keeps the user's search, columns and filter. Test in Task 4.

---

### Task 1 (PR 1): Bump gradio to 6

**Files:**
- Modify: `pyproject.toml:86` (`leaderboard` extra), `pyproject.toml:100` (`testpaths`)
- Modify: `hugging_face_competition/requirements.txt`, `hugging_face_competition/app.py` (leaderboard tab only)
- Create: `hugging_face_competition/conftest.py`
- Test: `hugging_face_competition/app_test.py`

**Interfaces:**
- Produces: `about`, `utils`, `app` importable in tests; a `fake_results` fixture in `app_test.py` (patches `app.load_dataset` to return `datasets.Dataset.from_pandas` of rows with `submission_time, problem_type, user, score, result_filename`) reused by Task 4.

Because `gradio-leaderboard` cannot install with gradio 6, this PR replaces `Leaderboard(...)` in `app.py` with a plain `gr.Dataframe(value=get_leaderboard(), datatype=[...same five...], interactive=False)`; the timer and `demo.load` refresh keep targeting it. Search and the problem-type filter are lost until PR 4; the stack merges together, so this interim state is never deployed alone.

- [ ] **Step 1: Test.**

```python
def test_interface_builds_and_keeps_admin_endpoint(fake_results):
    demo = app.gradio_interface()
    assert "/admin_evaluate" in demo.get_api_info()["named_endpoints"]
```

- [ ] **Step 2:** `requirements.txt`: `gradio` → `gradio>=6.17,<7`, delete `gradio-leaderboard`. `pyproject.toml`: `leaderboard = ["gradio>=6.17,<7"]`, `testpaths = ["tests", "hugging_face_competition"]`. `conftest.py` inserts its own directory at `sys.path[0]`. Swap the table as above.
- [ ] **Step 3:** `venv/bin/pip install -e '.[leaderboard,test]'`; `venv/bin/python -c "import gradio; print(gradio.__version__)"` prints `6.x`.
- [ ] **Step 4:** `venv/bin/pytest hugging_face_competition` PASS; `pre-commit run --all-files` PASS. Start `cd hugging_face_competition && ../venv/bin/python app.py`: all four tabs render; submitting a sample boundary still reaches the "Status" box.
- [ ] **Step 5:** `git add <files> && gt create -m "leaderboard: bump gradio to 6 and drop gradio-leaderboard"`.

### Task 2 (PR 2): Table component (`display/leaderboard.py`)

**Files:**
- Create: `hugging_face_competition/leaderboard/__init__.py`, `hugging_face_competition/leaderboard/display/__init__.py`, `hugging_face_competition/leaderboard/display/leaderboard.py`
- Test: `hugging_face_competition/leaderboard/display/leaderboard_test.py`

**Interfaces:**
- Produces:
  - `SelectColumns(default_selection: list[str] | None, cant_deselect: list[str] | None, label="Select columns:", info=None)`
  - `ColumnFilter(column: str, type="checkboxgroup", label: str | None = None)`
  - `search_rows(df, query: str, columns) -> pd.DataFrame`
  - `BEST_VALUE_CSS: str`
  - `style_frame(df, highlight_columns, integer_columns=(), group_by: str | None = None) -> Styler`
  - `write_csv(df, name: str, root: Path = CSV_DIR) -> str`
  - `Leaderboard(value: pd.DataFrame, datatype=None, select_columns=None, search_columns=None, hide_columns=None, filter_columns: list[ColumnFilter] | None = None, interactive=False, frame_fn: Callable[[], pd.DataFrame] | None = None, highlight_columns=None, highlight_group_by: str | None = None, integer_columns=None, label=None, download_name="leaderboard", api_name="leaderboard", reload_on: list | None = None) -> gr.Dataframe`

Port coilstellaration's file, removing the track/stratum machinery (`frames`, `tracks`, `strata`, `default_view`, `track_labels`, `track_label`, `stratum_label`, `stratum_info`, both radios). `frame_fn`, when given, is called on every view to get the current base frame (replaces callable `frames`). `reload_on` is a list of event listeners (e.g. `[demo.load, timer.tick]`); each re-runs `view` with the current control values, `api_visibility="private"`. Search placeholder: `"User or date"`. Keep `write_csv`, `_plain` and the download button unchanged.

`style_frame` with `group_by`: highlight the max of each `highlight_columns` column within each `group_by` group (compute a boolean mask via `df.groupby(group_by)[col].transform("max") == df[col]`, apply with `Styler.apply(..., axis=None)`); NaN never highlighted. Without `group_by`, behaviour is the ported `highlight_max`.

- [ ] **Step 1: Port tests.** Copy coilstellaration's `test_search_matches_plain_names_not_link_markup`, `test_empty_query_keeps_every_row`, `test_style_frame_marks_column_maxima_and_rounds`, `test_style_frame_formats_counts_as_integers_and_other_numbers_to_3dp`, `test_write_csv_turns_links_into_urls`, `test_write_csv_reuses_one_file_per_table`, `test_write_csv_prunes_tables_over_an_hour_old`, `test_leaderboard_publishes_one_view_endpoint`, adjusting imports to `leaderboard.display.leaderboard` and drop track/stratum assertions. Replace `test_leaderboard_reads_frames_from_a_function_on_each_view` with the `frame_fn` equivalent. Add:

```python
def test_style_frame_highlights_max_per_group():
    df = pd.DataFrame({"problem type": ["geometrical", "geometrical", "mhd_stable", "mhd_stable"],
                       "score": [0.9, 0.4, 12.0, float("nan")]})
    ctx = style_frame(df, ["score"], group_by="problem type")._compute().ctx  # pyright: ignore[reportAttributeAccessIssue]
    assert {cell for cell, props in ctx.items() if props} == {(0, 1), (2, 1)}

def test_search_rows_treats_regex_characters_literally():
    df = pd.DataFrame({"user": ["a(b", "ab"]})
    assert search_rows(df, "a(", ["user"])["user"].tolist() == ["a(b"]

def test_leaderboard_builds_with_empty_frame():
    cols = ["problem type", "score"]
    with gr.Blocks():
        Leaderboard(pd.DataFrame(columns=cols), filter_columns=[ColumnFilter("problem type")])
```

- [ ] **Step 2:** Run `venv/bin/pytest hugging_face_competition/leaderboard/display/leaderboard_test.py -v`; expect import failure.
- [ ] **Step 3:** Implement as above.
- [ ] **Step 4:** Run the tests; expect all PASS.
- [ ] **Step 5:** `git add <files> && gt create -m "leaderboard: add local Leaderboard table component"`.

### Task 3 (PR 3): Theme, header and link formatting

**Files:**
- Create: `hugging_face_competition/leaderboard/display/theme.py`, `hugging_face_competition/leaderboard/display/assets/logo.svg`, `hugging_face_competition/leaderboard/display/formatting.py`
- Modify: `hugging_face_competition/utils.py` (remove `LINK_STYLE`, `make_user_clickable`, `make_boundary_clickable`)
- Test: `hugging_face_competition/leaderboard/display/theme_test.py`, `hugging_face_competition/leaderboard/display/formatting_test.py`

**Interfaces:**
- Produces:
  - `theme.THEME: gradio.themes.Base`, `theme.CSS: str`, `theme.LOGO_SVG: str`
  - `theme.header_html(lead: str, cont: str, lead_url: str | None = None, logo_url: str | None = None, links: list[tuple[str, str]] | None = None) -> str` — `links` are `(label, url)`, rendered as `<nav class="pf-links">` of `<a target="_blank" rel="noopener">` under the title; omitted when empty.
  - `theme.PLOT_CLASS = "pf-plot"`
  - `formatting.make_user_link(username: str) -> str` (blank for empty), `formatting.make_results_link(results_repo: str, path: str) -> str` (anchor text `link`, URL `https://huggingface.co/datasets/{results_repo}/blob/main/{path}`, blank for empty path) — ported from coilstellaration with `model_hyperlink`.

Copy `css_html_js.py` → `theme.py`, keeping the theme and tokens; replace every `#pareto-plot` selector with `.pf-plot`; delete CSS for coil-only elements (anything targeting ids not used here, e.g. track/stratum radios, Netron frame). Add CSS for `.pf-links` (steel-blue links, 500 weight, gap between items).

- [ ] **Step 1: Tests.** Port `make_user_link`/`make_results_link` tests; add:

```python
def test_header_renders_links_and_logo_link():
    html = header_html("ConStellaration", "Leaderboard", logo_url="https://huggingface.co/proxima-fusion",
                       links=[("Paper", "https://arxiv.org/abs/2506.19583")])
    assert 'href="https://arxiv.org/abs/2506.19583"' in html and ">Paper<" in html
    assert 'href="https://huggingface.co/proxima-fusion"' in html

def test_header_without_links_has_no_nav():
    assert "pf-links" not in header_html("a", "b")

def test_css_targets_generic_plot_class():
    assert ".pf-plot" in CSS and "#pareto-plot" not in CSS
```

- [ ] **Step 2:** Run both test files; expect import failure.
- [ ] **Step 3:** Implement; remove the moved helpers from `utils.py`.
- [ ] **Step 4:** Run tests; expect PASS.
- [ ] **Step 5:** `git add <files> && gt create -m "leaderboard: add Proxima theme, header and link formatting"`.

### Task 4 (PR 4): Wire the leaderboard tab in `app.py`

**Files:**
- Modify: `hugging_face_competition/app.py`
- Test: `hugging_face_competition/app_test.py`

**Interfaces:**
- Consumes: Task 2 `Leaderboard`, `SelectColumns`, `ColumnFilter`; Task 3 `THEME`, `CSS`, `header_html`, `make_user_link`, `make_results_link`.
- Produces: `get_leaderboard() -> pd.DataFrame` (columns exactly the five above, `test` users removed); `gradio_interface() -> gr.Blocks`.

`gradio_interface()` builds `gr.Blocks()` and renders `header_html("ConStellaration", "Leaderboard", logo_url=..., links=[...])` via `gr.HTML` at the top. Pass `theme=THEME, css=CSS` to `launch()` in `__main__` (gradio 6 moved them from `Blocks` to `launch`). Leaderboard tab: `Leaderboard(value=get_leaderboard(), frame_fn=get_leaderboard, datatype=["date","str","html","number","html"], select_columns=SelectColumns(default_selection=<five>, cant_deselect=["user","score"]), search_columns=["submission time","user","score"], filter_columns=[ColumnFilter("problem type")], highlight_columns=["score"], highlight_group_by="problem type", reload_on=[demo.load, gr.Timer(60).tick])`. Remove PR 1's interim `gr.Dataframe` and its `timer.tick`/`demo.load` refresh. Leave About, Submit and admin code unchanged. Keep the Visualize tab as-is for now (Task 5 replaces it).

- [ ] **Step 1: Tests.** Reuse `fake_results` from PR 1; extend the PR 1 endpoint test to also assert `/leaderboard`.

```python
def test_get_leaderboard_columns_and_hides_test_user(fake_results):
    df = app.get_leaderboard()
    assert list(df.columns) == ["submission time", "problem type", "user", "score", "full results"]
    assert not df["user"].str.contains(">test<").any()

def test_interface_builds_with_only_test_rows(fake_results_only_test): ...  # builds, no exception

def test_refresh_keeps_filters(fake_results):
    # Call the leaderboard view function (via demo.fns for api_name "leaderboard") with
    # search="alice", problem type filter ["geometrical"]; append a new row to the fake
    # dataset; call again with the same inputs; assert only alice/geometrical rows, including the new one.
```

- [ ] **Step 2:** Run `venv/bin/pytest hugging_face_competition/app_test.py -v`; expect failures (no `/leaderboard` endpoint).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run full `venv/bin/pytest hugging_face_competition`; expect PASS. Then `cd hugging_face_competition && HF_TOKEN= ../venv/bin/python app.py` and open http://127.0.0.1:7860: header with logo and three links, table filters/search/download work, light and dark mode readable.
- [ ] **Step 5:** `git add <files> && gt create -m "leaderboard: use local table and Proxima theme in app"`.

### Task 5 (PR 5): Explore tab with lazily loaded Boundary sub-tab

**Files:**
- Create: `hugging_face_competition/leaderboard/explore/__init__.py`, `hugging_face_competition/leaderboard/explore/boundary.py`, `hugging_face_competition/leaderboard/explore/tab.py`
- Delete: `hugging_face_competition/visualize.py`
- Modify: `hugging_face_competition/app.py` (replace the Visualize tab)
- Test: `hugging_face_competition/leaderboard/explore/boundary_test.py`, `hugging_face_competition/leaderboard/explore/tab_test.py`

**Interfaces:**
- Consumes: Task 3 `PLOT_CLASS`; `utils.read_result_from_hub`, `evaluation.load_boundary`, `about.results_repo`.
- Produces:
  - `boundary.result_filenames() -> list[str]` — loads the results dataset (`download_mode="force_redownload"`); on failure raises `gr.Error("Could not load results: ...")`.
  - `boundary.boundary_figure(result_filename: str) -> plotly.graph_objects.Figure` — reads the result JSON; `problem_type == "mhd_stable"` raises `gr.Error("Sorry this isn't implemented for mhd_stable submissions yet!")`; otherwise `visualization.plot_surface(load_boundary(boundary_json))`.
  - `tab.explore_tab() -> gr.Tab` — renders `gr.Tab("🔍 Explore")` containing `gr.Tab("Boundary")` with dropdown (label "Choose a leaderboard entry"), "Reload" button, `gr.Plot(elem_classes=[PLOT_CLASS])`. On the Explore tab's `.select`, fill dropdown choices from `result_filenames()` (value = first, or `None` if empty) then draw `boundary_figure` if a value exists; Reload and dropdown `.change` redraw. Nothing touches the dataset at build time. Lazy events use `api_visibility="private"`.

- [ ] **Step 1: Tests.**

```python
def test_mhd_stable_raises_not_implemented(monkeypatch, tmp_path):
    # read_result_from_hub patched to a JSON file with problem_type "mhd_stable"
    with pytest.raises(gr.Error, match="mhd_stable"):
        boundary.boundary_figure("x_results.json")

def test_result_filenames_wraps_load_errors(monkeypatch):
    # load_dataset patched to raise
    with pytest.raises(gr.Error, match="Could not load results"):
        boundary.result_filenames()

def test_explore_tab_builds_without_loading_data(monkeypatch):
    # load_dataset patched to fail the test if called
    with gr.Blocks():
        tab.explore_tab()
```

Plus one test for a non-mhd result: patch `load_boundary` and `visualization.plot_surface` and assert `boundary_figure` returns the plot_surface result.

- [ ] **Step 2:** Run the two test files; expect import failure.
- [ ] **Step 3:** Implement; in `app.py` replace the Visualize tab block with `explore_tab()`, drop `from visualize import make_visual`, delete `visualize.py`.
- [ ] **Step 4:** Run `venv/bin/pytest hugging_face_competition`; expect PASS. Start the app; open Explore, confirm the plot draws for a `geometrical` entry and dark mode text is white.
- [ ] **Step 5:** `git add <files> && gt create -m "leaderboard: move boundary plot into lazily loaded Explore tab"`.

### Task 6 (PR 6): Docs and final checks

**Files:**
- Modify: `hugging_face_competition/README.md`

- [ ] **Step 1:** Add a short "Layout" section: what lives in `leaderboard/display` and `leaderboard/explore`, and "to add a visualization, add a module in `explore/` and a sub-tab in `explore/tab.py`; give plots `elem_classes=[PLOT_CLASS]`". Mention `pytest hugging_face_competition`.
- [ ] **Step 2:** Run `pre-commit run --all-files` and `venv/bin/pytest`; expect all pass (fix pyright/ruff findings in new files).
- [ ] **Step 3:** `grep -rn gradio_leaderboard --include=*.py --include=*.txt --include=*.toml .` returns nothing.
- [ ] **Step 4:** `git add <files> && gt create -m "docs: describe leaderboard layout"`.
- [ ] **Step 5:** `gt log short` shows six stacked branches in order; `gt submit --stack` opens the six PRs. Report the PR links.

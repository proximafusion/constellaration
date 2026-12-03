# Replace gradio-leaderboard with coilstellaration's leaderboard UI

## Goal

Drop the unmaintained `gradio-leaderboard` package from the ConStellaration
Hugging Face Space (`hugging_face_competition/`). Bring over coilstellaration's
local table component and theming, and restructure the app so future
visualizations have a clear home.

## Constraints

- Submission, evaluation and the `admin_evaluate` API endpoint behave exactly
  as today.
- The Space pins `constellaration==0.2.6`; all UI code lives in
  `hugging_face_competition/`, not in the installed package.
- The Dockerfile keeps working unchanged (`python app.py` from the Space root).
- Columns shown stay: submission time, problem type, user, score, full results.

## Layout

```
hugging_face_competition/
  app.py                 # thin: builds Blocks, wires tabs
  app_test.py
  leaderboard/
    __init__.py
    display/
      __init__.py
      leaderboard.py     # Leaderboard, SelectColumns, ColumnFilter, search_rows, style_frame
      leaderboard_test.py
      theme.py           # gradio theme, CSS, header_html, LOGO_SVG
      formatting.py      # make_user_clickable / make_boundary_clickable helpers (moved from utils.py)
      formatting_test.py
      assets/logo.svg
    explore/
      __init__.py
      boundary.py        # make_visual + get_boundary_vis (from visualize.py / app.py)
      tab.py             # Explore tab with lazily loaded sub-tabs
  submit.py, evaluation.py, utils.py, about.py   # unchanged except moved helpers
```

`visualize.py` is removed; its function moves into `explore/boundary.py`.

## Components

**Table (`display/leaderboard.py`).** Ported from
`coilstellaration/leaderboard/src/display/leaderboard.py` with the same API.
Configured with column selection (all five columns, `user` and `score`
cannot be deselected), search over submission time, user and score, and a
checkbox filter on problem type. The highest score per problem type is
highlighted (`BEST_VALUE_CSS`); scores show with 3 decimals. Coil-specific
code paths are removed.

**Theme (`display/theme.py`).** Ported from `css_html_js.py`: gradio theme,
CSS with light/dark variables, and the Plotly dark-mode fixes. The
`#pareto-plot` selectors are generalized to a `.pf-plot` class that every
Explore plot sets via `elem_classes`. `header_html` gains an optional
`links: list[tuple[str, str]]` argument rendering a link row under the title.

**Header.** Title "ConStellaration Leaderboard", Proxima logo linking to
https://huggingface.co/proxima-fusion, and links: Dataset
(https://huggingface.co/datasets/proxima-fusion/constellaration), GitHub
(https://github.com/proximafusion/constellaration), Paper
(https://arxiv.org/abs/2506.19583).

**Explore tab (`explore/tab.py`).** Replaces the Visualize tab. One sub-tab,
"Boundary": entry dropdown, reload button, `gr.Plot` with class `pf-plot`.
Its choices and plot load when the tab is first selected, not at app build
time (today the dataset is downloaded while building the UI). The
`mhd_stable` "not implemented" error is kept. Adding a visualization means
adding a module and a sub-tab in `tab.py`.

**Data flow.** `get_leaderboard()` keeps loading the results dataset and
building the frame; it returns the frame and the table is refreshed every 60s
and on page load, as today.

## Dependencies

Remove `gradio-leaderboard` from `hugging_face_competition/requirements.txt`
and from the `leaderboard` extra in `pyproject.toml`. Check whether the theme
needs a newer `gradio` version than the one used today and pin a minimum
version if so.

## Error handling

Unchanged: evaluation failures raise `gr.Error`; admin auth failures raise
`gr.Error`. A failed results load in the Explore tab raises `gr.Error`
instead of crashing app startup.

## Testing

Tests sit next to the module they test, named `<module>_test.py` (the repo's
existing suffix convention).

- `leaderboard_test.py`, `formatting_test.py`: ported from coilstellaration
  and adapted to the columns used here.
- `app_test.py`: builds `gradio_interface()` with `load_dataset` mocked to a
  small frame; asserts it builds and `get_leaderboard()` returns the expected
  columns.
- Tests run with `pytest hugging_face_competition`.

## Out of scope

New visualizations; coilstellaration's ONNX runner, queue and backend;
changes to scoring.

---
title: ConStellaration Design Leaderboard V2
emoji: 🔋
colorFrom: purple
colorTo: green
sdk: docker
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
hf_oauth_scopes:
  - read-repos
  - write-repos
  - manage-repos
  - inference-api
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Layout

The Space runs `python app.py` from this directory. `app.py` builds the page
and wires the tabs; submission and scoring live in `submit.py`, `evaluation.py`
and `utils.py`.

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
the repository root with `pytest hugging_face_competition`.

import os
import time
from pathlib import Path
from typing import cast

import gradio as gr
import pandas as pd

from leaderboard.display.leaderboard import (
    BEST_VALUE_CSS,
    CSV_MAX_AGE,
    ColumnFilter,
    Leaderboard,
    search_rows,
    style_frame,
    write_csv,
)

BASE = "https://huggingface.co/datasets/org/results/blob/main"


def _link(url, text):
    return f'<a target="_blank" href="{url}">{text}</a>'


def _frame():
    return pd.DataFrame(
        {
            "user": [
                _link("https://huggingface.co/alice", "alice"),
                _link("https://huggingface.co/bob", "bob"),
            ],
            "problem type": ["geometrical", "mhd_stable"],
            "score": [0.5, 0.5],
            "full results": [
                _link(f"{BASE}/a_results.json", "link"),
                _link(f"{BASE}/b_results.json", "link"),
            ],
        }
    )


def _columns(*names):
    return cast(pd.DataFrame, _frame()[list(names)])


def _highlighted(styled):
    # Private pandas API, so not in pandas-stubs; it's how pandas' own tests
    # read a Styler's per-cell CSS.
    ctx = styled._compute().ctx  # pyright: ignore[reportAttributeAccessIssue]
    return {cell for cell, props in ctx.items() if props}


def test_search_matches_plain_names_not_link_markup():
    frame = _frame()
    assert search_rows(frame, "ali", ["user"])["problem type"].tolist() == [
        "geometrical"
    ]
    # "href" is in every cell's markup, yet the query is matched literally there.
    assert len(search_rows(frame, "alice", ["user"])) == 1


def test_empty_query_keeps_every_row():
    assert len(search_rows(_frame(), "", ["user"])) == 2


def test_search_rows_treats_regex_characters_literally():
    frame = pd.DataFrame({"user": ["a(b", "ab"]})
    assert search_rows(frame, "a(", ["user"])["user"].tolist() == ["a(b"]


def test_style_frame_marks_column_maxima_and_rounds():
    frame = pd.DataFrame({"user": ["a", "b"], "score": [0.5, 0.512], "p": [0.2, None]})
    styled = style_frame(frame, ["score", "p", "not-shown"])
    html = styled.to_html()
    assert "0.500" in html
    assert "0.512" in html
    assert _highlighted(styled) == {(1, 1), (0, 2)}
    assert "font-weight: 600" in BEST_VALUE_CSS


def test_style_frame_formats_counts_as_integers_and_other_numbers_to_3dp():
    frame = pd.DataFrame({"x": [0.0412345], "n": [2771.0], "m": [float("nan")]})
    html = style_frame(frame, [], ["n", "m"]).to_html()
    assert "0.041" in html
    assert "2,771" in html
    assert "2771.0" not in html
    assert "nan" not in html


def test_style_frame_highlights_max_per_group():
    frame = pd.DataFrame(
        {
            "problem type": ["geometrical", "geometrical", "mhd_stable", "mhd_stable"],
            "score": [0.9, 0.4, 12.0, float("nan")],
        }
    )
    styled = style_frame(frame, ["score"], group_by="problem type")
    assert _highlighted(styled) == {(0, 1), (2, 1)}
    assert "nan" not in styled.to_html()


def test_write_csv_turns_links_into_urls(tmp_path):
    path = write_csv(_frame(), "leaderboard", root=tmp_path)
    assert path.endswith("leaderboard.csv")
    out = pd.read_csv(path)
    assert list(out["full results"]) == [
        f"{BASE}/a_results.json",
        f"{BASE}/b_results.json",
    ]
    assert list(out["user"]) == ["alice", "bob"]


def test_write_csv_reuses_one_file_per_table(tmp_path):
    frame = _columns("problem type", "score")
    first = write_csv(frame, "board", root=tmp_path)
    assert write_csv(frame.copy(), "board", root=tmp_path) == first
    other = write_csv(frame.head(1), "board", root=tmp_path)
    assert other != first
    assert len(list(tmp_path.iterdir())) == 2
    assert not list(tmp_path.rglob("*.part"))


def test_write_csv_prunes_tables_over_an_hour_old(tmp_path):
    frame = _columns("problem type", "score")
    old = Path(write_csv(frame, "old", root=tmp_path))
    stale = time.time() - CSV_MAX_AGE - 60
    os.utime(old.parent, (stale, stale))
    new = Path(write_csv(frame.head(1), "new", root=tmp_path))
    assert not old.exists()
    assert new.exists()


def _named_endpoints(demo):
    info = demo.get_api_info(all_endpoints=True)["named_endpoints"]
    return {
        name: (
            [p["parameter_name"] for p in api["parameters"]],
            [r["label"] for r in api["returns"]],
        )
        for name, api in info.items()
    }


def test_leaderboard_publishes_one_view_endpoint():
    with gr.Blocks() as demo:
        Leaderboard(
            value=_frame(),
            search_columns=["user"],
            filter_columns=[ColumnFilter("problem type")],
            label="Leaderboard",
        )
    endpoints = _named_endpoints(demo)
    assert list(endpoints) == ["/leaderboard"]
    params, returns = endpoints["/leaderboard"]
    # Filter values are positional (`*filter_values`), so gradio names them.
    assert params[:2] == ["columns", "search"]
    assert len(params) == 3
    assert returns == ["Leaderboard", "Download CSV"]


def _view(demo, trigger):
    return next(
        fn.fn
        for fn in demo.fns.values()
        if any(t == trigger for _, t in fn.targets) and fn.fn is not None
    )


def test_leaderboard_reads_frame_from_a_function_on_each_view():
    current = {"frame": pd.DataFrame({"user": ["alice"]})}
    with gr.Blocks() as demo:
        table = Leaderboard(
            value=current["frame"],
            frame_fn=lambda: current["frame"],
            reload_on=[demo.load],
        )
    assert table.value["data"] == [["alice"]]
    current["frame"] = pd.DataFrame({"user": ["alice", "bob"]})
    update, _csv = _view(demo, "load")(["user"], "")
    assert len(update["value"].data) == 2


def test_reload_keeps_search_and_filters():
    current = {"frame": _frame()}
    with gr.Blocks() as demo:
        Leaderboard(
            value=current["frame"],
            frame_fn=lambda: current["frame"],
            search_columns=["user"],
            filter_columns=[ColumnFilter("problem type")],
            reload_on=[demo.load],
        )
    view = _view(demo, "load")
    extra = pd.DataFrame(
        {
            "user": ["alice2", "alice3"],
            "problem type": ["geometrical", "mhd_stable"],
            "score": [0.7, 3.0],
            "full results": ["", ""],
        }
    )
    current["frame"] = pd.concat([_frame(), extra], ignore_index=True)
    update, _csv, _choices = view(list(_frame().columns), "alice", ["geometrical"])
    shown = update["value"].data
    assert shown["user"].str.contains("alice").all()
    assert set(shown["problem type"]) == {"geometrical"}
    assert len(shown) == 2


def test_leaderboard_builds_with_empty_frame():
    cols = ["problem type", "score"]
    with gr.Blocks():
        Leaderboard(
            pd.DataFrame(columns=pd.Index(cols)),
            filter_columns=[ColumnFilter("problem type")],
        )


def test_reload_refreshes_filter_choices_from_an_empty_start():
    current = {"frame": pd.DataFrame(columns=pd.Index(list(_frame().columns)))}
    with gr.Blocks() as demo:
        Leaderboard(
            value=current["frame"],
            frame_fn=lambda: current["frame"],
            filter_columns=[ColumnFilter("problem type")],
            reload_on=[demo.load],
        )
    current["frame"] = _frame()
    _table, _csv, choices = _view(demo, "load")(list(_frame().columns), "", [])
    assert choices["choices"] == sorted(_frame()["problem type"].unique())


def test_filter_default_applies_to_the_first_table():
    with gr.Blocks():
        table = Leaderboard(
            value=_frame(),
            filter_columns=[ColumnFilter("problem type", default=["mhd_stable"])],
        )
    assert [row[1] for row in table.value["data"]] == ["mhd_stable"]

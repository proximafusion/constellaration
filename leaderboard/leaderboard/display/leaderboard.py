"""A minimal local replacement for the `gradio_leaderboard` package.

Ported from coilstellaration's leaderboard. A read-only table with column
selection, free-text search, checkbox filters, best-value highlighting and a
CSV download. Built entirely from stock gradio components.
"""

import hashlib
import inspect
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import gradio as gr
import pandas as pd
from pandas.io.formats.style import Styler


class ColumnFilter:
    """A checkbox-group filter over the distinct values of one column."""

    def __init__(self, column, type="checkboxgroup", label=None, default=None):
        self.column = column
        self.default = default or []
        self.type = type
        self.label = label or column


class SelectColumns:
    """Which columns are shown, and which the user may not hide."""

    def __init__(
        self,
        default_selection=None,
        cant_deselect=None,
        label="Select columns:",
        info=None,
    ):
        self.default_selection = default_selection or []
        self.cant_deselect = cant_deselect or []
        self.label = label
        self.info = info


def search_rows(df: pd.DataFrame, query: str, columns) -> pd.DataFrame:
    """Rows where any of `columns` contains `query` (case-insensitive, literal)."""
    if not query:
        return df
    mask = pd.Series(False, index=df.index)
    for col in columns:
        mask |= (
            df[col].astype(str).str.contains(query, case=False, na=False, regex=False)
        )
    return cast(pd.DataFrame, df[mask])


# How the best value in each metric column is marked: SemiBold on a pale surface.
# This is the one place heavier than the design system's Medium, so the winners
# stand out from the Medium column headers. `--pf-best-bg` is set per light/dark
# mode in the app's CSS.
BEST_VALUE_CSS = "font-weight: 600; background: var(--pf-best-bg);"


def _group_max_mask(df: pd.DataFrame, columns, group_by: str) -> pd.DataFrame:
    """Per-cell CSS marking each `columns` maximum within its `group_by` group."""
    css = pd.DataFrame("", index=df.index, columns=df.columns)
    for col in columns:
        values = cast(pd.Series, pd.to_numeric(df[col], errors="coerce"))
        best = values.groupby(df[group_by]).transform("max")
        css.loc[values.notna() & (values == best), col] = BEST_VALUE_CSS
    return css


def style_frame(
    df: pd.DataFrame,
    highlight_columns,
    integer_columns=(),
    group_by: str | None = None,
) -> Styler:
    """A Styler that marks each `highlight_columns` maximum and formats numbers.

    With `group_by`, the maximum is marked within each group of that column
    instead of over the whole column.

    Gradio renders the Styler's display values, so every number is formatted
    here: `integer_columns` as whole numbers with thousands separators, the other
    numeric columns with 3 decimals. Missing values show as blank cells.
    """
    present = [c for c in highlight_columns if c in df.columns]
    integers = [c for c in integer_columns if c in df.columns]
    decimals = [
        c
        for c in df.columns
        if c not in integers and pd.api.types.is_numeric_dtype(df[c])
    ]
    if group_by is not None and group_by in df.columns:
        styler = df.style.apply(
            lambda frame: _group_max_mask(frame, present, group_by), axis=None
        )
    else:
        styler = df.style.highlight_max(subset=present, props=BEST_VALUE_CSS)
    formatted = styler.format(precision=3, na_rep="", subset=decimals).format(
        "{:,.0f}", na_rep="", subset=integers
    )
    return cast(Styler, formatted)


_HTML_TAG = re.compile(r"<[^>]+>")
_LINK = re.compile(r'<a\b[^>]*\bhref="([^"]+)"[^>]*>\s*link\s*</a>')


def _plain(value):
    """A cell as plain text: a "link" anchor becomes its URL, other HTML its text."""
    if not isinstance(value, str):
        return value
    if match := _LINK.fullmatch(value.strip()):
        return match.group(1)
    return _HTML_TAG.sub("", value)


# Where `write_csv` writes. Gradio copies each file it is given into its own
# cache straight away, so files here are only kept for `CSV_MAX_AGE` seconds.
CSV_DIR = Path(tempfile.gettempdir()) / "leaderboard-csv"
CSV_MAX_AGE = 3600


def _prune(root: Path, max_age: float) -> None:
    """Delete the entries in `root` last modified over `max_age` seconds ago."""
    cutoff = time.time() - max_age
    for entry in root.iterdir():
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except FileNotFoundError:
            pass  # Pruned by a concurrent call.


def write_csv(df: pd.DataFrame, name: str, root: Path = CSV_DIR) -> str:
    """Write `df` as CSV to a file called `<name>.csv`; return its path.

    "link" cells become their URL, and other HTML links are reduced to their
    text.
    The file's directory is named by a hash of its contents, so the same table
    always gets the same file, and users with different tables never share one.
    Each call also deletes the files older than `CSV_MAX_AGE`, so the directory
    holds only the tables written in the last hour.
    """
    plain = df.copy()
    for col in plain.columns:
        if not pd.api.types.is_numeric_dtype(plain[col]):
            plain[col] = plain[col].map(_plain)
    data = plain.to_csv(index=False).encode()
    root.mkdir(parents=True, exist_ok=True)
    _prune(root, CSV_MAX_AGE)
    folder = root / hashlib.sha256(data).hexdigest()[:16]
    folder.mkdir(exist_ok=True)
    # Mark it fresh first, so a concurrent call doesn't prune it while it's
    # written to. Writing the same table again keeps it for another hour.
    os.utime(folder)
    path = folder / f"{name}.csv"
    # Write then rename, so a concurrent call never sees a partial file.
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    Path(tmp).replace(path)
    return str(path)


def named_filters(view: Callable, filter_columns: list[ColumnFilter]) -> Callable:
    """`view` with one parameter per filter, named after its column.

    Gradio names API parameters from the signature; `*filter_values` alone
    would publish them as `param_2`, `param_3`, ...
    """

    def named(*args):
        return view(*args)

    keyword = inspect.Parameter.POSITIONAL_OR_KEYWORD
    names = ["columns", "search"] + [
        re.sub(r"\W+", "_", flt.column).strip("_") for flt in filter_columns
    ]
    named.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(name, keyword) for name in names]
    )
    return named


def Leaderboard(
    value: pd.DataFrame,
    datatype=None,
    select_columns: SelectColumns | None = None,
    search_columns=None,
    hide_columns=None,
    filter_columns: list[ColumnFilter] | None = None,
    interactive=False,
    frame_fn: Callable[[], pd.DataFrame] | None = None,
    highlight_columns=None,
    highlight_group_by: str | None = None,
    integer_columns=None,
    label=None,
    download_name="leaderboard",
    api_name="leaderboard",
    reload_on: list | None = None,
):
    """Render the leaderboard controls and table, returning the table component.

    `value.columns` is the full, ordered set of columns; `datatype` is the
    parallel list of gradio cell types. Selecting/searching/filtering all
    re-derive the displayed frame from the base frame, never mutating it.

    `highlight_columns` are the metric columns whose best (maximum) value is
    highlighted, within each `highlight_group_by` group when given.
    `integer_columns` are shown as whole numbers. A download button offers the
    displayed table as `<download_name>.csv`.

    Every control drives one event, published as the `api_name` endpoint: it
    takes the columns, search text and filter choices, and returns the table and
    the CSV.

    `frame_fn`, when given, is called on every view to get the current base
    frame, so the table can show data that changes while the app runs. Each
    event in `reload_on` (such as `demo.load` or a timer's `tick`) redraws the
    table from it, keeping the user's current columns, search and filters.
    """
    select_columns = select_columns or SelectColumns(
        default_selection=list(value.columns)
    )
    search_columns = search_columns or []
    hide_columns = hide_columns or []
    filter_columns = filter_columns or []
    highlight_columns = highlight_columns or []
    integer_columns = integer_columns or []

    all_columns = list(value.columns)
    type_of: dict[str, Any] = dict(
        zip(all_columns, datatype or ["str"] * len(all_columns))
    )
    selectable = [c for c in all_columns if c not in hide_columns]

    def current_frame() -> pd.DataFrame:
        return frame_fn() if frame_fn is not None else value

    def render(df: pd.DataFrame):
        return style_frame(
            df, highlight_columns, integer_columns, group_by=highlight_group_by
        )

    def apply_filters(frame: pd.DataFrame, filter_values) -> pd.DataFrame:
        for flt, chosen in zip(filter_columns, filter_values):
            if chosen and flt.column in frame.columns:
                column = cast(pd.Series, frame[flt.column])
                frame = cast(pd.DataFrame, frame[column.astype(str).isin(list(chosen))])
        return frame

    # The parameter names are the API endpoint's parameter names.
    def view(columns, search, *filter_values):
        frame = search_rows(current_frame(), search, search_columns)
        frame = apply_filters(frame, filter_values)
        # Honour the selection but keep the canonical column order, and never
        # drop columns the user isn't allowed to deselect.
        keep = [
            c for c in all_columns if c in columns or c in select_columns.cant_deselect
        ]
        frame = cast(pd.DataFrame, frame[keep])
        return (
            gr.update(value=render(frame), datatype=[type_of[c] for c in keep]),
            write_csv(frame, download_name),
        )

    def filter_choices(frame: pd.DataFrame, flt: ColumnFilter, chosen=()):
        values = set(chosen or [])
        if not frame.empty and flt.column in frame.columns:
            values |= set(frame[flt.column].astype(str).unique())
        return sorted(values)

    # Reloads also refresh the filter choices: a board that starts empty, or a
    # value first seen while the app runs, must still be filterable.
    def reload(columns, search, *filter_values):
        frame = current_frame()
        return view(columns, search, *filter_values) + tuple(
            gr.update(choices=filter_choices(frame, flt, chosen))
            for flt, chosen in zip(filter_columns, filter_values)
        )

    search_box = (
        gr.Textbox(value="", label="Search", placeholder="User or date")
        if search_columns
        else None
    )
    # Columns that can't be hidden aren't offered: they are always shown.
    column_picker = gr.Dropdown(
        choices=[c for c in selectable if c not in select_columns.cant_deselect],
        value=[
            c
            for c in select_columns.default_selection
            if c not in select_columns.cant_deselect
        ],
        multiselect=True,
        label=select_columns.label,
        info=select_columns.info,
    )
    filter_boxes = [
        gr.CheckboxGroup(
            choices=filter_choices(value, flt, flt.default),
            value=flt.default,
            label=flt.label,
        )
        for flt in filter_columns
    ]

    default_keep = [
        c
        for c in all_columns
        if c in select_columns.default_selection or c in select_columns.cant_deselect
    ]
    default_filters = [flt.default for flt in filter_columns]
    default_frame = cast(
        pd.DataFrame, apply_filters(value, default_filters)[default_keep]
    )
    table = gr.Dataframe(
        value=render(default_frame),
        datatype=[type_of[c] for c in default_keep],
        interactive=interactive,
        wrap=True,
        show_row_numbers=True,
        label=label,
        show_label=False,
        elem_id="leaderboard-table",
    )
    # Its file always matches the table: every view change rewrites it.
    download = gr.DownloadButton(
        "Download CSV",
        value=write_csv(default_frame, download_name),
        size="sm",
        variant="secondary",
    )

    controls = [column_picker] + ([search_box] if search_box else []) + filter_boxes
    inputs = [column_picker, search_box or gr.State("")] + filter_boxes
    gr.on(
        [control.change for control in controls],
        named_filters(view, filter_columns),
        inputs=inputs,
        outputs=[table, download],
        api_name=api_name,
    )
    for event in reload_on or []:
        event(
            reload,
            inputs=inputs,
            outputs=[table, download] + filter_boxes,
            api_visibility="private",
        )

    return table

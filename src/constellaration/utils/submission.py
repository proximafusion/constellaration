"""Write single-design submissions for the v2 leaderboard."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from constellaration.problems import Design


def save_design(design: "Design", path: str | Path) -> None:
    """Write a bare Design JSON object, without optimizer metadata."""
    Path(path).write_text(design.model_dump_json(indent=2) + "\n", encoding="utf-8")

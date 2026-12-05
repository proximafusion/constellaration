"""Write the leaderboard Space's requirements.txt from pyproject.toml.

Usage: python .github/scripts/write_space_requirements.py [repo-root]

The Space installs only requirements.txt and imports constellaration from src/,
so this lists the package's dependencies plus the `leaderboard` extra, verbatim
(environment markers included), and not the package itself.
"""

import sys
import tomllib
from pathlib import Path


def requirements(pyproject_text: str) -> list[str]:
    """The dependencies and `leaderboard` extra declared in `pyproject_text`."""
    project = tomllib.loads(pyproject_text)["project"]
    return project["dependencies"] + project["optional-dependencies"]["leaderboard"]


def main(repo_root: Path) -> None:
    """Write `repo_root/requirements.txt` from `repo_root/pyproject.toml`."""
    text = (repo_root / "pyproject.toml").read_text()
    (repo_root / "requirements.txt").write_text("\n".join(requirements(text)) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())

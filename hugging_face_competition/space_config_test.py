"""The Space READMEs and the sync workflow that deploys them."""

from pathlib import Path

import yaml

HERE = Path(__file__).parent
REPO = HERE.parent
WORKFLOW = REPO / ".github/workflows/sync-leaderboard-to-hf-spaces.yml"


def front_matter(name: str) -> dict:
    text = (HERE / name).read_text()
    _, block, _ = text.split("---\n", 2)
    return yaml.safe_load(block)


def test_leaderboard_space_requests_no_extra_scopes():
    fm = front_matter("space.leaderboard.md")
    assert "hf_oauth_scopes" not in fm
    assert fm["hf_oauth"] is True


def test_evaluator_space_has_no_oauth_and_same_app_file():
    fm = front_matter("space.evaluator.md")
    assert "hf_oauth" not in fm
    assert fm["app_file"] == "hugging_face_competition/app.py"


def test_workflow_syncs_both_spaces_with_version_file():
    text = WORKFLOW.read_text()
    workflow = yaml.safe_load(text)
    assert workflow["jobs"]
    assert "proxima-fusion/constellaration-bench-v2-evaluator" in text
    assert "src/constellaration/__about__.py" in text
    assert "fetch-depth: 0" in text
    assert "cp hugging_face_competition/space.evaluator.md README.md" in text

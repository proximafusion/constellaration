from pathlib import Path

import pytest
from about import PROBLEM_TYPES
from huggingface_hub import DatasetCard

HERE = Path(__file__).parent


@pytest.mark.parametrize("card", ["dataset.results.md", "dataset.requests.md"])
def test_card_declares_one_viewer_config_per_problem(card):
    """The "full results" links open `viewer/<problem>/train`."""
    configs = DatasetCard.load(HERE / card).data.to_dict()["configs"]
    assert configs == [
        {"config_name": p, "data_files": f"{p}.parquet"} for p in PROBLEM_TYPES
    ]

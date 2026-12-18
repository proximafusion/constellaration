import json
import os

from huggingface_hub import HfApi

PROBLEM_TYPES = [
    "geometrical",
    "simple_to_build",
    "mhd_stable",
    "max_beta",
    "simple_to_build_finite_beta",
]
FINITE_BETA_PROBLEMS = frozenset({"max_beta", "simple_to_build_finite_beta"})
MULTI_DESIGN_PROBLEMS = frozenset({"mhd_stable"})
MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS = 20
MAX_EVAL_PER_PROBLEM = 5
TOKEN = os.environ.get("HF_TOKEN")
CACHE_PATH = os.getenv("HF_HOME", ".")
API = HfApi(token=TOKEN)
organization = "proxima-fusion"
requests_repo = f"{organization}/constellaration-bench-v2-requests"
results_repo = f"{organization}/constellaration-bench-v2-results"


def too_many_designs(problem_type: str, design_json: str) -> bool:
    """Whether a multi-design submission lists more than `MAX_DESIGNS` Designs.

    Unparseable JSON is not too many: evaluation reports that error itself.
    """
    if problem_type not in MULTI_DESIGN_PROBLEMS:
        return False
    try:
        value = json.loads(design_json)
    except (TypeError, ValueError):
        return False
    return isinstance(value, list) and len(value) > MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS

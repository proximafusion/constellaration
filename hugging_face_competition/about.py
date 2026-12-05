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
MAX_EVAL_PER_PROBLEM = 5
TOKEN = os.environ.get("HF_TOKEN")
CACHE_PATH = os.getenv("HF_HOME", ".")
API = HfApi(token=TOKEN)
organization = "proxima-fusion"
requests_repo = f"{organization}/constellaration-bench-v2-requests"
results_repo = f"{organization}/constellaration-bench-v2-results"

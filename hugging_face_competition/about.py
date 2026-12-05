import os

from huggingface_hub import HfApi

PROBLEM_TYPES = ["geometrical", "simple_to_build", "mhd_stable"]
TOKEN = os.environ.get("HF_TOKEN")
CACHE_PATH = os.getenv("HF_HOME", ".")
API = HfApi(token=TOKEN)
organization = "proxima-fusion"
requests_repo = f"{organization}/constellaration-bench-v2-requests"
results_repo = f"{organization}/constellaration-bench-v2-results"

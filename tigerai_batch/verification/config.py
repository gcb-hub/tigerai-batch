"""Settings for the verification workflow. Keys come from the process environment (the site loads `env`)."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("VERIFY_DATA_DIR", BASE / "verification-data"))
HTTP_CACHE = Path(os.environ.get("VERIFY_HTTP_CACHE", DATA_DIR / "http_cache.sqlite"))
HTTP_CACHE_MAX_AGE_DAYS = int(os.environ.get("VERIFY_HTTP_CACHE_MAX_AGE_DAYS", "30"))

# Same models and settings as the benchmark run (revision/item-03: 09_l1_extract, 12_l1_judge, 10_l3_llm).
AGENT_MODEL = "gpt-5-mini-2025-08-07"
CONDITION_AGENT_EFFORT = "low"
JUDGE_AGENT_EFFORT = "medium"
CLAIM_AGENT_EFFORT = "medium"
# The judge agent is asked JUDGE_VOTES times; the score changes only if JUDGE_MAJORITY say different_condition.
JUDGE_VOTES = 3
JUDGE_MAJORITY = 2

# item-03 mapped MeSH supplementary concepts through the wrong column of mesh_scr_to_best.tsv.gz.
# True reproduces the benchmark behaviour exactly; see refdata.Reference.scr2best.
SCR_COMPAT = os.environ.get("VERIFY_SCR_COMPAT", "1") == "1"

SIM_CUTOFF = 0.8
# 1.0 = item-03 L5 v1 + 14_clean with the 2026-11-29 rules (generic-only supported/partial -> cannot_assess)
# 1.1 = 2026-12-04: judge agent asked 3 times, the score changes only on a 2-of-3 majority for different_condition
WORKFLOW_VERSION = "1.1"


def key(name):
    return os.environ.get(name, "").strip()

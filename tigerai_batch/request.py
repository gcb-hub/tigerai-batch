"""The ICES request (identical to the manuscript's primary GPT-5 run) and parsing of its answer."""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MANUSCRIPT_MODEL = "gpt-5-2025-08-07"   # what "gpt-5" resolved to for every manuscript response
VERDICTS = ["Very Strong", "Strong", "Moderate", "Weak", "Insufficient"]
BANDS = [(5.0, "Very Strong"), (4.0, "Strong"), (3.0, "Moderate"), (2.0, "Weak"), (0.0, "Insufficient")]

# Measured on the manuscript prompt with reasoning effort "high" (52-query Batch pilot):
AVG_INPUT_TOKENS = 3343
AVG_OUTPUT_TOKENS = 12785


@lru_cache(maxsize=1)
def _template():
    return json.loads((DATA / "ices_template.json").read_text())


def _fill(obj, t_sent, i_sent, target, indication):
    if isinstance(obj, str):
        return obj.replace(t_sent, target).replace(i_sent, indication)
    if isinstance(obj, list):
        return [_fill(x, t_sent, i_sent, target, indication) for x in obj]
    if isinstance(obj, dict):
        return {k: _fill(v, t_sent, i_sent, target, indication) for k, v in obj.items()}
    return obj


def build_request(target: str, indication: str, model: str = MANUSCRIPT_MODEL,
                  effort: str = "high", store: bool = True) -> dict:
    """Responses API body. With the defaults it equals the manuscript request (model alias pinned)."""
    t = _template()
    body = _fill(copy.deepcopy(t["body"]), t["target_sentinel"], t["indication_sentinel"], target, indication)
    body["model"] = model
    body["reasoning"]["effort"] = effort
    body["store"] = store
    return body


def output_text(body: dict) -> str:
    return "".join(c.get("text", "") for o in body.get("output", []) if o.get("type") == "message"
                   for c in o.get("content", []) if c.get("type") == "output_text")


def parse_answer(body: dict):
    """Parsed ICES JSON from a Responses API body, or None if the response is unusable."""
    if body.get("status") != "completed":
        return None
    try:
        j = json.loads(output_text(body))
    except Exception:  # noqa: BLE001
        return None
    if j.get("verdict") not in VERDICTS or not isinstance(j.get("scores"), dict):
        return None
    return j


def band(ices: float) -> str:
    for lo, v in BANDS:
        if ices >= lo:
            return v
    return "Insufficient"

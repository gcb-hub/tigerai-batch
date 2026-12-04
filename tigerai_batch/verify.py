"""Free checks on collected results (no model calls).

check_internal()   offline: verdict matches the ICES band, scores within 0-6, the answer names the queried
                   target, every evidence item carries a citation, evidence register non-empty
check_citations()  network, free: does each cited PMID exist (NCBI E-utilities esummary) and each DOI
                   resolve (doi.org handle API). A missing ID flags the citation; it does not mean the
                   claim is false (the manuscript's verification layer found most errors are mistyped IDs).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request

from .request import band, parse_answer

PMID_RE = re.compile(r"(?:PMID[:\s]*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{5,9})", re.I)
DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>\]\),;]+)", re.I)
SECTIONS = ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"]


def citations(ans: dict) -> list[str]:
    out = [it.get("citation", "") for s in SECTIONS for it in (ans.get("evidence", {}).get(s) or [])]
    out += [e.get("id_or_url", "") for e in ans.get("evidence_register") or []]
    return [c for c in out if c]


def check_internal(record: dict) -> list[str]:
    meta, body = record["metadata"], record["response"]
    ans = parse_answer(body)
    if ans is None:
        return ["unparseable"]
    flags = []
    sc = ans["scores"]
    for k in SECTIONS + ["ICES"]:
        v = sc.get(k)
        if not isinstance(v, (int, float)) or not 0 <= v <= 6:
            flags.append(f"score_out_of_range:{k}")
    if isinstance(sc.get("ICES"), (int, float)) and band(sc["ICES"]) != ans["verdict"]:
        flags.append("verdict_ices_mismatch")
    if ans.get("target", "").strip().upper() != meta["target_symbol"].upper():
        flags.append("target_echo_mismatch")
    for s in SECTIONS:
        if any(not (it.get("citation") or "").strip() for it in ans.get("evidence", {}).get(s) or []):
            flags.append(f"uncited_item:{s}")
    if not ans.get("evidence_register"):
        flags.append("empty_register")
    return flags


def _get_json(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tigerai-batch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def pmids_exist(pmids: set[str]) -> dict[str, bool]:
    key = os.environ.get("NCBI_API_KEY")
    out, ids = {}, sorted(pmids)
    for i in range(0, len(ids), 200):
        q = {"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "json", "tool": "tigerai_batch"}
        if key:
            q["api_key"] = key
        res = _get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode(q))
        r = res.get("result", {})
        for p in ids[i:i + 200]:
            out[p] = p in r and "error" not in r[p]
        time.sleep(0.12 if key else 0.4)
    return out


def doi_exists(doi: str) -> bool:
    try:
        res = _get_json("https://doi.org/api/handles/" + urllib.parse.quote(doi, safe="/"))
        return res.get("responseCode") == 1
    except Exception:  # noqa: BLE001  (404 -> handle not found)
        return False


def check_citations(records: list[dict]) -> dict[str, dict]:
    """pair_id -> {'pmid_total','pmid_missing','doi_total','doi_missing'}"""
    per, all_p, all_d = {}, set(), set()
    for rec in records:
        ans = parse_answer(rec["response"]) or {}
        cs = " ".join(citations(ans))
        p = set(PMID_RE.findall(cs))
        d = {x.rstrip(".").lower() for x in DOI_RE.findall(cs)}
        per[rec["metadata"]["pair_id"]] = (p, d)
        all_p |= p
        all_d |= d
    pm = pmids_exist(all_p) if all_p else {}
    dm = {d: doi_exists(d) for d in sorted(all_d)}
    return {k: {"pmid_total": len(p), "pmid_missing": sum(not pm[x] for x in p),
                "doi_total": len(d), "doi_missing": sum(not dm[x] for x in d)} for k, (p, d) in per.items()}

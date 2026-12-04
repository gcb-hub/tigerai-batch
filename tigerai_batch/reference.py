"""Reference data shipped with the CLI: allowed targets and indications, and the released TigerAI pairs."""
from __future__ import annotations

import csv
import gzip
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
_MESH = re.compile(r"^(MESH:)?([CD]\d{6,9})$", re.I)
_OT = re.compile(r"^[A-Za-z]+[_:][A-Za-z0-9]+$")


def safe(s: str) -> str:
    """File-name-safe token; same rule as the manuscript script (query_pooled.py)."""
    return "".join(c for c in s if c.isalnum() or c in ("-", "_"))


def pair_id(gene: str, key: str) -> str:
    return f"{safe(gene)}-{safe(key)}"


def _read(name):
    with gzip.open(DATA / name, "rt", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@lru_cache(maxsize=1)
def targets() -> dict:
    """symbol (upper) -> row"""
    return {r["symbol"].upper(): r for r in _read("targets.tsv.gz")}


@lru_cache(maxsize=1)
def indications() -> dict:
    """key (upper) -> row"""
    return {r["key"].upper(): r for r in _read("indications.tsv.gz")}


@lru_cache(maxsize=1)
def _indication_index():
    by_name, by_ot = {}, {}
    for k, r in indications().items():
        for n in [r["name"]] + [a for a in r["aliases"].split("|") if a]:
            by_name.setdefault(n.strip().lower(), set()).add(k)
        for o in r["ot_ids"].split(","):
            by_ot.setdefault(o.upper().replace(":", "_"), set()).add(k)
    return by_name, by_ot


@lru_cache(maxsize=1)
def precomputed() -> dict:
    """pair_id -> release ('benchmark_13k' | 'post_cutoff')"""
    return {pair_id(r["gene"], r["key"]): r["release"] for r in _read("precomputed.tsv.gz")}


@lru_cache(maxsize=1)
def _precomputed_names() -> dict:
    return {r["key"].upper(): r["name"] for r in _read("precomputed.tsv.gz")}


class ResolveError(ValueError):
    pass


def resolve_gene(text: str) -> str:
    t = targets().get(text.strip().upper())
    if not t:
        raise ResolveError(f"unknown target '{text}': use an Open Targets / HGNC approved symbol")
    return t["symbol"]


def resolve_indication(text: str) -> tuple[str, str]:
    """Return (key, name). Accepts a MeSH ID, an Open Targets ID (EFO_/MONDO_/...), or an exact name."""
    q = text.strip()
    m = _MESH.match(q)
    if m:
        k = m.group(2).upper()
        r = indications().get(k)
        if r:
            return r["key"], r["name"]
        if k in _precomputed_names():           # manuscript MeSH term not cross-referenced by Open Targets
            return k, _precomputed_names()[k]
        raise ResolveError(f"MeSH ID {k} is not in the reference data")
    by_name, by_ot = _indication_index()
    if _OT.match(q):
        ks = by_ot.get(q.upper().replace(":", "_"))
        if ks:
            k = sorted(ks)[0]
            return indications()[k]["key"], indications()[k]["name"]
    ks = by_name.get(q.lower())
    if ks and len(ks) == 1:
        k = next(iter(ks))
        return indications()[k]["key"], indications()[k]["name"]
    if ks:
        opts = ", ".join(f"{indications()[k]['key']} ({indications()[k]['name']})" for k in sorted(ks))
        raise ResolveError(f"'{text}' matches several indications: {opts}; pass the ID instead")
    hits = sorted({k for n, s in by_name.items() if q.lower() in n for k in s})[:10]
    hint = "; candidates: " + ", ".join(f"{indications()[k]['key']} ({indications()[k]['name']})" for k in hits) if hits else ""
    raise ResolveError(f"unknown indication '{text}'{hint}")


def gene_universe(scope: str) -> list[str]:
    rows = targets().values()
    if scope == "protein_coding":
        rows = [r for r in rows if r["biotype"] == "protein_coding"]
    elif scope != "all":
        raise ValueError(scope)
    return sorted(r["symbol"] for r in rows)


def indication_universe(scope: str) -> list[tuple[str, str]]:
    rows = indications().values()
    if scope == "mesh_disease":
        rows = [r for r in rows if r["mesh"] and r["is_disease"] == "1"]
    elif scope == "disease":
        rows = [r for r in rows if r["is_disease"] == "1"]
    elif scope != "all":
        raise ValueError(scope)
    return sorted((r["key"], r["name"]) for r in rows)

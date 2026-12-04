"""tigerai-batch: run TigerAI ICES assessments at scale with your own OpenAI API key.

  python -m tigerai_batch plan     --disease "IgA glomerulonephritis" --out runs/igan
  python -m tigerai_batch estimate --out runs/igan
  python -m tigerai_batch run      --out runs/igan --max-usd 1500         # asks before submitting
  python -m tigerai_batch status   --out runs/igan
  python -m tigerai_batch export   --out runs/igan                        # -> results.tsv
  python -m tigerai_batch verify   --out runs/igan [--citations]          # -> verification.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

from . import reference as ref
from .request import AVG_INPUT_TOKENS, AVG_OUTPUT_TOKENS, MANUSCRIPT_MODEL, build_request, parse_answer
from .runner import Pricing, Runner, log, read_plan
from .verify import check_citations, check_internal, citations

PLAN_COLS = ["pair_id", "gene", "indication_name", "indication_key", "status"]


# ------------------------------------------------------------------------------------------- plan
def _read_list(path):
    with open(path) as f:
        return [ln.strip().split("\t")[0] for ln in f if ln.strip() and not ln.startswith("#")]


def build_plan(a):
    pairs = []                                   # (gene, key, name)
    if a.disease:
        key, name = ref.resolve_indication(a.disease)
        genes = [ref.resolve_gene(g) for g in _read_list(a.genes_file)] if a.genes_file else ref.gene_universe(a.targets)
        pairs = [(g, key, name) for g in genes]
        log(f"indication {key} ({name}) x {len(genes):,} targets")
    elif a.gene:
        gene = ref.resolve_gene(a.gene)
        inds = ([ref.resolve_indication(x) for x in _read_list(a.indications_file)] if a.indications_file
                else ref.indication_universe(a.indications))
        pairs = [(gene, k, n) for k, n in inds]
        log(f"target {gene} x {len(inds):,} indications")
    else:
        with open(a.pairs, newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        if not rows or not {"gene", "indication"} <= set(rows[0]):
            sys.exit("--pairs needs a TSV with columns: gene, indication (name, MeSH ID or Open Targets ID)")
        errors = []
        for i, r in enumerate(rows, 2):
            try:
                k, n = ref.resolve_indication(r["indication"])
                pairs.append((ref.resolve_gene(r["gene"]), k, n))
            except ref.ResolveError as e:
                errors.append(f"line {i}: {e}")
        if errors:
            sys.exit("could not resolve:\n  " + "\n  ".join(errors[:50]))
    pre = ref.precomputed()
    seen, plan = set(), []
    for g, k, n in pairs:
        p = ref.pair_id(g, k)
        if p in seen:
            continue
        seen.add(p)
        plan.append({"pair_id": p, "gene": g, "indication_name": n, "indication_key": k,
                     "status": f"precomputed:{pre[p]}" if p in pre else "new"})
    return plan


def cmd_plan(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "state.json").exists():
        sys.exit(f"{out} already has a run (state.json); use a new --out directory")
    plan = build_plan(a)
    with open(out / "plan.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PLAN_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(plan)
    n_pre = sum(r["status"] != "new" for r in plan)
    log(f"wrote {out / 'plan.tsv'}: {len(plan):,} pairs ({len(plan) - n_pre:,} new, {n_pre:,} already in the "
        f"TigerAI release; those are skipped unless --include-precomputed is given to run)")


# ------------------------------------------------------------------------------------------- shared
def _pricing(a):
    return Pricing(a.usd_per_m_input, a.usd_per_m_output, a.batch_discount)


def _todo(a, rows):
    return [r for r in rows if r["status"] == "new" or getattr(a, "include_precomputed", False)]


def _client(a):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai")
    key = os.environ.get(a.api_key_env)
    if not key:
        sys.exit(f"set your OpenAI API key in ${a.api_key_env}")
    return OpenAI(api_key=key, max_retries=6, timeout=600)


def _estimate_lines(n, pricing, effort):
    tin, tout = n * AVG_INPUT_TOKENS, n * AVG_OUTPUT_TOKENS
    note = "" if effort == "high" else " (averages measured at effort=high; lower effort usually costs less)"
    return [f"{n:,} queries x ~{AVG_INPUT_TOKENS:,} input + ~{AVG_OUTPUT_TOKENS:,} output tokens{note}",
            f"= ~{tin / 1e6:,.1f}M input + ~{tout / 1e6:,.1f}M output tokens",
            f"at ${pricing.i}/M input, ${pricing.o}/M output, Batch factor {pricing.f}: "
            f"~${pricing.per_query():.4f}/query, ~${n * pricing.per_query():,.2f} total"]


def cmd_estimate(a):
    rows = _todo(a, read_plan(Path(a.out) / "plan.tsv"))
    for ln in _estimate_lines(len(rows), _pricing(a), a.effort):
        log(ln)
    if a.count_tokens and rows:
        client = _client(a)               # the token-count endpoint is free
        sample = random.Random(0).sample(rows, min(a.count_tokens, len(rows)))
        counts = []
        for r in sample:
            b = build_request(r["gene"], r["indication_name"], a.model, a.effort)
            res = client.responses.input_tokens.count(model=b["model"], input=b["input"], text=b["text"],
                                                      reasoning=b["reasoning"], tools=b["tools"])
            counts.append(res.input_tokens)
        log(f"exact input tokens on {len(counts)} sampled requests: mean {sum(counts) / len(counts):,.0f} "
            f"(min {min(counts):,}, max {max(counts):,}); output tokens cannot be counted in advance")


# ------------------------------------------------------------------------------------------- run
def _settings_guard(out, a):
    st = out / "state.json"
    want = {"model": a.model, "effort": a.effort, "store": not a.no_store}
    if st.exists():
        have = json.loads(st.read_text()).get("settings")
        if have and have != want:
            sys.exit(f"this run was started with {have}; refusing to mix settings ({want}). Use a new --out.")
    return want


def cmd_run(a):
    out = Path(a.out)
    rows = _todo(a, read_plan(out / "plan.tsv"))
    settings = _settings_guard(out, a)
    pricing = _pricing(a)
    if a.model != MANUSCRIPT_MODEL or a.effort != "high":
        log(f"NOTE: model={a.model}, effort={a.effort} differs from the manuscript setting "
            f"({MANUSCRIPT_MODEL}, high); scores are not benchmarked for this setting")
    if not 1 <= a.chunk <= 10000:
        sys.exit("--chunk must be 1..10000 (Batch files are limited to 200 MB, ~12,600 ICES requests)")
    client = None if a.dry_run else _client(a)
    r = Runner(rows, out, client, pricing, a.model, a.effort, store=not a.no_store, chunk=a.chunk,
               max_rounds=a.max_rounds, max_usd=a.max_usd, poll=a.poll)
    if a.dry_run:
        todo, paths = r.dry_run()
        log(f"dry run: {len(todo):,} requests written to {len(paths)} file(s) in {r.files}; nothing sent")
        for ln in _estimate_lines(len(todo), pricing, a.effort):
            log(ln)
        return
    r.state.setdefault("settings", settings)
    r.save()
    todo = r.pending()
    if todo and not r.state["batches"]:
        for ln in _estimate_lines(len(todo), pricing, a.effort):
            log(ln)
        log(f"spend guard: --max-usd {a.max_usd:,.2f}")
        if not a.yes and input("Submit to the OpenAI Batch API with your key? Type 'yes': ").strip() != "yes":
            sys.exit("not submitted")
    ok = r.run()
    if ok:
        log(f"next: python -m tigerai_batch export --out {out}")


def cmd_status(a):
    out = Path(a.out)
    rows = read_plan(out / "plan.tsv")
    r = Runner(rows, out, _client(a), _pricing(a), a.model, a.effort)
    r.poll()
    log(r.status_line())


# ------------------------------------------------------------------------------------------- outputs
def _records(out):
    for p in sorted((Path(out) / "raw").glob("*.json")):
        yield json.loads(p.read_text())


def cmd_export(a):
    out = Path(a.out)
    cols = ["pair_id", "gene", "indication_name", "indication_key", "verdict", "ICES", "HGC", "BIO_COH",
            "FUNC_ANIMAL", "CONSISTENCY", "supported", "n_citations", "model", "input_tokens", "output_tokens",
            "integration_summary"]
    n = 0
    with open(out / "results.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for rec in _records(out):
            m, body = rec["metadata"], rec["response"]
            ans = parse_answer(body)
            if ans is None:
                continue
            s, u = ans["scores"], body.get("usage") or {}
            w.writerow({"pair_id": m["pair_id"], "gene": m["target_symbol"], "indication_name": m["indication_name"],
                        "indication_key": m["mesh"], "verdict": ans["verdict"], **{k: s.get(k) for k in
                        ["ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"]},
                        "supported": int(isinstance(s.get("ICES"), (int, float)) and s["ICES"] >= 4.0),
                        "n_citations": len(citations(ans)), "model": body.get("model"),
                        "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                        "integration_summary": " ".join(ans.get("evidence", {}).get("ICES", {})
                                                        .get("integration_summary", "").split())})
            n += 1
    log(f"wrote {out / 'results.tsv'}: {n:,} pairs (supported = ICES >= 4.0, i.e. Strong or Very Strong)")


def cmd_verify(a):
    out = Path(a.out)
    recs = list(_records(out))
    cit = check_citations(recs) if a.citations else {}
    cols = ["pair_id", "flags"] + (["pmid_total", "pmid_missing", "doi_total", "doi_missing"] if a.citations else [])
    n_flag = 0
    with open(out / "verification.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for rec in recs:
            p = rec["metadata"]["pair_id"]
            fl = check_internal(rec)
            n_flag += bool(fl)
            w.writerow({"pair_id": p, "flags": ";".join(fl), **cit.get(p, {})})
    log(f"wrote {out / 'verification.tsv'}: {len(recs):,} pairs, {n_flag:,} with internal-consistency flags")


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tigerai_batch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model=True):
        p.add_argument("--out", required=True, help="run directory (holds plan.tsv, state, raw/ results)")
        p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding your key")
        if model:
            p.add_argument("--model", default=MANUSCRIPT_MODEL)
            p.add_argument("--effort", default="high", choices=["minimal", "low", "medium", "high"])
        g = p.add_argument_group("pricing (USD per 1M tokens; check your provider's current prices)")
        g.add_argument("--usd-per-m-input", type=float, default=1.25)
        g.add_argument("--usd-per-m-output", type=float, default=10.0)
        g.add_argument("--batch-discount", type=float, default=0.5, help="Batch API price factor")

    p = sub.add_parser("plan", help="expand a disease, a gene or a pair list into plan.tsv")
    p.add_argument("--out", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--disease", help="one indication (name, MeSH ID or Open Targets ID) x many targets")
    src.add_argument("--gene", help="one target (approved symbol) x many indications")
    src.add_argument("--pairs", help="TSV with columns gene, indication")
    p.add_argument("--targets", default="protein_coding", choices=["protein_coding", "all"])
    p.add_argument("--genes-file", help="restrict --disease to these symbols (one per line)")
    p.add_argument("--indications", default="mesh_disease", choices=["mesh_disease", "disease", "all"],
                   help="mesh_disease: disease terms mapped to MeSH (default); disease: all disease terms; "
                        "all: also measurements and phenotypes")
    p.add_argument("--indications-file", help="restrict --gene to these indications (one per line)")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("estimate", help="token and cost estimate for plan.tsv")
    common(p)
    p.add_argument("--include-precomputed", action="store_true")
    p.add_argument("--count-tokens", type=int, default=0, metavar="N",
                   help="count exact input tokens for N sampled requests (free endpoint; needs a key)")
    p.set_defaults(fn=cmd_estimate)

    p = sub.add_parser("run", help="submit plan.tsv to the Batch API and collect results (resumable)")
    common(p)
    p.add_argument("--max-usd", type=float, required=True, help="spend guard")
    p.add_argument("--include-precomputed", action="store_true", help="re-query pairs already in the release")
    p.add_argument("--dry-run", action="store_true", help="write the request files only; send nothing")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--no-store", action="store_true", help="ask OpenAI not to store responses")
    p.add_argument("--chunk", type=int, default=2000, help="requests per batch file")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--poll", type=int, default=120, help="seconds between status checks")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="check batches once and collect finished ones")
    common(p)
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("export", help="results.tsv from collected results")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("verify", help="free checks: internal consistency; --citations checks PMIDs/DOIs exist")
    p.add_argument("--out", required=True)
    p.add_argument("--citations", action="store_true")
    p.set_defaults(fn=cmd_verify)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except ref.ResolveError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

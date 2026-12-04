"""tigerai-batch: TigerAI ICES assessments for your own target-indication pairs, with your own OpenAI API key.

  tigerai-batch estimate pairs.tsv                                # cost estimate; sends nothing
  tigerai-batch run pairs.tsv --out runs/mine --max-usd 20        # asks, submits, waits, writes results.tsv
  tigerai-batch run --out runs/mine --max-usd 20                  # resume a stopped run
  tigerai-batch status --out runs/mine                            # check once, collect finished batches
  tigerai-batch verify --out runs/mine --max-usd 5                # verification workflow on the results

pairs.tsv (or .csv) needs two columns, `target` and `indication`, e.g. TNFSF13 <tab> IgA nephropathy.
An optional `mesh` column (MeSH descriptor ID, e.g. D005922) is used by `verify` for the condition check.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from .request import AVG_INPUT_TOKENS, AVG_OUTPUT_TOKENS, build_request, parse_answer  # noqa: F401
from .runner import Pricing, Runner, log

PAIR_COLS = ["pair_id", "target", "indication"]           # + "mesh" when the pairs file has one


# ------------------------------------------------------------------------------------------- pairs
def safe(s: str) -> str:
    """File-name-safe token (same rule as the paper's query script)."""
    return "".join(c for c in s if c.isalnum() or c in ("-", "_"))


def read_pairs(path) -> list[dict]:
    path = Path(path)
    delim = "," if path.suffix.lower() == ".csv" else "\t"
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=delim))
    if not rows:
        sys.exit(f"{path}: no rows")
    cols = {c.strip().lower(): c for c in rows[0] if c}
    tcol = cols.get("target") or cols.get("gene")
    icol = cols.get("indication") or cols.get("disease")
    mcol = cols.get("mesh") or cols.get("mesh_id")
    if not tcol or not icol:
        sys.exit(f"{path}: needs a header with columns `target` and `indication` (found: {', '.join(rows[0])})")
    pairs, seen, skipped = [], set(), 0
    for r in rows:
        t, i = (r.get(tcol) or "").strip(), (r.get(icol) or "").strip()
        if not t or not i:
            skipped += 1
            continue
        pid = f"{safe(t)}-{safe(i)}"
        if pid in seen:
            skipped += 1
            continue
        seen.add(pid)
        pairs.append({"pair_id": pid, "target": t, "indication": i,
                      **({"mesh": (r.get(mcol) or "").strip()} if mcol else {})})
    if skipped:
        log(f"{skipped} empty or duplicate row(s) skipped")
    return pairs


def _write_pairs(path, pairs):
    cols = PAIR_COLS + (["mesh"] if any("mesh" in p for p in pairs) else [])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)


def _run_pairs(a) -> list[dict]:
    """Pairs of the run in --out: from the run directory, or (first call) from the given file."""
    out = Path(a.out)
    saved = out / "pairs.tsv"
    if saved.exists():
        pairs = read_pairs(saved)
        if a.pairs and [p["pair_id"] for p in read_pairs(a.pairs)] != [p["pair_id"] for p in pairs]:
            sys.exit(f"{out} already holds a run with a different pair list; use a new --out directory")
        return pairs
    if not a.pairs:
        sys.exit(f"no run in {out}; give the pairs file: tigerai-batch run pairs.tsv --out {out} --max-usd ...")
    pairs = read_pairs(a.pairs)
    out.mkdir(parents=True, exist_ok=True)
    _write_pairs(saved, pairs)
    return pairs


# ------------------------------------------------------------------------------------------- shared
def _pricing(a):
    return Pricing(a.usd_per_m_input, a.usd_per_m_output, a.batch_discount)


def _client(a):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("set your OpenAI API key in the OPENAI_API_KEY environment variable")
    return OpenAI(api_key=key, max_retries=6, timeout=600)


def _estimate_lines(n, pricing):
    return [f"{n:,} pairs x ~{AVG_INPUT_TOKENS:,} input + ~{AVG_OUTPUT_TOKENS:,} output tokens per query",
            f"at ${pricing.i}/M input, ${pricing.o}/M output, Batch factor {pricing.f}: "
            f"~${pricing.per_query():.3f} per pair, ~${n * pricing.per_query():,.2f} in total "
            f"(output length varies, so the actual cost can differ)"]


def write_results(out):
    out = Path(out)
    cols = ["pair_id", "target", "indication", "verdict", "ICES", "HGC", "BIO_COH", "FUNC_ANIMAL",
            "CONSISTENCY", "supported", "model", "input_tokens", "output_tokens", "integration_summary"]
    n = 0
    with open(out / "results.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for p in sorted((out / "raw").glob("*.json")):
            rec = json.loads(p.read_text())
            m, body = rec["metadata"], rec["response"]
            ans = parse_answer(body)
            if ans is None:
                continue
            s, u = ans["scores"], body.get("usage") or {}
            w.writerow({"pair_id": m["pair_id"], "target": m["target_symbol"], "indication": m["indication_name"],
                        "verdict": ans["verdict"],
                        **{k: s.get(k) for k in ["ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"]},
                        "supported": int(isinstance(s.get("ICES"), (int, float)) and s["ICES"] >= 4.0),
                        "model": body.get("model"), "input_tokens": u.get("input_tokens"),
                        "output_tokens": u.get("output_tokens"),
                        "integration_summary": " ".join(ans.get("evidence", {}).get("ICES", {})
                                                        .get("integration_summary", "").split())})
            n += 1
    log(f"wrote {out / 'results.tsv'}: {n:,} pairs")


# ------------------------------------------------------------------------------------------- commands
def cmd_estimate(a):
    for ln in _estimate_lines(len(read_pairs(a.pairs)), _pricing(a)):
        log(ln)


def cmd_run(a):
    out = Path(a.out)
    pairs = _run_pairs(a)
    pricing = _pricing(a)
    client = None if a.dry_run else _client(a)
    r = Runner(pairs, out, client, pricing, chunk=a.chunk, max_usd=a.max_usd, poll=a.poll)
    if a.dry_run:
        todo, paths = r.dry_run()
        log(f"dry run: {len(todo):,} requests written to {r.files}; nothing sent")
        for ln in _estimate_lines(len(todo), pricing):
            log(ln)
        return
    todo = r.pending()
    if todo and not r.state["batches"]:
        for ln in _estimate_lines(len(todo), pricing):
            log(ln)
        log(f"spend limit: --max-usd {a.max_usd:,.2f}")
        if not a.yes and input("Submit to the OpenAI Batch API with your key? Type 'yes': ").strip() != "yes":
            sys.exit("not submitted")
    r.run()
    write_results(out)


def cmd_status(a):
    out = Path(a.out)
    r = Runner(_run_pairs(a), out, _client(a), Pricing(1.25, 10.0, 0.5))
    r.poll()
    log(r.status_line())
    write_results(out)


def cmd_verify(a):
    from .verify_cmd import STD_USD_PER_PAIR, verify_batch, verify_standard, write_summary
    out = Path(a.out)
    if not (out / "pairs.tsv").exists():
        sys.exit(f"no run in {out}")
    pairs = read_pairs(out / "pairs.tsv")
    if a.mesh:
        mesh = {p["pair_id"]: p.get("mesh", "") for p in read_pairs(a.mesh)}
        for p in pairs:
            if mesh.get(p["pair_id"]):
                p["mesh"] = mesh[p["pair_id"]]
    n_raw = sum((out / "raw" / f"{p['pair_id']}.json").exists() for p in pairs)
    n_done = sum((out / "verify" / f"{p['pair_id']}.json").exists() for p in pairs)
    todo = n_raw - n_done
    per = STD_USD_PER_PAIR * (0.5 if a.api == "batch" else 1.0)
    log(f"{n_raw:,} scored pairs, {n_done:,} already verified, {todo:,} to verify: ~${todo * per:,.2f} "
        f"(GPT-5 mini, {a.api} API; spend limit --max-usd {a.max_usd:,.2f})")
    if todo and not a.yes and input("Run the verification agents with your key? Type 'yes': ").strip() != "yes":
        sys.exit("not run")
    if todo:
        client = _client(a)
        if a.api == "batch":
            verify_batch(pairs, out, client, a.max_usd, poll=a.poll, data_dir=a.data_dir)
        else:
            verify_standard(pairs, out, client, a.max_usd, workers=a.workers, data_dir=a.data_dir)
    write_summary(pairs, out)


def cmd_verify_data(a):
    from .verify_data import ensure
    ensure(a.data_dir, log=log)


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tigerai-batch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pricing(p):
        g = p.add_argument_group("prices (USD per 1M tokens; check OpenAI's current prices)")
        g.add_argument("--usd-per-m-input", type=float, default=1.25)
        g.add_argument("--usd-per-m-output", type=float, default=10.0)
        g.add_argument("--batch-discount", type=float, default=0.5, help="Batch API price factor")

    p = sub.add_parser("estimate", help="cost estimate for a pairs file; sends nothing")
    p.add_argument("pairs", help="TSV or CSV with columns target, indication")
    pricing(p)
    p.set_defaults(fn=cmd_estimate)

    p = sub.add_parser("run", help="submit the pairs to the Batch API, wait, and write results.tsv (resumable)")
    p.add_argument("pairs", nargs="?", help="TSV or CSV with columns target, indication (omit to resume)")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--max-usd", type=float, required=True, help="spend limit; nothing new is submitted beyond it")
    p.add_argument("--dry-run", action="store_true", help="write the request files only; send nothing")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--chunk", type=int, default=2000, help=argparse.SUPPRESS)
    p.add_argument("--poll", type=int, default=120, help=argparse.SUPPRESS)
    pricing(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="check a run once, collect finished batches, update results.tsv")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_status, pairs=None)

    p = sub.add_parser("verify", help="run the verification and adjudication workflow on a run's results")
    p.add_argument("--out", required=True, help="run directory (with raw/ from `run`)")
    p.add_argument("--max-usd", type=float, required=True, help="spend limit for the verification agents")
    p.add_argument("--api", choices=["batch", "standard"], default="batch",
                   help="batch: OpenAI Batch API, half price, resumable (default); standard: immediate")
    p.add_argument("--mesh", help="TSV/CSV with target, indication, mesh: MeSH IDs for the condition check "
                                  "(otherwise the `mesh` column of the pairs file, or the indication name)")
    p.add_argument("--data-dir", help="reference data directory (default ~/.cache/tigerai-batch/...)")
    p.add_argument("--workers", type=int, default=4, help=argparse.SUPPRESS)
    p.add_argument("--poll", type=int, default=60, help=argparse.SUPPRESS)
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.set_defaults(fn=cmd_verify, pairs=None)

    p = sub.add_parser("verify-data", help="download the verification reference data (~70 MB) now")
    p.add_argument("--data-dir")
    p.set_defaults(fn=cmd_verify_data)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

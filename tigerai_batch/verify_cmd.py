"""`tigerai-batch verify`: the agentic verification and adjudication workflow of the TigerAI paper, run on the
assessments of a batch run. The same code as the web service (package `verification/`, copied unchanged):

  (a) database tools look up every citation (PubMed, Crossref, doi.org, OpenAlex, OMIM, OLS, Reactome, HGNC,
      Open Targets), check that the record exists and concerns the target gene, rebuild wrong gene IDs from HGNC
  (b) a condition agent checks which condition was assessed; when it differs from the indication, a judge agent
      compares the official MeSH definitions (different condition or subtype), asked three times (majority)
  (c) a claim agent labels each claim against the records retrieved for its citations
  (d) fixed rules: the score changes only for a different condition (ICES capped at 3.9)

Agents: GPT-5 mini (`gpt-5-mini-2025-08-07`), on your OpenAI key. Two modes:
  --api standard  one assessment after another (a few in parallel); about a minute each
  --api batch     OpenAI Batch API at half price, in two rounds (condition + claim agents, then the judge agent for
                  the few assessments that need it); resumable like `run`
Outputs in <run>/verify/: one JSON record per pair, and <run>/verification.tsv.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from .runner import log

STD_USD_PER_PAIR = 0.009         # measured 2026-12-04: ~3,400 input + ~3,500 output GPT-5 mini tokens per pair
PRICE = {"input": 0.25, "cached": 0.025, "output": 2.00}     # gpt-5-mini, USD per 1M tokens (standard API)


def _cost(u, factor=1.0):
    return ((u.get("input", 0) - u.get("cached", 0)) * PRICE["input"] + u.get("cached", 0) * PRICE["cached"]
            + u.get("output", 0) * PRICE["output"]) / 1e6 * factor


def setup(data_dir=None):
    from . import verify_data
    from .verification import config
    d = verify_data.ensure(data_dir, log=log)
    config.DATA_DIR = d
    config.HTTP_CACHE = verify_data.cache_root() / "lookup_cache.sqlite"
    return config


def _http(config):
    from .verification.http import Http
    return Http(cache_path=config.HTTP_CACHE)


def _load(raw_dir, p):
    return json.loads((raw_dir / f"{p['pair_id']}.json").read_text())


# ------------------------------------------------------------------------------------------- standard API
def verify_standard(pairs, out, client, max_usd, workers=4, data_dir=None):
    config = setup(data_dir)
    from .verification.pipeline import verify
    vdir = out / "verify"
    vdir.mkdir(exist_ok=True)
    todo = [p for p in pairs if (out / "raw" / f"{p['pair_id']}.json").exists()
            and not (vdir / f"{p['pair_id']}.json").exists()]
    spent = sum((json.loads(f.read_text()).get("usage_total") or {}).get("est_cost_usd", 0) or 0
                for f in vdir.glob("*.json"))
    log(f"{len(todo):,} assessments to verify (standard API, ~${STD_USD_PER_PAIR:.3f} each); spent so far ~${spent:.2f}")
    lock = threading.Lock()
    local = threading.local()
    stop = threading.Event()

    def one(p):
        nonlocal spent
        with lock:
            if spent + STD_USD_PER_PAIR * 1.5 > max_usd:
                stop.set()
                return None
        if stop.is_set():
            return None
        if not hasattr(local, "http"):
            local.http = _http(config)
        rec = verify(_load(out / "raw", p), p["target"], p["indication"], p.get("mesh", ""), client=client,
                     http=local.http)
        rec["pair_id"] = p["pair_id"]
        (vdir / f"{p['pair_id']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        with lock:
            spent += (rec.get("usage_total") or {}).get("est_cost_usd", 0) or 0
        return rec

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(one, p) for p in todo]):
            rec = f.result()
            if rec is None:
                continue
            n += 1
            if n % 10 == 0 or n == len(todo):
                log(f"verified {n:,}/{len(todo):,}; est spend ${spent:.2f}")
    if stop.is_set():
        log(f"SPEND GUARD: stopped at ~${spent:.2f} (--max-usd {max_usd:.2f}); rerun with a higher limit to continue")
    return n


# ------------------------------------------------------------------------------------------- Batch API
class AgentBatch:
    """Agent requests through the Batch API, in rounds; all state in <run>/verify/batch_state.json."""
    TERMINAL = {"completed", "expired", "cancelled", "failed"}

    def __init__(self, out, client, max_usd, poll=60, data_dir=None):
        self.config = setup(data_dir)
        self.out, self.client, self.max_usd, self.poll_s = out, client, max_usd, poll
        self.vdir = out / "verify"
        self.adir = self.vdir / "answers"
        self.fdir = self.vdir / "batch_files"
        for d in (self.vdir, self.adir, self.fdir):
            d.mkdir(parents=True, exist_ok=True)
        self.sf = self.vdir / "batch_state.json"
        self.state = json.loads(self.sf.read_text()) if self.sf.exists() else {
            "batches": [], "tokens": {"input": 0, "cached": 0, "output": 0, "reasoning": 0}, "spent_usd": 0.0,
            "attempts": {}}

    def save(self):
        tmp = self.sf.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.sf)

    def answers(self, pid):
        f = self.adir / f"{pid}.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def put_answer(self, pid, agent, ans, usage):
        a = self.answers(pid)
        a[agent] = ans
        a.setdefault("usage", []).append({"agent": agent, **usage})
        (self.adir / f"{pid}.json").write_text(json.dumps(a, ensure_ascii=False))

    def inflight(self):
        return {cid for b in self.state["batches"] if not b.get("collected") for cid in b["ids"]}

    def submit(self, reqs, name):
        """reqs: list of (custom_id, body)."""
        est = sum(STD_USD_PER_PAIR / 2.3 * 0.5 for _ in reqs)
        if self.state["spent_usd"] + est * 1.5 > self.max_usd:
            log(f"SPEND GUARD: spent ~${self.state['spent_usd']:.2f}; {len(reqs)} requests (~${est:.2f}) would exceed "
                f"--max-usd {self.max_usd:.2f}. Not submitting.")
            self.state["guard_tripped"] = True
            self.save()
            return
        for i in range(0, len(reqs), 2000):
            part = reqs[i:i + 2000]
            nm = f"{name}_{i // 2000 + 1:02d}"
            path = self.fdir / f"{nm}.jsonl"
            with open(path, "w") as f:
                for cid, body in part:
                    f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body},
                                       ensure_ascii=False) + "\n")
            with open(path, "rb") as fh:
                fo = self.client.files.create(file=fh, purpose="batch")
            bt = self.client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h",
                                            metadata={"project": "tigerai-batch-verify", "name": nm})
            for cid, _ in part:
                self.state["attempts"][cid] = self.state["attempts"].get(cid, 0) + 1
            self.state["batches"].append({"name": nm, "batch_id": bt.id, "ids": [c for c, _ in part],
                                          "status": bt.status, "collected": False,
                                          "submitted": datetime.now().isoformat()})
            self.save()
            log(f"submitted {nm}: {len(part)} agent requests -> {bt.id}")

    def poll(self):
        for b in self.state["batches"]:
            if b.get("collected"):
                continue
            bt = self.client.batches.retrieve(b["batch_id"])
            b["status"] = bt.status
            if bt.status not in self.TERMINAL:
                continue
            tok = {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
            for fid in (getattr(bt, "output_file_id", None), getattr(bt, "error_file_id", None)):
                if not fid:
                    continue
                for line in self.client.files.content(fid).read().decode().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    pid, agent = rec["custom_id"].rsplit("__", 1)
                    resp = rec.get("response") or {}
                    body = resp.get("body") or {}
                    u = body.get("usage") or {}
                    usage = {"model": body.get("model", ""), "input": u.get("input_tokens", 0),
                             "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                             "output": u.get("output_tokens", 0),
                             "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}
                    for k in tok:
                        tok[k] += usage[k]
                    txt = next((c.get("text") for o in body.get("output", []) or [] for c in (o.get("content") or [])
                                if c.get("type") == "output_text"), None)
                    try:
                        ans = json.loads(txt) if (resp.get("status_code") == 200 and txt) else None
                    except json.JSONDecodeError:
                        ans = None
                    if ans is not None:
                        self.put_answer(pid, agent, ans, usage)
            usd = _cost(tok, 0.5)
            for k in tok:
                self.state["tokens"][k] += tok[k]
            self.state["spent_usd"] = round(self.state["spent_usd"] + usd, 4)
            b.update(collected=True, tokens=tok, est_usd=round(usd, 4))
            log(f"collected {b['name']} ({bt.status}): tokens in={tok['input']:,} out={tok['output']:,} "
                f"est ${usd:.3f}; total est ${self.state['spent_usd']:.3f}")
        self.save()


def _prepare(R, http, rec, p):
    """Front half of pipeline.verify: lookups, then the condition- and claim-agent requests."""
    from .verification import agents, layers
    from .verification.pipeline import normalise_mesh, resolve_all
    j = layers.analysis_json(rec)
    if j is None:
        return None
    asked, _ = normalise_mesh(R, p.get("mesh", ""), p["indication"])
    out, claims, refs = layers.parse_assessment(j, p["target"], p["indication"], asked)
    ot_rows = resolve_all(http, R, out, refs)
    layers.layer2(R, http, out, refs)
    ot = layers.OTIndex(R, ot_rows)
    l3s = layers.layer3_structured(out, refs, ot)
    claim_body, _ = agents.claim_request(R, http, out, claims, refs, l3s, ot)
    return {"out": out, "asked": asked, "condition": agents.condition_request(out) if asked else None,
            "claims": claim_body}


def _judge_body(R, http, prep, cond):
    from .verification import agents, resolve
    rel = agents.condition_relation(R, prep["asked"], cond)
    if rel["relation"] not in ("different", "different_close"):
        return None
    recs = resolve.mesh_records(http, {prep["asked"], rel["mapped_to"]})
    return agents.judge_request(R, prep["out"], prep["asked"], rel["mapped_to"], recs,
                                cond.get("assessed_condition", ""), cond.get("quote", ""))


def verify_batch(pairs, out, client, max_usd, poll=60, data_dir=None, max_rounds=3):
    ab = AgentBatch(out, client, max_usd, poll, data_dir)
    from .verification.pipeline import verify
    from .verification.refdata import ref
    R = ref()
    http = _http(ab.config)
    raw = out / "raw"
    pend = [p for p in pairs if (raw / f"{p['pair_id']}.json").exists()
            and not (ab.vdir / f"{p['pair_id']}.json").exists()]
    log(f"{len(pend):,} assessments to verify (Batch API, ~${STD_USD_PER_PAIR / 2:.4f} each)")
    preps = {}

    def prep(p):
        if p["pair_id"] not in preps:
            preps[p["pair_id"]] = _prepare(R, http, _load(raw, p), p)
        return preps[p["pair_id"]]

    while True:
        ab.poll()
        infl = ab.inflight()
        # round 1: condition + claim agents; round 2: judge agent where the condition differs
        reqs, finals = [], []
        for p in pend:
            pid = p["pair_id"]
            if (ab.vdir / f"{pid}.json").exists():
                continue
            pr = prep(p)
            if pr is None:
                finals.append(p)
                continue
            a = ab.answers(pid)
            need = []
            for agent in ("condition", "claims"):
                if pr[agent] is not None and agent not in a:
                    need.append(agent)
            jb = _judge_body(R, http, pr, a["condition"]) if "condition" in a else None
            if jb is not None:
                need += [f"judge{i + 1}" for i in range(ab.config.JUDGE_VOTES) if f"judge{i + 1}" not in a]
            waiting = False
            for agent in need:
                cid = f"{pid}__{agent}"
                if cid in infl:
                    waiting = True
                elif ab.state["attempts"].get(cid, 0) < max_rounds:
                    waiting = True                       # blocked by the spend guard, or submitted below
                    if not ab.state.get("guard_tripped"):
                        reqs.append((cid, jb if agent.startswith("judge") else pr[agent]))
            if not waiting:
                finals.append(p)
        # finalize everything whose agents are done (or gave up)
        for p in finals:
            pid = p["pair_id"]
            a = ab.answers(pid)
            rec = verify(_load(raw, p), p["target"], p["indication"], p.get("mesh", ""), http=http,
                         agent_results={"condition": a.get("condition"), "claims": a.get("claims"),
                                        "judge": [a[k] for k in sorted(a) if k.startswith("judge")]})
            rec["pair_id"] = pid
            rec["usage"] = a.get("usage", [])
            tot = {k: sum(x.get(k, 0) for x in rec["usage"]) for k in ("input", "cached", "output", "reasoning")}
            rec["usage_total"] = {**tot, "calls": len(rec["usage"]), "est_cost_usd": round(_cost(tot, 0.5), 5),
                                  "api": "batch"}
            if rec.get("status") == "done" and a.get("claims") is None:
                rec["status"] = "partial"
            (ab.vdir / f"{pid}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            preps.pop(pid, None)
        if reqs:
            ab.submit(reqs, f"verify_r{1 + len(ab.state['batches'])}")
        left = [p for p in pend if not (ab.vdir / f"{p['pair_id']}.json").exists()]
        log(f"verified {len(pend) - len(left):,}/{len(pend):,}; est spend ${ab.state['spent_usd']:.3f}; "
            f"agent batches running: {len({b['name'] for b in ab.state['batches'] if not b.get('collected')})}")
        if not left:
            return len(pend)
        if not ab.inflight():
            if ab.state.get("guard_tripped"):
                log("stopped by the spend guard; rerun with a higher --max-usd to continue")
                return len(pend) - len(left)
            continue
        time.sleep(ab.poll_s)


# ------------------------------------------------------------------------------------------- summary
COLS = ["pair_id", "target", "indication", "asked_mesh", "asked_mesh_name", "status", "verdict", "ICES",
        "adjusted_verdict", "adjusted_ICES", "score_changed", "condition_relation", "assessed_condition",
        "condition_mapped_to", "judge_label", "citations", "verified", "repaired", "unverified", "removed",
        "hgc_evidence", "hgc_backed_target_and_indication", "source_contradiction", "claims_supported",
        "claims_not_supported_or_contradicted", "agent_calls", "est_usd"]


def write_summary(pairs, out):
    vdir = out / "verify"
    n = 0
    with open(out / "verification.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for p in pairs:
            fp = vdir / f"{p['pair_id']}.json"
            if not fp.exists():
                continue
            v = json.loads(fp.read_text())
            c = v.get("condition_check") or {}
            ct = v.get("citations") or {}
            cl = v.get("claims") or []
            w.writerow({
                "pair_id": p["pair_id"], "target": p["target"], "indication": p["indication"],
                "asked_mesh": (v.get("asked") or {}).get("mesh", ""), "asked_mesh_name": (v.get("asked") or {}).get("name", ""),
                "status": v.get("status"), "verdict": (v.get("original") or {}).get("verdict", ""),
                "ICES": (v.get("original") or {}).get("ICES", ""),
                "adjusted_verdict": (v.get("adjusted") or {}).get("verdict", ""),
                "adjusted_ICES": (v.get("adjusted") or {}).get("ICES", ""),
                "score_changed": int(bool((v.get("adjusted") or {}).get("changed"))),
                "condition_relation": c.get("relation", "" if c.get("checked") else "not_checked"),
                "assessed_condition": c.get("assessed_condition", ""), "condition_mapped_to": c.get("mapped_name", ""),
                "judge_label": (c.get("judge") or {}).get("label", ""),
                "citations": ct.get("total", ""), "verified": ct.get("keep", ""), "repaired": ct.get("repair", ""),
                "unverified": ct.get("flag", ""), "removed": ct.get("remove", ""),
                "hgc_evidence": v.get("tier_strict", ""), "hgc_backed_target_and_indication": int(bool(v.get("A_strict"))),
                "source_contradiction": int(bool(v.get("F_source_contradiction"))),
                "claims_supported": sum(x.get("support") in ("supported", "partially_supported") for x in cl),
                "claims_not_supported_or_contradicted": sum(x.get("support") in ("not_supported", "contradicted") for x in cl),
                "agent_calls": (v.get("usage_total") or {}).get("calls", ""),
                "est_usd": (v.get("usage_total") or {}).get("est_cost_usd", "")})
            n += 1
    log(f"wrote {out / 'verification.tsv'}: {n:,} pairs (details per pair in {vdir})")

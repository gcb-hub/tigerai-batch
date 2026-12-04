"""OpenAI Batch API runner.

All state lives in <out>/state.json, so `run` can be stopped and restarted at any time:
  * a pair is done when <out>/raw/<PAIR>.json exists (completed, ICES JSON parses with a valid verdict);
    anything else is resubmitted, up to --max-rounds rounds
  * batches rejected at validation for queue limits (token/request_limit_exceeded) are resubmitted
    without counting as a round
  * spend guard: spend is estimated from the token usage the API returns, at the prices given; nothing
    new is submitted if spent + projected would exceed --max-usd
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

from .request import AVG_INPUT_TOKENS, AVG_OUTPUT_TOKENS, build_request, parse_answer

TERMINAL = {"completed", "expired", "cancelled", "failed"}
QUEUE_LIMIT_CODES = {"token_limit_exceeded", "request_limit_exceeded"}
MAX_FILE_BYTES = 190 * 1024 * 1024     # Batch API input-file limit is 200 MB (~15.8 KB per ICES request)
MAX_QUEUE_REJECTIONS = 50


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class Pricing:
    def __init__(self, usd_per_m_input: float, usd_per_m_output: float, batch_discount: float):
        self.i, self.o, self.f = usd_per_m_input, usd_per_m_output, batch_discount

    def cost(self, input_tokens, output_tokens):
        return (input_tokens * self.i + output_tokens * self.o) / 1e6 * self.f

    def per_query(self):
        return self.cost(AVG_INPUT_TOKENS, AVG_OUTPUT_TOKENS)


def read_plan(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f, delimiter="\t")]


class Runner:
    def __init__(self, plan_rows, out, client, pricing: Pricing, model, effort, store=True,
                 chunk=2000, max_rounds=3, max_usd=None, poll=120, project="tigerai-batch"):
        self.rows = {r["pair_id"]: r for r in plan_rows}
        self.out = Path(out)
        self.raw = self.out / "raw"
        self.files = self.out / "batch_files"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.files.mkdir(exist_ok=True)
        self.client, self.pricing = client, pricing
        self.model, self.effort, self.store = model, effort, store
        self.chunk, self.max_rounds, self.max_usd, self.poll_s = chunk, max_rounds, max_usd, poll
        self.project = project
        self.state_f = self.out / "state.json"
        self.state = (json.loads(self.state_f.read_text()) if self.state_f.exists()
                      else {"batches": [], "spent_usd": 0.0, "tokens": {"input": 0, "output": 0}})

    # ---------------------------------------------------------------- state
    def save(self):
        tmp = self.state_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_f)

    def done(self):
        return {p for p in self.rows if (self.raw / f"{p}.json").exists()}

    def inflight(self):
        return {p for b in self.state["batches"] if not b.get("collected") for p in b["pairs"]}

    def attempts(self):
        c = {}
        for b in self.state["batches"]:
            if b.get("counts_as_round", True):
                for p in b["pairs"]:
                    c[p] = c.get(p, 0) + 1
        return c

    def pending(self):
        done, infl, att = self.done(), self.inflight(), self.attempts()
        return [p for p in self.rows if p not in done and p not in infl and att.get(p, 0) < self.max_rounds]

    # ---------------------------------------------------------------- requests
    def write_jsonl(self, pairs, name):
        path = self.files / f"{name}.jsonl"
        with open(path, "w") as f:
            for p in pairs:
                r = self.rows[p]
                body = build_request(r["gene"], r["indication_name"], self.model, self.effort, self.store)
                f.write(json.dumps({"custom_id": p, "method": "POST", "url": "/v1/responses", "body": body},
                                   ensure_ascii=False) + "\n")
        return path

    def dry_run(self):
        todo = self.pending()
        paths = [self.write_jsonl(todo[i:i + self.chunk], f"dryrun_chunk{i // self.chunk + 1:02d}")
                 for i in range(0, len(todo), self.chunk)]
        return todo, paths

    def submit(self, pairs, rnd, k):
        name = f"round{rnd}_chunk{k:02d}"
        path = self.write_jsonl(pairs, name)
        if path.stat().st_size > MAX_FILE_BYTES:
            raise SystemExit(f"{path.name} is {path.stat().st_size / 2**20:.0f} MB (> 200 MB Batch limit); lower --chunk")
        with open(path, "rb") as fh:
            fo = self.client.files.create(file=fh, purpose="batch")
        bt = self.client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h",
                                        metadata={"project": self.project, "name": name})
        self.state["batches"].append(dict(name=name, round=rnd, batch_id=bt.id, input_file_id=fo.id,
                                          pairs=list(pairs), status=bt.status, collected=False,
                                          submitted=datetime.now().isoformat()))
        self.save()
        log(f"submitted {name}: {len(pairs)} requests -> {bt.id}")

    def submit_pending(self):
        todo = self.pending()
        if not todo:
            return
        projected = self.state["spent_usd"] + len(todo) * self.pricing.per_query() * 1.2
        if self.max_usd is not None and projected > self.max_usd:
            log(f"SPEND GUARD: spent ~${self.state['spent_usd']:.2f}; {len(todo)} more requests would take the "
                f"projected total to ~${projected:.2f} > --max-usd {self.max_usd:.2f}. Not submitting.")
            self.state["guard_tripped"] = True
            self.save()
            return
        rnd = 1 + max((b["round"] for b in self.state["batches"]), default=0)
        for i in range(0, len(todo), self.chunk):
            self.submit(todo[i:i + self.chunk], rnd, i // self.chunk + 1)

    # ---------------------------------------------------------------- results
    def collect(self, b, bt):
        n_ok = n_bad = tin = tout = 0
        bad = self.files / f"{b['name']}_invalid.jsonl"
        for fid, kind in ((getattr(bt, "output_file_id", None), "output"), (getattr(bt, "error_file_id", None), "error")):
            if not fid:
                continue
            content = self.client.files.content(fid).read()
            (self.files / f"{b['name']}_{kind}.jsonl").write_bytes(content)
            for line in content.decode().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                p = rec["custom_id"]
                resp = rec.get("response") or {}
                body = resp.get("body") or {}
                u = body.get("usage") or {}
                tin += u.get("input_tokens", 0)
                tout += u.get("output_tokens", 0)
                ans = parse_answer(body) if resp.get("status_code") == 200 else None
                if ans is not None and p in self.rows:
                    r = self.rows[p]
                    meta = {"pair_id": p, "target_symbol": r["gene"], "indication_name": r["indication_name"],
                            "mesh": r["indication_key"], "timestamp": datetime.now().isoformat(),
                            "source": "batch_api", "prompt": "TigerAI ICES (manuscript prompt)",
                            "batch_id": b["batch_id"], "batch_name": b["name"]}
                    (self.raw / f"{p}.json").write_text(json.dumps({"metadata": meta, "response": body},
                                                                    indent=2, ensure_ascii=False))
                    n_ok += 1
                else:
                    with open(bad, "a") as f:
                        f.write(line.rstrip("\n") + "\n")
                    n_bad += 1
        usd = self.pricing.cost(tin, tout)
        rc = getattr(bt, "request_counts", None)
        b.update(collected=True, n_ok=n_ok, n_invalid=n_bad, input_tokens=tin, output_tokens=tout,
                 est_usd=round(usd, 4), request_counts=rc.model_dump() if hasattr(rc, "model_dump") else None)
        self.state["spent_usd"] = round(self.state["spent_usd"] + usd, 4)
        self.state["tokens"]["input"] += tin
        self.state["tokens"]["output"] += tout
        self.save()
        log(f"collected {b['name']} ({bt.status}): ok={n_ok} invalid/failed={n_bad} "
            f"tokens in={tin:,} out={tout:,} est ${usd:.2f}; total est ${self.state['spent_usd']:.2f}")

    def poll(self):
        for b in self.state["batches"]:
            if b.get("collected"):
                continue
            bt = self.client.batches.retrieve(b["batch_id"])
            b["status"] = bt.status
            rc = getattr(bt, "request_counts", None)
            b["progress"] = f"{rc.completed}+{rc.failed}/{rc.total}" if rc else None
            if bt.status == "failed":
                errs = [e.model_dump() if hasattr(e, "model_dump") else dict(e)
                        for e in (bt.errors.data if getattr(bt, "errors", None) else [])]
                codes = {e.get("code") for e in errs}
                b.update(errors=errs, collected=True, counts_as_round=not (codes & QUEUE_LIMIT_CODES))
                log(f"{b['name']} failed at validation: {errs}")
                if not b["counts_as_round"]:
                    self.state["queue_rejections"] = self.state.get("queue_rejections", 0) + 1
                    if self.state["queue_rejections"] > MAX_QUEUE_REJECTIONS:
                        self.state["fatal"] = ("the Batch queue limit of this API key rejected batches "
                                               f"{MAX_QUEUE_REJECTIONS} times; lower --chunk or wait and rerun")
                if b["counts_as_round"]:
                    self.state["fatal"] = f"{b['name']} failed validation: {errs}"
            elif bt.status in TERMINAL:
                self.collect(b, bt)
        self.save()

    def status_line(self):
        act = [f"{b['name']}:{b['status']}({b.get('progress')})" for b in self.state["batches"] if not b.get("collected")]
        return (f"done {len(self.done())}/{len(self.rows)} | est spend ${self.state['spent_usd']:.2f} | "
                f"active: {', '.join(act) or 'none'}")

    def run(self):
        while True:
            self.poll()
            if self.state.get("fatal"):
                log(f"STOPPED: {self.state['fatal']}")
                return False
            if not self.state.get("guard_tripped"):
                self.submit_pending()
            log(self.status_line())
            if not self.inflight():
                n = len(self.done())
                log(f"FINISHED: {n}/{len(self.rows)} valid; tokens in={self.state['tokens']['input']:,} "
                    f"out={self.state['tokens']['output']:,}; est spend ${self.state['spent_usd']:.2f}")
                return n == len(self.rows)
            time.sleep(self.poll_s)

"""Offline tests: no API calls, no cost.

    python -m unittest discover -s tests -v

1. The request the CLI builds is identical to the request of the TigerAI manuscript run
   (captured from the manuscript script for five pairs; model alias pinned to the snapshot).
2. Reference data: universe sizes and name / ID resolution.
3. Full Batch lifecycle (plan -> run -> collect -> retry -> export -> verify) against a fake OpenAI
   client that replays stored GPT-5 responses, including a failed request and a queue-limit rejection.
4. Dry run and spend guard.
"""
import csv
import gzip
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tigerai_batch import cli, reference as ref  # noqa: E402
from tigerai_batch.request import MANUSCRIPT_MODEL, build_request, parse_answer  # noqa: E402

FIX = HERE / "fixtures"


def stored(pair):
    with gzip.open(FIX / "stored" / f"{pair}.json.gz", "rt") as f:
        return json.load(f)


class TestRequestEquivalence(unittest.TestCase):
    def test_matches_manuscript_request(self):
        with gzip.open(FIX / "requests" / "manuscript_requests.json.gz", "rt") as f:
            cases = json.load(f)
        self.assertGreaterEqual(len(cases), 5)
        for c in cases:
            want = dict(c["request"], model=MANUSCRIPT_MODEL)
            got = build_request(c["target"], c["indication"])
            self.assertEqual(json.dumps(got, sort_keys=True), json.dumps(want, sort_keys=True), c["target"])

    def test_options(self):
        b = build_request("A2M", "Brain Ischemia", model="gpt-x", effort="low", store=False)
        self.assertEqual((b["model"], b["reasoning"]["effort"], b["store"]), ("gpt-x", "low", False))
        self.assertEqual(build_request("A2M", "Brain Ischemia")["reasoning"]["effort"], "high")


class TestReference(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(ref.gene_universe("protein_coding")), 20097)
        self.assertEqual(len(ref.indication_universe("mesh_disease")), 6062)
        self.assertEqual(len(ref.precomputed()), 19841)

    def test_resolve(self):
        for q in ["IgA nephropathy", "D005922", "MESH:D005922", "EFO_0004194", "EFO:0004194", "Glomerulonephritis, IGA"]:
            self.assertEqual(ref.resolve_indication(q)[0], "D005922", q)
        self.assertEqual(ref.resolve_gene("tnfsf13"), "TNFSF13")
        with self.assertRaises(ref.ResolveError):
            ref.resolve_gene("NOTAGENE1")
        with self.assertRaises(ref.ResolveError):
            ref.resolve_indication("glomerulonephritis")      # ambiguous: MeSH vs HPO term


class FakeClient:
    """Replays stored responses. One pair fails on its first attempt; the first batch is rejected once
    for a queue limit."""

    def __init__(self, fail_once=()):
        self.files_store, self.batches_store, self.n = {}, {}, 0
        self.fail_once, self.queue_rejected = set(fail_once), False
        self.files = SimpleNamespace(create=self._fcreate, content=self._fcontent)
        self.batches = SimpleNamespace(create=self._bcreate, retrieve=self._bretrieve)
        self.submitted_bodies = []

    def _id(self, p):
        self.n += 1
        return f"{p}_{self.n}"

    def _fcreate(self, file, purpose):
        fid = self._id("file")
        self.files_store[fid] = file.read()
        return SimpleNamespace(id=fid)

    def _fcontent(self, fid):
        return SimpleNamespace(read=lambda: self.files_store[fid])

    def _bcreate(self, input_file_id, endpoint, completion_window, metadata):
        bid = self._id("batch")
        lines = [json.loads(x) for x in self.files_store[input_file_id].decode().splitlines()]
        self.submitted_bodies += [ln["body"] for ln in lines]
        if not self.queue_rejected:
            self.queue_rejected = True
            err = SimpleNamespace(data=[SimpleNamespace(model_dump=lambda: {"code": "token_limit_exceeded"})])
            self.batches_store[bid] = SimpleNamespace(id=bid, status="failed", errors=err, request_counts=None)
            return SimpleNamespace(id=bid, status="validating")
        out, errs = [], []
        for ln in lines:
            p = ln["custom_id"]
            if p in self.fail_once:
                self.fail_once.discard(p)
                errs.append({"custom_id": p, "response": {"status_code": 500, "body": {}}})
                continue
            out.append({"custom_id": p, "response": {"status_code": 200, "body": stored(p)["response"]}})
        ofid, efid = self._id("file"), self._id("file")
        self.files_store[ofid] = "\n".join(json.dumps(x) for x in out).encode()
        self.files_store[efid] = "\n".join(json.dumps(x) for x in errs).encode()
        rc = SimpleNamespace(completed=len(out), failed=len(errs), total=len(lines),
                             model_dump=lambda: {"completed": len(out), "failed": len(errs), "total": len(lines)})
        self.batches_store[bid] = SimpleNamespace(id=bid, status="completed", output_file_id=ofid,
                                                  error_file_id=efid if errs else None, request_counts=rc)
        return SimpleNamespace(id=bid, status="validating")

    def _bretrieve(self, bid):
        return self.batches_store[bid]


class TestEndToEnd(unittest.TestCase):
    PAIRS = [("A2M", "D002545"), ("TNFSF13", "D005922"), ("APOE", "D000544")]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._client = cli._client

    def tearDown(self):
        cli._client = self._client
        shutil.rmtree(self.tmp)

    def test_lifecycle(self):
        pairs = self.PAIRS
        (self.tmp / "pairs.tsv").write_text("gene\tindication\n" + "".join(f"{g}\t{m}\n" for g, m in pairs))
        out = self.tmp / "run"
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["plan", "--pairs", str(self.tmp / "pairs.tsv"), "--out", str(out)])
        with open(out / "plan.tsv", newline="") as fh:
            plan = list(csv.DictReader(fh, delimiter="\t"))
        self.assertTrue(all(r["status"].startswith("precomputed") for r in plan))   # all in the release

        fake = FakeClient(fail_once={f"{pairs[1][0]}-{pairs[1][1]}"})
        cli._client = lambda a: fake
        with redirect_stdout(buf):
            cli.main(["run", "--out", str(out), "--max-usd", "5", "--include-precomputed", "--yes",
                      "--poll", "0", "--chunk", "2"])
            cli.main(["export", "--out", str(out)])
            cli.main(["verify", "--out", str(out)])
        st = json.loads((out / "state.json").read_text())
        names = [b["name"] for b in st["batches"]]
        self.assertTrue(st["batches"][0].get("counts_as_round") is False, names)   # queue rejection, resubmitted
        self.assertIn("round2_chunk01", names)                                      # failed pair retried
        self.assertEqual(sorted(p.stem for p in (out / "raw").glob("*.json")), sorted(f"{g}-{m}" for g, m in pairs))
        for b in fake.submitted_bodies:
            self.assertEqual(b["model"], MANUSCRIPT_MODEL)
            self.assertEqual(b["reasoning"]["effort"], "high")
        with open(out / "results.tsv", newline="") as fh:
            res = {r["pair_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
        for g, m in pairs:
            ans = parse_answer(stored(f"{g}-{m}")["response"])
            self.assertEqual(res[f"{g}-{m}"]["verdict"], ans["verdict"])
            self.assertEqual(float(res[f"{g}-{m}"]["ICES"]), float(ans["scores"]["ICES"]))
        self.assertTrue((out / "verification.tsv").exists())
        self.assertGreater(st["tokens"]["output"], 0)
        self.assertGreater(st["spent_usd"], 0)

    def test_spend_guard_and_dry_run(self):
        (self.tmp / "pairs.tsv").write_text("gene\tindication\nA2M\tD002545\n")
        out = self.tmp / "run"
        with redirect_stdout(io.StringIO()):
            cli.main(["plan", "--pairs", str(self.tmp / "pairs.tsv"), "--out", str(out)])
            cli.main(["run", "--out", str(out), "--max-usd", "1", "--include-precomputed", "--dry-run"])
        lines = (out / "batch_files" / "dryrun_chunk01.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(lines[0])["body"], build_request("A2M", "Brain Ischemia"))
        fake = FakeClient()
        cli._client = lambda a: fake
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["run", "--out", str(out), "--max-usd", "0.01", "--include-precomputed", "--yes", "--poll", "0"])
        self.assertIn("SPEND GUARD", buf.getvalue())
        self.assertEqual(fake.submitted_bodies, [])


if __name__ == "__main__":
    unittest.main()

"""Offline tests: no API calls, no cost.

    python -m unittest discover -s tests -v

1. The request the CLI builds is identical to the request of the TigerAI manuscript run
   (captured from the manuscript script for five pairs; model alias pinned to the snapshot).
2. Pairs file: header handling, CSV/TSV, empty and duplicate rows.
3. Full Batch lifecycle (run -> collect -> retry -> results.tsv) against a fake OpenAI client that
   replays stored GPT-5 responses, including a failed request and a queue-limit rejection.
4. Dry run and spend limit.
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

from tigerai_batch import cli  # noqa: E402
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


class TestPairsFile(unittest.TestCase):
    def test_read(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "p.tsv").write_text("Target\tIndication\nTNFSF13\tIgA nephropathy\n\t\nTNFSF13\tIgA nephropathy\n"
                                       "APOE\tAlzheimer Disease\n")
            with redirect_stdout(io.StringIO()):
                pairs = cli.read_pairs(tmp / "p.tsv")
            self.assertEqual([p["pair_id"] for p in pairs], ["TNFSF13-IgAnephropathy", "APOE-AlzheimerDisease"])
            (tmp / "p.csv").write_text('gene,disease\nA2M,"Brain Ischemia"\n')
            self.assertEqual(cli.read_pairs(tmp / "p.csv"),
                             [{"pair_id": "A2M-BrainIschemia", "target": "A2M", "indication": "Brain Ischemia"}])
            (tmp / "bad.tsv").write_text("symbol\tname\nA2M\tx\n")
            with self.assertRaises(SystemExit):
                cli.read_pairs(tmp / "bad.tsv")
        finally:
            shutil.rmtree(tmp)


class FakeClient:
    """Replays stored responses. One pair fails on its first attempt; the first batch is rejected once
    for a queue limit."""

    def __init__(self, fixtures, fail_once=()):
        self.fixtures = fixtures                     # custom_id -> stored fixture name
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
            out.append({"custom_id": p, "response": {"status_code": 200, "body": stored(self.fixtures[p])["response"]}})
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
    # (target, indication as the user writes it, stored fixture)
    PAIRS = [("A2M", "Brain Ischemia", "A2M-D002545"), ("TNFSF13", "IgA nephropathy", "TNFSF13-D005922"),
             ("APOE", "Alzheimer Disease", "APOE-D000544")]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._client = cli._client
        (self.tmp / "pairs.tsv").write_text("target\tindication\n" + "".join(f"{t}\t{i}\n" for t, i, _ in self.PAIRS))
        self.ids = {f"{cli.safe(t)}-{cli.safe(i)}": fx for t, i, fx in self.PAIRS}

    def tearDown(self):
        cli._client = self._client
        shutil.rmtree(self.tmp)

    def test_lifecycle(self):
        out = self.tmp / "run"
        failing = next(iter(self.ids))
        fake = FakeClient(self.ids, fail_once={failing})
        cli._client = lambda a: fake
        with redirect_stdout(io.StringIO()):
            cli.main(["run", str(self.tmp / "pairs.tsv"), "--out", str(out), "--max-usd", "5", "--yes",
                      "--poll", "0", "--chunk", "2"])
        st = json.loads((out / "state.json").read_text())
        names = [b["name"] for b in st["batches"]]
        self.assertTrue(st["batches"][0].get("counts_as_round") is False, names)   # queue rejection, resubmitted
        self.assertIn("round2_chunk01", names)                                      # failed pair retried
        self.assertEqual(sorted(p.stem for p in (out / "raw").glob("*.json")), sorted(self.ids))
        for b in fake.submitted_bodies:
            self.assertEqual(b["model"], MANUSCRIPT_MODEL)
            self.assertEqual(b["reasoning"]["effort"], "high")
        self.assertIn("IgA nephropathy", json.dumps(fake.submitted_bodies))     # indication sent as written
        with open(out / "results.tsv", newline="") as fh:
            res = {r["pair_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
        for pid, fx in self.ids.items():
            ans = parse_answer(stored(fx)["response"])
            self.assertEqual(res[pid]["verdict"], ans["verdict"])
            self.assertEqual(float(res[pid]["ICES"]), float(ans["scores"]["ICES"]))
        self.assertGreater(st["spent_usd"], 0)
        # resume without the pairs file is a no-op once done; a different pair list is refused
        with redirect_stdout(io.StringIO()):
            cli.main(["run", "--out", str(out), "--max-usd", "5", "--yes", "--poll", "0"])
        (self.tmp / "other.tsv").write_text("target\tindication\nPCSK9\tHypercholesterolemia\n")
        with self.assertRaises(SystemExit):
            cli.main(["run", str(self.tmp / "other.tsv"), "--out", str(out), "--max-usd", "5", "--yes"])

    def test_spend_limit_and_dry_run(self):
        (self.tmp / "one.tsv").write_text("target\tindication\nA2M\tBrain Ischemia\n")
        out = self.tmp / "run"
        with redirect_stdout(io.StringIO()):
            cli.main(["run", str(self.tmp / "one.tsv"), "--out", str(out), "--max-usd", "1", "--dry-run"])
        lines = (out / "batch_files" / "dryrun_chunk01.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(lines[0])["body"], build_request("A2M", "Brain Ischemia"))
        fake = FakeClient({})
        cli._client = lambda a: fake
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["run", "--out", str(out), "--max-usd", "0.01", "--yes", "--poll", "0"])
        self.assertIn("SPEND GUARD", buf.getvalue())
        self.assertEqual(fake.submitted_bodies, [])

    def test_estimate(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["estimate", str(self.tmp / "pairs.tsv")])
        self.assertIn("3 pairs", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

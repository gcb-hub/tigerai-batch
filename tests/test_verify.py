"""Offline tests of `tigerai-batch verify`: no API calls, no network, no cost.

Four benchmark assessments of the TigerAI paper are verified with stored lookups (tests/fixtures/verify/
lookup_cache.sqlite.gz) and the paper's stored agent answers, replayed by fake OpenAI clients for both the standard
and the Batch API path. The labels must equal the released benchmark labels (expected.json).

Needs the reference data (`tigerai-batch verify-data`, ~50 MB download); skipped otherwise.
"""
import csv
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tigerai_batch import cli, verify_data  # noqa: E402

FIX = HERE / "fixtures"
VFX = FIX / "verify"
DATA = verify_data.default_dir()
EXPECTED = json.loads((VFX / "expected.json").read_text())
with gzip.open(VFX / "agent_answers.json.gz", "rt") as _f:
    ANSWERS = json.load(_f)
FORMAT_AGENT = {"assessed_condition": "condition", "l1_judge": "judge", "claim_check": "claims"}


def _stored(pair):
    with gzip.open(FIX / "stored" / f"{pair}.json.gz", "rt") as f:
        return json.load(f)


def _response_body(answer, usage):
    return {"model": "gpt-5-mini-2025-08-07",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}],
            "usage": {"input_tokens": usage.get("input", 1000), "output_tokens": usage.get("output", 1000),
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}


class FakeAgents:
    """Answers agent requests from the stored benchmark answers (standard and Batch API)."""

    def __init__(self, by_target, override=None):
        self.by_target = by_target                    # target symbol -> fixture pair
        self.override = override or {}                # (fixture, agent) -> answer
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)
        self.files = SimpleNamespace(create=self._fcreate, content=self._fcontent)
        self.batches = SimpleNamespace(create=self._bcreate, retrieve=lambda bid: self.store[bid])
        self.store, self.n = {}, 0

    def with_options(self, **_):
        return self

    def _answer(self, fixture, agent):
        if (fixture, agent) in self.override:
            o = self.override[(fixture, agent)]
            return (o.pop(0) if isinstance(o, list) else o), {}
        a = ANSWERS[fixture][agent]
        return a["answer"], a["usage"]

    def _which(self, body):
        agent = FORMAT_AGENT[body["text"]["format"]["name"]]
        user = body["input"][1]["content"]
        target = user.split("\n", 1)[0].split(":", 1)[1].strip()
        return self.by_target[target], agent

    def _create(self, **body):
        fixture, agent = self._which(body)
        self.calls.append((fixture, agent))
        ans, usage = self._answer(fixture, agent)
        d = _response_body(ans, usage)
        return SimpleNamespace(model_dump=lambda: d)

    # Batch API
    def _id(self, p):
        self.n += 1
        return f"{p}_{self.n}"

    def _fcreate(self, file, purpose):
        fid = self._id("file")
        self.store[fid] = file.read()
        return SimpleNamespace(id=fid)

    def _fcontent(self, fid):
        return SimpleNamespace(read=lambda: self.store[fid])

    def _bcreate(self, input_file_id, endpoint, completion_window, metadata):
        out = []
        for line in self.store[input_file_id].decode().splitlines():
            ln = json.loads(line)
            fixture, agent = self._which(ln["body"])
            self.calls.append((fixture, agent))
            ans, usage = self._answer(fixture, agent)
            out.append({"custom_id": ln["custom_id"],
                        "response": {"status_code": 200, "body": _response_body(ans, usage)}})
        ofid, bid = self._id("file"), self._id("batch")
        self.store[ofid] = "\n".join(json.dumps(x) for x in out).encode()
        self.store[bid] = SimpleNamespace(id=bid, status="completed", output_file_id=ofid, error_file_id=None)
        return SimpleNamespace(id=bid, status="validating")


def _no_network(*a, **k):
    raise AssertionError("network access in an offline test")


@unittest.skipUnless(verify_data.present(DATA), "reference data missing: run `tigerai-batch verify-data` first")
class TestVerify(unittest.TestCase):
    def setUp(self):
        import requests
        from tigerai_batch.verification import config
        self.tmp = Path(tempfile.mkdtemp())
        self.env = os.environ.get("TIGERAI_CACHE_DIR")
        os.environ["TIGERAI_CACHE_DIR"] = str(self.tmp / "cache")
        (self.tmp / "cache").mkdir()
        with gzip.open(VFX / "lookup_cache.sqlite.gz", "rb") as f, open(self.tmp / "cache" / "lookup_cache.sqlite", "wb") as g:
            shutil.copyfileobj(f, g)
        self.max_age = config.HTTP_CACHE_MAX_AGE_DAYS
        config.HTTP_CACHE_MAX_AGE_DAYS = 100000          # fixture records never expire
        self.get, self.post = requests.Session.get, requests.Session.post
        requests.Session.get = requests.Session.post = _no_network
        self._client = cli._client
        # a finished run: pairs.tsv (with MeSH ids, as in the paper) + raw/ responses
        self.run = self.tmp / "run"
        (self.run / "raw").mkdir(parents=True)
        self.by_target, self.pid = {}, {}
        rows = []
        for fx in EXPECTED:
            m = _stored(fx)["metadata"]
            pid = f"{cli.safe(m['target_symbol'])}-{cli.safe(m['indication_name'])}"
            rows.append(f"{pid}\t{m['target_symbol']}\t{m['indication_name']}\t{EXPECTED[fx]['mesh']}\n")
            self.by_target[m["target_symbol"]], self.pid[fx] = fx, pid
            rec = {"metadata": {"pair_id": pid, "target_symbol": m["target_symbol"],
                                "indication_name": m["indication_name"]}, "response": _stored(fx)["response"]}
            (self.run / "raw" / f"{pid}.json").write_text(json.dumps(rec))
        (self.run / "pairs.tsv").write_text("pair_id\ttarget\tindication\tmesh\n" + "".join(rows))

    def tearDown(self):
        import requests
        from tigerai_batch.verification import config
        requests.Session.get, requests.Session.post = self.get, self.post
        config.HTTP_CACHE_MAX_AGE_DAYS = self.max_age
        cli._client = self._client
        if self.env is None:
            os.environ.pop("TIGERAI_CACHE_DIR", None)
        else:
            os.environ["TIGERAI_CACHE_DIR"] = self.env
        shutil.rmtree(self.tmp)

    def _run(self, api, fake, max_usd="1"):
        cli._client = lambda a: fake
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["verify", "--out", str(self.run), "--max-usd", max_usd, "--api", api, "--yes", "--poll", "0",
                      "--data-dir", str(DATA)])
        return buf.getvalue()

    def _check(self, judge_label="subtype_of_asked"):
        for fx, e in EXPECTED.items():
            v = json.loads((self.run / "verify" / f"{self.pid[fx]}.json").read_text())
            self.assertEqual(v["status"], "done", fx)
            self.assertEqual(v["asked"]["mesh"], e["mesh"], fx)
            got = [[x["action"], x["reason"]] for c in v["claims"] for x in c["citations"]]
            self.assertEqual(got, e["actions"], fx)
            self.assertEqual([c["support"] for c in v["claims"]], e["support_clean"], fx)
            self.assertEqual(v["tier_strict"], e["tier_strict"], fx)
            self.assertEqual(v["A_strict"], e["A_strict"], fx)
            self.assertEqual(v["condition_check"]["relation"], e["relation"], fx)
            if fx != "GABRA2-D013035":
                self.assertEqual(v["adjusted"]["verdict"], e["adj_verdict"], fx)
        g = json.loads((self.run / "verify" / f"{self.pid['GABRA2-D013035']}.json").read_text())
        self.assertEqual(g["condition_check"]["judge"]["label"], judge_label)
        with open(self.run / "verification.tsv", newline="") as f:
            rows = {r["pair_id"]: r for r in csv.DictReader(f, delimiter="\t")}
        self.assertEqual(len(rows), 4)
        return g, rows

    def test_standard_api(self):
        fake = FakeAgents(self.by_target)
        self._run("standard", fake)
        g, rows = self._check()
        self.assertEqual(g["adjusted"]["verdict"], "Strong")              # judge said subtype: score unchanged
        self.assertIn(("GABRA2-D013035", "judge"), fake.calls)
        self.assertEqual(sum(a == "judge" for _, a in fake.calls), 3)     # 3 votes, only the flagged assessment
        self.assertEqual(g["condition_check"]["judge"]["votes"], ["subtype_of_asked"] * 3)

    def test_batch_api_two_rounds(self):
        fake = FakeAgents(self.by_target)
        out = self._run("batch", fake)
        self._check()
        st = json.loads((self.run / "verify" / "batch_state.json").read_text())
        self.assertEqual(len(st["batches"]), 2, out)                      # agents, then the judge round
        self.assertEqual(st["batches"][1]["ids"], [f"{self.pid['GABRA2-D013035']}__judge{i}" for i in (1, 2, 3)])
        self.assertGreater(st["spent_usd"], 0)
        # rerun: nothing left to do, nothing submitted
        n = len(fake.calls)
        self._run("batch", fake)
        self.assertEqual(len(fake.calls), n)

    @staticmethod
    def _j(label):
        return {"label": label, "summary_reinterpreted": True, "assessed_in_own_words": "x", "rationale": "test"}

    def test_split_vote_keeps_score(self):
        votes = [self._j("different_condition"), self._j("subtype_of_asked"), self._j("subtype_of_asked")]
        fake = FakeAgents(self.by_target, override={("GABRA2-D013035", "judge"): votes})
        self._run("batch", fake)
        g, rows = self._check(judge_label="subtype_of_asked")
        self.assertEqual(g["condition_check"]["judge"]["votes"].count("different_condition"), 1)
        self.assertFalse(g["adjusted"]["changed"])
        self.assertEqual(rows[self.pid["GABRA2-D013035"]]["score_changed"], "0")

    def test_different_condition_caps_score(self):
        votes = [self._j("different_condition"), self._j("subtype_of_asked"), self._j("different_condition")]
        fake = FakeAgents(self.by_target, override={("GABRA2-D013035", "judge"): votes})
        self._run("batch", fake)
        g, rows = self._check(judge_label="different_condition")
        self.assertEqual(g["adjusted"], {"ICES": 3.9, "verdict": "Moderate", "changed": True,
                                         "reason": "different_condition"})
        r = rows[self.pid["GABRA2-D013035"]]
        self.assertEqual((r["verdict"], r["adjusted_verdict"], r["score_changed"]), ("Strong", "Moderate", "1"))

    def test_spend_guard(self):
        fake = FakeAgents(self.by_target)
        out = self._run("batch", fake, max_usd="0.001")
        self.assertIn("SPEND GUARD", out)
        self.assertEqual(fake.calls, [])
        self.assertEqual(list((self.run / "verify").glob("*-*.json")), [])

    def test_mesh_from_indication_name(self):
        from tigerai_batch.verify_cmd import setup
        setup(DATA)
        from tigerai_batch.verification.pipeline import normalise_mesh
        from tigerai_batch.verification.refdata import ref
        self.assertEqual(normalise_mesh(ref(), "", "Glomerulonephritis, IGA")[0], "D005922")
        self.assertEqual(normalise_mesh(ref(), "MESH:D000544", "anything")[0], "D000544")
        self.assertEqual(normalise_mesh(ref(), "", "not a disease name")[0], "")


if __name__ == "__main__":
    unittest.main()

"""Run the verification and adjudication workflow on ONE assessment (a new query on the site, or a CLI output).

  (a) database tools   look up every citation (PubMed, Crossref, doi.org, OpenAlex, OMIM, Reactome, HGNC, OLS,
                       Open Targets), check that the record exists and concerns the target gene, rebuild wrong
                       numeric identifiers from the gene's HGNC record
  (b) condition agent  which condition the assessment addressed; when it differs from the indication asked, a judge
                       agent compares the official MeSH definitions (different condition vs legitimate subtype)
  (c) claim agent      labels each claim against the records retrieved for its citations
  (d) fixed rules      a score changes only when the assessment addressed a different condition (ICES capped at
                       3.9); every other finding is a label on the citation or claim

The logic is revision/item-03 (L0-L5 v1 + 14_clean with the 2026-11-29 rules). `agent_results` lets the regression
test replay the benchmark's stored agent answers instead of calling the API.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from . import agents, config, layers, resolve
from .http import Http
from .refdata import ref

SUP = {"Strong", "Very Strong"}
# gpt-5-mini standard API list prices (USD per 1M tokens) for the cost estimate shown to operators
PRICE = {"input": 0.25, "cached": 0.025, "output": 2.00}


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalise_mesh(R, mesh, indication):
    """-> (descriptor id or '', how)."""
    m = (mesh or "").strip()
    if ":" in m:
        m = m.split(":", 1)[1]
    if re.match(r"^D\d{6,9}$", m) and R.mesh_trees(m):
        return m, "given"
    if re.match(r"^C\d{6,9}$", m):
        best = R.scr2best(m) if not config.SCR_COMPAT else None
        if best and R.mesh_trees(best):
            return best, "supplementary_concept"
    ids = sorted(i for i in R.mesh_ids_by_norm(indication or "") if i.startswith("D") and R.mesh_trees(i))
    if ids:
        return ids[0], "from_name"
    return "", "none"


def resolve_all(http, R, out, refs):
    by = {}
    for r in refs:
        by.setdefault(r["kind"], []).append(r["ident"])
    resolve.resolve_omim(http, by.get("omim", []))
    resolve.resolve_pubmed(http, by.get("pmid", []))
    resolve.resolve_doi(http, by.get("doi", []))
    resolve.enrich_doi(http, by.get("doi", []))
    traits = [t for t in by.get("trait_page", []) if re.match(r"^(EFO|MONDO|Orphanet|HP|DOID)[_:]", t)]
    import json
    for mim in set(by.get("omim", [])):
        c = http.get_cached("omim", mim)
        if c and c[0] == 200:
            traits += [m.replace(":", "_") for m in json.loads(c[1])["mondo"]]
    resolve.resolve_ols(http, traits)
    ensg = R.genes.rec.get(out["target"], {}).get("ensembl_gene_id", "")
    return resolve.ot_target(http, ensg) if ensg else None


def verify(response_data, target, indication, mesh, client=None, http=None, agent_results=None, log=None):
    """Return the verification record (a JSON-serialisable dict) for one stored OpenAI response.

    client         an OpenAI client (live agents); None together with agent_results=None skips the agents
    http           an Http instance (default: the live cache)
    agent_results  {"condition": json|None, "judge": json|list|None, "claims": json|None} to replay stored answers
                   (judge: a list of votes, or one answer that decides alone as in the benchmark run)
    """
    t0 = time.time()
    R = ref()
    own_http = http is None
    http = http or Http()
    log = log or (lambda *_: None)
    rec = {"status": "done", "workflow_version": config.WORKFLOW_VERSION, "started_at": _now(), "usage": [],
           "errors": []}
    try:
        j = layers.analysis_json(response_data)
        if j is None:
            rec.update(status="unparsed", finished_at=_now())
            return rec
        asked, mesh_how = normalise_mesh(R, mesh, indication)
        out, claims, refs = layers.parse_assessment(j, target, indication, asked)
        rec["asked"] = {"mesh": asked, "mesh_how": mesh_how, "name": R.mesh_name(asked) if asked else indication}

        pool = ThreadPoolExecutor(max_workers=3)
        fut_cond = None
        if client is not None and agent_results is None and asked:
            fut_cond = pool.submit(agents.call, client, agents.condition_request(out))

        # ---- (a) database tools
        ot_rows = resolve_all(http, R, out, refs)
        log("lookups done")
        l0 = layers.layer0(out, claims, refs)
        layers.layer2(R, http, out, refs)
        l4 = layers.layer4(R, out, refs)
        ot = layers.OTIndex(R, ot_rows)
        l3s = layers.layer3_structured(out, refs, ot)
        hgc = layers.hgc_status(claims, l3s, l4)

        # ---- (c) claim agent  (runs while the condition agent / judge work)
        body, generic = agents.claim_request(R, http, out, claims, refs, l3s, ot)
        fut_claims = None
        if client is not None and agent_results is None:
            fut_claims = pool.submit(agents.call, client, body)

        # ---- (b) condition agent + judge
        cond = {"checked": False}
        cj = None
        if agent_results is not None:
            cj = agent_results.get("condition")
        elif fut_cond is not None:
            cj, u, err = fut_cond.result()
            if u:
                rec["usage"].append({"agent": "condition", **u})
            if err:
                rec["errors"].append(f"condition agent: {err}")
        if not asked:
            cond["note"] = "the indication has no MeSH descriptor, so the condition check could not run"
        elif cj:
            cond.update(checked=True, assessed_condition=cj.get("assessed_condition", ""),
                        explicit_reinterpretation=bool(cj.get("explicit_reinterpretation")),
                        quote=cj.get("quote", ""), **agents.condition_relation(R, asked, cj))
        judge, e1 = None, False
        if cond.get("checked") and cond["relation"] in ("different", "different_close"):
            # The judge decides the only score change, and one call is not reproducible run to run, so it is asked
            # config.JUDGE_VOTES times and the score changes only on a majority for 'different_condition'.
            # A replayed single answer (dict; the benchmark run) counts as one vote that decides alone.
            votes, need = [], config.JUDGE_MAJORITY
            if agent_results is not None:
                jr = agent_results.get("judge")
                if isinstance(jr, dict):
                    votes, need = [jr], 1
                else:
                    votes = [v for v in (jr or []) if v]
            elif client is not None:
                recs = resolve.mesh_records(http, {asked, cond["mapped_to"]})
                jb = agents.judge_request(R, out, asked, cond["mapped_to"], recs, cond["assessed_condition"],
                                          cond["quote"])
                with ThreadPoolExecutor(max_workers=config.JUDGE_VOTES) as jp:
                    for jr, u, err in jp.map(lambda _: agents.call(client, jb), range(config.JUDGE_VOTES)):
                        if u:
                            rec["usage"].append({"agent": "judge", **u})
                        if err:
                            rec["errors"].append(f"judge agent: {err}")
                        if jr:
                            votes.append(jr)
            if votes:
                labels = [v.get("label") for v in votes]
                top = max(dict.fromkeys(labels), key=labels.count)        # first label among the most frequent
                maj = top if labels.count(top) >= need else "no_majority"
                rep = next((v for v in votes if v.get("label") == top), votes[0])
                judge = {"label": maj, "votes": labels,
                         **{k: rep.get(k) for k in ["summary_reinterpreted", "assessed_in_own_words", "rationale"]}}
                e1 = labels.count("different_condition") >= need
            else:
                cond["judge_missing"] = True
        cond["judge"] = judge
        cond["E1"] = e1

        cl_labels = {}
        if agent_results is not None:
            cl_labels = agents.parse_claims(agent_results.get("claims"))
            claims_checked = agent_results.get("claims") is not None
        elif fut_claims is not None:
            cjs, u, err = fut_claims.result()
            if u:
                rec["usage"].append({"agent": "claims", **u})
            if err:
                rec["errors"].append(f"claim agent: {err}")
            cl_labels = agents.parse_claims(cjs)
            claims_checked = cjs is not None
        else:
            claims_checked = False
        pool.shutdown(wait=False)

        # ---- (d) fixed rules: tier + adjudication (11_l5)
        tier = {"backed": "A_verified", "checked_not_backed": "B_checked_unmatched",
                "not_checkable": "C_unverifiable"}[hgc]
        kinds = {}
        for r in refs:
            kinds.setdefault(r["claim_id"], set()).add(r["kind"])
        f_flag = False
        for c in claims:
            lab = cl_labels.get(c["claim_id"])
            if not lab or c["section"] != "HGC" or lab["polarity"] != "asserts_evidence_for":
                continue
            if lab["support"] in ("supported", "partially_supported"):
                tier = "A_verified"
            db_only = kinds.get(c["claim_id"], set()) <= {"gene_page", "search", "home", "trait_page"}
            if lab["support"] == "contradicted" and not db_only:
                f_flag = True
        try:
            ices = float(out["ICES"])
        except (TypeError, ValueError):
            ices = None
        adj = 3.9 if (e1 and ices is not None and ices > 3.9) else ices

        # ---- cleaned output (14_clean)
        genes = R.genes
        l3_ok = {v["claim_id"] for v in l3s.values() if v["L3_label"] == "db_supports_indication"}
        for r in refs:
            r["action"], r["reason"], r["clean_ident"], r["clean_url"] = layers.classify(r, target, genes)
            gi = False
            if r["action"] == "keep" and r["reason"] == "gene" and r["kind"] in ("pmid", "doi", "omim"):
                if r["best_disease_sim"]:
                    s = float(r["best_disease_sim"])
                else:
                    ss = [R.sim(asked, p) for p in r["pheno_mesh"].split(",") if p]
                    ss = [x for x in ss if x is not None]
                    s = max(ss) if ss else None
                gi = s is not None and s >= config.SIM_CUTOFF
            r["gene_and_indication"] = gi
        claim_out = []
        a_strict = False
        by_claim = {}
        for r in refs:
            by_claim.setdefault(r["claim_id"], []).append(r)
        for c in claims:
            rr = by_claim.get(c["claim_id"], [])
            n = {a: sum(x["action"] == a for x in rr) for a in ("keep", "repair", "flag", "remove")}
            n_keep_gene = sum(x["action"] == "keep" and x["reason"] == "gene" for x in rr)
            n_keep_exists = sum(x["action"] == "keep" and x["reason"] == "exists" for x in rr)
            ev = "no_citation"
            if rr:
                ev = "nothing_left"
            if n["flag"] > 0:
                ev = "unverified_only"
            if n_keep_exists > 0:
                ev = "record_exists"
            if n_keep_gene + n["repair"] > 0:
                ev = "gene_record"
            lab = cl_labels.get(c["claim_id"]) or {}
            llm_ok = (c["section"] == "HGC" and lab.get("polarity") == "asserts_evidence_for"
                      and lab.get("support") in ("supported", "partially_supported")
                      and lab.get("about_asked_condition") == "yes")
            strict = c["section"] == "HGC" and (c["claim_id"] in l3_ok or any(x["gene_and_indication"] for x in rr)
                                                or llm_ok)
            a_strict = a_strict or strict
            sup_llm = lab.get("support", "")
            sup_clean = "cannot_assess" if (generic.get(c["claim_id"]) and sup_llm in
                                            ("supported", "partially_supported")) else sup_llm
            claim_out.append({
                "id": c["claim_id"], "section": c["section"], "idx": c["idx"], "summary": c["summary"],
                "polarity": lab.get("polarity", ""), "support": sup_clean, "support_llm": sup_llm,
                "about_asked_condition": lab.get("about_asked_condition", ""), "explanation": lab.get("explanation", ""),
                "relevance": (l4.get(c["claim_id"]) or {}).get("relevance", ""),
                "evidence_after_clean": ev, "strict_backed": bool(strict),
                "citations": [{
                    "original": x["raw"], "source": x["source"], "kind": x["kind"], "ident": x["ident"],
                    "status": x["status"], "gene_relation": x["gene_relation"], "title": x["resolved_title"],
                    "action": x["action"], "reason": x["reason"],
                    **({"cleaned": x["clean_url"]} if x["action"] == "repair" else {})} for x in rr]})
        counts = {a: sum(r["action"] == a for r in refs) for a in ("keep", "repair", "flag", "remove")}
        counts["total"] = len(refs)
        tier_strict = "A_strict" if a_strict else (tier if tier != "A_verified" else "A_loose_only")

        rec.update({
            "original": {"ICES": ices, "verdict": out["verdict"] or (layers.band(ices) if ices is not None else "")},
            "adjusted": {"ICES": adj, "verdict": layers.band(adj) if adj is not None else "",
                         "changed": bool(e1 and ices is not None and ices > 3.9),
                         "reason": "different_condition" if (e1 and ices is not None and ices > 3.9) else ""},
            "condition_check": cond, "claims_checked": claims_checked,
            "tier": tier, "tier_strict": tier_strict, "A_strict": a_strict, "hgc_status": hgc,
            "F_source_contradiction": f_flag, "consistency": l0, "citations": counts, "claims": claim_out,
            "open_targets": "unchecked" if ot_rows is None else ("no_record" if not ot_rows else "checked"),
        })
        if client is not None and agent_results is None and not claims_checked:
            rec["status"] = "partial"
    except Exception as e:                                                    # noqa: BLE001
        rec.update(status="failed", error=repr(e)[:500])
    finally:
        if own_http:
            http.close()
    u = rec["usage"]
    tot = {k: sum(x.get(k, 0) for x in u) for k in ("input", "cached", "output", "reasoning")}
    rec["usage_total"] = {**tot, "calls": len(u), "est_cost_usd": round(
        ((tot["input"] - tot["cached"]) * PRICE["input"] + tot["cached"] * PRICE["cached"]
         + tot["output"] * PRICE["output"]) / 1e6, 5)}
    rec["finished_at"] = _now()
    rec["seconds"] = round(time.time() - t0, 1)
    return rec

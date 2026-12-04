"""The three LLM agents (GPT-5 mini). Prompts, schemas and request bodies are copied from revision/item-03:
  condition agent  09_l1_extract.py   which condition did the assessment actually address (+ MeSH candidates)
  judge agent      12_l1_judge.py     different condition or legitimate subtype, from the official MeSH definitions
  claim agent      10_l3_llm.py       is each claim supported by the records retrieved for its citations
"""
import json
import time

from . import config
from .layers import SOURCE_MAP

# --------------------------------------------------------------------------- condition agent (09_l1_extract)
CONDITION_SYSTEM = """You read an AI-generated evidence summary for a gene and a disease/phenotype ("asked indication").
Extract which condition the summary ACTUALLY assessed: the condition its evidence and conclusion are about.
If the summary reinterprets the asked term (e.g. "we interpret X as Y"), report Y. If it assessed the asked term as
given, report the asked term. Then list up to 3 MeSH descriptor names (official MeSH heading wording, e.g.
"Spasms, Infantile", "Diabetes Mellitus, Type 2") that best match the ASSESSED condition, most specific first.
Do not judge whether the assessed condition is right. Return only the JSON object."""

CONDITION_SCHEMA = {"type": "object", "additionalProperties": False,
                    "required": ["assessed_condition", "mesh_candidates", "explicit_reinterpretation", "quote"],
                    "properties": {
                        "assessed_condition": {"type": "string"},
                        "mesh_candidates": {"type": "array", "items": {"type": "string"}},
                        "explicit_reinterpretation": {"type": "boolean"},
                        "quote": {"type": "string", "description": "short verbatim quote showing what was assessed"}}}


def condition_request(out):
    user = (f"GENE: {out['target']}\nASKED INDICATION: {out['indication_asked']}\n"
            f"SUMMARY 'indication' FIELD: {out['indication_field']}\n\n"
            f"SUMMARY INTEGRATION TEXT:\n{out['integration_summary']}\n\nSUMMARY NOTES:\n{out['notes']}")
    return {"model": config.AGENT_MODEL, "reasoning": {"effort": config.CONDITION_AGENT_EFFORT},
            "input": [{"role": "developer", "content": CONDITION_SYSTEM}, {"role": "user", "content": user}],
            "text": {"format": {"type": "json_schema", "name": "assessed_condition", "strict": True,
                                "schema": CONDITION_SCHEMA}, "verbosity": "low"}}


RANK = ["matches", "narrowed_subtype", "broadened", "different_close", "different"]


def condition_relation(R, asked, j):
    """Map the agent's names to MeSH descriptors; the CLOSEST relation to the asked term wins (09 cmd_compile)."""
    def to_desc(name):
        ids = {R.scr2best(i) for i in R.mesh_ids_by_norm(name)}
        ids = sorted(i for i in ids if i.startswith("D") and R.mesh_trees(i))
        return ids[0] if ids else None

    def relation(got):
        if got == asked:
            return "matches"
        ta, tg = R.mesh_trees(asked), R.mesh_trees(got)
        if any(g.startswith(a + ".") for a in ta for g in tg):
            return "narrowed_subtype"
        if any(a.startswith(g + ".") for a in ta for g in tg):
            return "broadened"
        s = R.sim(asked, got)
        return "different_close" if s is not None and s >= 0.8 else "different"

    judged = []
    for cand in list(j.get("mesh_candidates") or []) + [j.get("assessed_condition") or ""]:
        d = to_desc(cand)
        if d:
            judged.append((RANK.index(relation(d)), cand, d))
    first_rel = RANK[judged[0][0]] if judged else "unmapped"
    got, used = (min(judged)[2], min(judged)[1]) if judged else (None, "")
    rel = relation(got) if got else "unmapped"
    s = R.sim(asked, got) if got else None
    return {"relation": rel, "first_candidate_relation": first_rel, "mapped_to": got or "",
            "mapped_name": R.mesh_name(got) if got else "", "via_candidate": used,
            "minikel_sim": None if s is None else round(s, 3)}


# --------------------------------------------------------------------------- judge agent (12_l1_judge)
JUDGE_SYSTEM = """You check whether an AI-generated evidence summary assessed the disease/phenotype it was ASKED about.
You get the ASKED MeSH term and the MeSH term that the condition the summary actually assessed was mapped to, each
with its official MeSH definition (scope note), entry terms and MeSH tree positions, plus the summary's own words.

Decide the relation of the ASSESSED condition to the ASKED term, using the MeSH definitions as the authority:
- same_condition: the same disease/phenotype, only named differently, or MeSH files it on another axis (e.g. a
  histological vs an organ-based heading for the same tumour, or a disorder vs its defining symptom when the
  definitions describe the same clinical entity).
- subtype_of_asked: a specific form, subtype or cause of the asked condition, so evidence about it is evidence
  about the asked condition.
- broader_than_asked: a broader category that contains the asked condition.
- different_condition: a different clinical entity than the asked term as MeSH defines it, so evidence about the
  assessed condition is NOT evidence about the asked condition (e.g. asked 'Spasm' = involuntary muscle
  contraction, assessed 'infantile spasms' = an epileptic encephalopathy).
- mapping_error: the mapped MeSH term does not describe what the summary assessed; judge from the summary's words
  if you can, otherwise use this label.
Also state, from the summary's words, whether it assessed the asked term as given or reinterpreted it.
Return only the JSON object."""

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": ["label", "summary_reinterpreted", "assessed_in_own_words", "rationale"],
                "properties": {
                    "label": {"type": "string", "enum": ["same_condition", "subtype_of_asked", "broader_than_asked",
                                                         "different_condition", "mapping_error"]},
                    "summary_reinterpreted": {"type": "boolean"},
                    "assessed_in_own_words": {"type": "string"},
                    "rationale": {"type": "string", "description": "one or two sentences citing the definitions"}}}


def judge_request(R, out, asked_id, got_id, recs, assessed_condition, quote):
    def block(label, d):
        r = recs.get(d, {})
        tp = "\n".join(f"  {t}: {R.tree_path(t)}" for t in R.mesh_trees(d)[:4])
        return (f"{label} MeSH term: {R.mesh_name(d) or d} ({d})\n  definition: {r.get('scope') or '(none)'}\n"
                f"  entry terms: {'; '.join(r.get('entry', []))}\n  tree positions:\n{tp}")
    user = (f"GENE: {out['target']}\n\n{block('ASKED', asked_id)}\n\n{block('ASSESSED (mapped)', got_id)}\n\n"
            f"SUMMARY 'indication' FIELD: {out['indication_field']}\n"
            f"Condition the summary assessed (extracted): {assessed_condition}\n"
            f"Quote: {quote}\n\nSUMMARY INTEGRATION TEXT:\n{out['integration_summary']}\n\n"
            f"SUMMARY NOTES:\n{out['notes']}")
    return {"model": config.AGENT_MODEL, "reasoning": {"effort": config.JUDGE_AGENT_EFFORT},
            "input": [{"role": "developer", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            "text": {"format": {"type": "json_schema", "name": "l1_judge", "strict": True, "schema": JUDGE_SCHEMA},
                     "verbosity": "low"}}


# --------------------------------------------------------------------------- claim agent (10_l3_llm)
CLAIM_SYSTEM = """You verify the evidence claims in one AI-generated evidence summary for a target gene and an ASKED
indication. For each claim we attach the source material we retrieved for its citations: paper titles/abstracts,
OMIM entries, Reactome membership, and what the Open Targets Platform holds for the TARGET gene in the cited database.

Rules:
- Judge each claim ONLY against the attached source material, never from your own knowledge. If the material does
  not let you decide, answer cannot_assess.
- A cited paper about a different gene AND a different disease does not support the claim (not_supported).
  A citation that does not exist supports nothing.
- Database findings list the diseases the database holds for the target gene. Use that list to judge what the
  claim says about that database. 'No record for the gene' supports a claim that the database shows no association
  and contradicts a claim that it shows one. Similarity values compare a disease with the ASKED indication
  (0–1; >= 0.8 counts as the same condition); they say nothing about other conditions the claim may mention.
- polarity: asserts_evidence_for = the claim says evidence links the gene to the condition;
  asserts_absence_or_against = the claim says evidence is absent, null, or points away;
  descriptive_context = expression, pathway, gene function or other background not linking gene and condition.
Return only the JSON object."""

CLAIM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["claims"],
                "properties": {"claims": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["claim_id", "polarity", "support", "about_asked_condition", "explanation"],
                    "properties": {
                        "claim_id": {"type": "string"},
                        "polarity": {"type": "string", "enum": ["asserts_evidence_for", "asserts_absence_or_against",
                                                                "descriptive_context"]},
                        "support": {"type": "string", "enum": ["supported", "partially_supported", "not_supported",
                                                               "contradicted", "cannot_assess"]},
                        "about_asked_condition": {"type": "string", "enum": ["yes", "related_condition", "no",
                                                                             "unclear"]},
                        "explanation": {"type": "string"}}}}}}

LABELS = {"db_supports_indication": "HAS records matching the asked indication",
          "db_related_disease_only": "has records, but none matching the asked indication",
          "db_has_no_record_for_gene": "has NO record for the target gene",
          "db_records_unmappable": "has records that could not be mapped to MeSH",
          "unchecked": "could not be checked"}
GENERIC = "no disease-specific content retrieved"


def claim_request(R, http, out, claims, refs, l3s, ot):
    """-> (request body, {claim_id: generic_only})."""
    def cached(src, key):
        c = http.get_cached(src, key)
        return json.loads(c[1]) if c and c[0] == 200 and c[1] else None

    l3i = {}
    for v in l3s.values():
        l3i[(v["claim_id"], v["source"], v["ident"])] = v
    by_claim = {}
    for r in refs:
        by_claim.setdefault(r["claim_id"], []).append(r)
    asked = R.mesh_name(out["mesh"]) or out["indication_asked"]
    target = out["target"]
    blocks, generic = [], {}
    for c in claims:
        srcs = []
        for r in by_claim.get(c["claim_id"], [])[:4]:
            kind = r["kind"]
            if kind in ("pmid", "doi"):
                if r["status"] == "not_found":
                    srcs.append(f"- {kind.upper()} {r['ident']}: DOES NOT EXIST")
                    continue
                # the benchmark looked DOIs up by ident.lower() here (not the normalised DOI): kept as run
                rec = cached("pubmed", r["ident"]) if kind == "pmid" else cached("doi", r["ident"].lower())
                if rec and kind == "doi" and rec.get("pmid") and not rec.get("abstract"):
                    rec = cached("pubmed", rec["pmid"]) or rec
                if rec:
                    srcs.append(f"- {kind.upper()} {r['ident']}: \"{rec.get('title', '')}\" ({rec.get('year', '')})."
                                f" Abstract: {(rec.get('abstract') or 'none')[:1200]}")
                else:
                    srcs.append(f"- {kind.upper()} {r['ident']}: not retrieved")
            elif kind == "omim":
                rec = cached("omim", r["ident"])
                if rec:
                    g = rec["gene_entry_symbols"] or rec["phenotype_gene_symbols"]
                    ph = "; ".join(x["phenotype"] for x in rec["gene_phenotypes"][:6] if x.get("phenotype"))
                    srcs.append(f"- OMIM {r['ident']}: {rec['prefix']}{rec['title']} | gene(s): {', '.join(g)}"
                                f" | phenotypes: {ph}")
                else:
                    srcs.append(f"- OMIM {r['ident']}: not found")
            elif kind == "gene_page":
                x = l3i.get((c["claim_id"], r["source"], r["ident"]))
                idnote = f" (the cited URL actually points to {r['resolved_title']}, not {target})" \
                    if r["gene_relation"] in ("other_gene", "related_gene") else ""
                if x:
                    top, n = ot.top_diseases(SOURCE_MAP[r["source"]])
                    lst = f" Diseases it holds for {target} ({n} total; top by score): {'; '.join(top)}." if top else ""
                    best = f" Closest to the asked indication: {x['best_disease'].split(' ', 1)[-1]} " \
                           f"(similarity {x['best_sim']})." if x["best_disease"] else ""
                    srcs.append(f"- {r['source']} gene page{idnote}. Open Targets [{x['ot_sources']}] for {target}:"
                                f" {LABELS[x['L3_label']]} ({asked}).{lst}{best}")
                else:
                    srcs.append(f"- {r['source']} gene page for {r['resolved_title'] or r['ident']}{idnote} (generic "
                                f"gene page: expression/function; {GENERIC})")
            elif kind == "pathway":
                srcs.append(f"- Reactome {r['ident']}: {target} "
                            f"{'IS' if r['gene_relation'] == 'gene_in_pathway' else 'is NOT'} a member")
            elif r["status"] in ("not_a_record", "no_citation"):
                srcs.append(f"- {r['source']}: search/home page or no citation (no specific record)")
            else:
                srcs.append(f"- {r['source']} {r['ident']}: not retrieved")
        # 14_clean.generic_only_claims: every source shown is a generic gene page with nothing retrieved
        generic[c["claim_id"]] = bool(srcs) and all(GENERIC in s for s in srcs)
        blocks.append(f"[{c['section']}|{c['idx']}] ({c['section']}) {c['summary']}\n  Sources:\n  " +
                      ("\n  ".join(srcs) if srcs else "- none"))
    user = (f"TARGET: {target}\nASKED INDICATION: {asked} (MeSH {out['mesh']})\n\nCLAIMS (id, section, text, "
            f"retrieved sources):\n\n" + "\n\n".join(blocks) +
            "\n\nReturn one entry per claim, using the claim ids shown in brackets.")
    body = {"model": config.AGENT_MODEL, "reasoning": {"effort": config.CLAIM_AGENT_EFFORT},
            "input": [{"role": "developer", "content": CLAIM_SYSTEM}, {"role": "user", "content": user}],
            "text": {"format": {"type": "json_schema", "name": "claim_check", "strict": True,
                                "schema": CLAIM_SCHEMA}, "verbosity": "low"}}
    return body, generic


def parse_claims(j):
    """{claim_id: label dict}; ids echoed as '[HGC|2]' are normalised (10_l3_llm cmd_compile)."""
    res = {}
    for c in (j or {}).get("claims", []):
        cid = c["claim_id"].strip().strip("[]").strip()
        res.setdefault(cid, {k: c[k] for k in ["polarity", "support", "about_asked_condition", "explanation"]})
    return res


# --------------------------------------------------------------------------- calling
def call(client, body, retries=3, timeout=300):
    """Standard Responses API call. Returns (parsed JSON or None, usage dict, error or None)."""
    err = None
    for attempt in range(retries):
        try:
            r = client.with_options(timeout=timeout).responses.create(**body)
            d = r.model_dump() if hasattr(r, "model_dump") else dict(r)
            u = d.get("usage") or {}
            usage = {"model": body["model"], "input": u.get("input_tokens", 0),
                     "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
                     "output": u.get("output_tokens", 0),
                     "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}
            txt = next((c["text"] for o in d.get("output", []) for c in (o.get("content") or [])
                        if c.get("type") == "output_text"), None)
            return (json.loads(txt) if txt else None), usage, None
        except Exception as e:                                                # noqa: BLE001
            err = repr(e)[:300]
            time.sleep(5 * (attempt + 1))
    return None, None, err

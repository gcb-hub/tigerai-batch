"""Deterministic layers for ONE assessment. Each function is a port of a revision/item-03 script, kept line-for-line
where possible so live labels match the released benchmark labels:

  parse_assessment    01_extract.py   claims and references
  layer0              03_layers.py    L0 internal consistency
  layer2              03_layers.py    L2 citation check (record exists, right gene, disease MeSH, topic)
  layer4              03_layers.py    L4 relevance per claim
  layer3_structured   05_l3_structured.py  does the cited database hold a record for the target at the indication
  hgc_status          06_l5_draft.py  backed / checked_not_backed / not_checkable
  classify / repair   14_clean.py     one action per citation: keep / repair / flag / remove
"""
import json
import re
from collections import defaultdict

from . import config
from .extract import split_citation
from .resolve import norm_doi
from .text import flat, mentions_gene

SECTIONS = ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"]
BANDS = [(5.0, "Very Strong"), (4.0, "Strong"), (3.0, "Moderate"), (2.0, "Weak"), (0.0, "Insufficient")]
SIM_CUTOFF = config.SIM_CUTOFF

GENE_ONLY_SOURCES = {"gtex", "hpa", "reactome", "uniprot", "string", "biogrid", "go", "gnomad", "ensembl", "depmap",
                     "expression_atlas", "ncbi_gene"}
GENE_PHENO_PAGES = {"gwas", "opentargets", "genebass", "clingen", "gencc", "monarch", "intogen", "cosmic", "panelapp",
                    "gene2phenotype", "impc", "mgi"}

MENDELIAN = {"clingen", "gene2phenotype", "genomics_england", "orphanet", "eva", "uniprot_literature",
             "uniprot_variants"}
GENETIC = MENDELIAN | {"gwas_credible_sets", "gene_burden"}
SOURCE_MAP = {
    "gwas": {"gwas_credible_sets"}, "opentargets": GENETIC, "genebass": {"gene_burden"}, "clingen": {"clingen"},
    "gencc": MENDELIAN, "monarch": MENDELIAN, "panelapp": {"genomics_england"}, "gene2phenotype": {"gene2phenotype"},
    "intogen": {"intogen"}, "cosmic": {"cancer_gene_census"}, "impc": {"impc"}, "mgi": {"impc"},
}
EXCLUDED = {"clinical_precedence", "chembl", "cancer_biomarkers"}     # drug / trial evidence: never used


def band(x):
    for lo, name in BANDS:
        if x >= lo:
            return name
    return "Insufficient"


# --------------------------------------------------------------------------- parse (01_extract)
def analysis_json(response_data):
    """The assessment JSON inside a stored OpenAI response (item-03 common.parse_output), or None."""
    txt = None
    for o in (response_data.get("response") or {}).get("output", []) or []:
        for c in o.get("content", []) or []:
            if c.get("type") == "output_text":
                txt = c.get("text")
    if not txt:
        return None
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def parse_assessment(j, target, indication_asked, mesh):
    sc = j.get("scores", {}) or {}
    ev = j.get("evidence", {}) or {}
    reg_ids = [str(r.get("id_or_url", "")) for r in j.get("evidence_register", []) or []]
    claims, refs = [], []
    for sec in SECTIONS:
        for i, e in enumerate(ev.get(sec, []) or []):
            cid = f"{sec}|{i}"
            cit = str(e.get("citation", ""))
            claims.append({"claim_id": cid, "section": sec, "idx": i, "summary": flat(e.get("summary", "")),
                           "citation": flat(cit)})
            for raw, src, kind, ident, rec in split_citation(cit):
                refs.append({"claim_id": cid, "section": sec, "raw": flat(raw), "source": src, "kind": kind,
                             "ident": ident or "", "record": rec})
    ices_sum = (ev.get("ICES") or {}).get("integration_summary", "") if isinstance(ev.get("ICES"), dict) else ""
    out = {"target": target, "indication_asked": indication_asked, "mesh": mesh or "",
           "indication_field": str(j.get("indication", "")), "verdict": str(j.get("verdict", "")),
           **{k: sc.get(k) for k in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]},
           "n_claims": len(claims), "register_ids": reg_ids, "integration_summary": flat(ices_sum),
           "notes": flat(j.get("notes", ""))}
    return out, claims, refs


# --------------------------------------------------------------------------- L0
def layer0(out, claims, refs):
    try:
        scf = [float(out[k]) for k in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]]
        in_range = all(0 <= x <= 6 for x in scf)
        band_ok = band(scf[4]) == out["verdict"]
    except (TypeError, ValueError):
        in_range, band_ok = False, False
    secs = {c["section"] for c in claims}
    empty = [s for s in SECTIONS if s not in secs]
    cited = {(r["kind"], (r["ident"] or r["raw"]).lower()) for r in refs if r["kind"] != "free_text"}
    reg = set()
    for rid in out["register_ids"]:
        for x in split_citation(rid):
            if x[2] != "free_text":
                reg.add((x[2], (x[3] or x[0]).lower()))
    n_in = len(cited & reg)
    frac = n_in / len(cited) if cited else None
    flag = []
    if not band_ok:
        flag.append("verdict_band")
    if not in_range:
        flag.append("score_range")
    if cited and frac < 0.5:
        flag.append("register_mismatch")
    return {"verdict_band_ok": band_ok, "scores_in_range": in_range, "empty_sections": empty, "n_cited": len(cited),
            "n_cited_in_register": n_in, "n_register_not_cited": len(reg - cited),
            "register_match_frac": None if frac is None else round(frac, 2), "flags": flag or ["ok"]}


# --------------------------------------------------------------------------- L2
def _get(http, source, key):
    c = http.get_cached(source, key)
    if c is None:
        return None, None
    st, body = c
    return st, (json.loads(body) if st == 200 and body else None)


def layer2(R, http, out, refs):
    """Adds status, gene_relation, title, pheno_mesh, detail, topic, best_disease_sim to every reference."""
    genes = R.genes
    target, asked = out["target"], out["mesh"]

    def mesh_sim(asked_id, m):
        m = R.scr2best(m)
        if m == asked_id:
            return 1.0
        return R.sim(asked_id, m)

    def gene_relation(symbols):
        if not symbols:
            return "unmapped"
        if target in symbols:
            return "this_gene"
        tg = genes.gene_groups(target)
        if tg and any(tg & genes.gene_groups(s) for s in symbols):
            return "related_gene"
        return "other_gene"

    def symbols_for_gene_ident(ident, source):
        ident = ident.strip()
        if ident.startswith("SYM:"):
            return genes.symbols_for_symbol(ident[4:])
        if re.match(r"^ENSG\d+", ident):
            return genes.symbols_for_id(ident.split(".")[0])
        if ident.startswith(("HGNC:", "NCBIGene:", "UniProt:")):
            return genes.symbols_for_id(ident)
        if ident.startswith("MGI:"):
            s = genes.symbols_for_id(ident)
            if s:
                return s
            ms, hs = R.mgi(ident)
            if hs:
                return {x for h in hs for x in genes.symbols_for_symbol(h)}
            if not ms:
                return set()
            return genes.symbols_for_symbol(ms) or {"mouse:" + ms}
        return genes.symbols_for_symbol(ident)

    for r in refs:
        kind, ident, src = r["kind"], r["ident"], r["source"]
        status, rel, title, pheno, detail = "unchecked", "n/a", "", [], ""
        topic, bsim = "", ""
        if r["record"] in ("search_page", "home_page", "list_page"):
            status = "not_a_record"
        elif kind == "free_text":
            status = "no_citation"
        elif kind == "omim":
            st, rec = _get(http, "omim", ident)
            if st is None:
                status = "unchecked"
            elif st != 200:
                status = "not_found"
            else:
                status = "moved" if rec["status"] in ("moved", "removed") else "resolved"
                title = rec["title"]
                syms = set(rec["gene_entry_symbols"]) | set(rec["phenotype_gene_symbols"])
                rel = gene_relation({x for s in syms for x in genes.symbols_for_symbol(s)} or syms)
                mims = [ident] if rec["prefix"] != "*" else [str(g["pheno_mim"]) for g in rec["gene_phenotypes"]
                                                              if g.get("pheno_mim")]
                for mm in mims:
                    pheno += sorted(R.mim2mesh(mm))
                if not pheno:
                    for mo in rec["mondo"]:
                        s2, orec = _get(http, "ols", mo)
                        if orec:
                            pheno += orec["mesh"]
                detail = f"prefix={rec['prefix']}"
        elif kind in ("pmid", "doi"):
            if kind == "pmid":
                st, rec = _get(http, "pubmed", ident)
            else:
                st, rec = _get(http, "doi", norm_doi(ident))
                if rec and rec.get("pmid"):
                    s3, prec = _get(http, "pubmed", rec["pmid"])
                    if prec:
                        rec = {**rec, "mesh": prec["mesh"], "pub_types": prec["pub_types"],
                               "abstract": rec["abstract"] or prec["abstract"]}
            if st is None:
                status = "unchecked"
            elif st != 200:
                status = "not_found"
            else:
                status = "retracted" if rec.get("retracted") else "resolved"
                title = rec.get("title", "") or ""
                rel = "gene_mentioned" if mentions_gene(title + " " + (rec.get("abstract") or ""),
                                                        genes.mention_terms(target)) else "gene_not_mentioned"
                pheno = [m["ui"] for m in rec.get("mesh", []) if R.is_disease_mesh(m["ui"])]
                pts = rec.get("pub_types", [])
                detail = "pubtypes=" + "|".join(pts)
                sims = [x for x in (mesh_sim(asked, p_) for p_ in pheno) if x is not None]
                best_s = max(sims) if sims else None
                bsim = f"{best_s:.3f}" if best_s is not None else ""
                has_text = bool(rec.get("abstract")) or bool(rec.get("mesh"))
                g_ok, d_ok = rel == "gene_mentioned", (best_s or 0) >= SIM_CUTOFF
                topic = ("gene+disease" if g_ok and d_ok else "gene" if g_ok else "disease" if d_ok
                         else "no_text" if not has_text else
                         "off_topic" if (best_s is None or best_s < 0.3) else "neither_related_disease")
        elif kind == "gene_page":
            syms = symbols_for_gene_ident(ident, src)
            status = "resolved" if syms else "unchecked"
            rel = gene_relation(syms)
            title = ",".join(sorted(syms))
            m_sym = re.search(r"/ENSG\d+-([A-Za-z0-9.-]+)", r["raw"])
            if m_sym and syms and not (genes.symbols_for_symbol(m_sym.group(1)) & syms):
                detail = "id_symbol_conflict:url_says=" + m_sym.group(1)
        elif kind == "pathway" and src == "reactome":
            members = R.reactome.get(ident)
            if members is None:
                status = "not_found"
            else:
                status = "resolved"
                tu = {u for u in genes.rec.get(target, {}).get("uniprot_ids", "").split("|") if u}
                rel = "gene_in_pathway" if tu & members else "gene_not_in_pathway"
        elif kind == "trait_page":
            st, rec = _get(http, "ols", ident)
            if st is None:
                status = "unchecked"
            elif rec is None:
                status = "not_found"
            else:
                status = "resolved"
                title = rec["label"]
                pheno = list(rec["mesh"])
                if not pheno:
                    for mo in rec["mondo"]:
                        s2, orec = _get(http, "ols", mo)
                        if orec:
                            pheno += orec["mesh"]
        r.update({"status": status, "gene_relation": rel, "resolved_title": (title or "")[:200],
                  "pheno_mesh": ",".join(sorted(set(pheno))), "detail": detail, "topic": topic,
                  "best_disease_sim": bsim})
    return refs


# --------------------------------------------------------------------------- L4
def layer4(R, out, refs):
    asked_m = out["mesh"]

    def mesh_sim(m):
        m = R.scr2best(m)
        if m == asked_m:
            return 1.0
        return R.sim(asked_m, m)

    by_claim = defaultdict(list)
    for r in refs:
        by_claim[r["claim_id"]].append(r)
    rank = {"only_wrong_gene_refs": 0, "matches_indication": 6, "related_disease_below_cutoff": 5,
            "phenotype_unmapped": 4, "gene_page_phenotype_unspecified": 3, "gene_only": 2, "no_checkable_ref": 1}
    res = {}
    for cid, rows in by_claim.items():
        usable = [x for x in rows if x["status"] in ("resolved", "retracted")
                  and x["gene_relation"] not in ("other_gene", "related_gene")]
        best, best_m, labels = None, "", []
        for x in usable:
            src, kind = x["source"], x["kind"]
            phen = [p for p in x["pheno_mesh"].split(",") if p]
            if phen:
                sims = [(mesh_sim(p), p) for p in phen]
                sims = [(s, p) for s, p in sims if s is not None]
                if sims:
                    s, p = max(sims)
                    if best is None or s > best:
                        best, best_m = s, p
                    labels.append("matches_indication" if s >= SIM_CUTOFF else "related_disease_below_cutoff")
                else:
                    labels.append("phenotype_unmapped")
            elif kind == "gene_page" and src in GENE_PHENO_PAGES:
                labels.append("gene_page_phenotype_unspecified")
            elif kind == "pathway" or src in GENE_ONLY_SOURCES:
                labels.append("gene_only")
            elif kind in ("pmid", "doi", "omim", "trait_page"):
                labels.append("phenotype_unmapped")
        if not labels and rows and all(x["gene_relation"] in ("other_gene", "related_gene")
                                       or x["status"] in ("not_a_record", "no_citation") for x in rows) \
                and any(x["gene_relation"] in ("other_gene", "related_gene") for x in rows):
            labels = ["only_wrong_gene_refs"]
        rel = max(labels, key=lambda z: rank[z]) if labels else "no_checkable_ref"
        res[cid] = {"relevance": rel, "best_sim": None if best is None else round(best, 3), "best_sim_mesh": best_m}
    return res


# --------------------------------------------------------------------------- L3 structured
class OTIndex:
    """Open Targets associations of the target, per datasource, with MeSH mappings (05_l3_structured)."""

    def __init__(self, R, rows):
        self.R = R
        self.rows = rows                       # None = could not be fetched; [] = no record
        self.by_source = defaultdict(list)
        for r in rows or []:
            ms, how = R.term_mesh(r["disease"]["id"])
            for ds in r["datasourceScores"]:
                if ds["id"] in EXCLUDED or ds["score"] <= 0:
                    continue
                self.by_source[ds["id"]].append((r["disease"]["id"], r["disease"]["name"], ms, how))

    def msim(self, a, m):
        return 1.0 if a == m or self.R.narrower(a, m) else self.R.sim(a, m)

    def best_match(self, asked, sources):
        best = (None, "", "")
        n = 0
        for s in sorted(sources):
            for did, nm, ms, how in self.by_source.get(s, []):
                n += 1
                for m in sorted(ms):
                    v = self.msim(asked, m)
                    if v is not None and (best[0] is None or v > best[0]):
                        best = (v, f"{did} {nm}", how + ("+narrower" if v == 1.0 and m != asked else ""))
        return n, best

    def top_diseases(self, sources, k=6):
        """10_l3_llm.top_diseases: top diseases by the best score among `sources` (excluded sources included as in
        the benchmark; SOURCE_MAP never names one)."""
        hits = []
        for r in self.rows or []:
            s = max([x["score"] for x in r["datasourceScores"] if x["id"] in sources] or [0])
            if s > 0:
                hits.append((s, r["disease"]["name"]))
        return [n for _, n in sorted(hits, reverse=True)[:k]], len(hits)


def layer3_structured(out, refs, ot):
    res = {}
    for i, r in enumerate(refs):
        if r["kind"] != "gene_page" or r["source"] not in SOURCE_MAP:
            continue
        srcs = SOURCE_MAP[r["source"]]
        if ot.rows is None:
            label, n, best = "unchecked", 0, (None, "", "")
        else:
            n, best = ot.best_match(out["mesh"], srcs)
            if n == 0:
                label = "db_has_no_record_for_gene"
            elif best[0] is None:
                label = "db_records_unmappable"
            elif best[0] >= SIM_CUTOFF:
                label = "db_supports_indication"
            else:
                label = "db_related_disease_only"
        res[i] = {"claim_id": r["claim_id"], "source": r["source"], "ident": r["ident"],
                  "id_repaired": int(r["gene_relation"] in ("other_gene", "related_gene")),
                  "ot_sources": "|".join(sorted(srcs)), "n_db_records": n,
                  "best_sim": f"{best[0]:.3f}" if best[0] is not None else "", "best_disease": best[1],
                  "mesh_via": best[2], "L3_label": label}
    return res


# --------------------------------------------------------------------------- tier (06_l5_draft)
def hgc_status(claims, l3s, l4):
    l4_match = {c for c, v in l4.items() if v["relevance"] == "matches_indication"}
    l3_match = {v["claim_id"] for v in l3s.values() if v["L3_label"] == "db_supports_indication"}
    l3_checked = {v["claim_id"] for v in l3s.values()}
    l4_checked = {c for c, v in l4.items() if v["relevance"] in ("matches_indication", "related_disease_below_cutoff")}
    hgc = [c["claim_id"] for c in claims if c["section"] == "HGC" and c["claim_id"] in l4]
    backed = any(c in l4_match or c in l3_match for c in hgc)
    checked = any(c in l3_checked or c in l4_checked for c in hgc)
    return "backed" if backed else ("checked_not_backed" if checked else "not_checkable")


# --------------------------------------------------------------------------- clean (14_clean)
ID_FIELD = {
    "ENSG": ("ensembl_gene_id", lambda v: v, "ensembl:"),
    "HGNC:": ("hgnc_id", lambda v: v, "hgnc:"),
    "UniProt:": ("uniprot_ids", lambda v: "UniProt:" + v, "uniprot:"),
    "MGI:": ("mgd_id", lambda v: v, "mgi:"),
    "NCBIGene:": ("entrez_id", lambda v: "NCBIGene:" + v, "ncbigene:"),
}


def _core(ident):
    for p in ("UniProt:", "NCBIGene:"):
        if ident.startswith(p):
            return ident[len(p):]
    return ident.split(".")[0]


def repair(ident, raw, target, genes):
    rec = genes.rec.get(target)
    if not rec:
        return None
    for pref, (col, render, fallback) in ID_FIELD.items():
        if ident.startswith(pref):
            val = rec.get(col, "").split("|")[0].strip()
            if not val:
                return None
            new = render(val)
            old_c, new_c = _core(ident), _core(new)
            url = raw.replace(old_c, new_c) if old_c in raw else ""
            m = re.search(r"/(ENSG\d+)-([A-Za-z0-9.-]+)", url)
            if m:
                url = url.replace(f"{m.group(1)}-{m.group(2)}", f"{m.group(1)}-{target}")
            return new, url or f"https://identifiers.org/{fallback}{new_c.replace('HGNC:', '')}"
    return None


def classify(r, target, genes):
    """-> (action, reason, clean_ident, clean_url)"""
    st, rel, kind = r["status"], r["gene_relation"], r["kind"]
    if st == "not_found":
        if kind == "trait_page":
            return "flag", "trait_id_not_resolved", r["ident"], r["raw"]
        return "remove", "does_not_exist", "", ""
    if st == "retracted":
        return "remove", "retracted", "", ""
    if st == "not_a_record":
        return "flag", "not_a_record", r["ident"], r["raw"]
    if st == "no_citation":
        return "flag", "free_text", "", ""
    if st == "moved":
        return "flag", "moved_record", r["ident"], r["raw"]
    if st == "unchecked":
        return "flag", "unchecked", r["ident"], r["raw"]
    if rel in ("other_gene", "related_gene"):
        if kind == "gene_page" and not r["ident"].startswith("SYM:"):
            fix = repair(r["ident"], r["raw"], target, genes)
            if fix:
                return "repair", "wrong_id_repaired", fix[0], fix[1]
        why = "names_another_gene" if r["ident"].startswith("SYM:") else (
            "omim_entry_of_another_gene" if kind == "omim" else "wrong_gene_not_repairable")
        return "remove", why, "", ""
    if rel == "gene_not_in_pathway":
        return "flag", "pathway_without_gene", r["ident"], r["raw"]
    if rel in ("this_gene", "gene_mentioned", "gene_in_pathway"):
        return "keep", "gene", r["ident"], r["raw"]
    if kind in ("pmid", "doi") and r["topic"] == "off_topic":
        return "flag", "probably_unrelated_paper", r["ident"], r["raw"]
    return "keep", "exists", r["ident"], r["raw"]

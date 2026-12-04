"""Database tools: look up identifiers in OMIM, PubMed, Crossref / doi.org, OpenAlex, OLS, Open Targets and MeSH.

Same requests, record layouts and cache keys as revision/item-03 (02_resolve.py, 05_l3_structured.ot_target,
12_l1_judge.mesh_records), restricted to the identifiers of one assessment.
"""
import hashlib
import json
import re
import xml.etree.ElementTree as ET

from . import config


def _h(batch):
    return hashlib.md5(",".join(batch).encode()).hexdigest()[:12]


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def norm_doi(d):
    d = d.strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    d = re.sub(r"(/full|/abstract|/pdf|/epdf|\.pdf|/fulltext)$", "", d)
    return d.rstrip(".);,")


def todo(http, source, ids):
    return [i for i in ids if http.get_cached(source, i) is None]


# --------------------------------------------------------------------------- OMIM
def resolve_omim(http, ids):
    key = config.key("OMIM_API_KEY")
    ids = todo(http, "omim", sorted(set(ids)))
    if not ids or not key or http.offline:
        return
    for batch in chunks(ids, 20):
        st, body = http.fetch("omim_batch", ",".join(batch), "https://api.omim.org/api/entry",
                              params={"mimNumber": ",".join(batch), "include": "geneMap,externalLinks",
                                      "format": "json", "apiKey": key})
        found = set()
        if st == 200:
            for x in json.loads(body)["omim"]["entryList"]:
                e = x["entry"]
                mim = str(e["mimNumber"])
                found.add(mim)
                gm = e.get("geneMap") or {}
                pm = [p["phenotypeMap"] for p in e.get("phenotypeMapList", []) or []]
                pm += [p["phenotypeMap"] for p in gm.get("phenotypeMapList", []) or []]
                el = e.get("externalLinks") or {}
                rec = {
                    "mim": mim, "prefix": e.get("prefix", ""), "status": e.get("status"),
                    "moved_to": e.get("movedTo"),
                    "title": (e.get("titles") or {}).get("preferredTitle", ""),
                    "gene_entry_symbols": [s for s in (gm.get("approvedGeneSymbols") or "").split(",") if s]
                    or [s.strip() for s in (gm.get("geneSymbols") or "").split(",")[:1] if s.strip()],
                    "phenotype_gene_symbols": sorted({s.strip() for p in pm if e.get("prefix") != "*"
                                                      for s in (p.get("approvedGeneSymbols") or "").split(",")
                                                      if s.strip()}),
                    "gene_phenotypes": [{"pheno_mim": p.get("phenotypeMimNumber"), "phenotype": p.get("phenotype")}
                                        for p in pm],
                    "mondo": ["MONDO_" + m.strip().split(":")[-1].zfill(7)
                              for m in (el.get("mondoIDs") or "").split(",") if m.strip()],
                }
                http.put("omim", mim, 200, json.dumps(rec))
        for mim in batch:
            if mim not in found and st == 200:
                http.put("omim", mim, 404, "")


# --------------------------------------------------------------------------- PubMed
def _text(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def resolve_pubmed(http, ids):
    key = config.key("NCBI_API_KEY")
    ids = todo(http, "pubmed", sorted(set(i for i in ids if i and i.isdigit())))
    if not ids or http.offline:
        return
    for batch in chunks(ids, 200):
        st, body = http.fetch("pubmed_batch", ",".join(batch[:3]) + f"...n={len(batch)}#{_h(batch)}",
                              "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                              data={"db": "pubmed", "id": ",".join(batch), "retmode": "xml",
                                    **({"api_key": key} if key else {})})
        if st != 200:
            continue
        root = ET.fromstring(body)
        found = set()
        for art in root.findall(".//PubmedArticle"):
            pmid = _text(art.find(".//MedlineCitation/PMID"))
            found.add(pmid)
            a = art.find(".//Article")
            year = _text(art.find(".//Article/Journal/JournalIssue/PubDate/Year")) or \
                _text(art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))[:4]
            rec = {
                "pmid": pmid,
                "title": _text(a.find("ArticleTitle")) if a is not None else "",
                "abstract": " ".join(_text(x) for x in art.findall(".//Abstract/AbstractText")),
                "journal": _text(art.find(".//Journal/Title")),
                "year": year,
                "pub_types": [_text(x) for x in art.findall(".//PublicationTypeList/PublicationType")],
                "mesh": [{"ui": x.find("DescriptorName").get("UI"), "name": _text(x.find("DescriptorName")),
                          "major": x.find("DescriptorName").get("MajorTopicYN") == "Y",
                          "qual": [_text(q) for q in x.findall("QualifierName")]}
                         for x in art.findall(".//MeshHeadingList/MeshHeading")],
                "retracted": any(c.get("RefType") == "RetractionIn"
                                 for c in art.findall(".//CommentsCorrectionsList/CommentsCorrections")),
            }
            http.put("pubmed", pmid, 200, json.dumps(rec))
        for pmid in batch:
            if pmid not in found:
                http.put("pubmed", pmid, 404, "")


# --------------------------------------------------------------------------- DOIs
def _abstract(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def resolve_doi(http, ids):
    """Crossref first; if Crossref has no record, the DOI registry itself (doi.org handle API). Only a DOI unknown
    to doi.org is labelled not found."""
    ids = todo(http, "doi", sorted(set(norm_doi(i) for i in ids if i)))
    if http.offline:
        return
    for d in ids:
        st2, body2 = http.fetch("crossref", d, "https://api.crossref.org/works/" + d)
        if st2 == 200:
            m = json.loads(body2)["message"]
            rec = {"doi": d, "source": "crossref", "title": " ".join(m.get("title") or []),
                   "year": ((m.get("issued") or {}).get("date-parts") or [[None]])[0][0],
                   "type": m.get("type"), "pmid": "", "retracted": False,
                   "abstract": re.sub(r"<[^>]+>", " ", m.get("abstract") or "")}
            http.put("doi", d, 200, json.dumps(rec))
        elif st2 in (404, 410):
            st3, body3 = http.fetch("doi_handle", d, "https://doi.org/api/handles/" + d)
            code = json.loads(body3).get("responseCode") if st3 == 200 and body3 else None
            if code == 1:
                http.put("doi", d, 200, json.dumps({"doi": d, "source": "doi.org", "title": "", "year": None,
                                                    "type": "registered_non_crossref", "pmid": "",
                                                    "retracted": False, "abstract": ""}))
            elif code == 100 or st3 == 404:
                http.put("doi", d, 404, "")


def enrich_doi(http, ids):
    """For DOIs found via Crossref/doi.org: abstract + PubMed ID from OpenAlex (keyed), then the PubMed records
    (MeSH, publication types) for those PubMed IDs."""
    if http.offline:
        return
    key = config.key("OPENALEX_API_KEY")
    recs = {}
    for d in sorted(set(norm_doi(i) for i in ids if i)):
        c = http.get_cached("doi", d)
        if c and c[0] == 200 and c[1]:
            recs[d] = json.loads(c[1])
    need = sorted(d for d, r in recs.items() if r.get("source") != "openalex" and not r.get("enriched"))
    for batch in chunks(need, 50):
        safe = [d for d in batch if "|" not in d and "," not in d]
        params = {"filter": "doi:" + "|".join(safe), "per-page": 50,
                  "select": "doi,title,publication_year,ids,is_retracted,abstract_inverted_index"}
        if key:
            params["api_key"] = key
        st, body = http.fetch("openalex_batch_keyed", f"{batch[0]}...n={len(batch)}#{_h(batch)}",
                              "https://api.openalex.org/works", params=params)
        got = {}
        if st == 200:
            for w in json.loads(body).get("results", []):
                got[norm_doi(w.get("doi") or "")] = w
        for d in batch:
            r = recs[d]
            w = got.get(d)
            if w:
                r["pmid"] = ((w.get("ids") or {}).get("pmid") or "").rsplit("/", 1)[-1]
                r["abstract"] = r.get("abstract") or _abstract(w.get("abstract_inverted_index"))
                r["title"] = r.get("title") or w.get("title") or ""
                r["retracted"] = bool(w.get("is_retracted")) or r.get("retracted", False)
            r["enriched"] = st == 200
            http.put("doi", d, 200, json.dumps(r))
    resolve_pubmed(http, [r.get("pmid") for r in recs.values() if r.get("pmid")])


# --------------------------------------------------------------------------- OLS (EFO / MONDO -> MeSH)
def resolve_ols(http, ids):
    ids = todo(http, "ols", sorted(set(ids)))
    if http.offline:
        return
    for t in ids:
        onto = t.split("_")[0].split(":")[0].lower()
        obo = t.replace(":", "_")
        if onto not in ("efo", "mondo", "orphanet", "hp", "doid", "go", "ncit"):
            onto = "efo"
        st, body = http.fetch("ols_raw", obo, f"https://www.ebi.ac.uk/ols4/api/ontologies/{onto}/terms",
                              params={"obo_id": obo.replace("_", ":", 1)})
        rec = None
        if st == 200:
            terms = (json.loads(body).get("_embedded") or {}).get("terms") or []
            if terms:
                tt = terms[0]
                xr = (tt.get("annotation") or {}).get("database_cross_reference") or []
                xr += [f"{x.get('database')}:{x.get('id')}" for x in (tt.get("obo_xref") or []) if x.get("database")]
                rec = {"id": obo, "label": tt.get("label"), "obsolete": tt.get("is_obsolete", False),
                       "mesh": sorted({x.split(":", 1)[1] for x in xr if x.upper().startswith("MESH:")}),
                       "mondo": sorted({x.replace(":", "_") for x in xr if x.upper().startswith("MONDO:")})}
        if st is None:
            continue                       # network failure: leave uncached so it is retried next time
        http.put("ols", t, 200 if rec else 404, json.dumps(rec) if rec else "")


# --------------------------------------------------------------------------- Open Targets
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
OT_Q = """query q($id:String!, $i:Int!) { target(ensemblId:$id) { approvedSymbol
  associatedDiseases(page:{index:$i,size:3000}) { count rows { disease { id name }
  datasourceScores { id score } } } } }"""


def ot_target(http, ensg):
    """All associated diseases for a target (all pages), cached per page. None = could not be fetched."""
    rows, i = [], 0
    while True:
        st, body = http.fetch("opentargets", f"{ensg}#p{i}", OT_URL,
                              data=json.dumps({"query": OT_Q, "variables": {"id": ensg, "i": i}}),
                              headers={"Content-Type": "application/json"})
        if st != 200:
            return None
        d = json.loads(body).get("data", {}).get("target")
        if not d:
            return []
        ad = d["associatedDiseases"]
        rows += ad["rows"]
        if len(rows) >= ad["count"] or not ad["rows"]:
            return rows
        i += 1


# --------------------------------------------------------------------------- MeSH definitions (judge agent)
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def mesh_records(http, ids):
    """MeSH descriptor id -> {scope, entry} from NCBI E-utilities (cached)."""
    key, out = config.key("NCBI_API_KEY"), {}
    for d in sorted(ids):
        p = {"db": "mesh", "term": f"{d}[MHUI]", "retmode": "json"}
        if key:
            p["api_key"] = key
        st, b = http.fetch("eutils", f"mesh_esearch:{d}", EUTILS + "esearch.fcgi", params=p)
        uids = json.loads(b)["esearchresult"]["idlist"] if st == 200 else []
        uid = next((u for u in uids if u.startswith("68") or len(uids) == 1), uids[0] if uids else None)
        if not uid:
            continue
        p = {"db": "mesh", "id": uid, "retmode": "json"}
        if key:
            p["api_key"] = key
        st, b = http.fetch("eutils", f"mesh_esummary:{uid}", EUTILS + "esummary.fcgi", params=p)
        if st != 200:
            continue
        r = json.loads(b)["result"][uid]
        if r.get("ds_meshui") != d:
            continue
        out[d] = {"scope": r.get("ds_scopenote", "").strip(), "entry": r.get("ds_meshterms", [])[:8]}
    return out

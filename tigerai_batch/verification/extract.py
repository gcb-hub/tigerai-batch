"""Split an assessment into claims and individual references (item-03 01_extract.py, unchanged logic).

route_url() returns (source, kind, ident, record):
  kind   = what the reference points to (pmid, doi, omim, gene_page, trait_page, ...)
  ident  = the identifier to look up
  record = record | search_page | home_page | list_page | free_text
"""
import re
from urllib.parse import urlparse, parse_qs, unquote

URL_RE = re.compile(r"https?://[^\s;,<>\"'\]]+")
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s;,<>\"]+)", re.I)
PMID_RE = re.compile(r"PMIDs?\s*[:#]?\s*((?:\d{5,9}(?:\s*(?:,|;|and|&)\s*(?:PMID\s*[:#]?\s*)?)?)+)", re.I)
PMC_RE = re.compile(r"\bPMC\d{5,9}\b")
OMIM_TXT_RE = re.compile(r"\b(?:OMIM|MIM)\s*[#*%+:]?\s*#?(\d{6})\b")


def clean_url(u):
    u = u.rstrip(".").rstrip(":")
    while u.endswith(")") and u.count("(") < u.count(")"):   # drop unbalanced closing brackets
        u = u[:-1].rstrip(".")
    return u


def route_url(u):
    """Return (source, kind, ident, record)."""
    p = urlparse(u)
    host = p.netloc.lower().replace("www.", "")
    path = unquote(p.path)
    q = parse_qs(p.query)
    frag = p.fragment
    segs = [s for s in path.split("/") if s]

    def qv(*names):
        for n in names:
            if n in q:
                return q[n][0]
        return None

    # ---- literature
    if host == "pubmed.ncbi.nlm.nih.gov":
        if segs and segs[0].isdigit():
            return "pubmed", "pmid", segs[0], "record"
        return "pubmed", "search", None, "search_page"
    if host in ("ncbi.nlm.nih.gov",) and len(segs) >= 2 and segs[0] == "pubmed" and segs[1].isdigit():
        return "pubmed", "pmid", segs[1], "record"
    m = re.search(r"(PMC\d+)", u)
    if m and ("ncbi.nlm.nih.gov" in host or "europepmc" in host):
        return "pmc", "pmcid", m.group(1), "record"
    if host in ("doi.org", "dx.doi.org"):
        return "doi", "doi", path.lstrip("/"), "record"
    if host == "nature.com" and len(segs) >= 2 and segs[0] == "articles":
        return "doi", "doi", "10.1038/" + segs[1], "record"
    m = re.search(r"/doi/(?:full/|abs/|pdf/|epdf/)?(10\.\d{4,9}/[^?#]+)", path)
    if m:
        return "doi", "doi", m.group(1), "record"
    m = DOI_RE.search(path)
    if m and host not in ("ebi.ac.uk",):
        return "doi", "doi", m.group(1), "record"
    if host == "ncbi.nlm.nih.gov" and segs[:1] == ["books"] and len(segs) >= 2:
        return "ncbi_books", "book", segs[1], "record"

    # ---- OMIM
    if host == "omim.org":
        if len(segs) >= 2 and segs[0] == "entry" and segs[1].isdigit():
            return "omim", "omim", segs[1], "record"
        return "omim", "search", None, "search_page" if p.query else "home_page"

    # ---- GWAS Catalog
    if host == "ebi.ac.uk" and segs[:1] == ["gwas"]:
        if len(segs) >= 3 and segs[1] == "genes":
            return "gwas", "gene_page", "SYM:" + segs[2], "record"
        if len(segs) >= 3 and segs[1] == "studies":
            return "gwas", "gwas_study", segs[2], "record"
        if len(segs) >= 3 and segs[1] == "efotraits":
            return "gwas", "trait_page", segs[2], "record"
        if len(segs) >= 3 and segs[1] == "variants":
            return "gwas", "variant_page", segs[2], "record"
        if len(segs) >= 3 and segs[1] == "publications":
            return "pubmed", "pmid", segs[2], "record"
        return "gwas", "search", None, "search_page" if (p.query or "search" in segs) else "home_page"

    # ---- Open Targets
    if host in ("genetics.opentargets.org", "platform.opentargets.org"):
        if len(segs) >= 2 and segs[0] == "gene":
            return "opentargets", "gene_page", segs[1], "record"
        if len(segs) >= 2 and segs[0] == "target":
            return "opentargets", "gene_page", segs[1], "record"
        if len(segs) >= 3 and segs[0] == "evidence":
            return "opentargets", "gene_trait", segs[1] + "|" + segs[2], "record"
        if len(segs) >= 2 and segs[0] == "study":
            return "opentargets", "gwas_study", segs[1], "record"
        if len(segs) >= 2 and segs[0] in ("trait", "disease"):
            return "opentargets", "trait_page", segs[1], "record"
        if len(segs) >= 2 and segs[0] == "variant":
            return "opentargets", "variant_page", segs[1], "record"
        return "opentargets", "search", None, "search_page" if p.query else "home_page"

    # ---- gene-level resources (identity check by URL id)
    gene_rules = [
        ("gtexportal.org", r"/gene/([^/?#]+)", "gtex"),
        ("genebass.org", r"/gene/([^/?#]+)", "genebass"),
        ("gnomad.broadinstitute.org", r"/gene/([^/?#]+)", "gnomad"),
        ("depmap.org", r"/gene/([^/?#]+)", "depmap"),
        ("search.clinicalgenome.org", r"/genes/([^/?#]+)", "clingen"),
        ("search.thegencc.org", r"/genes/([^/?#]+)", "gencc"),
        ("monarchinitiative.org", r"/gene/([^/?#]+)", "monarch"),
        ("ebi.ac.uk", r"/gxa/(?:sc/)?genes/([^/?#]+)", "expression_atlas"),
        ("ncbi.nlm.nih.gov", r"^/gene/(\d+)", "ncbi_gene"),
        ("cancer.sanger.ac.uk", r"/census/gene/([^/?#]+)", "cosmic"),
        ("mousephenotype.org", r"/data/genes/([^/?#]+)", "impc"),
        ("informatics.jax.org", r"/marker/([^/?#]+)", "mgi"),
        ("uniprot.org", r"/uniprot(?:kb)?/([A-Z0-9]{6,10})", "uniprot"),
        ("amigo.geneontology.org", r"/gene_product/UniProtKB:([A-Z0-9]+)", "go"),
        ("string-db.org", r"/network/9606\.(ENS[GP]\d+)", "string"),
        ("panelapp.genomicsengland.co.uk", r"/gene/([^/?#]+)", "panelapp"),
        ("ebi.ac.uk", r"/gene2phenotype/gene/([^/?#]+)", "gene2phenotype"),
    ]
    for h, rx, src in gene_rules:
        if host.endswith(h):
            m = re.search(rx, path)
            if m:
                ident = m.group(1)
                if src == "ncbi_gene":
                    ident = "NCBIGene:" + ident
                elif src in ("uniprot", "go"):
                    ident = "UniProt:" + ident
                return src, "gene_page", ident, "record"
    if host.endswith("proteinatlas.org"):
        m = re.search(r"/(ENSG\d+)(?:-([^/?#]+))?", path)
        if m:
            return "hpa", "gene_page", m.group(1), "record"
    if host.endswith("ensembl.org"):
        g = qv("g")
        if g:
            return "ensembl", "gene_page", g, "record"
    if host.endswith("intogen.org"):
        g = qv("gene")
        if g:
            return "intogen", "gene_page", "SYM:" + g, "record"
    if host.endswith("cancer.sanger.ac.uk"):
        g = qv("ln", "genome", "gene")
        if g:
            return "cosmic", "gene_page", "SYM:" + g, "record"
        return "cosmic", "list", None, "list_page"
    if host.endswith("thebiogrid.org"):
        if segs and segs[0].isdigit():
            return "biogrid", "gene_page_unmapped", "BioGRID:" + segs[0], "record"
    if host.endswith("ncbi.nlm.nih.gov") and segs[:1] == ["clinvar"]:
        if len(segs) >= 3 and segs[1] == "variation":
            return "clinvar", "clinvar_variant", segs[2], "record"
        return "clinvar", "search", None, "search_page" if p.query else "home_page"

    # ---- pathway / ontology terms (gene-agnostic records)
    if host.endswith("reactome.org"):
        m = re.search(r"(R-HSA-\d+)", u)
        if m:
            return "reactome", "pathway", m.group(1), "record"
    if "GO:" in u and ("QuickGO" in u or "amigo" in host):
        m = re.search(r"(GO:\d{7})", u)
        return "go", "go_term", m.group(1) if m else None, "record"

    # ---- generic search / home detection
    if any(k in q for k in ("q", "query", "term", "search", "searchTerm", "keywords")) or "search" in path.lower():
        return host, "search", None, "search_page"
    if not segs:
        return host, "home", None, "home_page"
    return host, "other_url", u, "record"


def split_citation(cit):
    """Return a list of (raw, source, kind, ident, record) for every reference in a citation string."""
    refs, seen = [], set()
    text = cit or ""
    for u in URL_RE.findall(text):
        u = clean_url(u)
        r = route_url(u)
        key = (r[1], r[2] or u)
        if key not in seen:
            seen.add(key)
            refs.append((u,) + r)
    text_wo_urls = URL_RE.sub(" ", text)
    for m in PMID_RE.finditer(text_wo_urls):
        for pmid in re.findall(r"\d{5,9}", m.group(1)):
            if ("pmid", pmid) not in seen:
                seen.add(("pmid", pmid))
                refs.append(("PMID:" + pmid, "pubmed", "pmid", pmid, "record"))
    for m in PMC_RE.finditer(text_wo_urls):
        if ("pmcid", m.group(0)) not in seen:
            seen.add(("pmcid", m.group(0)))
            refs.append((m.group(0), "pmc", "pmcid", m.group(0), "record"))
    for m in DOI_RE.finditer(text_wo_urls):
        d = m.group(1).rstrip(".")
        if ("doi", d) not in seen:
            seen.add(("doi", d))
            refs.append(("doi:" + d, "doi", "doi", d, "record"))
    for m in OMIM_TXT_RE.finditer(text_wo_urls):
        if ("omim", m.group(1)) not in seen:
            seen.add(("omim", m.group(1)))
            refs.append(("OMIM:" + m.group(1), "omim", "omim", m.group(1), "record"))
    if not refs:
        refs.append((text.strip()[:200], "none", "free_text", None, "free_text"))
    return refs

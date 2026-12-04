"""Reference data for the verification workflow (built by build_reference.py). Loaded once per process."""
import csv
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .text import norm_name

_lock = threading.Lock()
_ref = None


def ref():
    """The process-wide Reference object (lazy; thread-safe)."""
    global _ref
    with _lock:
        if _ref is None:
            _ref = Reference(config.DATA_DIR)
        return _ref


class GeneIndex:
    """Maps any gene identifier seen in citations to HGNC approved symbol(s) (item-03 common.GeneIndex)."""

    def __init__(self, path):
        self.by_symbol, self.by_alias, self.by_id, self.rec = {}, {}, {}, {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["status"] != "Approved":
                    continue
                s = r["symbol"]
                self.rec[s] = {k: r[k] for k in ("symbol", "hgnc_id", "entrez_id", "ensembl_gene_id", "uniprot_ids",
                                                 "mgd_id", "omim_id", "alias_symbol", "prev_symbol", "gene_group_id")}
                self.by_symbol[s.upper()] = s
                for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
                    if a:
                        self.by_alias.setdefault(a.upper(), set()).add(s)

                def add(key):
                    self.by_id.setdefault(key, set()).add(s)
                add(r["hgnc_id"])
                if r["entrez_id"]:
                    add("NCBIGene:" + r["entrez_id"])
                if r["ensembl_gene_id"]:
                    add(r["ensembl_gene_id"])
                for u in r["uniprot_ids"].split("|"):
                    if u:
                        add("UniProt:" + u)
                for m in r["mgd_id"].split("|"):
                    if m:
                        add(m)
                for o in r["omim_id"].split("|"):
                    if o:
                        add("OMIM:" + o)

    def symbols_for_symbol(self, sym):
        u = sym.upper()
        if u in self.by_symbol:
            return {self.by_symbol[u]}
        return set(self.by_alias.get(u, set()))

    def symbols_for_id(self, key):
        return set(self.by_id.get(key, set()))

    def gene_groups(self, sym):
        r = self.rec.get(sym)
        return set(g for g in (r["gene_group_id"].split("|") if r else []) if g)

    def mention_terms(self, sym):
        r = self.rec.get(sym)
        terms = {sym}
        if r:
            for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
                if len(a) >= 3:
                    terms.add(a)
        return terms


class Reference:
    def __init__(self, data_dir: Path):
        data_dir = Path(data_dir)
        self.dir = data_dir
        self.genes = GeneIndex(data_dir / "hgnc_complete_set.txt")
        self.reactome = {}
        with open(data_dir / "reactome_human_uniprot2pathway.tsv") as f:
            for line in f:
                u, pw, _ = line.rstrip("\n").split("\t")
                self.reactome.setdefault(pw, set()).add(u)
        self._db_path = data_dir / "verify_ref.sqlite"
        self._local = threading.local()
        ids = (data_dir / "sim_ids.txt").read_text().split()
        self._sim_idx = {x: i for i, x in enumerate(ids)}
        self._sim = np.load(data_dir / "sim.npy", mmap_mode="r")

    # ------------------------------------------------------------------ sqlite (one connection per thread)
    @property
    def db(self):
        c = getattr(self._local, "db", None)
        if c is None:
            c = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True, check_same_thread=False)
            self._local.db = c
        return c

    # ------------------------------------------------------------------ MeSH
    @lru_cache(maxsize=200000)
    def mesh_trees(self, d):
        return tuple(r[0] for r in self.db.execute("SELECT tree FROM mesh_tree WHERE id=? ORDER BY rowid", (d,)))

    @lru_cache(maxsize=200000)
    def mesh_name(self, d):
        r = self.db.execute("SELECT name FROM mesh_name WHERE id=?", (d,)).fetchone()
        return r[0] if r else None

    @lru_cache(maxsize=50000)
    def mesh_by_tree(self, t):
        r = self.db.execute("SELECT id FROM mesh_tree WHERE tree=?", (t,)).fetchone()
        return r[0] if r else None

    @lru_cache(maxsize=200000)
    def scr2best(self, m):
        """item-03 read column 2 of mesh_scr_to_best.tsv.gz ('preferredMappedTo' / 'mappedTo') instead of the
        descriptor. config.SCR_COMPAT keeps that behaviour so live labels match the released benchmark labels."""
        r = self.db.execute("SELECT col1, main FROM mesh_scr WHERE scr=?", (m,)).fetchone()
        if not r:
            return m
        return r[0] if config.SCR_COMPAT else r[1]

    @lru_cache(maxsize=100000)
    def mesh_ids_by_norm(self, name):
        return frozenset(r[0] for r in self.db.execute("SELECT id FROM mesh_vocab WHERE name_norm=?",
                                                       (norm_name(name),)))

    def is_disease_mesh(self, m):
        return any(t.startswith(("C", "F03")) for t in self.mesh_trees(m))

    def narrower(self, a, m):
        """m sits below the asked term a in the MeSH tree."""
        return any(tm.startswith(ta + ".") for ta in self.mesh_trees(a) for tm in self.mesh_trees(m))

    def tree_path(self, t):
        parts = t.split(".")
        return " > ".join(self.mesh_name(self.mesh_by_tree(".".join(parts[:i + 1])) or "") or "?"
                          for i in range(len(parts)))

    # ------------------------------------------------------------------ similarity (Minikel sim.tsv.gz)
    def sim(self, a, b):
        """sim[(asked, other)] as item-03 common.load_similarity: (a, a) = 1.0, otherwise the matrix value or None."""
        if a == b:
            return 1.0
        i, j = self._sim_idx.get(a), self._sim_idx.get(b)
        if i is None or j is None:
            return None
        v = int(self._sim[i, j])
        return None if v == 65535 else v / 1000.0

    # ------------------------------------------------------------------ MGI, OMIM, ontology
    @lru_cache(maxsize=50000)
    def mgi(self, mgi_id):
        r = self.db.execute("SELECT mouse_symbol, human_symbols FROM mgi WHERE mgi_id=?", (mgi_id,)).fetchone()
        if not r:
            return None, set()
        return (r[0] or None), set(x for x in r[1].split("|") if x)

    @lru_cache(maxsize=50000)
    def mim2mesh(self, mim):
        return frozenset(r[0] for r in self.db.execute("SELECT mesh FROM mim_mesh WHERE mim=?", (mim,)))

    @lru_cache(maxsize=200000)
    def term_mesh(self, tid):
        """(mesh ids, how) for an ontology term (item-03 05_l3_structured.term_mesh; the walk is precomputed by
        build_reference.py, the supplementary-concept mapping is applied here)."""
        r = self.db.execute("SELECT how, raw_mesh FROM onto_mesh WHERE term=?", (tid,)).fetchone()
        if not r or r[0] == "unmapped":
            return frozenset(), "unmapped"
        return frozenset(self.scr2best(m) for m in r[1].split("|") if m), r[0]

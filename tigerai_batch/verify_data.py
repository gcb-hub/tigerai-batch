"""Reference data for the verification workflow: download once from the TigerAI public bucket, check, unpack."""
from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

DATA_VERSION = "1.0"
ARCHIVE = f"tigerai_verification_data_v{DATA_VERSION}.tar.gz"
URL = f"https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/{ARCHIVE}"
SHA256 = "0ac191c896cf4ac4a2418f0e2daa609f7afed2b711b2e2b6541bf8bfe2d3eb12"
FILES = ["verify_ref.sqlite", "sim.npy", "sim_ids.txt", "hgnc_complete_set.txt", "reactome_human_uniprot2pathway.tsv"]


def cache_root() -> Path:
    return Path(os.environ.get("TIGERAI_CACHE_DIR") or Path.home() / ".cache" / "tigerai-batch")


def default_dir() -> Path:
    env = os.environ.get("TIGERAI_VERIFY_DATA")
    return Path(env) if env else cache_root() / f"verification-data-v{DATA_VERSION}"


def present(d: Path) -> bool:
    return all((d / f).exists() for f in FILES)


def ensure(d: Path | None = None, log=print) -> Path:
    """Return the data directory, downloading and unpacking the archive (~70 MB) the first time."""
    d = Path(d) if d else default_dir()
    if present(d):
        return d
    d.mkdir(parents=True, exist_ok=True)
    tmp = d.parent / (ARCHIVE + ".part")
    log(f"downloading the verification reference data (v{DATA_VERSION}) from {URL} ...")
    h = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            got += len(chunk)
            if total and sys.stderr.isatty():
                print(f"\r  {got / 2**20:.0f}/{total / 2**20:.0f} MB", end="", file=sys.stderr)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    if h.hexdigest() != SHA256:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {ARCHIVE}; try again")
    with tarfile.open(tmp, "r:gz") as t:
        for m in t.getmembers():                         # only plain files, no paths outside the directory
            name = Path(m.name).name
            if not m.isfile() or name != m.name.split("/")[-1] or name.startswith("."):
                continue
            m.name = name
            t.extract(m, d)
    tmp.unlink()
    if not present(d):
        raise SystemExit(f"{ARCHIVE} did not contain the expected files")
    log(f"reference data ready in {d}")
    return d

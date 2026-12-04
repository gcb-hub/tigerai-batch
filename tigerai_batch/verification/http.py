"""HTTP access with a sqlite cache (same table layout and keys as revision/item-03/cache/http_cache.sqlite).

Every stored response keeps its retrieval time. Live mode re-fetches records older than
config.HTTP_CACHE_MAX_AGE_DAYS. Offline mode (used by the regression test against the benchmark cache) never
touches the network: a record that is not cached is treated exactly like one that could not be fetched.
"""
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

from . import config

USER_AGENT = "TIGERai-verification/1.0 (academic research service; https://www.tigerai.bio)"
MIN_INTERVAL = {"omim": 0.6, "omim_batch": 0.6, "pubmed": 0.12, "pubmed_batch": 0.12, "openalex": 0.12,
                "openalex_batch_keyed": 0.12, "crossref": 0.25, "doi_handle": 0.1, "ols": 0.12, "ols_raw": 0.12,
                "opentargets": 0.15, "eutils": 0.12}
_throttle_lock = threading.Lock()
_init_lock = threading.Lock()
_last = {}


class Http:
    def __init__(self, cache_path=None, offline=False, max_age_days=None, readonly=False):
        self.path = str(cache_path or config.HTTP_CACHE)
        self.offline = offline
        self.readonly = readonly or offline
        self.max_age = None if offline else timedelta(days=max_age_days if max_age_days is not None
                                                      else config.HTTP_CACHE_MAX_AGE_DAYS)
        if self.readonly:
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False, timeout=30)
        else:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
            # several threads / processes may open a new cache at once: switching to WAL needs a moment alone
            with _init_lock:
                for attempt in range(20):
                    try:
                        self.db.execute("PRAGMA journal_mode=WAL")
                        self.db.execute("CREATE TABLE IF NOT EXISTS cache (source TEXT, key TEXT, status INTEGER, "
                                        "body TEXT, fetched_at TEXT, PRIMARY KEY (source, key))")
                        self.db.commit()
                        break
                    except sqlite3.OperationalError:
                        if attempt == 19:
                            raise
                        time.sleep(0.5)
        self._lock = threading.Lock()
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self.n_fetched = 0

    def close(self):
        try:
            self.db.close()
        except Exception:                                                     # noqa: BLE001
            pass

    # ------------------------------------------------------------------ cache
    def get_cached(self, source, key):
        with self._lock:
            r = self.db.execute("SELECT status, body, fetched_at FROM cache WHERE source=? AND key=?",
                                (source, key)).fetchone()
        if not r:
            return None
        if self.max_age is not None and r[2]:
            try:
                if datetime.now() - datetime.strptime(r[2], "%Y-%m-%dT%H:%M:%S") > self.max_age:
                    return None
            except ValueError:
                pass
        return r[0], r[1]

    def put(self, source, key, status, body):
        if self.readonly:
            return
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)",
                            (source, key, status, body, time.strftime("%Y-%m-%dT%H:%M:%S")))
            self.db.commit()

    def fetched_at(self, source, key):
        with self._lock:
            r = self.db.execute("SELECT fetched_at FROM cache WHERE source=? AND key=?", (source, key)).fetchone()
        return r[0] if r else None

    # ------------------------------------------------------------------ network
    def _throttle(self, source):
        gap = MIN_INTERVAL.get(source, 0.2)
        with _throttle_lock:
            dt = time.time() - _last.get(source, 0)
            wait = gap - dt if dt < gap else 0
            _last[source] = time.time() + wait
        if wait > 0:
            time.sleep(wait)

    def fetch(self, source, key, url, params=None, data=None, retries=4, headers=None, timeout=60):
        """Fetch once; cache 200/404/410 responses. `key` is what the cache is keyed on (never an API key)."""
        hit = self.get_cached(source, key)
        if hit is not None:
            return hit
        if self.offline:
            return None, None
        for attempt in range(retries):
            self._throttle(source)
            try:
                if data is not None:
                    resp = self.s.post(url, params=params, data=data, timeout=timeout, headers=headers)
                else:
                    resp = self.s.get(url, params=params, timeout=timeout, headers=headers)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            self.n_fetched += 1
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + 1)
                continue
            if resp.status_code in (200, 404, 410):
                self.put(source, key, resp.status_code, resp.text)
            return resp.status_code, resp.text
        return None, None

"""Client minimal pour l'API JeuxDeMots, avec cache disque (indispensable pour
une inférence < 1 s et pour ne pas surcharger le serveur du LIRMM)."""
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://jdm-api.demo.lirmm.fr/v0"
CACHE_PATH = Path(__file__).resolve().parent.parent / "cache" / "jdm.sqlite"


class JDM:
    def __init__(self, cache_path: Path = CACHE_PATH, timeout: float = 20.0):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (url TEXT PRIMARY KEY, body TEXT)")
        self._lock = threading.Lock()
        self.timeout = timeout

    def _get(self, path: str, params: dict | None = None, refresh_missing: bool = False):
        url = API + path
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        with self._lock:
            row = self._db.execute("SELECT body FROM cache WHERE url=?", (url,)).fetchone()
        if row is not None and not (refresh_missing and row[0] == "null"):
            return json.loads(row[0])
        data = self._fetch(url)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (url, json.dumps(data)))
            self._db.commit()
        return data

    def _fetch(self, url: str, retries: int = 3):
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                # L'API renvoie un 500 dont le corps contient "status_code": 404
                # pour un terme inconnu : on met aussi l'absence en cache.
                try:
                    body = json.loads(e.read().decode("utf-8"))
                except ValueError:
                    body = {}
                if e.code in (404, 422) or body.get("status_code") == 404:
                    # Sous charge le serveur répond parfois « not found » à tort :
                    # on ne conclut à l'absence qu'après `retries` réponses identiques.
                    if attempt == retries - 1:
                        return None
                elif attempt == retries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == retries - 1:
                    raise
            time.sleep(2 ** attempt)

    @staticmethod
    def _q(name: str) -> str:
        return urllib.parse.quote(name, safe="")

    def node(self, name: str, refresh_missing: bool = False):
        """Nœud JDM du terme, ou None s'il n'existe pas.

        refresh_missing=True réinterroge l'API si l'absence est en cache
        (utile après une période de surcharge du serveur)."""
        return self._get(f"/node_by_name/{self._q(name)}", refresh_missing=refresh_missing)

    def relations_from(self, name: str, types_ids=None, min_weight=1, limit=None):
        params = {"min_weight": min_weight}
        if types_ids is not None:
            params["types_ids"] = list(types_ids)
        if limit:
            params["limit"] = limit
        return self._get(f"/relations/from/{self._q(name)}", params)

    def relations_to(self, name: str, types_ids=None, min_weight=1, limit=None, without_nodes=False):
        params = {"min_weight": min_weight}
        if types_ids is not None:
            params["types_ids"] = list(types_ids)
        if limit:
            params["limit"] = limit
        if without_nodes:
            params["without_nodes"] = "true"
        return self._get(f"/relations/to/{self._q(name)}", params)

    def relations_between(self, a: str, b: str):
        return self._get(f"/relations/from/{self._q(a)}/to/{self._q(b)}")

    def relation_types(self):
        return self._get("/relations_types")

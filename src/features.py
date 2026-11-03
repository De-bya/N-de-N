"""Signatures JDM des termes et pseudo-embeddings des formes « A de B ».

Une signature est un vecteur creux {trait: poids} construit à partir de JDM :
  lex:  le terme lui-même (et son lemme)
  isa:  hyperonymes (r_isa)                          -> « H » de l'article
  sem:  types sémantiques _INFO-SEM-*, _PROP-*       -> « SST » (via r_infopot)
  pos:  catégorie, genre, nombre (r_pos)
  in:/out:  nombre de relations typées entrantes / sortantes -> « TRT »
Le vecteur d'une forme « A de B » concatène les signatures de A et de B
(préfixes A| et B|), les relations directes A->B et B->A dans JDM (AB|, BA|)
et les traits de définitude du complément (DEF|).
"""
import json
import math
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jdm_client import CACHE_PATH, JDM  # noqa: E402
from parse import Genitive  # noqa: E402

R_POS, R_ISA, R_LEMMA, R_INFOPOT = 4, 6, 19, 36

# Types de relation dont on compte les occurrences (TRT) : ceux qui caractérisent
# un terme comme lieu, partie, agent, matière, produit, possession, etc.
TRT_TYPES = {
    9: "r_has_part", 10: "r_holo", 13: "r_agent", 14: "r_patient", 15: "r_lieu",
    16: "r_instr", 17: "r_carac", 23: "r_carac-1", 24: "r_agent-1", 28: "r_lieu-1",
    31: "r_action_lieu", 41: "r_has_conseq", 42: "r_has_causatif", 50: "r_object>mater",
    51: "r_mater>object", 53: "r_make", 54: "r_product_of", 58: "r_quantificateur",
    70: "r_processus>agent", 76: "r_processus>patient", 80: "r_processus>instr",
    100: "r_has_auteur", 113: "r_has_social_tie_with", 121: "r_own", 122: "r_own-1",
    136: "r_has_auteur-1", 137: "r_processus>agent-1", 138: "r_processus>patient-1",
    139: "r_processus>instr-1", 142: "r_has_topic", 153: "r_has_prop", 171: "r_lieu>origine",
    172: "r_depict", 173: "r_has_prop-1", 174: "r_quantificateur-1", 40: "r_action-verbe",
}
MAX_ISA = 40  # hyperonymes gardés (les plus forts)
# Seuil sur les relations entrantes : les gros nœuds (« France ») en ont des dizaines de
# milliers de poids faible, qui coûtent cher à récupérer et n'apportent que du bruit.
MIN_W_IN = 10

_REFINEMENT = re.compile(r">\d+$")


def _clean(name: str) -> str:
    """« lieu>134218 » (raffinement numéroté) -> « lieu »."""
    return _REFINEMENT.sub("", name)


def _lw(w: float) -> float:
    return math.log1p(w)


class SignatureBuilder:
    def __init__(self, jdm: JDM | None = None, cache_path: Path = CACHE_PATH):
        self.jdm = jdm or JDM()
        # Cache des signatures déjà calculées : l'inférence n'a plus besoin de
        # relire les grosses réponses brutes de l'API (< 1 ms par terme).
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS signatures (term TEXT PRIMARY KEY, sig TEXT)")
        self._lock = threading.Lock()
        self.rel_names = {t["id"]: t["name"] for t in self.jdm.relation_types()}

    # ---------- signature d'un terme ----------

    def cached_signature(self, term: str) -> dict[str, float] | None:
        with self._lock:
            row = self._db.execute("SELECT sig FROM signatures WHERE term=?", (term,)).fetchone()
        return None if row is None else json.loads(row[0])

    def term_signature(self, term: str) -> dict[str, float]:
        sig = self.cached_signature(term)
        if sig is not None:
            return sig
        sig = self._compute(term)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO signatures VALUES (?, ?)", (term, json.dumps(sig)))
            self._db.commit()
        return sig

    def _resolve(self, term: str) -> str | None:
        """Le terme tel que JDM le connaît (essaie aussi la forme en minuscules)."""
        for t in (term, term.lower()):
            if self.jdm.node(t) is not None:
                return t
        return None

    def _relations(self, fn, term, **kw):
        # Les faux « not found » du serveur sous charge renverraient une signature vide.
        for attempt in range(3):
            r = fn(term, **kw)
            if r is not None:
                return r
            time.sleep(1 + attempt)
        return {"nodes": [], "relations": []}

    def _compute(self, term: str, with_lemma: bool = True) -> dict[str, float]:
        t = self._resolve(term)
        sig: dict[str, float] = {f"lex:{term.lower()}": 1.0}
        if t is None:
            sig["unknown"] = 1.0
            return sig

        out = self._relations(self.jdm.relations_from, t, types_ids=OUT_TYPES)
        lemmas = _add_out(sig, out)
        inc = self._relations(self.jdm.relations_to, t, types_ids=list(TRT_TYPES),
                              min_weight=MIN_W_IN, without_nodes=True)
        _add_in(sig, inc)

        # Les variantes fléchies (« chevaux ») sont souvent pauvres dans JDM :
        # on complète avec la signature du lemme (« cheval »).
        if with_lemma and lemmas:
            lemma = max(lemmas)[1]
            if lemma.lower() != t.lower():
                for k, v in self._compute(lemma, with_lemma=False).items():
                    if k != "unknown":
                        sig[k] = max(sig.get(k, 0.0), v)
        return sig

    # ---------- vecteur d'une forme « A de B » ----------

    def pair_relations(self, a: str, b: str) -> dict[str, float]:
        feats = {}
        ra, rb = self._resolve(a), self._resolve(b)
        if ra is None or rb is None:
            return feats
        for prefix, x, y in (("AB", ra, rb), ("BA", rb, ra)):
            _add_between(feats, prefix, self.jdm.relations_between(x, y), self.rel_names)
        return feats

    def features(self, g: Genitive) -> dict[str, float]:
        f = {}
        for k, v in self.term_signature(g.a).items():
            f[f"A|{k}"] = v
        for k, v in self.term_signature(g.b).items():
            f[f"B|{k}"] = v
        f.update(self.pair_relations(g.a, g.b))
        f.update(definiteness(g))
        return f

    def features_within(self, g: Genitive, budget: float) -> tuple[dict[str, float], list[str]]:
        """Comme features(), mais en temps borné (pour l'inférence < 1 s).

        Les termes déjà en cache sont lus directement. Pour un terme jamais vu, toutes
        les requêtes JDM partent en parallèle et on garde ce qui est arrivé avant
        l'échéance. Retourne (traits, liste des requêtes non abouties)."""
        deadline = time.monotonic() + budget
        sigs = {t: self.cached_signature(t) for t in (g.a, g.b)}
        jobs = {}
        for t, sig in sigs.items():
            if sig is None:
                jobs[(t, "out")] = _start(self.jdm.relations_from, t, types_ids=OUT_TYPES)
                jobs[(t, "in")] = _start(self.jdm.relations_to, t, types_ids=list(TRT_TYPES),
                                         min_weight=MIN_W_IN, without_nodes=True)
        jobs["AB"] = _start(self.jdm.relations_between, g.a, g.b)
        jobs["BA"] = _start(self.jdm.relations_between, g.b, g.a)
        for job in jobs.values():
            job.join(max(0.0, deadline - time.monotonic()))

        missing = [f"{k[0]}:{k[1]}" if isinstance(k, tuple) else k
                   for k, job in jobs.items() if job.is_alive() or job.error]
        for t, sig in sigs.items():
            if sig is None:
                sig = {f"lex:{t.lower()}": 1.0}
                out, inc = jobs[(t, "out")], jobs[(t, "in")]
                if not out.is_alive() and out.result:
                    _add_out(sig, out.result)
                if not inc.is_alive() and inc.result:
                    _add_in(sig, inc.result)
                sigs[t] = sig
        f = {f"A|{k}": v for k, v in sigs[g.a].items()}
        f.update({f"B|{k}": v for k, v in sigs[g.b].items()})
        for prefix in ("AB", "BA"):
            if not jobs[prefix].is_alive():
                _add_between(f, prefix, jobs[prefix].result, self.rel_names)
        f.update(definiteness(g))
        return f, missing


class _Job(threading.Thread):
    """Requête JDM en arrière-plan ; daemon pour ne pas bloquer la sortie du programme."""

    def __init__(self, fn, *args, **kw):
        super().__init__(daemon=True)
        self.fn, self.args, self.kw = fn, args, kw
        self.result, self.error = None, None

    def run(self):
        try:
            self.result = self.fn(*self.args, **self.kw)
        except Exception as e:  # réseau, surcharge du serveur
            self.error = e


def _start(fn, *args, **kw) -> _Job:
    job = _Job(fn, *args, **kw)
    job.start()
    return job


OUT_TYPES = [R_POS, R_ISA, R_LEMMA, R_INFOPOT, *TRT_TYPES]


def _add_out(sig: dict, out: dict) -> list:
    """Ajoute à sig les traits tirés des relations sortantes ; renvoie les lemmes."""
    names = {n["id"]: n["name"] for n in out["nodes"]}
    isa, lemmas, counts = [], [], {}
    for r in out["relations"]:
        w, typ, name = r["w"], r["type"], names.get(r["node2"], "")
        if w <= 0:
            continue
        if typ == R_ISA:
            if not name.startswith(("_", ":")):
                isa.append((w, _clean(name)))
        elif typ == R_INFOPOT:
            if name.startswith(("_INFO-SEM", "_PROP")):
                sig[f"sem:{name}"] = _lw(w)
        elif typ == R_POS:
            if "+" not in name and not name.startswith("Verbal"):
                sig[f"pos:{name}"] = _lw(w)
        elif typ == R_LEMMA:
            lemmas.append((w, name))
        else:
            counts[typ] = counts.get(typ, 0) + 1
    for w, name in sorted(isa, reverse=True)[:MAX_ISA]:
        sig[f"isa:{name}"] = max(sig.get(f"isa:{name}", 0.0), _lw(w))
    for typ, n in counts.items():
        sig[f"out:{TRT_TYPES[typ]}"] = _lw(n)
    return lemmas


def _add_in(sig: dict, inc: dict) -> None:
    """Ajoute à sig le nombre (log) de relations entrantes par type (TRT)."""
    counts = {}
    for r in inc["relations"]:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    for typ, n in counts.items():
        if typ in TRT_TYPES:
            sig[f"in:{TRT_TYPES[typ]}"] = _lw(n)


def _add_between(feats: dict, prefix: str, r: dict | None, rel_names: dict) -> None:
    """Relations directes entre A et B, poids signé en log."""
    for rel in (r or {"relations": []})["relations"]:
        name = rel_names.get(rel["type"], f"t{rel['type']}")
        feats[f"{prefix}|{name}"] = math.copysign(_lw(abs(rel["w"])), rel["w"])


# Familles de traits (préfixe après « A| » ou « B| », ou préfixe global)
GROUPS = {
    "H": ("isa:", "lex:"),       # hyperonymes + le terme lui-même (comme dans l'article)
    "SST": ("sem:",),
    "TRT": ("in:", "out:"),
    "POS": ("pos:",),
}
PAIR_GROUPS = {"AB": ("AB|", "BA|"), "DEF": ("DEF|",)}


def select(features: dict, groups: set[str]) -> dict:
    """Ne garde que les traits des familles demandées."""
    term_prefixes = tuple(p for g in groups if g in GROUPS for p in GROUPS[g])
    pair_prefixes = tuple(p for g in groups if g in PAIR_GROUPS for p in PAIR_GROUPS[g])
    out = {}
    for k, v in features.items():
        if k.startswith(("A|", "B|")):
            if k[2:].startswith(term_prefixes):
                out[k] = v
        elif k.startswith(pair_prefixes):
            out[k] = v
    return out


def block_normalize(features: dict) -> dict:
    """Normalisation L2 par bloc (A, B, AB, BA, DEF), pour qu'aucun bloc ne domine
    simplement parce qu'il a plus de traits."""
    blocks = {}
    for k, v in features.items():
        blocks.setdefault(k.split("|", 1)[0], {})[k] = v
    out = {}
    for blk in blocks.values():
        norm = math.sqrt(sum(v * v for v in blk.values())) or 1.0
        out.update({k: v / norm for k, v in blk.items()})
    return out


def definiteness(g: Genitive) -> dict[str, float]:
    """Traits morpho-syntaxiques du complément B (cf. article, Expérience 2)."""
    return {
        "DEF|Det" if g.has_det else "DEF|NoDet": 1.0,
        "DEF|Def" if g.is_definite else "DEF|NoDef": 1.0,
        f"DEF|det={g.det or '0'}": 1.0,
        "DEF|nom_propre" if g.b[:1].isupper() else "DEF|nom_commun": 1.0,
    }

"""Signatures des termes et vecteurs des formes « A de B ».

Une signature est un vecteur creux {symbole: poids}, construit à partir de la KB
(interface `KnowledgeBase`, voir kb.py), en blocs activables séparément :
  lex:      le terme lui-même                                  } bloc « H »
  isa:      ses hyperonymes (r_isa), les MAX_ISA plus forts       } de l'article
  sem:      types sémantiques _INFO-SEM-*, _PROP-*             -> bloc « SST »
  in:/out:  nombre de relations typées entrantes / sortantes  -> bloc « TRT »
  pos:      catégorie, genre, nombre (r_pos)                   -> bloc « POS » (ajout)
Poids = log(1 + poids JDM) ; TRT = log(1 + nombre de relations).
[Choix] Pour une forme fléchie (« chevaux »), on ajoute la signature du lemme (« cheval »)
en prenant le maximum symbole par symbole.

Le vecteur d'une forme « A de B » concatène les signatures de A et de B (préfixes A| et
B|) et les traits de définitude du complément (DEF|). Les relations directes A->B et
B->A de la KB (AB|, BA|) ne servent qu'à une variante : elles risquent la circularité
(la relation à prédire peut déjà être dans la KB, cf. 6. Annexes, piège 1).
"""
import json
import math
import sqlite3
import threading
import time
from pathlib import Path

from .jdm_client import CACHE_PATH
from .kb import JDMKnowledgeBase, KnowledgeBase, TermFacts, facts_from_raw
from .preprocess import Genitive

MAX_ISA = 40  # hyperonymes gardés (les plus forts)


def _lw(w: float) -> float:
    return math.log1p(w)


def signature_from_facts(term: str, facts: TermFacts | None) -> dict[str, float]:
    """Signature d'un terme à partir de ce que la KB en sait (sans le lemme)."""
    sig: dict[str, float] = {f"lex:{term.lower()}": 1.0}
    if facts is None:
        sig["unknown"] = 1.0
        return sig
    for name, w in facts.sem_types.items():
        sig[f"sem:{name}"] = _lw(w)
    for name, w in facts.pos.items():
        sig[f"pos:{name}"] = _lw(w)
    for w, name in facts.hypernyms[:MAX_ISA]:
        sig[f"isa:{name}"] = max(sig.get(f"isa:{name}", 0.0), _lw(w))
    for rel, n in facts.out_types.items():
        sig[f"out:{rel}"] = _lw(n)
    for rel, n in facts.in_types.items():
        sig[f"in:{rel}"] = _lw(n)
    return sig


def _merge_lemma(sig: dict, lemma_sig: dict) -> None:
    for k, v in lemma_sig.items():
        if k != "unknown":
            sig[k] = max(sig.get(k, 0.0), v)


class SignatureBuilder:
    def __init__(self, kb: KnowledgeBase | None = None, cache_path: Path | None = CACHE_PATH):
        self.kb = kb or JDMKnowledgeBase()
        self.jdm = getattr(self.kb, "jdm", None)
        # Cache des signatures déjà calculées (table SQLite à côté du cache JDM) :
        # l'inférence n'a plus besoin de relire les grosses réponses de l'API.
        # cache_path=None : cache en mémoire seulement (tests, KB JSON).
        self._lock = threading.Lock()
        self._mem: dict[str, dict] = {}
        self._db = None
        if cache_path is not None:
            self._db = sqlite3.connect(cache_path, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS signatures (term TEXT PRIMARY KEY, sig TEXT)")

    # ---------- signature d'un terme ----------

    def cached_signature(self, term: str) -> dict[str, float] | None:
        if self._db is None:
            return self._mem.get(term)
        with self._lock:
            row = self._db.execute("SELECT sig FROM signatures WHERE term=?", (term,)).fetchone()
        return None if row is None else json.loads(row[0])

    def term_signature(self, term: str) -> dict[str, float]:
        sig = self.cached_signature(term)
        if sig is not None:
            return sig
        sig = self.compute(term)
        if self._db is None:
            self._mem[term] = sig
        else:
            with self._lock:
                self._db.execute("INSERT OR REPLACE INTO signatures VALUES (?, ?)", (term, json.dumps(sig)))
                self._db.commit()
        return sig

    def compute(self, term: str, with_lemma: bool = True) -> dict[str, float]:
        """Signature calculée depuis la KB, sans passer par le cache des signatures."""
        t = self.kb.resolve(term)
        facts = self.kb.facts(t) if t is not None else None
        sig = signature_from_facts(term, facts)
        if with_lemma and facts is not None and facts.lemmas:
            lemma = max(facts.lemmas)[1]
            if lemma.lower() != t.lower():
                _merge_lemma(sig, self.compute(lemma, with_lemma=False))
        return sig

    # ---------- vecteur d'une forme « A de B » ----------

    def pair_relations(self, a: str, b: str) -> dict[str, float]:
        """Relations directes A->B et B->A (variante « AB » seulement)."""
        feats = {}
        ra, rb = self.kb.resolve(a), self.kb.resolve(b)
        if ra is None or rb is None:
            return feats
        for prefix, x, y in (("AB", ra, rb), ("BA", rb, ra)):
            _add_between(feats, prefix, self.kb.relations_between(x, y))
        return feats

    def features(self, g: Genitive) -> dict[str, float]:
        f = {f"A|{k}": v for k, v in self.term_signature(g.a).items()}
        f.update({f"B|{k}": v for k, v in self.term_signature(g.b).items()})
        f.update(self.pair_relations(g.a, g.b))
        f.update(definiteness(g))
        return f

    def features_within(self, g: Genitive, budget: float) -> tuple[dict[str, float], list[str]]:
        """Comme features(), mais en temps borné (KB JeuxDeMots seulement).

        Les termes déjà en cache sont lus directement. Pour un terme jamais vu, toutes
        les requêtes JDM partent en parallèle et on garde ce qui est arrivé avant
        l'échéance. Retourne (traits, liste des requêtes non abouties)."""
        kb = self.kb
        deadline = time.monotonic() + budget
        sigs = {t: self.cached_signature(t) for t in (g.a, g.b)}
        jobs = {}
        for t, sig in sigs.items():
            if sig is None:
                jobs[(t, "out")] = _start(kb.fetch_out, t)
                jobs[(t, "in")] = _start(kb.fetch_in, t)
        jobs["AB"] = _start(kb.relations_between, g.a, g.b)
        jobs["BA"] = _start(kb.relations_between, g.b, g.a)
        for job in jobs.values():
            job.join(max(0.0, deadline - time.monotonic()))

        missing = [f"{k[0]}:{k[1]}" if isinstance(k, tuple) else k
                   for k, job in jobs.items() if job.is_alive() or job.error]
        done = lambda k: not jobs[k].is_alive() and jobs[k].result  # noqa: E731
        for t, sig in sigs.items():
            if sig is None:
                facts = facts_from_raw(jobs[(t, "out")].result if done((t, "out")) else None,
                                       jobs[(t, "in")].result if done((t, "in")) else None)
                sig = signature_from_facts(t, facts)
                sig.pop("unknown", None)
                sigs[t] = sig
        f = {f"A|{k}": v for k, v in sigs[g.a].items()}
        f.update({f"B|{k}": v for k, v in sigs[g.b].items()})
        for prefix in ("AB", "BA"):
            if done(prefix):
                _add_between(f, prefix, jobs[prefix].result)
        f.update(definiteness(g))
        return f, missing


class _Job(threading.Thread):
    """Requête KB en arrière-plan ; daemon pour ne pas bloquer la sortie du programme."""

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


def _add_between(feats: dict, prefix: str, rels: list[tuple[str, float]] | None) -> None:
    """Relations directes entre A et B, poids signé en log."""
    for name, w in rels or []:
        feats[f"{prefix}|{name}"] = math.copysign(_lw(abs(w)), w)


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

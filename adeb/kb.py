"""Base de connaissances (KB) : interface commune et deux implémentations.

L'interface `KnowledgeBase` est celle demandée par le TP (02_systeme_attendu, §2.1) :
    exists(term), neighbors(term, rel, direction), hypernyms(term, depth, min_weight),
    incoming_rel_types(term), sem_types(term)
plus trois méthodes utiles aux signatures : outgoing_rel_types, pos, lemma.

- `JDMKnowledgeBase` interroge l'API JeuxDeMots, avec un cache SQLite sur disque
  (cache/jdm.sqlite). [Choix] structure de données : on ne charge pas l'export complet
  (540 M de relations) ; on ne garde que les réponses utiles au corpus, indexées par URL.
- `JsonKnowledgeBase` lit le format minimal du squelette (mini_kb.json de l'enseignant) :
  {"relations": [[source, type, cible, poids], ...], "sem_types": {terme: [type, ...]}}.
  Elle sert aux tests, et permettrait de brancher un export converti à ce format.

Les poids négatifs (relations jugées fausses par les joueurs) sont ignorés partout.
"""
import json
import re
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .jdm_client import JDM

R_POS, R_ISA, R_LEMMA, R_INFOPOT = 4, 6, 19, 36

# Types de relation comptés dans le bloc TRT : ceux qui caractérisent un terme
# comme lieu, partie, agent, matière, produit, possession, etc.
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
OUT_TYPES = [R_POS, R_ISA, R_LEMMA, R_INFOPOT, *TRT_TYPES]
# Seuil sur les relations entrantes : un gros nœud (« France ») en a des dizaines de
# milliers de poids faible, coûteuses à récupérer et qui n'apportent que du bruit.
MIN_W_IN = 10

_REFINEMENT = re.compile(r">\d+$")


def clean(name: str) -> str:
    """« lieu>134218 » (raffinement de sens numéroté) -> « lieu »."""
    return _REFINEMENT.sub("", name)


def keep_pos(name: str) -> bool:
    """Catégories grammaticales simples (« Nom:Mas ») ; on écarte les combinaisons
    (« Nom:Mas+SG ») et les traits verbaux."""
    return "+" not in name and not name.startswith("Verbal")


@dataclass
class TermFacts:
    """Ce que la KB sait d'un terme, sous la forme dont les signatures ont besoin."""
    hypernyms: list = field(default_factory=list)   # [(poids, nom)], ordre décroissant
    sem_types: dict = field(default_factory=dict)   # {_INFO-SEM-… / _PROP-…: poids}
    pos: dict = field(default_factory=dict)         # {Nom:Mas: poids, …}
    lemmas: list = field(default_factory=list)      # [(poids, lemme)]
    out_types: Counter = field(default_factory=Counter)  # {r_lieu: nb de relations sortantes}
    in_types: Counter = field(default_factory=Counter)   # {r_lieu: nb de relations entrantes}


class KnowledgeBase(ABC):
    """Interface commune ; les signatures n'utilisent que ces méthodes."""

    @abstractmethod
    def exists(self, term: str) -> bool: ...

    @abstractmethod
    def neighbors(self, term: str, rel: str, direction: str = "out") -> list[tuple[str, float]]:
        """Voisins de `term` par la relation `rel` ("out" : term -> x, "in" : x -> term)."""

    @abstractmethod
    def facts(self, term: str) -> TermFacts | None:
        """Tout ce qu'il faut pour la signature ; None si le terme est inconnu."""

    def resolve(self, term: str) -> str | None:
        """Le terme tel que la KB le connaît (essaie aussi la forme en minuscules)."""
        for t in (term, term.lower()):
            if self.exists(t):
                return t
        return None

    def hypernyms(self, term: str, depth: int = 1, min_weight: float = 1) -> list[tuple[str, float]]:
        """Hyperonymes par r_isa jusqu'à `depth` sauts (parcours en largeur), sans doublon."""
        seen, frontier, out = {term}, [term], []
        for _ in range(depth):
            nxt = []
            for t in frontier:
                for name, w in self.neighbors(t, "r_isa", "out"):
                    name = clean(name)
                    if w >= min_weight and name not in seen:
                        seen.add(name)
                        out.append((name, w))
                        nxt.append(name)
            frontier = nxt
        return out

    def incoming_rel_types(self, term: str) -> Counter:
        f = self.facts(term)
        return f.in_types if f else Counter()

    def outgoing_rel_types(self, term: str) -> Counter:
        f = self.facts(term)
        return f.out_types if f else Counter()

    def sem_types(self, term: str) -> dict:
        f = self.facts(term)
        return f.sem_types if f else {}

    def pos(self, term: str) -> dict:
        f = self.facts(term)
        return f.pos if f else {}

    def lemma(self, term: str) -> str | None:
        f = self.facts(term)
        return max(f.lemmas)[1] if f and f.lemmas else None

    def relations_between(self, a: str, b: str) -> list[tuple[str, float]]:
        """Relations directes a -> b (utilisées seulement par la variante « AB »)."""
        return []


# ---------------------------------------------------------------- JeuxDeMots (API)

def facts_from_raw(out: dict | None, inc: dict | None) -> TermFacts:
    """Construit les faits d'un terme à partir des deux réponses brutes de l'API :
    relations sortantes (types OUT_TYPES) et entrantes (types TRT, poids >= MIN_W_IN)."""
    f = TermFacts()
    if out:
        names = {n["id"]: n["name"] for n in out["nodes"]}
        isa = []
        for r in out["relations"]:
            w, typ, name = r["w"], r["type"], names.get(r["node2"], "")
            if w <= 0:
                continue
            if typ == R_ISA:
                if not name.startswith(("_", ":")):
                    isa.append((w, clean(name)))
            elif typ == R_INFOPOT:
                if name.startswith(("_INFO-SEM", "_PROP")):
                    f.sem_types[name] = w
            elif typ == R_POS:
                if keep_pos(name):
                    f.pos[name] = w
            elif typ == R_LEMMA:
                f.lemmas.append((w, name))
            elif typ in TRT_TYPES:
                f.out_types[TRT_TYPES[typ]] += 1
        f.hypernyms = sorted(isa, reverse=True)
    if inc:
        for r in inc["relations"]:
            if r["type"] in TRT_TYPES:
                f.in_types[TRT_TYPES[r["type"]]] += 1
    return f


class JDMKnowledgeBase(KnowledgeBase):
    def __init__(self, jdm: JDM | None = None):
        self.jdm = jdm or JDM()
        types = self.jdm.relation_types()
        self.rel_names = {t["id"]: t["name"] for t in types}
        self.rel_ids = {t["name"]: t["id"] for t in types}

    def exists(self, term: str) -> bool:
        return self.jdm.node(term) is not None

    # Les deux requêtes de base ; toujours avec les mêmes paramètres, pour que le cache serve.
    def fetch_out(self, term: str):
        return self.jdm.relations_from(term, types_ids=OUT_TYPES)

    def fetch_in(self, term: str):
        return self.jdm.relations_to(term, types_ids=list(TRT_TYPES), min_weight=MIN_W_IN,
                                     without_nodes=True)

    def _retry(self, fn, term):
        # Sous charge, le serveur répond parfois « not found » à tort.
        for attempt in range(3):
            r = fn(term)
            if r is not None:
                return r
            time.sleep(1 + attempt)
        return None

    def facts(self, term: str) -> TermFacts | None:
        t = self.resolve(term)
        if t is None:
            return None
        return facts_from_raw(self._retry(self.fetch_out, t), self._retry(self.fetch_in, t))

    def neighbors(self, term: str, rel: str, direction: str = "out") -> list[tuple[str, float]]:
        typ = self.rel_ids[rel]
        if direction == "out":
            r = self.jdm.relations_from(term, types_ids=[typ])
            key = "node2"
        else:
            r = self.jdm.relations_to(term, types_ids=[typ])
            key = "node1"
        if not r:
            return []
        names = {n["id"]: n["name"] for n in r["nodes"]}
        return [(names.get(x[key], ""), x["w"]) for x in r["relations"] if x["w"] > 0]

    def hypernyms(self, term: str, depth: int = 1, min_weight: float = 1) -> list[tuple[str, float]]:
        if depth == 1:  # cas courant : relu dans la réponse déjà en cache
            f = self.facts(term)
            return [(n, w) for w, n in (f.hypernyms if f else []) if w >= min_weight]
        return super().hypernyms(term, depth, min_weight)

    def relations_between(self, a: str, b: str) -> list[tuple[str, float]]:
        r = self.jdm.relations_between(a, b)
        return [(self.rel_names.get(x["type"], f"t{x['type']}"), x["w"])
                for x in (r or {"relations": []})["relations"]]


# ---------------------------------------------------------------- format JSON du squelette

class JsonKnowledgeBase(KnowledgeBase):
    """KB en mémoire : listes d'adjacence {terme: {relation: [(cible, poids)]}} dans les
    deux sens, construites une fois au chargement."""

    def __init__(self, data: dict):
        self.out = defaultdict(lambda: defaultdict(list))
        self.inc = defaultdict(lambda: defaultdict(list))
        for src, rel, dst, w in data.get("relations", []):
            if w > 0:
                self.out[src][rel].append((dst, w))
                self.inc[dst][rel].append((src, w))
        self._sem = {t: list(v) for t, v in data.get("sem_types", {}).items()}
        self._terms = set(self.out) | set(self.inc) | set(self._sem)

    @classmethod
    def load(cls, path: str | Path) -> "JsonKnowledgeBase":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def exists(self, term: str) -> bool:
        return term in self._terms

    def neighbors(self, term: str, rel: str, direction: str = "out") -> list[tuple[str, float]]:
        side = self.out if direction == "out" else self.inc
        return list(side.get(term, {}).get(rel, []))

    def facts(self, term: str) -> TermFacts | None:
        t = self.resolve(term)
        if t is None:
            return None
        trt = set(TRT_TYPES.values())
        f = TermFacts()
        f.hypernyms = sorted(((w, clean(n)) for n, w in self.neighbors(t, "r_isa")), reverse=True)
        f.sem_types = {s: 1.0 for s in self._sem.get(t, [])}
        f.pos = {n: w for n, w in self.neighbors(t, "r_pos") if keep_pos(n)}
        f.lemmas = [(w, n) for n, w in self.neighbors(t, "r_lemma")]
        f.out_types = Counter({r: len(v) for r, v in self.out.get(t, {}).items() if r in trt})
        f.in_types = Counter({r: len(v) for r, v in self.inc.get(t, {}).items() if r in trt})
        return f

    def relations_between(self, a: str, b: str) -> list[tuple[str, float]]:
        return [(rel, w) for rel, pairs in self.out.get(a, {}).items() for dst, w in pairs if dst == b]

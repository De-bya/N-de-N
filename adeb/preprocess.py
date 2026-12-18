"""Prétraitement : découpage d'une forme génitive « A de B » en (A, déterminant, B)
(segmentation, prépositions multiples, traits de définitude du complément)."""
import re
from dataclasses import dataclass

# Ordre important : les formes longues avant les courtes.
_PREPS = [
    ("de la ", "la"), ("de l'", "l'"), ("d'une ", "une"), ("d'un ", "un"),
    ("des ", "les"), ("du ", "le"), ("de ", None), ("d'", None),
]
_DEFINITE = {"le", "la", "l'", "les"}


@dataclass
class Genitive:
    a: str
    b: str
    det: str | None          # déterminant devant B (None si absent)

    @property
    def has_det(self) -> bool:
        return self.det is not None

    @property
    def is_definite(self) -> bool:
        # Un nom propre sans déterminant est « forcé » défini (cf. article, 4.4.2)
        return self.det in _DEFINITE or (self.det is None and self.b[:1].isupper())


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("`", "'")
    return re.sub(r"\s+", " ", text).strip()


def candidates(phrase: str) -> list[Genitive]:
    """Toutes les coupures possibles, de la plus à gauche à la plus à droite.

    « lunettes de soleil de marque » donne (lunettes | soleil de marque) puis
    (lunettes de soleil | marque) ; le choix final se fait avec JDM.
    """
    phrase = normalize(phrase)
    out = []
    low = phrase.lower()
    i = 0
    while True:
        j = _next_prep(low, i)
        if j is None:
            break
        pos, prep, det = j
        surface = phrase[pos + 1:pos + 1 + len(prep)]
        if det in ("la", "l'") and "L" in surface:
            # Article intégré au nom propre (« La Havane », « Le Caire ») : il reste dans B
            prep, det = "de ", None
        a, b = phrase[:pos].strip(), phrase[pos + len(prep) + 1:].strip()
        if a and b:
            out.append(Genitive(a, b, det))
        i = pos + 1
    return out


def _next_prep(low: str, start: int):
    best = None
    for prep, det in _PREPS:
        k = low.find(" " + prep, start)
        if k != -1 and (best is None or k < best[0]):
            best = (k, prep, det)
    return best


def split_genitive(phrase: str) -> Genitive | None:
    """Coupure par défaut : la première préposition « de »."""
    c = candidates(phrase)
    return c[0] if c else None


def choose_split(phrase: str, exists) -> Genitive | None:
    """[Choix] Prépositions multiples : on garde la première coupure (de gauche à droite)
    dont A et B existent dans la KB (`exists(terme) -> bool`, essayé aussi en minuscules) ;
    si aucune ne convient, la première coupure."""
    cands = candidates(phrase)
    if not cands:
        return None
    known = lambda t: exists(t) or exists(t.lower())  # noqa: E731
    return next((g for g in cands if known(g.a) and known(g.b)), cands[0])


if __name__ == "__main__":
    for p in ["désert d'Algérie", "photo d'une famille", "lunettes de soleil de marque",
              "rhum de la Martinique", "tableau de Chagall", "chat du rabbin"]:
        g = split_genitive(p)
        print(f"{p:32} -> A={g.a!r} B={g.b!r} det={g.det} def={g.is_definite}")

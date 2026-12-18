"""Similarités entre vecteurs creux {symbole: poids} (interchangeables).

Le socle utilise le cosinus, comme l'article. Jaccard et Dice pondérés sont là pour la
variante C1. Toutes renvoient une valeur dans [0, 1] pour des poids positifs.

Coût : un produit scalaire creux parcourt le plus petit des deux dictionnaires et
cherche chaque symbole dans l'autre (table de hachage) : O(min(|u|, |v|)).
"""
import math


def dot(u: dict, v: dict) -> float:
    if len(u) > len(v):
        u, v = v, u
    return sum(w * v[k] for k, w in u.items() if k in v)


def norm(u: dict) -> float:
    return math.sqrt(sum(w * w for w in u.values()))


def cosine(u: dict, v: dict) -> float:
    """u·v / (‖u‖ ‖v‖) : invariant si l'on multiplie u ou v par une constante positive,
    insensible à la longueur, sensible à la composition. 0 si un vecteur est vide."""
    nu, nv = norm(u), norm(v)
    return 0.0 if nu == 0 or nv == 0 else dot(u, v) / (nu * nv)


def jaccard(u: dict, v: dict) -> float:
    """Jaccard pondéré : Σ min / Σ max."""
    keys = u.keys() | v.keys()
    den = sum(max(u.get(k, 0.0), v.get(k, 0.0)) for k in keys)
    return 0.0 if den == 0 else sum(min(u.get(k, 0.0), v.get(k, 0.0)) for k in keys) / den


def dice(u: dict, v: dict) -> float:
    """Dice pondéré : 2 Σ min / (Σ u + Σ v)."""
    den = sum(u.values()) + sum(v.values())
    return 0.0 if den == 0 else 2 * sum(min(w, v[k]) for k, w in u.items() if k in v) / den


SIMILARITIES = {"cosine": cosine, "jaccard": jaccard, "dice": dice}


def contributions(u: dict, v: dict) -> list[tuple[float, str]]:
    """Part de chaque symbole commun dans le cosinus de u et v (la somme fait le cosinus),
    de la plus forte à la plus faible : c'est l'explication d'une décision."""
    nu, nv = norm(u), norm(v)
    if nu == 0 or nv == 0:
        return []
    return sorted(((w * v[k] / (nu * nv), k) for k, w in u.items() if k in v), reverse=True)

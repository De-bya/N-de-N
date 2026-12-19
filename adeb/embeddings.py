"""Variante B9 : plongements (embeddings) denses par projection aléatoire (« random indexing »).

Méthode du cours « Plongements du réseau JeuxDeMots » (M. Lafourcade), appliquée à nos
signatures. Une signature est un vecteur CREUX : une dimension par symbole (isa:lieu,
sem:…, in:r_lieu…), des dizaines de milliers de dimensions possibles. On la compresse en
un vecteur DENSE de D nombres (D = 512 par défaut) :

    v(t) = Σ_symboles  poids(symbole) · r(symbole)

où r(symbole) est le « vecteur d'index » du symbole : un vecteur de dimension D avec
k = 16 composantes non nulles valant ±1/√k, fabriqué de façon DÉTERMINISTE à partir du
nom du symbole par MD5 (pour j = 0..k-1 : MD5("bloc|symbole|j") ; 4 premiers octets
modulo D -> position ; bit faible du 5e octet -> signe). Même nom -> même vecteur, sur
n'importe quelle machine ; rien à stocker ; un symbole jamais vu a déjà son vecteur.

La composante « identité » γ·r(t) du cours est déjà dans nos signatures : c'est le
symbole lex:terme. Le poids log(1 + w) et la normalisation par bloc aussi.

Pourquoi ça marche : en grande dimension, des vecteurs aléatoires sont presque
orthogonaux, donc les produits scalaires (et les cosinus) sont à peu près conservés
(lemme de Johnson–Lindenstrauss). Le bruit sur un cosinus est de l'ordre de 1/√D :
≈ 0,044 pour D = 512, ≈ 0,125 pour D = 64.

Le classifieur : régression logistique (comme A7) sur la paire [v(A) ; v(B)], chaque
moitié de norme 1, centrée par la moyenne de l'entraînement (le cours recommande le
centrage : tous les termes partagent des symboles banals). Les traits DEF vont côté B.
"""
import hashlib
import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from .classify import split_ab

K_NONZERO = 16
_IV_CACHE: dict = {}


def index_vector(key: str, dim: int, k: int = K_NONZERO, block: str = "flat") -> list[tuple[int, float]]:
    """r(key) : k couples (position, ±1/√k) dérivés de MD5 (même algorithme que le cours)."""
    ck = (block, key, dim, k)
    iv = _IV_CACHE.get(ck)
    if iv is None:
        s = 1.0 / math.sqrt(k)
        iv = []
        for j in range(k):
            h = hashlib.md5(f"{block}|{key}|{j}".encode("utf-8")).digest()
            iv.append((int.from_bytes(h[0:4], "big") % dim, s if h[4] & 1 else -s))
        _IV_CACHE[ck] = iv
    return iv


def embed(signature: dict, dim: int = 512) -> np.ndarray:
    """v = Σ poids · r(symbole), ramené à la norme 1."""
    v = np.zeros(dim)
    for sym, w in signature.items():
        for pos, val in index_vector(sym, dim):
            v[pos] += w * val
    n = np.linalg.norm(v)
    return v / n if n else v


def pair_matrix(X: list[dict], dim: int) -> np.ndarray:
    """Une ligne [v(A) ; v(B)] par forme « A de B »."""
    return np.array([np.concatenate([embed(a, dim), embed(b, dim)]) for a, b in map(split_ab, X)])


class EmbeddingModel:
    """Régression logistique sur les plongements denses de A et de B."""

    def __init__(self, dim: int = 512, C: float = 10.0):
        self.dim, self.C = dim, C

    def fit(self, X: list[dict], y: list[str]) -> "EmbeddingModel":
        M = pair_matrix(X, self.dim)
        self.mean_ = M.mean(axis=0)
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(M - self.mean_, y)
        self.classes_ = self.clf.classes_
        return self

    def scores(self, X: list[dict]) -> np.ndarray:
        return self.clf.predict_proba(pair_matrix(X, self.dim) - self.mean_)

    def predict(self, X: list[dict]) -> np.ndarray:
        return self.classes_[self.scores(X).argmax(axis=1)]


def neighbours(term: str, others: list[str], sb, dim: int = 512, groups=("H", "SST", "TRT")):
    """Les termes de `others` les plus proches de `term` (cosinus des plongements).
    Démo : python -X utf8 -m adeb.embeddings rat souris voiture fromage"""
    from .signature import select
    sig = lambda t: select({f"A|{k}": w for k, w in sb.term_signature(t).items()}, set(groups))  # noqa: E731
    v = embed({k[2:]: w for k, w in sig(term).items()}, dim)
    out = [(float(v @ embed({k[2:]: w for k, w in sig(o).items()}, dim)), o) for o in others]
    return sorted(out, reverse=True)


def main():
    import argparse
    from .signature import SignatureBuilder
    ap = argparse.ArgumentParser(description="Cosinus des plongements d'un terme avec d'autres.")
    ap.add_argument("term")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--dim", type=int, default=512)
    args = ap.parse_args()
    sb = SignatureBuilder()
    print(f"plongements de dimension {args.dim} (bruit attendu ≈ 1/√D = {1 / math.sqrt(args.dim):.3f})")
    for c, o in neighbours(args.term, args.others, sb, args.dim):
        print(f"  cos({args.term}, {o}) = {c:+.3f}")


if __name__ == "__main__":
    main()

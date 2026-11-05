"""Modèles de classification des formes « A de B ».

- GraspIt : réimplémentation de l'algorithme de l'article (règles <sL, sR, rt>,
  fusion des règles similaires, classement par similarité cosinus moyenne).
- LinearModel : régression logistique sur le pseudo-embedding complet.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import block_normalize, select  # noqa: E402,F401  (select réexporté)


def _split_ab(features: dict):
    """Sépare un vecteur de forme en signature de A et signature de B (+ DEF côté B,
    comme dans l'article où la définitude est ajoutée à la signature de B)."""
    a, b = {}, {}
    for k, v in features.items():
        if k.startswith("A|"):
            a[k[2:]] = v
        elif k.startswith("B|"):
            b[k[2:]] = v
        elif k.startswith("DEF|"):
            b[k] = v
    return a, b


class GraspIt:
    """Règles R = <sL, sR, rt>. Deux règles de même type fusionnent si cos(sL) et
    cos(sR) dépassent le seuil ; la règle fusionnée est la somme des signatures.
    trim=False garde toutes les règles (exemples + fusions), trim=True ne garde que
    les règles finales (fusions et exemples jamais fusionnés)."""

    def __init__(self, threshold: float = 0.5, trim: bool = False):
        self.threshold, self.trim = threshold, trim

    def fit(self, X: list[dict], y: list[str]):
        pairs = [_split_ab(f) for f in X]
        self.va, self.vb = DictVectorizer(), DictVectorizer()
        A = self.va.fit_transform([a for a, _ in pairs]).tocsr()
        B = self.vb.fit_transform([b for _, b in pairs]).tocsr()
        y = np.asarray(y)
        rules_a, rules_b, rules_y, weights = [], [], [], []
        for rt in np.unique(y):
            idx = np.flatnonzero(y == rt)
            fused_a, fused_b, n_merged = [], [], []   # règles en cours d'agrégation
            for i in idx:
                a, b = A[i], B[i]
                best, best_sim = None, -1.0
                for j, (fa, fb) in enumerate(zip(fused_a, fused_b)):
                    sa = _cos(a, fa)
                    sb = _cos(b, fb)
                    if sa > self.threshold and sb > self.threshold and (sa + sb) > best_sim:
                        best, best_sim = j, sa + sb
                if best is None:
                    fused_a.append(a), fused_b.append(b), n_merged.append(0)
                else:
                    fused_a[best] = fused_a[best] + a
                    fused_b[best] = fused_b[best] + b
                    n_merged[best] += 1
            for fa, fb, n in zip(fused_a, fused_b, n_merged):
                rules_a.append(fa), rules_b.append(fb), rules_y.append(rt), weights.append(n)
            if not self.trim:  # on garde aussi les exemples d'origine
                for i in idx:
                    rules_a.append(A[i]), rules_b.append(B[i]), rules_y.append(rt), weights.append(0)
        self.RA = normalize(sparse.vstack(rules_a).tocsr())
        self.RB = normalize(sparse.vstack(rules_b).tocsr())
        self.ry = np.asarray(rules_y)
        self.weights = np.asarray(weights)
        self.classes_ = np.unique(y)
        return self

    def scores(self, X: list[dict]) -> np.ndarray:
        pairs = [_split_ab(f) for f in X]
        A = normalize(self.va.transform([a for a, _ in pairs]))
        B = normalize(self.vb.transform([b for _, b in pairs]))
        sim = 0.5 * ((A @ self.RA.T).toarray() + (B @ self.RB.T).toarray())  # formule (3)
        # score d'un type = meilleure règle de ce type
        return np.stack([sim[:, self.ry == c].max(axis=1) for c in self.classes_], axis=1)

    def predict(self, X):
        return self.classes_[self.scores(X).argmax(axis=1)]

    @property
    def n_rules(self):
        return len(self.ry)


def _cos(u, v) -> float:
    nu, nv = sparse.linalg.norm(u), sparse.linalg.norm(v)
    return 0.0 if nu == 0 or nv == 0 else float((u @ v.T).toarray()[0, 0] / (nu * nv))


class LinearModel:
    """Régression logistique multinomiale sur le pseudo-embedding.
    Les vecteurs sont normalisés L2 par bloc (A, B, AB/BA, DEF) pour qu'aucun
    bloc ne domine simplement parce qu'il a plus de traits."""

    # C (inverse de la régularisation) choisi en validation croisée 3x5 :
    # 3 -> 0,902 ; 10 -> 0,906 ; 50 -> 0,910 ; 100 -> 0,910 ; 300 -> 0,903 ; 1000 -> 0,892
    def __init__(self, C: float = 50.0):
        self.C = C

    _blocks = staticmethod(block_normalize)

    def export(self) -> dict:
        """Version légère (dict + numpy) pour la prédiction sans scikit-learn."""
        return {"vocab": self.vec.vocabulary_, "coef": self.clf.coef_.astype(np.float32),
                "intercept": self.clf.intercept_, "classes": list(self.classes_)}

    def fit(self, X: list[dict], y: list[str]):
        self.vec = DictVectorizer()
        M = self.vec.fit_transform([self._blocks(f) for f in X])
        self.clf = LogisticRegression(C=self.C, max_iter=5000)
        self.clf.fit(M, y)
        self.classes_ = self.clf.classes_
        return self

    def scores(self, X: list[dict]) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform([self._blocks(f) for f in X]))

    def predict(self, X):
        return self.classes_[self.scores(X).argmax(axis=1)]

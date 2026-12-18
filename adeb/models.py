"""Régression logistique sur les signatures concaténées (variante A7).

Le socle GRASP-it est dans learn.py (fusion) et classify.py (classification) ; il est
réexporté ici pour les scripts existants.
"""
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .classify import GraspIt  # noqa: F401  (réexporté)
from .signature import block_normalize, select  # noqa: F401  (select réexporté)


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

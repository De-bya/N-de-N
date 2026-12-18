"""Métriques et outils d'évaluation (02_systeme_attendu, §2.6 ; 6. Annexes, D).

- macro_prf : précision, rappel, F1 par type et leur moyenne (macro), via la matrice de
  confusion. Sur un test équilibré (30 par type), le rappel macro est égal à
  l'exactitude : chaque rappel vaut VP_t / 30, leur moyenne vaut Σ VP_t / 450 (G31).
- bootstrap_ci : intervalle de confiance à 95 % du F1 macro, en rééchantillonnant le
  test avec remise (1000 fois).
- mcnemar : test de McNemar entre deux systèmes évalués sur les mêmes exemples.
- cross_val_score : F1 macro moyen en validation croisée stratifiée, sur les données
  qu'on lui donne (toujours l'entraînement seul : c'est ce qui sert aux réglages).
"""
import math
import random
from collections import defaultdict

import numpy as np


def confusion(y_true, y_pred, labels) -> np.ndarray:
    """Matrice de confusion (lignes = attendu, colonnes = prédit)."""
    pos = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    t = np.array([pos[c] for c in y_true])
    p = np.array([pos[c] for c in y_pred])
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def prf_from_confusion(cm: np.ndarray):
    """(P, R, F1) par type, à partir de la matrice de confusion ; 0 si non défini."""
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def macro_prf(y_true, y_pred, labels) -> dict:
    p, r, f = prf_from_confusion(confusion(y_true, y_pred, labels))
    return {"P": float(p.mean()), "R": float(r.mean()), "F1": float(f.mean()),
            "per_class": dict(zip(labels, map(float, f)))}


def bootstrap_ci(y_true, y_pred, labels, n: int = 1000, seed: int = 0, level: float = 0.95):
    """IC du F1 macro par bootstrap (rééchantillonnage du test avec remise)."""
    pos = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    t = np.array([pos[c] for c in y_true])
    p = np.array([pos[c] for c in y_pred])
    rng = np.random.default_rng(seed)
    scores = np.empty(n)
    for b in range(n):
        s = rng.integers(0, len(t), len(t))
        cm = np.bincount(t[s] * k + p[s], minlength=k * k).reshape(k, k)
        scores[b] = prf_from_confusion(cm)[2].mean()
    a = (1 - level) / 2
    return float(np.quantile(scores, a)), float(np.quantile(scores, 1 - a))


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Test de McNemar (avec correction de continuité) : b = A juste et B faux, c = l'inverse.
    p-valeur par la loi du χ² à 1 degré de liberté."""
    b = sum(1 for t, x, y in zip(y_true, pred_a, pred_b) if x == t and y != t)
    c = sum(1 for t, x, y in zip(y_true, pred_a, pred_b) if x != t and y == t)
    if b + c == 0:
        return {"b": 0, "c": 0, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "chi2": chi2, "p": math.erfc(math.sqrt(chi2 / 2))}


def stratified_folds(y, k: int = 5, seed: int = 0) -> list[list[int]]:
    """k paquets d'indices, chaque type réparti équitablement entre les paquets."""
    by = defaultdict(list)
    for i, c in enumerate(y):
        by[c].append(i)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for c in sorted(by):
        idx = list(by[c])
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [sorted(f) for f in folds]


def cross_val_score(make_model, X, y, k: int = 5, seed: int = 0) -> float:
    """F1 macro moyen en validation croisée stratifiée à k plis."""
    labels = sorted(set(y))
    scores = []
    for fold in stratified_folds(y, k, seed):
        held = set(fold)
        tr = [i for i in range(len(y)) if i not in held]
        model = make_model().fit([X[i] for i in tr], [y[i] for i in tr])
        pred = model.predict([X[i] for i in fold])
        scores.append(macro_prf([y[i] for i in fold], list(pred), labels)["F1"])
    return float(np.mean(scores))


def mean_std(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0

"""Les expériences de l'article, sur plusieurs découpages (02_systeme_attendu, §2.6).

Pour chaque graine : un découpage 50 / 30 par type ; réglage des points [Choix] du socle
(critère de fusion, normalisation) par validation croisée SUR L'ENTRAÎNEMENT SEUL ;
puis évaluation sur le test de ce découpage.

- exp1 : apport des traits sémantiques (H, H+SST, H+TRT, H+TRT+SST)
- exp2 : apport de la définitude (+DEF), et son effet type par type (Agent / Patient)
- exp3 : élagage (Trim / No Trim) : nombre de règles, temps, F1
- sensitivity : variance selon l'ordre des exemples (fusion gloutonne) et courbe du F1
  en fonction du seuil de fusion (en validation croisée sur l'entraînement)
"""
import time

import numpy as np

from .classify import GraspIt
from .data import Example, stratified_split
from .evaluate import bootstrap_ci, confusion, cross_val_score, macro_prf
from .signature import select

FEATURE_CONFIGS = [  # (nom, familles de traits), comme les tableaux 2 et 4 de l'article
    ("H", {"H"}),
    ("H+SST", {"H", "SST"}),
    ("H+TRT", {"H", "TRT"}),
    ("H+TRT+SST", {"H", "TRT", "SST"}),
    ("H+TRT+SST+DEF", {"H", "TRT", "SST", "DEF"}),
]
FULL = {"H", "TRT", "SST", "DEF"}
ARTICLE = {"H": 0.653, "H+SST": 0.691, "H+TRT": 0.767, "H+TRT+SST": 0.772, "H+TRT+SST+DEF": 0.795,
           "trim_f1": 0.770, "notrim_f1": 0.798, "trim_rules": 49, "notrim_rules": 1384,
           "trim_time": 25.0, "notrim_time": 93.0}


class Split:
    """Un découpage : les données d'entraînement et de test, et les réglages choisis."""

    def __init__(self, examples: list[Example], seed: int, n_train: int, n_test: int):
        tr, te = stratified_split(examples, n_train, n_test, seed)
        self.seed = seed
        self.Xtr = [examples[i].features for i in tr]
        self.ytr = [examples[i].relation for i in tr]
        self.Xte = [examples[i].features for i in te]
        self.yte = [examples[i].relation for i in te]
        self.phrases_te = [examples[i].phrase for i in te]
        self.labels = sorted(set(self.ytr))
        self.params: dict = {}

    def tr(self, groups):
        return [select(x, groups) for x in self.Xtr]

    def te(self, groups):
        return [select(x, groups) for x in self.Xte]


def tune(split: Split, cfg: dict, log=print) -> dict:
    """Choisit (critère, normalisation) par validation croisée sur l'entraînement seul."""
    X = split.tr(FULL)
    best = None
    for criterion in cfg["tune"]["criterion"]:
        for normalize in cfg["tune"]["normalize"]:
            make = lambda: GraspIt(cfg["threshold"], criterion, normalize=normalize)  # noqa: E731
            score = cross_val_score(make, X, split.ytr, cfg["cv_folds"], seed=split.seed)
            log(f"    CV entraînement : critère={criterion:6s} normalisation={normalize!s:5s} F1={score:.3f}")
            if best is None or score > best[0]:
                best = (score, {"criterion": criterion, "normalize": normalize})
    split.params = best[1]
    return {**best[1], "cv_f1": best[0]}


def evaluate_model(split: Split, groups: set, cfg: dict, **kw) -> dict:
    """Apprend sur l'entraînement, évalue sur le test ; temps et taille du modèle."""
    model = GraspIt(cfg["threshold"], **{**split.params, **kw})
    t0 = time.perf_counter()
    model.fit(split.tr(groups), split.ytr)
    t_fit = time.perf_counter() - t0
    X = split.te(groups)
    t0 = time.perf_counter()
    pred = list(model.predict(X))
    t_pred = time.perf_counter() - t0
    m = macro_prf(split.yte, pred, split.labels)
    lo, hi = bootstrap_ci(split.yte, pred, split.labels, cfg["bootstrap"], seed=split.seed)
    return {**m, "ci": (lo, hi), "pred": pred, "n_rules": model.n_rules, "fit_s": t_fit,
            "test_s": t_pred, "n_test": len(X)}


def run_split(split: Split, cfg: dict, log=print) -> dict:
    out = {"seed": split.seed}
    log(f"  découpage {split.seed} : {len(split.ytr)} entraînement / {len(split.yte)} test")
    out["tuning"] = tune(split, cfg, log)
    log(f"    -> choix : {split.params}")
    exps = set(cfg["experiments"])
    if exps & {"exp1", "exp2"}:
        out["features"] = {name: evaluate_model(split, g, cfg) for name, g in FEATURE_CONFIGS}
        log("    exp. 1-2 : " + ", ".join(f"{n} {r['F1']:.3f}" for n, r in out["features"].items()))
    if "exp3" in exps:
        out["trim"] = {t: evaluate_model(split, FULL, cfg, trim=t) for t in (False, True)}
        log("    exp. 3   : " + ", ".join(f"{'Trim' if t else 'No Trim'} {r['F1']:.3f} "
                                          f"({r['n_rules']} règles)" for t, r in out["trim"].items()))
    if "sensitivity" in exps:
        out["order"] = [evaluate_model(split, FULL, cfg, seed=o)["F1"] for o in cfg["order_seeds"]]
        X = split.tr(FULL)
        out["threshold_cv"] = {
            th: cross_val_score(lambda: GraspIt(th, **split.params), X, split.ytr,
                                cfg["cv_folds"], seed=split.seed)
            for th in cfg["thresholds"]}
        log(f"    ordre : F1 de {min(out['order']):.3f} à {max(out['order']):.3f} ; seuils (CV) : "
            + ", ".join(f"{t} {s:.3f}" for t, s in out["threshold_cv"].items()))
    out["labels"], out["yte"], out["phrases_te"] = split.labels, split.yte, split.phrases_te
    return out


def summed_confusion(results: list[dict], name: str = "H+TRT+SST+DEF") -> tuple[list, np.ndarray]:
    labels = results[0]["labels"]
    cm = sum(confusion(r["yte"], r["features"][name]["pred"], labels) for r in results)
    return labels, cm

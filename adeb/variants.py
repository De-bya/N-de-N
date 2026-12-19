"""Variantes comparées au socle, sur les mêmes découpages (04_variantes).

Référence : le socle tel que l'article le décrit (traits H+TRT+SST+DEF, seuil 0,5,
sans Trim ; critère de fusion et normalisation choisis en CV sur l'entraînement).

Variantes (chaque hyperparamètre est choisi par validation croisée sur l'entraînement
du découpage, jamais sur son test) :
- seuil+trim  GRASP-it avec le seuil de fusion et l'élagage réglés en CV
              (la courbe du rapport socle montre que 0,5 n'est pas le meilleur seuil)
- A7          régression logistique sur les mêmes traits que le socle (mêmes informations,
              seul l'apprenant change) ; C réglé en CV                     [niveau ambitieux]
- A7+AB       la même, avec les relations JDM directes entre A et B. Gain attendu, mais
              CIRCULAIRE : la relation à prédire est elle-même une relation JDM ; ces traits
              peuvent contenir la réponse (piège de l'annexe C). Mesurée pour le montrer,
              exclue de la configuration finale.
- A1 arbre    fusion agglomérative hiérarchique (le meilleur couple d'abord) : un arbre
              binaire par type, indépendant de l'ordre, sans seuil ; linkage et mode de
              classification (racine / descente / tous les nœuds) réglés en CV  [tree.py]
- B9 D=512    plongements denses par random indexing (cours « Plongements du réseau
              JeuxDeMots ») de A et de B, puis régression logistique ; D = 512 ;
              C réglé en CV  [embeddings.py]

Les résultats négatifs de l'exploration (IDF B4, traits à deux pas, croisements A×B B10)
sont résumés dans le README ; ils ne sont pas relancés ici.
"""
import time

import numpy as np

from .classify import GraspIt
from .embeddings import EmbeddingModel
from .evaluate import bootstrap_ci, cross_val_score, macro_prf, mcnemar
from .experiments import FULL, Split, tune
from .models import LinearModel
from .signature import select
from .tree import GraspTree

POS = FULL | {"POS"}
AB = POS | {"AB"}


def tune_grasp(split: Split, cfg: dict, log=print) -> dict:
    """Seuil et Trim choisis en CV (critère et normalisation déjà choisis par tune)."""
    X = split.tr(FULL)
    best = None
    for th in cfg["grasp_thresholds"]:
        for trim in (False, True):
            make = lambda: GraspIt(th, trim=trim, **split.params)  # noqa: E731
            s = cross_val_score(make, X, split.ytr, cfg["cv_folds"], seed=split.seed)
            if best is None or s > best[0]:
                best = (s, {"threshold": th, "trim": trim})
    log(f"    GRASP-it réglé : {best[1]} (CV {best[0]:.3f})")
    return best[1]


def tune_lr(split: Split, groups: set, cfg: dict, log=print) -> float:
    X = split.tr(groups)
    scores = {C: cross_val_score(lambda: LinearModel(C), X, split.ytr, cfg["cv_folds"], seed=split.seed)
              for C in cfg["C"]}
    C = max(scores, key=scores.get)
    log(f"    A7 : C = {C} (CV " + ", ".join(f"{c}:{s:.3f}" for c, s in scores.items()) + ")")
    return C


def tune_tree(split: Split, cfg: dict, log=print) -> dict:
    """Linkage et mode de classification de l'arbre (A1), choisis en CV."""
    X = split.tr(FULL)
    best = None
    for link in cfg["tree_linkage"]:
        for mode in cfg["tree_mode"]:
            s = cross_val_score(lambda: GraspTree(link, mode), X, split.ytr, cfg["cv_folds"], seed=split.seed)
            if best is None or s > best[0]:
                best = (s, {"linkage": link, "mode": mode})
    log(f"    A1 arbre : {best[1]} (CV {best[0]:.3f})")
    return best[1]


def tune_emb(split: Split, cfg: dict, log=print) -> float:
    """C de la régression sur plongements (B9), choisi en CV à D = 512."""
    X = split.tr(FULL)
    scores = {C: cross_val_score(lambda: EmbeddingModel(512, C), X, split.ytr, cfg["cv_folds"], seed=split.seed)
              for C in cfg["emb_C"]}
    C = max(scores, key=scores.get)
    log(f"    B9 : C = {C} (CV " + ", ".join(f"{c}:{s:.3f}" for c, s in scores.items()) + ")")
    return C


def size_of(model) -> int:
    """Taille du modèle en nombre de valeurs stockées."""
    if isinstance(model, GraspTree):
        return int(model._NL.nnz + model._NR.nnz)
    if isinstance(model, GraspIt):
        return sum(r.size for r in model.rules)
    return int(model.clf.coef_.size + model.clf.intercept_.size)


def measure(model, Xtr, ytr, Xte, yte, labels, cfg, seed) -> dict:
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = list(model.predict(Xte))
    test_s = time.perf_counter() - t0
    m = macro_prf(yte, pred, labels)
    return {**m, "ci": bootstrap_ci(yte, pred, labels, cfg["bootstrap"], seed=seed), "pred": pred,
            "fit_s": fit_s, "ms": 1000 * test_s / len(Xte), "size": size_of(model),
            "n_train": len(ytr)}


def run_variants_split(examples, seed: int, cfg: dict, log=print) -> dict:
    sp = Split(examples, seed, cfg["n_train"], cfg["n_test"])
    log(f"  découpage {seed} : {len(sp.ytr)} entraînement / {len(sp.yte)} test")
    tune(sp, cfg, log=lambda *_: None)
    log(f"    socle : {sp.params}")
    gp = tune_grasp(sp, cfg, log)
    C = tune_lr(sp, FULL, cfg, log)
    tp = tune_tree(sp, cfg, log)
    Ce = tune_emb(sp, cfg, log)

    def run(model, s, groups):
        return measure(model, s.tr(groups), s.ytr, s.te(groups), s.yte, s.labels, cfg, seed)

    th = cfg["threshold"]
    res = {
        "socle": run(GraspIt(th, **sp.params), sp, FULL),
        "seuil+trim": run(GraspIt(gp["threshold"], trim=gp["trim"], **sp.params), sp, FULL),
        "A7": run(LinearModel(C), sp, FULL),
        "A7+AB": run(LinearModel(C), sp, AB),
        "A1 arbre": run(GraspTree(**tp), sp, FULL),
        **{f"B9 D={d}": run(EmbeddingModel(d, Ce), sp, FULL) for d in cfg["emb_dims"]},
    }
    log("    " + ", ".join(f"{k} {v['F1']:.3f}" for k, v in res.items()))
    depth = GraspTree(**tp).fit(sp.tr(FULL), sp.ytr).depth
    return {"seed": seed, "params": {**sp.params, **gp, "C": C, **tp, "C_emb": Ce,
                                     "depth": float(np.mean(list(depth.values())))}, "variants": res,
            "yte": sp.yte, "labels": sp.labels}


LEVEL = {"socle": "référence", "seuil+trim": "standard", "A7": "ambitieux", "A7+AB": "piège (circulaire)",
         "A1 arbre": "standard (A1)", "B9 D=512": "standard (B9)"}


def report(results: list[dict], cfg: dict, elapsed: float) -> str:
    from .evaluate import mean_std

    def f(vals, d=3):
        m, s = mean_std(vals)
        return f"{m:.{d}f} ± {s:.{d}f}"

    names = list(results[0]["variants"])
    y = [t for r in results for t in r["yte"]]
    ref = [p for r in results for p in r["variants"]["socle"]["pred"]]
    L = ["# Variantes comparées au socle\n",
         f"{len(results)} découpages (graines {[r['seed'] for r in results]}), {cfg['n_train']} "
         f"entraînement / {cfg['n_test']} test par type ; mêmes découpages que le rapport du socle. "
         "Tous les hyperparamètres sont choisis par validation croisée sur l'entraînement de chaque "
         f"découpage. McNemar : prédictions des {len(results)} découpages réunies, contre le socle. "
         f"Durée : {elapsed / 60:.1f} min.\n",
         "| Variante | Niveau | F1 | IC 95 % | vs socle : gagnés / perdus (p) | Apprentissage (s) "
         "| Test (ms / ex.) | Taille (valeurs) | Exemples d'entraînement |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        rows = [r["variants"][n] for r in results]
        lo, hi = np.mean([x["ci"][0] for x in rows]), np.mean([x["ci"][1] for x in rows])
        if n == "socle":
            vs = "—"
        else:
            m = mcnemar(y, ref, [p for r in results for p in r["variants"][n]["pred"]])
            vs = f"+{m['c']} / −{m['b']} (p = {m['p']:.2g})"
        L.append(f"| {n} | {LEVEL[n]} | **{f([x['F1'] for x in rows])}** | [{lo:.3f} ; {hi:.3f}] | {vs} "
                 f"| {f([x['fit_s'] for x in rows], 2)} | {f([x['ms'] for x in rows], 2)} "
                 f"| {np.mean([x['size'] for x in rows]):,.0f} | {np.mean([x['n_train'] for x in rows]):.0f} |")
    L += ["\n## Hyperparamètres choisis (CV sur l'entraînement)\n",
          "| Découpage | Critère | Normalisation | Seuil | Trim | C (A7) | A1 : linkage, mode | "
          "A1 : profondeur moyenne des arbres | C (B9) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        p = r["params"]
        L.append(f"| {r['seed']} | {p['criterion']} | {p['normalize']} | {p['threshold']} | {p['trim']} | {p['C']} "
                 f"| {p['linkage']}, {p['mode']} | {p['depth']:.1f} | {p['C_emb']} |")

    L += ["\n## Front de Pareto (F1 contre temps de test)\n",
          "Une variante est sur le front si aucune autre n'est à la fois plus juste et plus rapide.\n"]
    pts = {n: (np.mean([r["variants"][n]["F1"] for r in results]),
               np.mean([r["variants"][n]["ms"] for r in results])) for n in names if n != "A7+AB"}
    front = [n for n, (f1, ms) in pts.items()
             if not any(f2 >= f1 and m2 <= ms and (f2, m2) != (f1, ms) for f2, m2 in pts.values())]
    L.append("Sur le front (hors A7+AB, exclue) : " + ", ".join(
        f"{n} (F1 {pts[n][0]:.3f}, {pts[n][1]:.2f} ms)" for n in sorted(front, key=lambda n: pts[n][1])) + ".\n")

    L += ["## F1 par type : socle contre A7\n", "| Type | socle | A7 | écart |", "|---|---|---|---|"]
    rows = []
    for c in results[0]["labels"]:
        a = np.mean([r["variants"]["socle"]["per_class"][c] for r in results])
        b = np.mean([r["variants"]["A7"]["per_class"][c] for r in results])
        rows.append((b - a, c, a, b))
    for d, c, a, b in sorted(rows, reverse=True):
        L.append(f"| {c} | {a:.3f} | {b:.3f} | {d:+.3f} |")
    return "\n".join(L) + "\n"

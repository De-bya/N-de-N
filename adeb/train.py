"""Configuration figée pour le test caché : choix (en CV), puis apprentissage sur tout le corpus.

    python -X utf8 -m adeb.train --select   # choisit la config en CV et l'écrit dans configs/final.json
    python -X utf8 -m adeb.train            # apprend le modèle décrit par configs/final.json

Choix (--select), uniquement par validation croisée stratifiée 5 plis × 2 répétitions sur
le corpus entier (le test caché, lui, n'a jamais été vu) :
- modèle principal : régression logistique (A7), familles de traits parmi
  H+TRT+SST+DEF et H+TRT+SST+DEF+POS, et C (régularisation) ;
- GRASP-it (socle, gardé pour l'explication par règles et la comparaison) : les réglages
  les plus souvent choisis en CV sur les 5 découpages de reports/variantes.json.
Les traits AB (relations JDM directes entre A et B) sont exclus : circularité (annexe C).

Sorties : models/model.joblib (scikit-learn), models/model_light.joblib (prédiction sans
scikit-learn) et models/grasp.joblib (règles GRASP-it).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from .classify import GraspIt
from .data import ROOT, load_examples
from .evaluate import cross_val_score
from .models import LinearModel
from .signature import select

FINAL = ROOT / "configs" / "final.json"
MODEL_PATH = ROOT / "models" / "model.joblib"
LIGHT_PATH = ROOT / "models" / "model_light.joblib"
GRASP_PATH = ROOT / "models" / "grasp.joblib"
GROUP_SETS = {"H+TRT+SST+DEF": ["H", "TRT", "SST", "DEF"],
              "H+TRT+SST+DEF+POS": ["H", "TRT", "SST", "DEF", "POS"]}
CS = [3, 10, 30, 100]


def select_config(X, y) -> dict:
    scores = {}
    for name, groups in GROUP_SETS.items():
        Xg = [select(x, set(groups)) for x in X]
        for C in CS:
            s = np.mean([cross_val_score(lambda: LinearModel(C), Xg, y, k=5, seed=r) for r in (0, 1)])
            scores[f"{name} C={C}"] = (s, name, C)
            print(f"  CV 5×2 : {name:18s} C={C:<4} F1={s:.4f}", flush=True)
    s, name, C = max(scores.values())
    variants = json.loads((ROOT / "reports" / "variantes.json").read_text(encoding="utf-8"))
    votes = Counter(tuple(sorted((k, r["params"][k]) for k in ("criterion", "normalize", "threshold", "trim")))
                    for r in variants["results"])
    grasp = dict(votes.most_common(1)[0][0])
    return {
        "name": "final",
        "description": "Configuration figée pour le test caché (choisie en CV, jamais sur un test)",
        "date": time.strftime("%Y-%m-%d"),
        "model": {"type": "A7 régression logistique", "groups": GROUP_SETS[name], "C": C, "cv_f1": round(s, 4)},
        "cv_scores": {k: round(v[0], 4) for k, v in scores.items()},
        "grasp": {**grasp, "groups": ["H", "TRT", "SST", "DEF"],
                  "votes": f"{votes.most_common(1)[0][1]} découpages sur {len(variants['results'])}"},
        "multilabel": "top-2 : les deux relations les plus probables",
        "excluded": "AB (circularité : la relation à prédire est une relation JDM)",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", action="store_true", help="refait le choix en CV et réécrit configs/final.json")
    args = ap.parse_args()

    ex = load_examples()
    X, y = [e.features for e in ex], [e.relation for e in ex]
    if args.select or not FINAL.exists():
        print(f"Choix de la configuration en CV sur {len(y)} exemples…")
        FINAL.write_text(json.dumps(select_config(X, y), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"-> {FINAL}")
    cfg = json.loads(FINAL.read_text(encoding="utf-8"))

    m = cfg["model"]
    groups = set(m["groups"])
    t0 = time.time()
    model = LinearModel(m["C"]).fit([select(x, groups) for x in X], y)
    print(f"A7 {'+'.join(m['groups'])} C={m['C']} : appris sur {len(y)} formes en {time.time() - t0:.1f} s")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "groups": groups, "config": cfg}, MODEL_PATH)
    joblib.dump({**model.export(), "groups": sorted(groups)}, LIGHT_PATH)

    g = cfg["grasp"]
    t0 = time.time()
    grasp = GraspIt(g["threshold"], g["criterion"], g["trim"], normalize=g["normalize"]).fit(
        [select(x, set(g["groups"])) for x in X], y)
    print(f"GRASP-it : {grasp.n_rules} règles apprises en {time.time() - t0:.1f} s")
    grasp.all_rules = None        # règles intermédiaires de la fusion : inutiles pour prédire
    joblib.dump({"model": grasp, "groups": set(g["groups"]), "config": cfg}, GRASP_PATH)
    for p in (MODEL_PATH, LIGHT_PATH, GRASP_PATH):
        print(f"-> {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()

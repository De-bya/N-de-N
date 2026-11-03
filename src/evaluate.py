"""Entraînement et évaluation : GRASP-it (réimplémentation) et régression logistique,
avec ablations des familles de traits, comparées aux résultats de l'article.

Usage : python -X utf8 src/evaluate.py
Écrit reports/resultats.md.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import GraspIt, LinearModel, select  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR = ROOT / "data" / "features"
REPORT = ROOT / "reports" / "resultats.md"

SHORT = {
    "r_has_causatif": "Co", "r_has_property-1": "Ca", "r_objet>matière": "M", "r_lieu>origine": "O",
    "r_topic": "T", "r_depict": "D", "r_holo": "H", "r_lieu": "L", "r_processus>agent": "A",
    "r_processus>patient": "P", "r_processus>instr-1": "I", "r_own-1": "Po",
    "r_quantificateur": "Q", "r_social_tie": "LS", "r_product_of": "AC",
}


def load(name):
    rows = [json.loads(line) for line in open(FEAT_DIR / f"{name}.jsonl", encoding="utf-8")]
    return [r["phrase"] for r in rows], [r["features"] for r in rows], [r["relation"] for r in rows]


def macro(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return 100 * p, 100 * r, f


def run(model, groups, Xtr, ytr, Xte, yte):
    t0 = time.time()
    model.fit([select(x, groups) for x in Xtr], ytr)
    t_fit = time.time() - t0
    Xs = [select(x, groups) for x in Xte]
    t0 = time.time()
    pred = model.predict(Xs)
    t_pred = (time.time() - t0) / len(Xte)
    return pred, t_fit, t_pred


def cross_val(make_model, groups, X, y, k=5):
    """F1 macro moyen en validation croisée sur tout le corpus (plus stable que 1 split)."""
    y = np.asarray(y)
    f1s = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
        m = make_model().fit([select(X[i], groups) for i in tr], y[tr])
        f1s.append(macro(y[te], m.predict([select(X[i], groups) for i in te]))[2])
    return float(np.mean(f1s)), float(np.std(f1s))


def main():
    _, Xtr, ytr = load("train")
    ph_te, Xte, yte = load("test")
    lines = ["# Résultats — étape 3", "",
             f"Train : {len(ytr)} formes, test : {len(yte)} formes, 15 relations.", ""]

    # ---- 1. GRASP-it, mêmes configurations que l'article (Tableaux 2, 4, 5) ----
    lines += ["## GRASP-it (réimplémentation)", "",
              "| Configuration | P (%) | R (%) | F1 | #règles | apprentissage | inférence / forme | article F1 |",
              "|---|---|---|---|---|---|---|---|"]
    paper = {"H": "0,653", "H+SST": "0,691", "H+TRT": "0,767", "H+TRT+SST": "0,772",
             "H+TRT+SST+DEF": "0,795", "H+TRT+SST+DEF (trim)": "0,77"}
    configs = [("H", {"H"}), ("H+SST", {"H", "SST"}), ("H+TRT", {"H", "TRT"}),
               ("H+TRT+SST", {"H", "TRT", "SST"}), ("H+TRT+SST+DEF", {"H", "TRT", "SST", "DEF"})]
    for name, groups in configs + [("H+TRT+SST+DEF (trim)", {"H", "TRT", "SST", "DEF"})]:
        m = GraspIt(trim="trim" in name)
        pred, t_fit, t_pred = run(m, groups, Xtr, ytr, Xte, yte)
        p, r, f = macro(yte, pred)
        lines.append(f"| {name} | {p:.1f} | {r:.1f} | {f:.3f} | {m.n_rules} | {t_fit:.1f} s "
                     f"| {1000 * t_pred:.2f} ms | {paper[name]} |")
        print(name, f"F1={f:.3f}", flush=True)

    # ---- 2. Régression logistique, ablations ----
    lines += ["", "## Régression logistique sur le pseudo-embedding", "",
              "F1 test = split fixe ; F1 CV = validation croisée à 5 plis sur tout le corpus.", "",
              "| Traits | P (%) | R (%) | F1 test | F1 CV (± écart-type) | apprentissage | inférence / forme |",
              "|---|---|---|---|---|---|---|"]
    X_all, y_all = Xtr + Xte, ytr + yte
    lr_configs = configs + [("H+TRT+SST+DEF+POS", {"H", "TRT", "SST", "DEF", "POS"}),
                            ("H+TRT+SST+DEF+POS+AB", {"H", "TRT", "SST", "DEF", "POS", "AB"}),
                            ("AB seul", {"AB"})]
    best = None
    for name, groups in lr_configs:
        m = LinearModel()
        pred, t_fit, t_pred = run(m, groups, Xtr, ytr, Xte, yte)
        p, r, f = macro(yte, pred)
        cv, sd = cross_val(LinearModel, groups, X_all, y_all)
        lines.append(f"| {name} | {p:.1f} | {r:.1f} | {f:.3f} | {cv:.3f} ± {sd:.3f} "
                     f"| {t_fit:.1f} s | {1000 * t_pred:.2f} ms |")
        print("LR", name, f"F1={f:.3f} CV={cv:.3f}", flush=True)
        if name.startswith("H+TRT+SST+DEF+POS"):
            best = (name, groups, m, pred)

    # ---- 3. Détail par relation du meilleur modèle + erreurs ----
    name, groups, model, pred = best
    lines += ["", f"## Détail par relation — régression logistique {name}", "", "```",
              classification_report(yte, pred, digits=3, zero_division=0), "```"]
    labels = sorted(set(yte))
    cm = confusion_matrix(yte, pred, labels=labels)
    lines += ["", "### Matrice de confusion (lignes = attendu, colonnes = prédit)", "",
              "| | " + " | ".join(SHORT[l] for l in labels) + " |",
              "|---" * (len(labels) + 1) + "|"]
    for l, row in zip(labels, cm):
        lines.append(f"| **{SHORT[l]}** | " + " | ".join(str(v) if v else "·" for v in row) + " |")
    confusions = Counter((t, p) for t, p in zip(yte, pred) if t != p)
    lines += ["", "### Confusions les plus fréquentes", ""]
    for (t, p), n in confusions.most_common(8):
        ex = [ph for ph, a, b in zip(ph_te, yte, pred) if a == t and b == p][:4]
        lines.append(f"- {t} → {p} ({n}) : {', '.join(ex)}")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {REPORT}")


if __name__ == "__main__":
    main()

"""Test caché (05_evaluation, §5) : exécute la configuration figée sur un fichier inédit.

    python -X utf8 -m adeb.hidden_test test.tsv [--ambigus ambigus.tsv] [--model a7|grasp]

Format accepté : une forme par ligne, séparateur tabulation ; 1re colonne = la forme
« A de B », colonnes suivantes = la (ou les) relation(s) admissible(s), en nom complet
(r_holo) ou en abréviation de l'article (H). Une ligne d'en-tête est ignorée.
Si le fichier est au format du corpus (phrase, A, det, B, relation), la dernière colonne
est prise comme relation.

Rapporte : F1 macro mono-label, F1 multi-label top-2 sur les ambigus (une prédiction est
juste si l'une des deux relations les plus probables est admissible), temps moyen par
exemple (signatures comprises, donc requêtes JDM pour les termes jamais vus) et taille du
modèle. Écrit les prédictions dans reports/hidden_<fichier>.tsv.
"""
import argparse
import time
from pathlib import Path

import joblib

from .data import ROOT
from .evaluate import macro_prf
from .predict import GRASP_PATH, LIGHT_PATH, Predictor
from .run import SHORT

RELATIONS = list(SHORT)
FROM_SHORT = {v: k for k, v in SHORT.items()}


def read_tsv(path: Path) -> list[tuple[str, list[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = [c.strip() for c in line.split("\t")]
        if not cols[0] or cols[0].startswith("#"):
            continue
        if len(cols) == 5 and FROM_SHORT.get(cols[4], cols[4]) in RELATIONS:   # format du corpus
            cols = [cols[0], cols[4]]
        labels = [FROM_SHORT.get(c, c) for c in cols[1:] if c]
        if labels and not all(lab in RELATIONS for lab in labels):
            if not rows:          # en-tête
                continue
            raise ValueError(f"relation inconnue dans {line!r}")
        rows.append((cols[0], labels))
    return rows


def top2_choice(gold: list[str], top2: list[str]) -> str:
    """Prédiction retenue en multi-label : la relation admissible trouvée dans le top-2,
    sinon la première du top-2 (comptée fausse)."""
    return next((t for t in top2 if t in gold), top2[0])


def run_file(pred: Predictor, rows, model: str):
    out = []
    t0 = time.perf_counter()
    for phrase, gold in rows:
        r = pred.predict(phrase, model=model)
        out.append((phrase, gold, [c for c, _ in r["top3"][:2]], r))
    return out, (time.perf_counter() - t0) / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", type=Path)
    ap.add_argument("--ambigus", type=Path, help="sous-ensemble ambigu (2 relations admissibles par ligne)")
    ap.add_argument("--model", choices=["a7", "grasp"], default="a7")
    ap.add_argument("--budget", type=float, default=0.8, help="temps JDM max par forme (s)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pred = Predictor(budget=args.budget, grasp=args.model == "grasp")
    load_s = time.perf_counter() - t0
    path = GRASP_PATH if args.model == "grasp" else LIGHT_PATH
    size = (f"{pred.grasp.n_rules} règles" if args.model == "grasp"
            else f"{pred.coef.size:,} coefficients")
    print(f"Modèle {args.model} : {size}, {path.stat().st_size / 1e6:.2f} Mo, chargé en {load_s:.2f} s")
    cfg = joblib.load(path).get("config") if args.model == "grasp" else None
    if cfg:
        print(f"  config : {cfg['grasp']}")

    lines = ["phrase\tattendu\tprédit\tsecond\tjuste\tms"]
    for name, file, multi in (("mono-label", args.test, False), ("ambigus (top-2)", args.ambigus, True)):
        if not file:
            continue
        rows = read_tsv(file)
        res, sec = run_file(pred, rows, args.model)
        scored = [(g, t) for _, g, t, _ in res if g]
        if multi:
            y = [top2_choice(g, t) if top2_choice(g, t) in g else g[0] for g, t in scored]
            p = [top2_choice(g, t) for g, t in scored]
        else:
            y, p = [g[0] for g, _ in scored], [t[0] for _, t in scored]
        if scored:
            labels = sorted(set(y) | set(p))
            m = macro_prf(y, p, labels)
            acc = sum(a == b for a, b in zip(y, p)) / len(y)
            print(f"\n{name} : {len(rows)} formes — F1 macro {m['F1']:.3f} (P {m['P']:.3f}, R {m['R']:.3f}), "
                  f"exactitude {acc:.3f}, {1000 * sec:.0f} ms / forme")
        else:
            print(f"\n{name} : {len(rows)} formes sans relation attendue (prédictions seules), "
                  f"{1000 * sec:.0f} ms / forme")
        for phrase, g, t, r in res:
            ok = "" if not g else ("1" if (t[0] in g if not multi else any(x in g for x in t)) else "0")
            lines.append(f"{phrase}\t{'|'.join(g)}\t{t[0]}\t{t[1]}\t{ok}\t{r['ms']:.0f}")
    out = ROOT / "reports" / f"hidden_{args.test.stem}_{args.model}.tsv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nPrédictions : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

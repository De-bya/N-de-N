"""Point d'entrée unique : reproduit les expériences et écrit le rapport.

    python -X utf8 -m adeb.run                       # socle puis variantes (~ 20 min)
    python -X utf8 -m adeb.run --config configs/socle.json --seeds 0 1

Prérequis : data/features/*.jsonl (python -X utf8 -m adeb.build_features).
Sorties : reports/<nom>.md (tableaux) et reports/<nom>.json (valeurs brutes).

Règle du protocole : le test d'un découpage ne sert QU'À la mesure finale ; tous les
réglages (critère de fusion, normalisation) sont choisis par validation croisée sur
l'entraînement de ce même découpage.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .data import ROOT, load_examples
from .evaluate import mcnemar, mean_std
from .experiments import ARTICLE, FEATURE_CONFIGS, Split, run_split, summed_confusion

SHORT = {
    "r_has_causatif": "Co", "r_has_property-1": "Ca", "r_objet>matière": "M", "r_lieu>origine": "O",
    "r_topic": "T", "r_depict": "D", "r_holo": "H", "r_lieu": "L", "r_processus>agent": "A",
    "r_processus>patient": "P", "r_processus>instr-1": "I", "r_own-1": "Po",
    "r_quantificateur": "Q", "r_social_tie": "LS", "r_product_of": "AC",
}


def fmt(values, pct=False, digits=3) -> str:
    m, s = mean_std(values)
    if pct:
        m, s, digits = 100 * m, 100 * s, 1
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def report(results: list[dict], cfg: dict, elapsed: float) -> str:
    seeds = [r["seed"] for r in results]
    L = [f"# Socle GRASP-it — expériences 1 à 3\n",
         f"Configuration `{cfg['name']}` : {len(results)} découpages (graines {seeds}), "
         f"{cfg['n_train']} entraînement / {cfg['n_test']} test par type, seuil de fusion "
         f"{cfg['threshold']}. Valeurs : moyenne ± écart-type sur les découpages ; "
         f"IC = intervalle de confiance à 95 % par bootstrap ({cfg['bootstrap']} tirages), "
         f"moyenne des bornes. Durée totale : {elapsed / 60:.1f} min.\n",
         "## Réglages choisis par validation croisée sur l'entraînement\n",
         "| Découpage | Critère de fusion | Normalisation | F1 en CV (entraînement) |",
         "|---|---|---|---|"]
    for r in results:
        t = r["tuning"]
        L.append(f"| {r['seed']} | {t['criterion']} | {t['normalize']} | {t['cv_f1']:.3f} |")
    choices = Counter((r["tuning"]["criterion"], r["tuning"]["normalize"]) for r in results)
    (crit, norm), n = choices.most_common(1)[0]
    L.append(f"\nChoix le plus fréquent : critère « {crit} », normalisation {'oui' if norm else 'non'} "
             f"({n} découpages sur {len(results)}).\n")

    if "features" in results[0]:
        L += ["## Expériences 1 et 2 : familles de traits (tableaux 2 et 4 de l'article)\n",
              "| Traits | P (%) | R (%) | F1 | IC 95 % du F1 | Règles | Article (F1) |",
              "|---|---|---|---|---|---|---|"]
        for name, _ in FEATURE_CONFIGS:
            rows = [r["features"][name] for r in results]
            lo = np.mean([x["ci"][0] for x in rows])
            hi = np.mean([x["ci"][1] for x in rows])
            L.append(f"| {name} | {fmt([x['P'] for x in rows], True)} | {fmt([x['R'] for x in rows], True)} "
                     f"| **{fmt([x['F1'] for x in rows])}** | [{lo:.3f} ; {hi:.3f}] "
                     f"| {np.mean([x['n_rules'] for x in rows]):.0f} | {ARTICLE[name]:.3f} |")
        L.append("\nRappel = exactitude ici : le test est équilibré (même nombre d'exemples par type).\n")

        # McNemar sur les découpages réunis : apport de chaque famille
        L += ["### Tests de McNemar (prédictions de tous les découpages réunies)\n",
              "| Comparaison | B juste, A faux | A juste, B faux | p-valeur |", "|---|---|---|---|"]
        pairs = [("H", "H+SST"), ("H", "H+TRT"), ("H+TRT", "H+TRT+SST"), ("H+TRT+SST", "H+TRT+SST+DEF")]
        y = [t for r in results for t in r["yte"]]
        for a, b in pairs:
            pa = [p for r in results for p in r["features"][a]["pred"]]
            pb = [p for r in results for p in r["features"][b]["pred"]]
            m = mcnemar(y, pa, pb)
            L.append(f"| {a} → {b} | {m['c']} | {m['b']} | {m['p']:.2g} |")
        L.append("")

        # Exp. 2 : DEF type par type
        L += ["### Expérience 2 : effet de DEF par type (F1 moyen)\n",
              "| Type | sans DEF | avec DEF | écart |", "|---|---|---|---|"]
        diffs = []
        for c in results[0]["labels"]:
            a = np.mean([r["features"]["H+TRT+SST"]["per_class"][c] for r in results])
            b = np.mean([r["features"]["H+TRT+SST+DEF"]["per_class"][c] for r in results])
            diffs.append((b - a, c, a, b))
        for d, c, a, b in sorted(diffs, reverse=True):
            L.append(f"| {c} ({SHORT.get(c, c)}) | {a:.3f} | {b:.3f} | {d:+.3f} |")
        L.append("")

        labels, cm = summed_confusion(results)
        L += ["### Matrice de confusion (H+TRT+SST+DEF, découpages réunis ; lignes = attendu)\n",
              "| | " + " | ".join(SHORT.get(c, c) for c in labels) + " |",
              "|---" * (len(labels) + 1) + "|"]
        for c, row in zip(labels, cm):
            L.append(f"| **{SHORT.get(c, c)}** | " + " | ".join(str(v) if v else "·" for v in row) + " |")
        off = [(cm[i, j] + cm[j, i], labels[i], labels[j]) for i in range(len(labels))
               for j in range(i + 1, len(labels))]
        L.append("\nConfusions les plus fréquentes (dans les deux sens) : " + ", ".join(
            f"{SHORT.get(a, a)}↔{SHORT.get(b, b)} ({n})" for n, a, b in sorted(off, reverse=True)[:5]) + ".\n")

    if "trim" in results[0]:
        L += ["## Expérience 3 : élagage (tableau 3 de l'article)\n",
              "| | F1 | Règles | Apprentissage (s) | Test (ms / exemple) | Article : F1, règles, temps |",
              "|---|---|---|---|---|---|"]
        for t, name in ((False, "No Trim"), (True, "Trim")):
            rows = [r["trim"][t] for r in results]
            art = "trim" if t else "notrim"
            L.append(f"| {name} | {fmt([x['F1'] for x in rows])} | {fmt([x['n_rules'] for x in rows], digits=0)} "
                     f"| {fmt([x['fit_s'] for x in rows], digits=2)} | {fmt([1000 * x['test_s'] / x['n_test'] for x in rows], digits=2)} "
                     f"| {ARTICLE[art + '_f1']:.3f}, {ARTICLE[art + '_rules']}, {ARTICLE[art + '_time']:.0f} s |")
        L.append("")

    if "order" in results[0]:
        L += ["## Sensibilité : ordre des exemples et seuil de fusion\n",
              "La fusion est gloutonne : le résultat dépend de l'ordre dans lequel on présente les "
              f"exemples. Pour chaque découpage, {len(cfg['order_seeds'])} ordres mélangés :\n",
              "| Découpage | F1 min | F1 max | écart-type |", "|---|---|---|---|"]
        for r in results:
            o = r["order"]
            L.append(f"| {r['seed']} | {min(o):.3f} | {max(o):.3f} | {np.std(o, ddof=1):.3f} |")
        L += ["", "F1 en validation croisée sur l'entraînement selon le seuil (moyenne des découpages) :\n",
              "| Seuil | " + " | ".join(str(t) for t in cfg["thresholds"]) + " |",
              "|---" * (len(cfg["thresholds"]) + 1) + "|",
              "| F1 (CV) | " + " | ".join(
                  f"{np.mean([r['threshold_cv'][t] for r in results]):.3f}" for t in cfg["thresholds"]) + " |", ""]
    return "\n".join(L)


def _strip_preds(raw: list[dict]) -> None:
    for r in raw:
        for group in ("features", "trim", "variants"):
            for v in r.get(group, {}).values():
                v.pop("pred", None)
        if "trim" in r:
            r["trim"] = {("trim" if k else "no_trim"): v for k, v in r["trim"].items()}
        if "threshold_cv" in r:
            r["threshold_cv"] = {str(k): v for k, v in r["threshold_cv"].items()}


def run_config(path: Path, examples, seeds=None, out=None) -> Path:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if seeds:
        cfg["seeds"] = seeds
    out = Path(out) if out else ROOT / "reports" / cfg["name"]
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n== {cfg['name']} : {cfg['description']}")
    t0 = time.perf_counter()
    if cfg.get("kind") == "variants":
        from . import variants
        results = [variants.run_variants_split(examples, seed, cfg) for seed in cfg["seeds"]]
        text = variants.report(results, cfg, time.perf_counter() - t0)
    else:
        results = [run_split(Split(examples, seed, cfg["n_train"], cfg["n_test"]), cfg)
                   for seed in cfg["seeds"]]
        text = report(results, cfg, time.perf_counter() - t0)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    raw = [{k: v for k, v in r.items() if k not in ("yte", "phrases_te", "labels")} for r in results]
    _strip_preds(raw)
    out.with_suffix(".json").write_text(json.dumps({"config": cfg, "results": raw}, indent=1,
                                                   ensure_ascii=False), encoding="utf-8")
    print(f"Rapport : {out.with_suffix('.md')} ({(time.perf_counter() - t0) / 60:.1f} min)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="*", default=[str(ROOT / "configs" / "socle.json"),
                                                    str(ROOT / "configs" / "variantes.json")])
    ap.add_argument("--seeds", type=int, nargs="*", help="remplace les graines de la configuration")
    ap.add_argument("--out", default=None, help="préfixe des sorties, si une seule configuration")
    args = ap.parse_args()
    examples = load_examples()
    print(f"{len(examples)} exemples, {len({e.relation for e in examples})} types")
    for path in args.config:
        run_config(path, examples, args.seeds, args.out if len(args.config) == 1 else None)


if __name__ == "__main__":
    main()

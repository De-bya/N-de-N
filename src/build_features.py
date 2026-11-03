"""Pré-calcule les signatures JDM de tous les termes du corpus, puis les vecteurs
des formes « A de B » du split, dans data/features/{train,test}.jsonl.

Long la première fois (requêtes JDM), instantané ensuite (cache SQLite).

Usage : python -X utf8 src/build_features.py [--workers 3]
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import SignatureBuilder  # noqa: E402
from parse import Genitive  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "split"
FEAT_DIR = ROOT / "data" / "features"


def read_split(name):
    with open(SPLIT_DIR / f"{name}.tsv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def run_parallel(fn, items, workers, label):
    """Applique fn à chaque élément ; réessaie séquentiellement ceux qui ont échoué."""
    failed, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, x): x for x in items}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:  # erreurs réseau / surcharge du serveur
                failed.append((futures[fut], e))
            if i % 50 == 0 or i == len(items):
                print(f"  {label} {i}/{len(items)}  ({time.time() - t0:.0f} s)", flush=True)
    still = []
    for x, _ in failed:
        time.sleep(3)
        try:
            fn(x)
        except Exception as e:
            still.append((x, e))
    for x, e in still:
        print(f"  ÉCHEC {label} {x!r} : {e}")
    return still


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    sb = SignatureBuilder()
    splits = {name: read_split(name) for name in ("train", "test")}
    rows = [r for rs in splits.values() for r in rs]

    terms = sorted({r["A"] for r in rows} | {r["B"] for r in rows})
    print(f"{len(terms)} termes, {len(rows)} formes")
    run_parallel(sb.term_signature, terms, args.workers, "termes")
    pairs = sorted({(r["A"], r["B"]) for r in rows})
    run_parallel(lambda p: sb.pair_relations(*p), pairs, args.workers, "paires")

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        with open(FEAT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for r in rs:
                g = Genitive(r["A"], r["B"], r["det"] or None)
                out.write(json.dumps({"phrase": r["phrase"], "relation": r["relation"],
                                      "features": sb.features(g)}, ensure_ascii=False) + "\n")
        print(f"-> {FEAT_DIR / (name + '.jsonl')} ({len(rs)} formes)")


if __name__ == "__main__":
    main()

"""Entraîne le modèle final sur tout le corpus (train + test) et le sauvegarde.

Usage : python -X utf8 src/train.py [--no-ab]
  --no-ab : sans les relations directes A->B de JDM (configuration comparable à l'article)
"""
import argparse
import sys
import time
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load  # noqa: E402
from models import LinearModel, select  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
LIGHT_PATH = ROOT / "models" / "model_light.joblib"
BEST_GROUPS = {"H", "TRT", "SST", "DEF", "POS", "AB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ab", action="store_true")
    args = ap.parse_args()
    groups = BEST_GROUPS - ({"AB"} if args.no_ab else set())

    X, y = [], []
    for name in ("train", "test"):
        _, Xs, ys = load(name)
        X += Xs
        y += ys
    t0 = time.time()
    model = LinearModel().fit([select(x, groups) for x in X], y)
    print(f"Modèle {'+'.join(sorted(groups))} entraîné sur {len(y)} formes en {time.time() - t0:.1f} s")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "groups": groups}, MODEL_PATH)
    # Version légère utilisée par predict.py (charge sans scikit-learn, < 0,2 s)
    joblib.dump({**model.export(), "groups": sorted(groups)}, LIGHT_PATH)
    print(f"-> {MODEL_PATH}\n-> {LIGHT_PATH}")


if __name__ == "__main__":
    main()

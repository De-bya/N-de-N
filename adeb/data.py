"""Données : exemples avec leurs traits pré-calculés, et découpages entraînement / test.

Les traits de chaque forme (signatures de A et B, DEF, et AB pour la variante) ne
dépendent pas du découpage : ils sont calculés une fois par build_features.py et lus ici.
Les découpages sont refaits en mémoire, de façon reproductible (graine).

Protocole « article » (02_systeme_attendu, §2.6) : par type, 50 exemples d'entraînement et
30 de test, tirés au hasard parmi les exemples du corpus (15 × 80 dans l'article ; notre
corpus en a 133 à 154 par type). Plusieurs graines = plusieurs découpages indépendants.
"""
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR = ROOT / "data" / "features"


@dataclass
class Example:
    phrase: str
    features: dict
    relation: str


def load_examples(feat_dir: Path = FEAT_DIR) -> list[Example]:
    """Tous les exemples du corpus, dans un ordre fixe (celui des fichiers)."""
    out = []
    for name in ("train", "test"):
        path = feat_dir / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.append(Example(r["phrase"], r["features"], r["relation"]))
    return out


def load(name: str, feat_dir: Path = FEAT_DIR):
    """Ancien format (phrases, traits, relations) d'un fichier ; utilisé par train.py."""
    rows = [json.loads(line) for line in open(feat_dir / f"{name}.jsonl", encoding="utf-8")]
    return [r["phrase"] for r in rows], [r["features"] for r in rows], [r["relation"] for r in rows]


def stratified_split(examples: list[Example], n_train: int, n_test: int,
                     seed: int) -> tuple[list[int], list[int]]:
    """Indices (train, test) : par type, n_test exemples de test puis n_train
    d'entraînement, tirés sans remise. n_train=None : tout le reste va à l'entraînement."""
    by_rel = defaultdict(list)
    for i, ex in enumerate(examples):
        by_rel[ex.relation].append(i)
    rng = random.Random(seed)
    train, test = [], []
    for rel in sorted(by_rel):
        idx = sorted(by_rel[rel], key=lambda i: examples[i].phrase)
        rng.shuffle(idx)
        if len(idx) < n_test + (n_train or 0):
            raise ValueError(f"{rel} : {len(idx)} exemples, il en faut {n_test + (n_train or 0)}")
        test += idx[:n_test]
        train += idx[n_test:n_test + n_train] if n_train else idx[n_test:]
    return sorted(train), sorted(test)

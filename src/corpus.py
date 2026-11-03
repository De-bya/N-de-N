"""Chargement, validation et découpage train/test du corpus « A de B | r_type ».

Usage :
    python src/corpus.py                 # validation du format + doublons + split
    python src/corpus.py --check-jdm     # + vérifie que A et B existent dans JDM
"""
import argparse
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse import candidates, normalize, split_genitive  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
SPLIT_DIR = ROOT / "data" / "split"

RELATIONS = [
    "r_has_causatif", "r_has_property-1", "r_objet>matière", "r_lieu>origine",
    "r_topic", "r_depict", "r_holo", "r_lieu", "r_processus>agent",
    "r_processus>patient", "r_processus>instr-1", "r_own-1", "r_quantificateur",
    "r_social_tie", "r_product_of",
]


def load_corpus(corpus_dir: Path = CORPUS_DIR):
    """Retourne (exemples, erreurs) ; un exemple = (phrase, relation, fichier, ligne)."""
    examples, errors = [], []
    for path in sorted(corpus_dir.glob("*.txt")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = normalize(line)
            if not line or line.startswith("#"):
                continue
            if line.count("|") != 1:
                errors.append(f"{path.name}:{n} format invalide : {line!r}")
                continue
            phrase, rel = (s.strip() for s in line.split("|"))
            if rel not in RELATIONS:
                errors.append(f"{path.name}:{n} relation inconnue {rel!r}")
            elif split_genitive(phrase) is None:
                errors.append(f"{path.name}:{n} pas de « de » dans {phrase!r}")
            else:
                examples.append((phrase, rel, path.name, n))
    return examples, errors


def find_duplicates(examples):
    by_phrase = defaultdict(list)
    for phrase, rel, f, n in examples:
        by_phrase[phrase.lower()].append((rel, f, n))
    same, conflict = [], []
    for phrase, occ in by_phrase.items():
        if len(occ) > 1:
            (conflict if len({r for r, _, _ in occ}) > 1 else same).append((phrase, occ))
    return same, conflict


def check_jdm(examples, workers: int = 2):
    """Choisit la coupure A/B dont les deux termes existent dans JDM et liste les absents."""
    from jdm_client import JDM
    jdm = JDM()
    terms = {t for phrase, *_ in examples for g in candidates(phrase) for t in (g.a, g.b)}
    terms |= {t.lower() for t in terms}
    with ThreadPoolExecutor(workers) as pool:
        known = dict(zip(sorted(terms), pool.map(lambda t: jdm.node(t) is not None, sorted(terms))))
    # Seconde passe séquentielle sur les absents : le serveur renvoie de faux
    # « not found » quand il est chargé.
    for _ in range(2):
        absents = [t for t, ok in known.items() if not ok]
        if not absents:
            break
        time.sleep(5)
        for t in absents:
            known[t] = jdm.node(t, refresh_missing=True) is not None

    resolved, missing = {}, []
    for phrase, rel, f, n in examples:
        cands = candidates(phrase)
        ok = lambda t: known.get(t) or known.get(t.lower())  # noqa: E731
        best = next((g for g in cands if ok(g.a) and ok(g.b)), cands[0])
        resolved[phrase] = best
        absent = [t for t in (best.a, best.b) if not ok(t)]
        if absent:
            missing.append((phrase, rel, absent))
    return resolved, missing


def split(examples, test_ratio: float, seed: int, resolved=None):
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for ex in examples:
        by_rel[ex[1]].append(ex)
    train, test = [], []
    for rel in RELATIONS:
        items = sorted(by_rel[rel])
        rng.shuffle(items)
        k = round(len(items) * test_ratio)
        test += items[:k]
        train += items[k:]

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(SPLIT_DIR / f"{name}.tsv", "w", encoding="utf-8") as out:
            out.write("phrase\tA\tdet\tB\trelation\n")
            for phrase, rel, *_ in rows:
                g = (resolved or {}).get(phrase) or split_genitive(phrase)
                out.write(f"{phrase}\t{g.a}\t{g.det or ''}\t{g.b}\t{rel}\n")
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-jdm", action="store_true")
    ap.add_argument("--test-ratio", type=float, default=0.375)  # 50 train / 30 test pour 80
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    examples, errors = load_corpus()
    for e in errors:
        print("ERREUR", e)

    same, conflict = find_duplicates(examples)
    for phrase, occ in same:
        print(f"DOUBLON {phrase!r} : {occ}")
    for phrase, occ in conflict:
        print(f"CONFLIT {phrase!r} annoté avec plusieurs relations : {occ}")
    seen, uniq = set(), []
    for ex in examples:  # on garde la première occurrence
        if ex[0].lower() not in seen:
            seen.add(ex[0].lower())
            uniq.append(ex)

    counts = Counter(rel for _, rel, *_ in uniq)
    print(f"\n{len(uniq)} exemples uniques, {len(counts)} relations")
    for rel in RELATIONS:
        flag = "" if counts[rel] >= 80 else "  <-- moins de 80"
        print(f"  {rel:22} {counts[rel]:4}{flag}")

    resolved = None
    if args.check_jdm:
        resolved, missing = check_jdm(uniq)
        print(f"\n{len(missing)} exemples avec un terme absent de JDM :")
        for phrase, rel, absent in missing:
            print(f"  {phrase:40} {rel:22} absent : {absent}")

    train, test = split(uniq, args.test_ratio, args.seed, resolved)
    print(f"\nSplit : {len(train)} train / {len(test)} test -> {SPLIT_DIR}")


if __name__ == "__main__":
    main()

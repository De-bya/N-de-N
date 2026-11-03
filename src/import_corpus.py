"""Import d'exemples externes (CSV ou texte) dans data/corpus/.

Formats acceptés (un ou plusieurs fichiers / dossiers) :
  - CSV avec colonnes `syntagme` (ou `phrase`) et `relation`
  - texte « A de B ; r_type » ou « A de B | r_type »

Les étiquettes sont normalisées (accents, `_` / `>`), les doublons exacts ignorés,
les conflits (même syntagme, autre relation) seulement signalés, pas importés.
Les exemples retenus sont ajoutés à la fin du fichier de leur relation
(sous un commentaire seulement si --source est donné).

Usage :
    python src/import_corpus.py CHEMIN... [--source "commentaire"] [--exclude "syntagme"] [--dry-run]
"""
import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import CORPUS_DIR, RELATIONS, load_corpus  # noqa: E402
from parse import normalize, split_genitive  # noqa: E402

ALIASES = {"r_holonymie": "r_holo"}


def _key(label: str) -> str:
    label = unicodedata.normalize("NFD", label.lower())
    label = "".join(c for c in label if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9-]", "", label)


_CANON = {_key(r): r for r in RELATIONS}


def canonical(label: str) -> str | None:
    label = ALIASES.get(label.strip(), label.strip())
    return _CANON.get(_key(label))


def read_examples(path: Path):
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    for f in files:
        if f.suffix == ".csv":
            with open(f, encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                col = next((c for c in ("syntagme", "phrase") if c in (reader.fieldnames or [])), None)
                if col is None or "relation" not in reader.fieldnames:
                    print(f"  ignoré (colonnes inconnues) : {f.name}")
                    continue
                for row in reader:
                    yield row[col], row["relation"], f.name
        elif f.suffix == ".txt":
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.startswith("#"):
                    parts = re.split(r"\s[;|]\s", line)
                    if len(parts) == 2:
                        yield parts[0], parts[1], f.name


def relation_files():
    """relation -> fichier de data/corpus/ qui la contient."""
    out = {}
    for _, rel, fname, _ in load_corpus()[0]:
        out.setdefault(rel, CORPUS_DIR / fname)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--source", default=None)
    ap.add_argument("--exclude", action="append", default=[], help="syntagme à écarter")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    existing = {p.lower(): rel for p, rel, *_ in load_corpus()[0]}
    excluded = {normalize(e).lower() for e in args.exclude}
    to_add, n_dup, conflicts, rejected = {}, 0, [], []
    for path in args.paths:
        for phrase, label, fname in read_examples(path):
            phrase, rel = normalize(phrase), canonical(label)
            key = phrase.lower()
            if rel is None or split_genitive(phrase) is None:
                rejected.append((phrase, label, fname))
            elif key in excluded:
                rejected.append((phrase, label, "exclu manuellement"))
            elif key in existing:
                if existing[key] == rel:
                    n_dup += 1
                else:
                    conflicts.append((phrase, existing[key], rel))
            else:
                existing[key] = rel
                to_add.setdefault(rel, []).append(phrase)

    print(f"  {sum(map(len, to_add.values()))} nouveaux exemples, {n_dup} doublons ignorés")
    for rel in RELATIONS:
        print(f"    {rel:22} +{len(to_add.get(rel, []))}")
    for phrase, ours, theirs in conflicts:
        print(f"  CONFLIT (non importé) {phrase!r} : corpus {ours}, fichier importé {theirs}")
    for phrase, label, why in rejected:
        print(f"  REJETÉ {phrase!r} [{label}] ({why})")

    if args.dry_run:
        return
    files = relation_files()
    for rel, phrases in to_add.items():
        with open(files[rel], "a", encoding="utf-8") as out:
            if args.source:
                out.write(f"# --- {args.source} ---\n")
            out.writelines(f"{p} | {rel}\n" for p in phrases)


if __name__ == "__main__":
    main()

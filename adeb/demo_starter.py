"""Démo sur les fichiers de départ du TP : la mini-KB jouet et le corpus d'exemple.

    python -X utf8 -m adeb.demo_starter              # ou : make demo
    python -X utf8 -m adeb.demo_starter --depth 1    # hyperonymes directs seulement

Montre que le système tourne de bout en bout SANS JeuxDeMots ni réseau, avec les
fichiers officiels (data/starter/) : interface KnowledgeBase au format JSON, découpage
A / B, signatures, GRASP-it, explication. Même protocole que le squelette de
l'enseignant : seuls les exemples dont A et B existent dans la mini-KB sont gardés,
et on mesure l'exactitude en « leave-one-out » (on apprend sur tous les exemples sauf
un, on prédit celui-là, et on recommence pour chacun).

[Choix] La mini-KB n'a que des hyperonymes directs : « désert » → « zone
géographique » → « lieu ». Pour que deux lieux se ressemblent, il faut monter de
plusieurs niveaux. La démo prend donc les hyperonymes jusqu'à la profondeur 3 (comme le
squelette), alors que le système principal sur JeuxDeMots n'en prend qu'un niveau (JDM
donne déjà des dizaines d'hyperonymes directs).
"""
import argparse
from pathlib import Path

from .classify import GraspIt
from .data import ROOT
from .hidden_test import read_tsv
from .kb import JsonKnowledgeBase, clean
from .preprocess import choose_split
from .signature import SignatureBuilder, select

STARTER = ROOT / "data" / "starter"
CONFIGS = [("H", {"H"}), ("H+TRT+SST", {"H", "TRT", "SST"}), ("H+TRT+SST+DEF", {"H", "TRT", "SST", "DEF"})]


class DeepJsonKB(JsonKnowledgeBase):
    """La KB JSON, avec des hyperonymes pris sur plusieurs niveaux de r_isa."""

    def __init__(self, data: dict, depth: int = 3):
        super().__init__(data)
        self.depth = depth

    def facts(self, term):
        f = super().facts(term)
        t = self.resolve(term)
        if f is not None:
            f.hypernyms = sorted(((w, clean(n)) for n, w in self.hypernyms(t, depth=self.depth)), reverse=True)
        return f


def load(depth: int = 3, kb_path: Path = STARTER / "mini_kb.json",
         corpus_path: Path = STARTER / "corpus_exemple.tsv"):
    """(kb, exemples utilisables [(phrase, traits, relation)], nombre total d'exemples)."""
    import json
    kb = DeepJsonKB(json.loads(kb_path.read_text(encoding="utf-8")), depth)
    sb = SignatureBuilder(kb, cache_path=None)
    rows = read_tsv(corpus_path)
    usable = []
    for phrase, labels in rows:
        g = choose_split(phrase, kb.exists)
        if g and kb.exists(g.a) and kb.exists(g.b):
            usable.append((phrase, sb.features(g), labels[0]))
    return kb, sb, usable, len(rows)


def leave_one_out(examples, groups) -> float:
    ok = 0
    for i, (_, x, y) in enumerate(examples):
        rest = [e for j, e in enumerate(examples) if j != i]
        model = GraspIt().fit([select(f, groups) for _, f, _ in rest], [r for *_, r in rest])
        ok += model.predict([select(x, groups)])[0] == y
    return ok / len(examples)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=3, help="profondeur des hyperonymes (défaut 3)")
    args = ap.parse_args()

    kb, sb, ex, total = load(args.depth)
    print(f"{len(ex)} exemples utilisables sur la mini-KB (sur {total} dans le TSV) : "
          + ", ".join(p for p, *_ in ex))
    for name, groups in CONFIGS:
        print(f"  {name:16s} exactitude leave-one-out = {leave_one_out(ex, groups):.2f}")

    groups = {"H", "TRT", "SST", "DEF"}
    model = GraspIt().fit([select(f, groups) for _, f, _ in ex], [r for *_, r in ex])
    print(f"\n{model.n_rules} règles apprises sur les {len(ex)} exemples (seuil 0,5, sans Trim)")
    for phrase in ("désert d'Algérie", "cuillère de fer"):
        g = choose_split(phrase, kb.exists)
        out = model.classify(select(sb.features(g), groups), explain=True)
        r = out["rule"]
        rank = ", ".join(f"{c} {s:.2f}" for c, s in out["ranking"][:3])
        print(f"\n{phrase}  =>  {out['type']}  ({rank})")
        print(f"  règle n° {r['index']} : {r['examples']} exemple(s), w = {r['w']}")
        for side in ("A", "B"):
            syms = ", ".join(f"{k} ({c:.2f})" for k, c in out[f"symbols_{side}"][:4])
            print(f"  côté {side} (cos {out[f'cos_{side}']:.2f}) : {syms}")


if __name__ == "__main__":
    main()

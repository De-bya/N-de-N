"""Classification par les règles de GRASP-it (02_systeme_attendu, §2.5).

Pour une entrée (A, B) et une règle R = <sL, sR, rt, w> :
    score(R) = ½ ( cos(s(A), sL) + cos(s(B), sR) )
Le score d'un type est celui de sa meilleure règle ; la prédiction est le type de score
maximal (top-1). classify(..., explain=True) donne aussi le classement des types, la
règle gagnante et les symboles communs qui ont le plus pesé côté A et côté B.

[Choix] Structure de données : les règles sont gardées en dictionnaires (lisibles,
explicables) et compilées une fois en deux matrices creuses CSR normalisées (scipy).
Le score de toutes les règles pour un lot d'entrées est alors deux produits de
matrices : mêmes valeurs que le calcul règle par règle (vérifié par un test), mais
bien plus rapide. Une règle sans aucun symbole commun avec l'entrée a un score de 0
(c'est ce qu'exploiterait un index inversé, variante S3).
"""
import numpy as np
from scipy import sparse

from .learn import Rule, learn_rules, trim
from .similarity import contributions, cosine


def split_ab(features: dict) -> tuple[dict, dict]:
    """Sépare le vecteur d'une forme en signature de A et signature de B.
    Les traits DEF vont côté B, comme dans l'article (la définitude porte sur B)."""
    a, b = {}, {}
    for k, v in features.items():
        if k.startswith("A|"):
            a[k[2:]] = v
        elif k.startswith("B|"):
            b[k[2:]] = v
        elif k.startswith("DEF|"):
            b[k] = v
    return a, b


class _Index:
    """Vocabulaire symbole -> colonne, et passage dict -> matrice CSR normalisée."""

    def __init__(self, vectors):
        self.vocab = {}
        for v in vectors:
            for k in v:
                self.vocab.setdefault(k, len(self.vocab))

    def matrix(self, vectors) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for i, v in enumerate(vectors):
            n = np.sqrt(sum(w * w for w in v.values())) or 1.0
            for k, w in v.items():
                j = self.vocab.get(k)
                if j is not None:
                    rows.append(i), cols.append(j), vals.append(w / n)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(vectors), len(self.vocab)))


class GraspIt:
    """Le socle : apprentissage par fusion + classification par la meilleure règle."""

    def __init__(self, threshold: float = 0.5, criterion: str = "both", trim: bool = False,
                 seed: int | None = None, normalize: bool = False):
        self.threshold, self.criterion, self.trim = threshold, criterion, trim
        self.seed, self.normalize = seed, normalize

    def fit(self, X: list[dict], y: list[str]) -> "GraspIt":
        examples = [(*split_ab(f), rt) for f, rt in zip(X, y)]
        self.all_rules = learn_rules(examples, self.threshold, self.criterion,
                                     self.seed, self.normalize)
        self.rules: list[Rule] = trim(self.all_rules) if self.trim else self.all_rules
        self.classes_ = np.array(sorted(set(y)))
        self._ia = _Index(r.left for r in self.rules)
        self._ib = _Index(r.right for r in self.rules)
        self._RA = self._ia.matrix([r.left for r in self.rules])
        self._RB = self._ib.matrix([r.right for r in self.rules])
        rtypes = np.array([r.rtype for r in self.rules])
        self._masks = [rtypes == c for c in self.classes_]
        return self

    @property
    def n_rules(self) -> int:
        return len(self.rules)

    def rule_scores(self, X: list[dict]) -> np.ndarray:
        """Matrice (entrées × règles) des scores ½(cos A + cos B)."""
        pairs = [split_ab(f) for f in X]
        A = self._ia.matrix([a for a, _ in pairs])
        B = self._ib.matrix([b for _, b in pairs])
        return 0.5 * ((A @ self._RA.T).toarray() + (B @ self._RB.T).toarray())

    def scores(self, X: list[dict]) -> np.ndarray:
        """Matrice (entrées × types) : score de la meilleure règle de chaque type."""
        sim = self.rule_scores(X)
        return np.stack([sim[:, m].max(axis=1) for m in self._masks], axis=1)

    def predict(self, X: list[dict]) -> np.ndarray:
        return self.classes_[self.scores(X).argmax(axis=1)]

    def classify(self, features: dict, explain: bool = False, top: int = 5) -> dict:
        """Type prédit, classement complet des types, règle gagnante et explication."""
        sim = self.rule_scores([features])[0]
        best = int(sim.argmax())
        per_type = sorted(((float(sim[m].max()), c) for m, c in zip(self._masks, self.classes_)),
                          reverse=True)
        rule = self.rules[best]
        out = {"type": rule.rtype, "score": float(sim[best]),
               "ranking": [(c, s) for s, c in per_type]}
        if explain:
            a, b = split_ab(features)
            out["rule"] = {"index": best, "type": rule.rtype, "w": rule.w,
                           "examples": len(rule.sources), "size": rule.size}
            out["cos_A"], out["cos_B"] = cosine(a, rule.left), cosine(b, rule.right)
            out["symbols_A"] = [(k, c) for c, k in contributions(a, rule.left)[:top]]
            out["symbols_B"] = [(k, c) for c, k in contributions(b, rule.right)[:top]]
        return out


def main():
    """Démo : apprend les règles sur data/features/train.jsonl et explique des exemples.

    python -X utf8 -m adeb.classify "coque du bateau" "photo d'une famille" [--trim]
    """
    import argparse
    import json
    import time

    from .preprocess import choose_split
    from .signature import SignatureBuilder, select

    ap = argparse.ArgumentParser(description=main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phrases", nargs="+")
    ap.add_argument("--trim", action="store_true")
    ap.add_argument("--criterion", default="both", choices=["both", "mean", "concat"])
    args = ap.parse_args()

    groups = {"H", "TRT", "SST", "DEF"}
    rows = [json.loads(l) for l in open("data/features/train.jsonl", encoding="utf-8")]
    t0 = time.perf_counter()
    model = GraspIt(criterion=args.criterion, trim=args.trim).fit(
        [select(r["features"], groups) for r in rows], [r["relation"] for r in rows])
    print(f"{model.n_rules} règles apprises en {time.perf_counter() - t0:.1f} s")
    sb = SignatureBuilder()
    for phrase in args.phrases:
        g = choose_split(phrase, sb.kb.exists)
        t0 = time.perf_counter()
        out = model.classify(select(sb.features(g), groups), explain=True)
        ms = 1000 * (time.perf_counter() - t0)
        rank = ", ".join(f"{c} {s:.2f}" for c, s in out["ranking"][:3])
        r = out["rule"]
        print(f"\n{phrase}  =>  {out['type']}  (score {out['score']:.2f} ; {rank} ; {ms:.0f} ms)")
        print(f"  règle n° {r['index']} : {r['examples']} exemple(s), w = {r['w']}, {r['size']} symboles")
        for side in ("A", "B"):
            syms = ", ".join(f"{k} ({c:.2f})" for k, c in out[f"symbols_{side}"])
            print(f"  côté {side} (cos {out[f'cos_{side}']:.2f}) : {syms}")


if __name__ == "__main__":
    main()

"""Apprentissage des règles de GRASP-it par fusion (02_systeme_attendu, §2.4).

Une règle R = <sL, sR, rt, w> : signature gauche (contrainte sur A), signature droite
(contrainte sur B), type de relation, et w = nombre de fusions qui l'ont produite.

Initialisation : chaque exemple (A, B, rt) donne la règle <s(A), s(B), rt, 0>.
Fusion de R1 et R2 (même rt) : <s1L ∪ s2L, s1R ∪ s2R, rt, w1 + w2 + 1>, l'union étant la
somme des vecteurs. Les deux règles sources sont marquées « utilisées ».

Points [Choix] laissés ouverts par l'article, tous paramétrables :
- criterion : quand deux règles sont-elles « fusionnables » ?
    "both"   les deux cosinus (gauche et droite) > seuil   (défaut)
    "mean"   leur moyenne > seuil (la même formule qu'à la classification)
    "concat" cosinus des signatures concaténées [sL ; sR] > seuil
- stratégie : glouton séquentiel, dans l'ordre du corpus ou dans un ordre mélangé (seed).
  Chaque nouvel exemple est comparé aux règles « actives » (jamais utilisées dans une
  fusion) de son type ; il fusionne avec la plus proche si elle est fusionnable.
  Le résultat dépend donc de l'ordre (question de fond n° 2, variante A1).
- normalize : normaliser chaque signature (norme 1) avant de les additionner, pour
  qu'un exemple aux poids élevés ne domine pas la règle fusionnée.
- règles sources : toujours conservées ; trim() ne garde que les règles jamais
  utilisées dans une fusion (« Trim » de l'article, expérience 3).

Propriétés : pour n exemples d'un type, il y a au plus n - 1 fusions (chacune retire une
règle active), donc au plus 2n - 1 règles ; après Trim, il en reste n - (nb de fusions).
Coût : O(n × nb de règles actives) cosinus par type, soit O(n²) dans le pire cas.
Les types sont indépendants : on ne fusionne jamais deux règles de types différents.
"""
import random
from dataclasses import dataclass, field

from .similarity import cosine, norm


@dataclass
class Rule:
    left: dict            # sL
    right: dict           # sR
    rtype: str            # rt
    w: int = 0            # nombre de fusions
    used: bool = False    # utilisée comme source d'une fusion ?
    sources: tuple = field(default_factory=tuple)   # indices des exemples couverts

    @property
    def size(self) -> int:
        return len(self.left) + len(self.right)


def add(u: dict, v: dict) -> dict:
    """Union de deux signatures = somme des vecteurs."""
    out = dict(u)
    for k, w in v.items():
        out[k] = out.get(k, 0.0) + w
    return out


def unit(u: dict) -> dict:
    n = norm(u)
    return {k: w / n for k, w in u.items()} if n else dict(u)


def fuse(r1: Rule, r2: Rule) -> Rule:
    assert r1.rtype == r2.rtype, "on ne fusionne que des règles de même type"
    return Rule(add(r1.left, r2.left), add(r1.right, r2.right), r1.rtype,
                r1.w + r2.w + 1, sources=tuple(sorted(r1.sources + r2.sources)))


def fusion_score(r1: Rule, r2: Rule, criterion: str = "both") -> tuple[float, float]:
    """(valeur comparée au seuil, valeur qui départage les candidates) selon le critère.

    "both" : fusionnable si min(cos gauche, cos droite) > seuil ; la plus proche est
    celle dont la moyenne des deux cosinus est la plus haute."""
    if criterion == "concat":
        u = {**{("L", k): w for k, w in r1.left.items()}, **{("R", k): w for k, w in r1.right.items()}}
        v = {**{("L", k): w for k, w in r2.left.items()}, **{("R", k): w for k, w in r2.right.items()}}
        c = cosine(u, v)
        return c, c
    sl, sr = cosine(r1.left, r2.left), cosine(r1.right, r2.right)
    mean = (sl + sr) / 2
    return (min(sl, sr) if criterion == "both" else mean), mean


def learn_rules(examples: list[tuple[dict, dict, str]], threshold: float = 0.5,
                criterion: str = "both", seed: int | None = None,
                normalize: bool = False) -> list[Rule]:
    """examples = [(s(A), s(B), rt)] ; renvoie toutes les règles (sources comprises).

    seed=None : ordre du corpus ; sinon les exemples de chaque type sont mélangés."""
    by_type: dict[str, list[int]] = {}
    for i, (_, _, rt) in enumerate(examples):
        by_type.setdefault(rt, []).append(i)
    rng = random.Random(seed)
    rules: list[Rule] = []
    for rt in sorted(by_type):
        idx = list(by_type[rt])
        if seed is not None:
            rng.shuffle(idx)
        active: list[Rule] = []
        for i in idx:
            a, b, _ = examples[i]
            if normalize:
                a, b = unit(a), unit(b)
            new = Rule(a, b, rt, sources=(i,))
            rules.append(new)
            best, best_rank = None, -1.0
            for r in active:
                ok, rank = fusion_score(new, r, criterion)
                if ok > threshold and rank > best_rank:
                    best, best_rank = r, rank
            if best is None:
                active.append(new)
            else:
                merged = fuse(best, new)
                best.used = new.used = True
                active.remove(best)
                active.append(merged)
                rules.append(merged)
    return rules


def trim(rules: list[Rule]) -> list[Rule]:
    """Élagage (« Trim ») : on ne garde que les règles jamais utilisées dans une fusion."""
    return [r for r in rules if not r.used]

"""Variantes A1 (arbre binaire agglomératif) et B9 (plongements par random indexing)."""
import math
import random

import numpy as np

from adeb.embeddings import EmbeddingModel, embed, index_vector
from adeb.tree import GraspTree, agglomerate


def toy():
    """Deux types bien séparés : lieux (A = endroit, B = pays) et matières (A = objet, B = matériau)."""
    X, y = [], []
    for a, b in [("désert", "algérie"), ("tour", "pise"), ("plage", "brésil"), ("forêt", "france")]:
        X.append({f"A|lex:{a}": 1.0, "A|isa:lieu": 1.0, f"B|lex:{b}": 1.0, "B|isa:pays": 1.0, "DEF|Def": 1.0})
        y.append("r_lieu")
    for a, b in [("cuillère", "bois"), ("trône", "fer"), ("table", "chêne"), ("bague", "or")]:
        X.append({f"A|lex:{a}": 1.0, "A|isa:objet": 1.0, f"B|lex:{b}": 1.0, "B|isa:matériau": 1.0, "DEF|NoDef": 1.0})
        y.append("r_objet>matière")
    return X, y


def test_binary_tree_has_2n_minus_1_nodes():
    X, y = toy()
    m = GraspTree().fit(X, y)
    assert m.n_rules == 2 * 4 - 1 + 2 * 4 - 1
    for c, r in m.roots.items():
        assert len(m.nodes[r][2]) == 4                     # la racine couvre tous les exemples du type
        assert all(y[i] == c for i in m.nodes[r][2])       # jamais de fusion entre types
    internal = [n for n in m.nodes if n[1] is not None]
    assert all(len(n[1]) == 2 for n in internal)           # chaque nœud interne a 2 enfants


def test_agglomerate_merges_closest_pair_first():
    # feuilles 0 et 1 identiques, 2 orthogonale : la première fusion est (0, 1)
    F = np.array([[1.0, 0], [1.0, 0], [0, 1.0]])
    children, members = agglomerate(F @ F.T, F @ F.T)
    assert set(children[3]) == {0, 1} and members[4] == (0, 1, 2)


def test_tree_independent_of_order_and_predicts():
    X, y = toy()
    q = [{"A|isa:lieu": 1.0, "A|lex:montagne": 1.0, "B|isa:pays": 1.0, "DEF|Def": 1.0},
         {"A|isa:objet": 1.0, "B|isa:matériau": 1.0, "B|lex:argent": 1.0}]
    for mode in ("root", "descent", "all"):
        ref = GraspTree(mode=mode).fit(X, y).predict(q)
        assert list(ref) == ["r_lieu", "r_objet>matière"]
        idx = list(range(len(y)))
        random.Random(1).shuffle(idx)
        assert list(GraspTree(mode=mode).fit([X[i] for i in idx], [y[i] for i in idx]).predict(q)) == list(ref)
    out = GraspTree().fit(X, y).classify(q[0])
    assert out["path"][0][2] == 4 and out["type"] == "r_lieu"


def test_index_vector_deterministic_and_unit():
    r = index_vector("isa:lieu", 512)
    assert r == index_vector("isa:lieu", 512) and len(r) == 16
    v = embed({"isa:lieu": 3.0}, 512)
    assert math.isclose(np.linalg.norm(v), 1.0)


def test_random_vectors_almost_orthogonal():
    """Bruit de cosinus entre symboles sans rapport ≈ 1/√D (Johnson–Lindenstrauss)."""
    for dim in (64, 512):
        cs = [abs(embed({f"s{i}": 1.0}, dim) @ embed({f"t{i}": 1.0}, dim)) for i in range(300)]
        assert np.mean(cs) < 2 / math.sqrt(dim)


def test_shared_symbols_give_close_vectors():
    a = embed({"isa:rongeur": 1.0, "isa:animal": 1.0, "lex:rat": 1.0})
    b = embed({"isa:rongeur": 1.0, "isa:animal": 1.0, "lex:souris": 1.0})
    c = embed({"isa:véhicule": 1.0, "isa:objet": 1.0, "lex:voiture": 1.0})
    assert a @ b > 0.5 > abs(a @ c)


def test_embedding_model_learns_toy():
    X, y = toy()
    m = EmbeddingModel(dim=256, C=10).fit(X, y)
    assert list(m.predict(X)) == y

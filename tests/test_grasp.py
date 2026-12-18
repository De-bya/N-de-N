"""Socle GRASP-it : similarités, fusion, élagage, classification et explication."""
import math

import numpy as np
import pytest

from adeb.classify import GraspIt, split_ab
from adeb.learn import Rule, fuse, learn_rules, trim, unit
from adeb.similarity import contributions, cosine, dice, jaccard


# ---------- similarités (G22-G23)

def test_cosine_known_values():
    assert cosine({"a": 1, "b": 0}, {"a": 1}) == pytest.approx(1.0)
    assert cosine({"a": 1}, {"b": 1}) == 0.0
    assert cosine({"a": 1, "b": 1}, {"a": 1}) == pytest.approx(1 / math.sqrt(2))
    assert cosine({}, {"a": 1}) == 0.0


def test_cosine_scale_invariant():
    u, v = {"a": 1.0, "b": 2.0}, {"a": 3.0, "c": 1.0}
    assert cosine(u, v) == pytest.approx(cosine({k: 7 * w for k, w in u.items()}, v))


def test_cosine_drops_when_other_symbols_added():
    u = {"a": 1.0}
    assert cosine(u, {"a": 1.0, "z": 1.0}) < cosine(u, {"a": 1.0})


def test_jaccard_dice():
    u, v = {"a": 1, "b": 1}, {"a": 1, "c": 1}
    assert jaccard(u, v) == pytest.approx(1 / 3)
    assert dice(u, v) == pytest.approx(0.5)


def test_contributions_sum_to_cosine():
    u, v = {"a": 1.0, "b": 2.0, "c": 1.0}, {"a": 2.0, "b": 1.0, "d": 5.0}
    assert sum(c for c, _ in contributions(u, v)) == pytest.approx(cosine(u, v))
    assert contributions(u, v)[0][1] in {"a", "b"}


# ---------- fusion (G24-G28)

def R(left, right, rt="r_lieu", i=0):
    return Rule(left, right, rt, sources=(i,))


def test_fusion_commutative_and_counts():
    r1, r2 = R({"x": 1.0}, {"y": 1.0}, i=0), R({"x": 1.0, "z": 2.0}, {"y": 3.0}, i=1)
    f12, f21 = fuse(r1, r2), fuse(r2, r1)
    assert (f12.left, f12.right, f12.w, f12.sources) == (f21.left, f21.right, f21.w, f21.sources)
    assert f12.left == {"x": 2.0, "z": 2.0} and f12.w == 1


def test_fusion_idempotent_in_direction():
    r = R({"x": 1.0, "z": 3.0}, {"y": 2.0})
    f = fuse(r, r)
    assert unit(f.left) == pytest.approx(unit(r.left)) and cosine(f.right, r.right) == pytest.approx(1)


def test_fusion_refuses_different_types():
    with pytest.raises(AssertionError):
        fuse(R({"x": 1}, {"y": 1}, "r_lieu"), R({"x": 1}, {"y": 1}, "r_holo"))


EXAMPLES = [  # (s(A), s(B), rt)
    ({"isa:meuble": 1.0}, {"isa:bois": 1.0}, "M"),
    ({"isa:meuble": 1.0, "lex:table": 1.0}, {"isa:bois": 1.0}, "M"),
    ({"isa:meuble": 1.0, "lex:chaise": 1.0}, {"isa:bois": 1.0, "lex:chêne": 1.0}, "M"),
    ({"isa:monument": 1.0}, {"isa:ville": 1.0}, "L"),
    ({"isa:monument": 1.0, "lex:tour": 1.0}, {"isa:ville": 1.0, "lex:Pise": 1.0}, "L"),
    ({"isa:animal": 1.0}, {"isa:mer": 1.0}, "L"),
]


def test_learn_bounds_and_trim():
    rules = learn_rules(EXAMPLES, threshold=0.5)
    for rt in ("M", "L"):
        n = sum(1 for e in EXAMPLES if e[2] == rt)
        assert len([r for r in rules if r.rtype == rt]) <= 2 * n - 1
    kept = trim(rules)
    assert all(not r.used for r in kept)
    # chaque exemple est couvert par exactement une règle après Trim
    assert sorted(i for r in kept for i in r.sources) == list(range(len(EXAMPLES)))
    assert {len(r.sources) for r in kept if r.rtype == "M"} == {3}   # les 3 meubles fusionnent


def test_rules_never_mix_types():
    for r in learn_rules(EXAMPLES):
        assert {EXAMPLES[i][2] for i in r.sources} == {r.rtype}


def test_threshold_one_means_no_fusion():
    rules = learn_rules(EXAMPLES, threshold=1.0)
    assert len(rules) == len(EXAMPLES) and not any(r.used for r in rules)


def test_order_with_seed_is_reproducible():
    a = [r.sources for r in learn_rules(EXAMPLES, seed=3)]
    b = [r.sources for r in learn_rules(EXAMPLES, seed=3)]
    assert a == b


# ---------- classification (G29) et explication

def to_features(a, b):
    return {**{f"A|{k}": w for k, w in a.items()}, **{f"B|{k}": w for k, w in b.items()}}


@pytest.fixture(scope="module")
def model():
    X = [to_features(a, b) for a, b, _ in EXAMPLES]
    return GraspIt().fit(X, [rt for *_, rt in EXAMPLES])


def test_split_ab_puts_def_on_b():
    a, b = split_ab({"A|isa:x": 1.0, "B|isa:y": 2.0, "DEF|Def": 1.0, "AB|r_lieu": 1.0})
    assert a == {"isa:x": 1.0} and b == {"isa:y": 2.0, "DEF|Def": 1.0}


def test_matrix_scores_equal_rule_by_rule(model):
    f = to_features({"isa:meuble": 1.0, "lex:banc": 1.0}, {"isa:bois": 2.0})
    a, b = split_ab(f)
    expected = [0.5 * (cosine(a, r.left) + cosine(b, r.right)) for r in model.rules]
    assert model.rule_scores([f])[0] == pytest.approx(np.array(expected))


def test_classify_with_explanation(model):
    f = to_features({"isa:meuble": 1.0, "lex:banc": 1.0}, {"isa:bois": 1.0})
    out = model.classify(f, explain=True)
    assert out["type"] == "M" and out["ranking"][0][0] == "M"
    assert len(out["ranking"]) == 2
    assert out["symbols_A"][0][0] == "isa:meuble" and out["symbols_B"][0][0] == "isa:bois"
    assert out["score"] == pytest.approx((out["cos_A"] + out["cos_B"]) / 2)


def test_trim_model_has_fewer_rules():
    X = [to_features(a, b) for a, b, _ in EXAMPLES]
    y = [rt for *_, rt in EXAMPLES]
    assert GraspIt(trim=True).fit(X, y).n_rules < GraspIt().fit(X, y).n_rules

"""Protocole d'évaluation : métriques, découpages stratifiés, McNemar, bootstrap."""
import pytest
from sklearn.metrics import f1_score

from adeb.data import Example, stratified_split
from adeb.evaluate import bootstrap_ci, confusion, macro_prf, mcnemar, stratified_folds

LABELS = ["a", "b", "c"]
Y = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
P = ["a", "a", "b", "a", "b", "b", "b", "c", "c", "c", "a", "c"]


def test_macro_f1_matches_sklearn():
    assert macro_prf(Y, P, LABELS)["F1"] == pytest.approx(f1_score(Y, P, average="macro"))


def test_macro_recall_equals_accuracy_on_balanced_test():
    acc = sum(t == p for t, p in zip(Y, P)) / len(Y)
    assert macro_prf(Y, P, LABELS)["R"] == pytest.approx(acc)


def test_confusion_rows_are_true_labels():
    cm = confusion(Y, P, LABELS)
    assert cm.sum() == len(Y) and list(cm.sum(axis=1)) == [4, 4, 4]
    assert cm[0, 1] == 1          # un « a » prédit « b »


def test_bootstrap_interval_contains_estimate():
    lo, hi = bootstrap_ci(Y * 5, P * 5, LABELS, n=300)
    assert lo <= macro_prf(Y * 5, P * 5, LABELS)["F1"] <= hi


def test_mcnemar():
    y = ["a"] * 20
    same = mcnemar(y, ["a"] * 20, ["a"] * 20)
    assert same["p"] == 1.0
    better = mcnemar(y, ["b"] * 20, ["a"] * 20)    # B corrige 20 erreurs de A
    assert better["c"] == 20 and better["b"] == 0 and better["p"] < 0.001


EX = [Example(f"{r}{i}", {}, r) for r in "xyz" for i in range(10)]


def test_split_is_stratified_disjoint_and_reproducible():
    tr, te = stratified_split(EX, n_train=5, n_test=3, seed=1)
    assert not set(tr) & set(te)
    for r in "xyz":
        assert sum(EX[i].relation == r for i in tr) == 5
        assert sum(EX[i].relation == r for i in te) == 3
    assert (tr, te) == stratified_split(EX, 5, 3, seed=1)
    assert te != stratified_split(EX, 5, 3, seed=2)[1]


def test_split_too_small_raises():
    with pytest.raises(ValueError):
        stratified_split(EX, n_train=8, n_test=3, seed=0)


def test_folds_partition_and_balance():
    y = [e.relation for e in EX]
    folds = stratified_folds(y, k=5, seed=0)
    assert sorted(i for f in folds for i in f) == list(range(len(y)))
    assert all(sum(y[i] == "x" for i in f) == 2 for f in folds)

"""Interface KnowledgeBase, sur la mini-KB au format du squelette."""
from pathlib import Path

import pytest

from adeb.kb import JsonKnowledgeBase, clean

KB_PATH = Path(__file__).parent / "data" / "mini_kb.json"


@pytest.fixture(scope="module")
def kb():
    return JsonKnowledgeBase.load(KB_PATH)


def test_exists_and_resolve(kb):
    assert kb.exists("vélo") and not kb.exists("licorne")
    assert kb.resolve("Vélo") == "vélo"        # essaie aussi les minuscules
    assert kb.resolve("licorne") is None


def test_neighbors_both_directions(kb):
    assert ("véhicule", 80) in kb.neighbors("vélo", "r_isa", "out")
    assert {n for n, _ in kb.neighbors("vélo", "r_holo", "in")} == {"roue", "selle"}


def test_negative_weights_ignored(kb):
    assert "faux-ami" not in {n for n, _ in kb.neighbors("vélo", "r_isa")}


def test_hypernyms_depth(kb):
    assert {n for n, _ in kb.hypernyms("vélo", depth=1)} == {"véhicule", "deux-roues"}
    assert {n for n, _ in kb.hypernyms("vélo", depth=2)} == {"véhicule", "deux-roues", "objet"}
    assert {n for n, _ in kb.hypernyms("vélo", depth=1, min_weight=70)} == {"véhicule"}


def test_refinement_cleaned(kb):
    assert clean("étendue>12345") == "étendue"
    assert "étendue" in {n for n, _ in kb.hypernyms("désert")}


def test_rel_types_and_sem_types(kb):
    assert kb.incoming_rel_types("vélo") == {"r_holo": 2, "r_own": 1}
    assert kb.outgoing_rel_types("vélo") == {"r_has_part": 1}
    assert kb.sem_types("désert") == {"_INFO-SEM-PLACE": 1.0}


def test_lemma(kb):
    assert kb.lemma("vélos") == "vélo"
    assert kb.lemma("vélo") is None

"""Signatures (G18-G19) : contenu des blocs, présence du terme, lemme, sélection des blocs."""
from pathlib import Path

import pytest

from adeb.kb import JsonKnowledgeBase
from adeb.preprocess import split_genitive
from adeb.signature import SignatureBuilder, block_normalize, select

KB_PATH = Path(__file__).parent / "data" / "mini_kb.json"


@pytest.fixture(scope="module")
def sb():
    return SignatureBuilder(JsonKnowledgeBase.load(KB_PATH), cache_path=None)


def test_signature_contains_term_and_blocks(sb):
    sig = sb.term_signature("vélo")
    assert "lex:vélo" in sig                                   # le terme lui-même (bloc H)
    assert {"isa:véhicule", "isa:deux-roues"} <= sig.keys()     # hyperonymes (bloc H)
    assert "sem:_INFO-SEM-THING-ARTEFACT" in sig                # bloc SST
    assert {"in:r_holo", "in:r_own", "out:r_has_part"} <= sig.keys()  # bloc TRT
    assert "pos:Nom:Mas" in sig and "pos:Nom:Mas+SG" not in sig


def test_unknown_term(sb):
    assert sb.term_signature("licorne") == {"lex:licorne": 1.0, "unknown": 1.0}


def test_inflected_form_gets_lemma_signature(sb):
    sig = sb.term_signature("vélos")
    assert "lex:vélos" in sig and "lex:vélo" in sig
    assert "isa:véhicule" in sig and "in:r_holo" in sig


def test_select_blocks(sb):
    f = sb.features(split_genitive("roue du vélo"))
    only_h = select(f, {"H"})
    assert only_h and all(k[2:].startswith(("isa:", "lex:")) for k in only_h)
    with_def = select(f, {"H", "DEF"})
    assert {"DEF|Det", "DEF|Def"} <= with_def.keys()
    assert not any(k.startswith("AB|") for k in select(f, {"H", "TRT", "SST", "DEF"}))


def test_block_normalize_unit_blocks():
    x = block_normalize({"A|a": 3.0, "A|b": 4.0, "B|c": 2.0})
    assert x == {"A|a": 0.6, "A|b": 0.8, "B|c": 1.0}

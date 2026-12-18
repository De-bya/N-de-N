"""Le système tourne de bout en bout sur les fichiers de départ du TP (sans réseau)."""
from adeb.demo_starter import CONFIGS, leave_one_out, load


def test_starter_end_to_end():
    kb, sb, ex, total = load()
    assert total == 30 and len(ex) == 8          # comme le squelette : A et B connus de la mini-KB
    assert {r for *_, r in ex} == {"r_own-1", "r_objet>matière", "r_lieu>origine", "r_lieu"}
    for _, groups in CONFIGS:
        assert leave_one_out(ex, groups) >= 0.75


def test_deeper_hypernyms_reach_lieu():
    kb, sb, *_ = load(depth=3)
    assert "isa:lieu" in sb.term_signature("désert")
    kb1, sb1, *_ = load(depth=1)
    assert "isa:lieu" not in sb1.term_signature("désert")

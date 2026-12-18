"""Test caché : lecture des fichiers de l'enseignant et règle du top-2."""
import pytest

from adeb.hidden_test import read_tsv, top2_choice


def test_read_formats(tmp_path):
    f = tmp_path / "t.tsv"
    f.write_text("phrase\trelation\n"                       # en-tête ignorée
                 "coque du bateau\tr_holo\n"
                 "portrait de Van Gogh\tD\tAC\n"            # abréviations, 2 labels
                 "cigares de La Havane\tcigares\t\tLa Havane\tr_lieu>origine\n"   # format du corpus
                 "tour de Pise\n", encoding="utf-8")         # sans label
    assert read_tsv(f) == [("coque du bateau", ["r_holo"]),
                           ("portrait de Van Gogh", ["r_depict", "r_product_of"]),
                           ("cigares de La Havane", ["r_lieu>origine"]),
                           ("tour de Pise", [])]


def test_unknown_relation_raises(tmp_path):
    f = tmp_path / "t.tsv"
    f.write_text("coque du bateau\tr_holo\nvol des oiseaux\tr_vol\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_tsv(f)


def test_top2_choice():
    assert top2_choice(["r_depict", "r_product_of"], ["r_topic", "r_product_of"]) == "r_product_of"
    assert top2_choice(["r_depict"], ["r_topic", "r_lieu"]) == "r_topic"

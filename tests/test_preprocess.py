"""Segmentation A / B : 10 cas pièges (jalon S4) et traits de définitude (G16)."""
import pytest

from adeb.preprocess import candidates, choose_split, split_genitive

KNOWN = {"lunettes de soleil", "marque", "lunettes", "soleil", "restaurant", "fruits de mer",
         "chef de gare", "Lyon", "chef", "gare", "mer"}


@pytest.mark.parametrize("phrase, a, det, b", [
    ("désert d'Algérie", "désert", None, "Algérie"),
    ("photo d'une famille", "photo", "une", "famille"),
    ("photo de famille", "photo", None, "famille"),
    ("rhum de la Martinique", "rhum", "la", "Martinique"),
    ("coque du bateau", "coque", "le", "bateau"),
    ("écaille de l'esturgeon", "écaille", "l'", "esturgeon"),
    ("vol des oiseaux", "vol", "les", "oiseaux"),
    ("photo d'un coucher", "photo", "un", "coucher"),
    ("cigares de La Havane", "cigares", None, "La Havane"),   # article du nom propre gardé dans B
    ("film   d’horreur", "film", None, "horreur"),            # apostrophe typographique, espaces
])
def test_segmentation(phrase, a, det, b):
    g = split_genitive(phrase)
    assert (g.a, g.det, g.b) == (a, det, b)


def test_candidates_listed_left_to_right():
    cuts = [(g.a, g.b) for g in candidates("lunettes de soleil de marque")]
    assert cuts == [("lunettes", "soleil de marque"), ("lunettes de soleil", "marque")]


@pytest.mark.parametrize("phrase, a, b", [
    ("lunettes de soleil de marque", "lunettes de soleil", "marque"),
    ("restaurant de fruits de mer", "restaurant", "fruits de mer"),
    ("chef de gare de Lyon", "chef de gare", "Lyon"),
])
def test_multiple_prepositions_use_kb(phrase, a, b):
    g = choose_split(phrase, KNOWN.__contains__)
    assert (g.a, g.b) == (a, b)


def test_no_known_cut_falls_back_to_first():
    g = choose_split("truc de machin de bidule", lambda t: False)
    assert (g.a, g.b) == ("truc", "machin de bidule")


def test_no_preposition():
    assert split_genitive("tour Eiffel") is None


@pytest.mark.parametrize("phrase, has_det, definite", [
    ("chat du rabbin", True, True),        # du = de + le
    ("écran de cinéma", False, False),
    ("tableau de Chagall", False, True),   # nom propre : forcé défini
    ("photo d'une famille", True, False),
])
def test_definiteness(phrase, has_det, definite):
    g = split_genitive(phrase)
    assert (g.has_det, g.is_definite) == (has_det, definite)

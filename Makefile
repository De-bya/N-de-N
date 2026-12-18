PY = python -X utf8

.PHONY: run test features demo

# Reproduit les expériences 1 à 3 (5 découpages) et écrit reports/socle.md
run:
	$(PY) -m adeb.run

# Tests unitaires
test:
	$(PY) -m pytest -q

# Recalcule les traits (signatures) de tout le corpus (cache JDM)
features:
	$(PY) -m adeb.build_features

# Démo sur la mini-KB et le corpus d'exemple du TP (sans JeuxDeMots, sans réseau)
demo:
	$(PY) -m adeb.demo_starter

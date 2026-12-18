PY = python -X utf8

.PHONY: run test features

# Reproduit les expériences 1 à 3 (5 découpages) et écrit reports/socle.md
run:
	$(PY) -m adeb.run

# Tests unitaires
test:
	$(PY) -m pytest -q

# Recalcule les traits (signatures) de tout le corpus (cache JDM)
features:
	$(PY) -m adeb.build_features

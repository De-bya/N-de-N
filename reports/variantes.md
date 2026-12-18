# Variantes comparées au socle

5 découpages (graines [0, 1, 2, 3, 4]), 50 entraînement / 30 test par type ; mêmes découpages que le rapport du socle. Tous les hyperparamètres sont choisis par validation croisée sur l'entraînement de chaque découpage. McNemar : prédictions des 5 découpages réunies, contre le socle. Durée : 13.2 min.

| Variante | Niveau | F1 | IC 95 % | vs socle : gagnés / perdus (p) | Apprentissage (s) | Test (ms / ex.) | Taille (valeurs) | Exemples d'entraînement |
|---|---|---|---|---|---|---|---|---|
| socle | référence | **0.619 ± 0.010** | [0.568 ; 0.659] | — | 1.66 ± 0.44 | 0.46 ± 0.01 | 308,398 | 750 |
| seuil+trim | standard | **0.727 ± 0.019** | [0.683 ; 0.764] | +404 / −169 (p = 1.4e-22) | 0.42 ± 0.13 | 0.25 ± 0.01 | 27,757 | 750 |
| A7 | ambitieux | **0.842 ± 0.014** | [0.805 ; 0.873] | +567 / −69 (p = 1.9e-86) | 2.69 ± 0.39 | 0.34 ± 0.01 | 240,762 | 750 |
| A7+POS | standard (B5) | **0.847 ± 0.017** | [0.811 ; 0.878] | +579 / −69 (p = 6e-89) | 2.87 ± 0.36 | 0.36 ± 0.01 | 241,719 | 750 |
| A7+AB | piège (circulaire) | **0.872 ± 0.012** | [0.840 ; 0.901] | +653 / −87 (p = 8.1e-96) | 2.59 ± 0.32 | 0.39 ± 0.01 | 243,930 | 750 |
| D1 GRASP-it réglé | standard (D1) | **0.744 ± 0.030** | [0.701 ; 0.780] | +449 / −180 (p = 1.2e-26) | 1.41 ± 0.60 | 0.25 ± 0.01 | 47,697 | 1714 |
| D1 A7 | standard (D1) | **0.875 ± 0.019** | [0.841 ; 0.903] | +635 / −64 (p = 4.3e-103) | 5.47 ± 1.07 | 0.34 ± 0.00 | 389,841 | 1714 |

## Hyperparamètres choisis (CV sur l'entraînement)

| Découpage | Critère | Normalisation | Seuil | Trim | C (A7) |
|---|---|---|---|---|---|
| 0 | concat | True | 0.2 | True | 10 |
| 1 | concat | True | 0.2 | True | 10 |
| 2 | mean | True | 0.2 | True | 300 |
| 3 | mean | True | 0.2 | True | 300 |
| 4 | mean | True | 0.2 | True | 30 |

## Front de Pareto (F1 contre temps de test)

Une variante est sur le front si aucune autre n'est à la fois plus juste et plus rapide.

Sur le front (hors A7+AB, exclue) : seuil+trim (F1 0.727, 0.25 ms), D1 GRASP-it réglé (F1 0.744, 0.25 ms), D1 A7 (F1 0.875, 0.34 ms).

## F1 par type : socle contre A7

| Type | socle | A7 | écart |
|---|---|---|---|
| r_holo | 0.457 | 0.849 | +0.392 |
| r_depict | 0.528 | 0.902 | +0.375 |
| r_quantificateur | 0.505 | 0.843 | +0.338 |
| r_objet>matière | 0.663 | 0.910 | +0.247 |
| r_own-1 | 0.508 | 0.745 | +0.237 |
| r_product_of | 0.511 | 0.742 | +0.231 |
| r_topic | 0.568 | 0.799 | +0.231 |
| r_processus>patient | 0.620 | 0.849 | +0.228 |
| r_has_property-1 | 0.746 | 0.946 | +0.200 |
| r_processus>agent | 0.625 | 0.816 | +0.191 |
| r_social_tie | 0.702 | 0.872 | +0.170 |
| r_processus>instr-1 | 0.687 | 0.840 | +0.153 |
| r_has_causatif | 0.759 | 0.899 | +0.140 |
| r_lieu>origine | 0.756 | 0.864 | +0.108 |
| r_lieu | 0.653 | 0.752 | +0.099 |

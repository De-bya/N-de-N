# Socle GRASP-it — expériences 1 à 3

Configuration `socle` : 5 découpages (graines [0, 1, 2, 3, 4]), 50 entraînement / 30 test par type, seuil de fusion 0.5. Valeurs : moyenne ± écart-type sur les découpages ; IC = intervalle de confiance à 95 % par bootstrap (1000 tirages), moyenne des bornes. Durée totale : 8.2 min.

## Réglages choisis par validation croisée sur l'entraînement

| Découpage | Critère de fusion | Normalisation | F1 en CV (entraînement) |
|---|---|---|---|
| 0 | concat | True | 0.604 |
| 1 | concat | True | 0.628 |
| 2 | mean | True | 0.558 |
| 3 | mean | True | 0.622 |
| 4 | mean | True | 0.626 |

Choix le plus fréquent : critère « mean », normalisation oui (3 découpages sur 5).

## Expériences 1 et 2 : familles de traits (tableaux 2 et 4 de l'article)

| Traits | P (%) | R (%) | F1 | IC 95 % du F1 | Règles | Article (F1) |
|---|---|---|---|---|---|---|
| H | 50.8 ± 1.8 | 49.8 ± 1.6 | **0.495 ± 0.017** | [0.443 ; 0.536] | 863 | 0.653 |
| H+SST | 53.9 ± 2.0 | 52.9 ± 1.9 | **0.527 ± 0.019** | [0.476 ; 0.568] | 900 | 0.691 |
| H+TRT | 58.6 ± 2.0 | 57.5 ± 1.3 | **0.574 ± 0.016** | [0.523 ; 0.614] | 1114 | 0.767 |
| H+TRT+SST | 62.3 ± 1.6 | 61.6 ± 1.3 | **0.614 ± 0.014** | [0.563 ; 0.654] | 1154 | 0.772 |
| H+TRT+SST+DEF | 62.8 ± 1.2 | 62.1 ± 0.9 | **0.619 ± 0.010** | [0.568 ; 0.659] | 1157 | 0.795 |

Rappel = exactitude ici : le test est équilibré (même nombre d'exemples par type).

### Tests de McNemar (prédictions de tous les découpages réunies)

| Comparaison | B juste, A faux | A juste, B faux | p-valeur |
|---|---|---|---|
| H → H+SST | 136 | 66 | 1.2e-06 |
| H → H+TRT | 313 | 140 | 6.4e-16 |
| H+TRT → H+TRT+SST | 125 | 33 | 4.5e-13 |
| H+TRT+SST → H+TRT+SST+DEF | 14 | 2 | 0.006 |

### Expérience 2 : effet de DEF par type (F1 moyen)

| Type | sans DEF | avec DEF | écart |
|---|---|---|---|
| r_objet>matière (M) | 0.635 | 0.663 | +0.028 |
| r_product_of (AC) | 0.500 | 0.511 | +0.010 |
| r_holo (H) | 0.447 | 0.457 | +0.010 |
| r_quantificateur (Q) | 0.497 | 0.505 | +0.009 |
| r_processus>agent (A) | 0.620 | 0.625 | +0.005 |
| r_processus>instr-1 (I) | 0.683 | 0.687 | +0.005 |
| r_topic (T) | 0.563 | 0.568 | +0.004 |
| r_processus>patient (P) | 0.617 | 0.620 | +0.004 |
| r_has_property-1 (Ca) | 0.744 | 0.746 | +0.003 |
| r_social_tie (LS) | 0.700 | 0.702 | +0.002 |
| r_own-1 (Po) | 0.506 | 0.508 | +0.002 |
| r_lieu (L) | 0.652 | 0.653 | +0.000 |
| r_depict (D) | 0.528 | 0.528 | +0.000 |
| r_lieu>origine (O) | 0.757 | 0.756 | -0.001 |
| r_has_causatif (Co) | 0.760 | 0.759 | -0.001 |

### Matrice de confusion (H+TRT+SST+DEF, découpages réunis ; lignes = attendu)

| | D | Co | Ca | H | L | O | M | Po | A | I | P | AC | Q | LS | T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **D** | 80 | 8 | 5 | 13 | 1 | · | 3 | 2 | 6 | · | 10 | 13 | · | 8 | 1 |
| **Co** | 3 | 112 | 1 | 3 | 1 | · | · | · | 1 | 3 | 18 | · | 3 | · | 5 |
| **Ca** | 3 | 1 | 109 | 6 | 2 | · | 3 | 3 | 9 | · | 7 | 1 | 1 | 4 | 1 |
| **H** | 16 | · | 1 | 69 | 3 | · | 11 | 7 | 3 | 5 | 8 | 10 | 7 | 8 | 2 |
| **L** | 6 | · | 3 | 10 | 95 | 18 | · | 4 | · | 2 | 2 | 4 | 2 | 4 | · |
| **O** | · | · | · | · | 25 | 110 | · | 6 | · | · | · | 6 | · | 3 | · |
| **M** | 2 | · | 1 | 11 | 4 | 1 | 98 | 7 | 2 | 4 | 4 | 4 | 12 | · | · |
| **Po** | · | · | 4 | 3 | 2 | · | 1 | 76 | 7 | 5 | 1 | 21 | 4 | 24 | 2 |
| **A** | 3 | 2 | 4 | 2 | · | · | · | 2 | 95 | · | 21 | 5 | 2 | 11 | 3 |
| **I** | 4 | 2 | 1 | 7 | 2 | 1 | 1 | 4 | · | 101 | 2 | · | 6 | 2 | 17 |
| **P** | 6 | 2 | 3 | 2 | 2 | · | 4 | · | 15 | 1 | 111 | · | 3 | 1 | · |
| **AC** | 14 | · | 2 | 6 | 2 | 5 | 1 | 25 | 4 | 2 | 1 | 77 | 1 | 4 | 6 |
| **Q** | · | 3 | 6 | 16 | · | 1 | 21 | 4 | 5 | 5 | 10 | 3 | 66 | 3 | 7 |
| **LS** | 9 | · | 1 | · | 1 | 5 | · | 7 | 3 | · | 2 | 1 | 1 | 120 | · |
| **T** | 7 | 15 | 1 | 5 | 1 | · | 1 | 1 | 4 | 16 | 10 | 7 | 3 | 1 | 78 |

Confusions les plus fréquentes (dans les deux sens) : Po↔AC (46), L↔O (43), A↔P (36), I↔T (33), M↔Q (33).

## Expérience 3 : élagage (tableau 3 de l'article)

| | F1 | Règles | Apprentissage (s) | Test (ms / exemple) | Article : F1, règles, temps |
|---|---|---|---|---|---|
| No Trim | 0.619 ± 0.010 | 1157 ± 26 | 1.72 ± 0.47 | 0.48 ± 0.01 | 0.798, 1384, 93 s |
| Trim | 0.644 ± 0.009 | 343 ± 26 | 1.33 ± 0.46 | 0.30 ± 0.01 | 0.770, 49, 25 s |

## Sensibilité : ordre des exemples et seuil de fusion

La fusion est gloutonne : le résultat dépend de l'ordre dans lequel on présente les exemples. Pour chaque découpage, 5 ordres mélangés :

| Découpage | F1 min | F1 max | écart-type |
|---|---|---|---|
| 0 | 0.612 | 0.647 | 0.013 |
| 1 | 0.628 | 0.657 | 0.014 |
| 2 | 0.628 | 0.637 | 0.004 |
| 3 | 0.585 | 0.625 | 0.015 |
| 4 | 0.588 | 0.616 | 0.011 |

F1 en validation croisée sur l'entraînement selon le seuil (moyenne des découpages) :

| Seuil | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| F1 (CV) | 0.659 | 0.657 | 0.652 | 0.608 | 0.558 | 0.563 |

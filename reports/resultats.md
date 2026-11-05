# Résultats — étape 3

Train : 1352 formes, test : 812 formes, 15 relations.

## GRASP-it (réimplémentation)

| Configuration | P (%) | R (%) | F1 | #règles | apprentissage | inférence / forme | article F1 |
|---|---|---|---|---|---|---|---|
| H | 54.1 | 54.2 | 0.537 | 2646 | 44.4 s | 0.36 ms | 0,653 |
| H+SST | 55.5 | 55.3 | 0.549 | 2625 | 44.3 s | 0.48 ms | 0,691 |
| H+TRT | 62.3 | 61.5 | 0.612 | 2381 | 47.6 s | 1.12 ms | 0,767 |
| H+TRT+SST | 66.5 | 65.6 | 0.653 | 2296 | 37.3 s | 0.91 ms | 0,772 |
| H+TRT+SST+DEF | 67.1 | 66.1 | 0.658 | 2291 | 34.0 s | 0.76 ms | 0,795 |
| H+TRT+SST+DEF (trim) | 66.9 | 65.7 | 0.656 | 939 | 34.9 s | 0.55 ms | 0,77 |

## Régression logistique sur le pseudo-embedding

F1 test = split fixe ; F1 CV = validation croisée à 5 plis sur tout le corpus.

| Traits | P (%) | R (%) | F1 test | F1 CV (± écart-type) | apprentissage | inférence / forme |
|---|---|---|---|---|---|---|
| H | 75.1 | 75.0 | 0.748 | 0.770 ± 0.010 | 4.2 s | 0.20 ms |
| H+SST | 78.8 | 78.8 | 0.786 | 0.800 ± 0.009 | 4.1 s | 0.23 ms |
| H+TRT | 84.8 | 84.7 | 0.846 | 0.857 ± 0.011 | 4.6 s | 0.45 ms |
| H+TRT+SST | 86.3 | 86.2 | 0.861 | 0.863 ± 0.013 | 4.9 s | 0.36 ms |
| H+TRT+SST+DEF | 87.5 | 87.5 | 0.874 | 0.900 ± 0.014 | 5.4 s | 0.47 ms |
| H+TRT+SST+DEF+POS | 88.7 | 88.5 | 0.885 | 0.904 ± 0.015 | 6.4 s | 0.43 ms |
| H+TRT+SST+DEF+POS+AB | 90.1 | 90.1 | 0.900 | 0.914 ± 0.016 | 6.1 s | 0.41 ms |
| AB seul | 60.2 | 48.2 | 0.504 | 0.512 ± 0.010 | 0.5 s | 0.03 ms |

## Détail par relation — régression logistique H+TRT+SST+DEF+POS+AB

```
                     precision    recall  f1-score   support

           r_depict      0.914     0.930     0.922        57
     r_has_causatif      0.891     0.907     0.899        54
   r_has_property-1      0.945     0.963     0.954        54
             r_holo      0.889     0.960     0.923        50
             r_lieu      0.875     0.845     0.860        58
     r_lieu>origine      0.958     0.902     0.929        51
    r_objet>matière      0.929     0.963     0.945        54
            r_own-1      0.860     0.891     0.875        55
  r_processus>agent      0.863     0.800     0.830        55
r_processus>instr-1      0.943     0.926     0.935        54
r_processus>patient      0.831     0.891     0.860        55
       r_product_of      1.000     0.909     0.952        55
   r_quantificateur      0.900     0.865     0.882        52
       r_social_tie      0.881     0.929     0.904        56
            r_topic      0.843     0.827     0.835        52

           accuracy                          0.900       812
          macro avg      0.901     0.901     0.900       812
       weighted avg      0.901     0.900     0.900       812

```

### Matrice de confusion (lignes = attendu, colonnes = prédit)

| | D | Co | Ca | H | L | O | M | Po | A | I | P | AC | Q | LS | T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **D** | 53 | 1 | · | · | · | · | · | · | 2 | · | 1 | · | · | · | · |
| **Co** | · | 49 | 1 | · | · | · | · | · | · | · | 1 | · | 2 | · | 1 |
| **Ca** | · | 1 | 52 | · | · | · | · | · | · | · | 1 | · | · | · | · |
| **H** | 1 | · | · | 48 | 1 | · | · | · | · | · | · | · | · | · | · |
| **L** | · | 2 | · | 1 | 49 | 2 | · | 3 | · | · | · | · | · | 1 | · |
| **O** | · | · | · | · | 3 | 46 | · | · | · | · | · | · | · | 2 | · |
| **M** | · | · | · | · | · | · | 52 | · | · | · | · | · | 2 | · | · |
| **Po** | 1 | · | · | 2 | · | · | · | 49 | 1 | · | · | · | · | 2 | · |
| **A** | · | · | · | · | · | · | · | 2 | 44 | · | 7 | · | · | 2 | · |
| **I** | · | · | · | · | · | · | · | · | · | 50 | · | · | · | · | 4 |
| **P** | 1 | 1 | 2 | · | · | · | · | · | 2 | · | 49 | · | · | · | · |
| **AC** | 1 | · | · | · | 2 | · | · | 1 | 1 | · | · | 50 | · | · | · |
| **Q** | · | · | · | · | · | · | 4 | · | · | · | · | · | 45 | · | 3 |
| **LS** | 1 | · | · | · | 1 | · | · | 2 | · | · | · | · | · | 52 | · |
| **T** | · | 1 | · | 3 | · | · | · | · | 1 | 3 | · | · | 1 | · | 43 |

### Confusions les plus fréquentes

- r_processus>agent → r_processus>patient (7) : inauguration du maire, nidification des oiseaux, jugement du tribunal, croissance des plantes
- r_processus>instr-1 → r_topic (4) : tenue de travail, salle d'opération, robot de cuisine, chaussures de randonnée
- r_quantificateur → r_objet>matière (4) : mèche de cheveux, filet d'oranges, pelote de laine, cuillère de sirop
- r_lieu>origine → r_lieu (3) : lettre de Rome, bœuf de Kobe, cigares de La Havane
- r_topic → r_holo (3) : ministère de l'Éducation, salon de l'automobile, foire du livre
- r_topic → r_processus>instr-1 (3) : brochure de prévention, rayon de bricolage, permis de chasse
- r_lieu → r_own-1 (3) : îles de la Méditerranée, mines du Chili, pompes de la station
- r_quantificateur → r_topic (3) : groupe d'étudiants, caisse de bouteilles, foule de curieux

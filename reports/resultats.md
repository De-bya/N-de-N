# Résultats — étape 3

Train : 1352 formes, test : 812 formes, 15 relations.

## GRASP-it (réimplémentation)

| Configuration | P (%) | R (%) | F1 | #règles | apprentissage | inférence / forme | article F1 |
|---|---|---|---|---|---|---|---|
| H | 54.1 | 54.2 | 0.537 | 2646 | 33.3 s | 0.27 ms | 0,653 |
| H+SST | 55.5 | 55.3 | 0.549 | 2625 | 32.0 s | 0.43 ms | 0,691 |
| H+TRT | 62.3 | 61.5 | 0.612 | 2381 | 28.2 s | 0.68 ms | 0,767 |
| H+TRT+SST | 66.5 | 65.6 | 0.653 | 2296 | 25.7 s | 0.70 ms | 0,772 |
| H+TRT+SST+DEF | 67.1 | 66.1 | 0.658 | 2291 | 26.0 s | 0.71 ms | 0,795 |
| H+TRT+SST+DEF (trim) | 66.9 | 65.7 | 0.656 | 939 | 27.1 s | 0.49 ms | 0,77 |

## Régression logistique sur le pseudo-embedding

F1 test = split fixe ; F1 CV = validation croisée à 5 plis sur tout le corpus.

| Traits | P (%) | R (%) | F1 test | F1 CV (± écart-type) | apprentissage | inférence / forme |
|---|---|---|---|---|---|---|
| H | 75.2 | 74.9 | 0.747 | 0.761 ± 0.010 | 3.3 s | 0.17 ms |
| H+SST | 77.9 | 77.6 | 0.775 | 0.785 ± 0.017 | 3.3 s | 0.19 ms |
| H+TRT | 84.0 | 83.8 | 0.837 | 0.843 ± 0.015 | 3.5 s | 0.34 ms |
| H+TRT+SST | 85.5 | 85.3 | 0.853 | 0.852 ± 0.010 | 2.7 s | 0.35 ms |
| H+TRT+SST+DEF | 87.3 | 87.1 | 0.870 | 0.885 ± 0.016 | 4.7 s | 0.37 ms |
| H+TRT+SST+DEF+POS | 88.4 | 88.3 | 0.883 | 0.891 ± 0.013 | 4.6 s | 0.39 ms |
| H+TRT+SST+DEF+POS+AB | 89.1 | 89.0 | 0.890 | 0.906 ± 0.017 | 4.6 s | 0.44 ms |
| AB seul | 60.8 | 49.0 | 0.510 | 0.515 ± 0.016 | 0.2 s | 0.02 ms |

## Détail par relation — régression logistique H+TRT+SST+DEF+POS+AB

```
                     precision    recall  f1-score   support

           r_depict      0.930     0.930     0.930        57
     r_has_causatif      0.875     0.907     0.891        54
   r_has_property-1      0.945     0.963     0.954        54
             r_holo      0.920     0.920     0.920        50
             r_lieu      0.836     0.793     0.814        58
     r_lieu>origine      0.902     0.902     0.902        51
    r_objet>matière      0.963     0.963     0.963        54
            r_own-1      0.833     0.909     0.870        55
  r_processus>agent      0.830     0.800     0.815        55
r_processus>instr-1      0.925     0.907     0.916        54
r_processus>patient      0.828     0.873     0.850        55
       r_product_of      1.000     0.855     0.922        55
   r_quantificateur      0.902     0.885     0.893        52
       r_social_tie      0.836     0.911     0.872        56
            r_topic      0.843     0.827     0.835        52

           accuracy                          0.889       812
          macro avg      0.891     0.890     0.890       812
       weighted avg      0.891     0.889     0.889       812

```

### Matrice de confusion (lignes = attendu, colonnes = prédit)

| | D | Co | Ca | H | L | O | M | Po | A | I | P | AC | Q | LS | T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **D** | 53 | 1 | · | · | · | · | · | · | 2 | · | 1 | · | · | · | · |
| **Co** | · | 49 | 1 | · | · | · | · | · | · | · | 1 | · | 2 | · | 1 |
| **Ca** | · | 1 | 52 | · | · | · | · | · | · | · | 1 | · | · | · | · |
| **H** | 1 | · | · | 46 | 1 | · | · | · | · | · | · | · | · | 2 | · |
| **L** | · | 2 | · | 1 | 46 | 4 | · | 3 | · | · | · | · | · | 2 | · |
| **O** | · | · | · | · | 3 | 46 | · | · | · | · | · | · | · | 2 | · |
| **M** | · | · | · | · | · | · | 52 | · | · | · | · | · | 2 | · | · |
| **Po** | 1 | · | · | 1 | · | · | · | 50 | 1 | · | · | · | · | 2 | · |
| **A** | · | · | · | · | · | · | · | 2 | 44 | · | 7 | · | · | 2 | · |
| **I** | · | · | · | · | · | · | · | 1 | · | 49 | · | · | 1 | · | 3 |
| **P** | 1 | 1 | 2 | · | · | · | · | · | 3 | · | 48 | · | · | · | · |
| **AC** | · | · | · | · | 3 | 1 | · | 2 | 2 | · | · | 47 | · | · | · |
| **Q** | · | · | · | · | · | · | 2 | · | · | · | · | · | 46 | · | 4 |
| **LS** | 1 | · | · | 1 | 1 | · | · | 2 | · | · | · | · | · | 51 | · |
| **T** | · | 2 | · | 1 | 1 | · | · | · | 1 | 4 | · | · | · | · | 43 |

### Confusions les plus fréquentes

- r_processus>agent → r_processus>patient (7) : inauguration du maire, nidification des oiseaux, jugement du tribunal, croissance des plantes
- r_topic → r_processus>instr-1 (4) : brochure de prévention, chaîne d'information, rayon de bricolage, permis de chasse
- r_lieu → r_lieu>origine (4) : crocodiles du Nil, aurores de Laponie, ruelles de Lisbonne, canicule de Séville
- r_quantificateur → r_topic (4) : caisse de bouteilles, année de travail, foule de curieux, siècle d'histoire
- r_lieu>origine → r_lieu (3) : lettre de Rome, bœuf de Kobe, cigares de La Havane
- r_lieu → r_own-1 (3) : îles de la Méditerranée, mines du Chili, pompes de la station
- r_processus>patient → r_processus>agent (3) : dressage du chiot, adoption du chiot, remorquage de l'épave
- r_processus>instr-1 → r_topic (3) : tenue de travail, salle d'opération, robot de cuisine

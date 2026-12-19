# N de N — Que veut dire « de » ?

## Le problème

En français, on relie très souvent deux noms avec « de ». Pourtant, ce petit mot ne veut pas
toujours dire la même chose :

| Expression | Ce que « de » exprime |
|---|---|
| saucisse **de** Toulouse | l'**origine** : la saucisse vient de Toulouse |
| tabouret **de** bois | la **matière** : le tabouret est fait en bois |
| coque **du** bateau | une **partie** : la coque fait partie du bateau |
| fusil **du** soldat | la **possession** : le fusil appartient au soldat |
| portrait **de** Van Gogh | l'**auteur** : Van Gogh a peint le portrait |
| photo **d'une** famille | une **représentation** : la photo montre une famille |
| photo **de** famille | un **thème** : une photo « de famille », comme un genre |

Pour un ordinateur, « tabouret de bois » et « saucisse de Toulouse » ont la même forme : un nom,
« de », un autre nom. **Le but : deviner automatiquement la relation cachée derrière « A de B »**,
parmi les 15 types de l'article de H. Guenoune et M. Lafourcade (IC@PFIA 2024).

Le projet suit le TP « A de B ». On reproduit d'abord l'algorithme de l'article, **GRASP-it**
(le *socle*), avec ses trois expériences. Puis on le compare à des **variantes**, dans les mêmes
conditions.

## L'idée en deux phrases

1. **Chaque mot reçoit une « fiche d'identité »** (une *signature*), construite avec le réseau
   lexical **JeuxDeMots** : ce qu'il est (« tabouret » est un meuble), sa catégorie générale
   (objet, lieu, personne…), les relations dans lesquelles il apparaît souvent, et l'article
   devant B (« photo **d'une** famille » ≠ « photo **de** famille »).
2. **GRASP-it apprend des règles** : chaque exemple devient une règle (fiche de A, fiche de B,
   relation) ; les règles de même relation qui se ressemblent fusionnent ; une nouvelle
   expression reçoit la relation de la règle la plus proche (similarité cosinus).

## Installation

Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
python -X utf8 -m pytest -q          # 66 tests unitaires
```

Les traits de tout le corpus sont fournis (`data/features/`). Le cache des réponses de
JeuxDeMots (`cache/`, environ 1,2 Go) n'est pas dans le dépôt. Il ne sert que dans deux cas :
- recalculer les traits (`make features`, environ 40 min) ;
- prédire des mots jamais vus, par des requêtes à l'API JeuxDeMots limitées à 0,8 s par
  expression.

## Reproduire les résultats

Une seule commande relance toutes les expériences et réécrit les rapports :

```bash
make run                              # ou : python -X utf8 -m adeb.run
```

| Sortie | Contenu | Durée |
|---|---|---|
| [reports/socle.md](reports/socle.md) | expériences 1 à 3 de l'article, sensibilité à l'ordre et au seuil | ≈ 8 min |
| [reports/variantes.md](reports/variantes.md) | variantes comparées au socle, front de Pareto | ≈ 25 min |

Les graines sont fixées et les configurations versionnées dans [configs/](configs/). Les mêmes
chiffres reviennent à chaque exécution ; seuls les temps varient.

## Essayer le programme

```bash
python -X utf8 -m adeb.predict "tabouret de bois" "photo d'une famille"
python -X utf8 -m adeb.predict "roue de la charrette" --grasp --explain 4
python -X utf8 -m adeb.predict -i                       # mode interactif
```

Avec `--grasp --explain`, le programme montre trois choses :
- **la règle utilisée**, et combien d'exemples elle regroupe ;
- la relation choisie ;
- **les symboles communs qui ont le plus pesé**, côté A et côté B.

```
roue de la charrette  =>  r_own-1 (Possession, score 59%)
    autres : r_holo 58%, r_product_of 58%
    règle n° 7 : 147 exemple(s) fusionné(s), w = 146
      +0.06  A|in:r_has_part
      +0.03  B|isa:personne        ← JeuxDeMots range aussi « charrette » parmi les personnes
```

Cette réponse est fausse : la bonne relation (partie d'un tout) arrive deuxième, à un point
près. Elle illustre deux faiblesses analysées plus bas : les règles trop générales, et la
polysémie dans la base.

## Le test caché 

La configuration est **figée** dans [configs/final.json](configs/final.json) et les modèles
correspondants sont dans `models/`. 

```bash
python -X utf8 -m adeb.hidden_test test.tsv --ambigus ambigus.tsv               # modèle final
python -X utf8 -m adeb.hidden_test test.tsv --ambigus ambigus.tsv --model grasp  # socle réglé
```

Le script affiche quatre mesures :
- le **F1 macro** ;
- le **F1 multi-label top-2** sur les cas ambigus : une réponse est juste si l'une des deux
  relations les plus probables est admissible ;
- le **temps moyen par expression** ;
- la **taille du modèle**.

Format du fichier : une expression par ligne, puis la ou les relations, séparées par des
tabulations. Les relations s'écrivent en nom complet (`r_holo`) ou en abréviation de l'article
(`H`).

Deux fichiers d'exemple permettent de répéter : [data/exemple_test_cache.tsv](data/exemple_test_cache.tsv)
et [data/exemple_ambigus.tsv](data/exemple_ambigus.tsv).

Pour refaire le choix de la configuration (en validation croisée) et réentraîner :
`python -X utf8 -m adeb.train --select`.

## Organisation du code

| Fichier | Rôle |
|---|---|
| [adeb/kb.py](adeb/kb.py) | interface `KnowledgeBase` (`exists`, `neighbors`, `hypernyms`, `incoming_rel_types`, `sem_types`) ; JeuxDeMots par l'API avec cache SQLite, ou fichier JSON au format `mini_kb.json` |
| [adeb/preprocess.py](adeb/preprocess.py) | découpage A / B, prépositions multiples, déterminant et définitude |
| [adeb/signature.py](adeb/signature.py) | signatures des termes (blocs H, SST, TRT, POS) et traits de la paire (DEF, AB) |
| [adeb/similarity.py](adeb/similarity.py) | cosinus, Jaccard, Dice sur vecteurs creux ; contribution de chaque symbole |
| [adeb/learn.py](adeb/learn.py) | règles GRASP-it, fusion gloutonne paramétrable, élagage (Trim) |
| [adeb/classify.py](adeb/classify.py) | classification par la meilleure règle, `classify(..., explain=True)` |
| [adeb/models.py](adeb/models.py) | régression logistique (variante A7) |
| [adeb/data.py](adeb/data.py), [adeb/evaluate.py](adeb/evaluate.py) | découpages stratifiés ; F1 macro, bootstrap, McNemar, validation croisée |
| [adeb/experiments.py](adeb/experiments.py), [adeb/variants.py](adeb/variants.py), [adeb/run.py](adeb/run.py) | expériences, variantes, commande unique |
| [adeb/tree.py](adeb/tree.py), [adeb/embeddings.py](adeb/embeddings.py) | variantes A1 (arbre binaire agglomératif) et B9 (embeddings par random indexing) |
| [adeb/train.py](adeb/train.py), [adeb/predict.py](adeb/predict.py), [adeb/hidden_test.py](adeb/hidden_test.py) | configuration figée, prédiction, test caché |
| [tests/](tests/) | tests unitaires (segmentation, KB, signatures, cosinus, fusion, métriques) |
| [data/corpus/](data/corpus/) | les 2164 exemples, un fichier par relation |

## Les données

Le corpus contient **2164 expressions**, générées avec des IA génératives puis vérifiées une à
une : entre 133 et 154 par relation, sans doublon.

Pour suivre le protocole de l'article, chaque expérience tire **50 exemples d'entraînement et
30 de test par relation**, soit 750 et 450. On répète ce tirage avec **5 graines** différentes.

**Aucune fuite du test.**
- Le test d'un découpage ne sert qu'à la mesure finale.
- Tous les réglages (critère de fusion, normalisation, seuil, Trim, régularisation C) sont
  choisis par validation croisée à 5 plis, **sur l'entraînement seul**.
- Les signatures ne dépendent que de JeuxDeMots, jamais des étiquettes.

## Résultats du socle (expériences 1 à 3)

Moyenne ± écart-type sur les 5 découpages. Les détails sont dans [reports/socle.md](reports/socle.md).

| Traits | Notre GRASP-it (F1) | Article |
|---|---|---|
| H (hyperonymes) | 0,495 ± 0,017 | 0,653 |
| H + SST | 0,527 ± 0,019 | 0,691 |
| H + TRT | 0,574 ± 0,016 | 0,767 |
| H + TRT + SST | 0,614 ± 0,014 | 0,772 |
| H + TRT + SST + DEF | 0,619 ± 0,010 | 0,795 |

- **Les tendances de l'article sont retrouvées.** Chaque famille ajoutée améliore le score de
  façon significative (McNemar, p < 0,01 à chaque étape), et **TRT apporte plus que SST**,
  comme dans l'article.
- **DEF n'apporte qu'un demi-point.**
  - Ce sont deux symboles ajoutés à une signature d'environ 130 symboles : ils pèsent très peu
    dans le cosinus.
  - L'article observe une dégradation d'Agent et de Patient avec DEF. Chez nous, ces deux types
    ne bougent pas (+0,005 et +0,004).
- **Trim (expérience 3) :**
  - 0,644 ± 0,009 avec 343 règles, contre 0,619 avec 1157 règles ;
  - le temps de classification baisse aussi : 0,30 ms contre 0,48 ms par exemple ;
  - l'article trouvait un F1 un peu plus bas avec Trim ; chez nous, il est plus haut.
- **Ordre des exemples :** la fusion est gloutonne, donc l'ordre compte. Sur un même découpage,
  5 ordres différents font varier le F1 de 1 à 4 points.
- **Seuil de fusion :** 0,5 n'est pas optimal sur nos données. En validation croisée, on obtient
  environ 0,65 avec un seuil de 0,2 à 0,4, contre 0,61 à 0,5 et 0,56 à 0,6.

**Pourquoi nos chiffres sont plus bas que ceux de l'article.**
- *Le corpus est différent.* Le nôtre est généré par IA, avec des formulations variées pour
  chaque relation. Celui de l'article n'est pas public.
- *L'article ne précise pas tout* : poids des hyperonymes, profondeur, normalisation des
  comptes TRT, ordre de fusion, départage des règles. Chaque point a été fixé par nous et
  documenté (voir « Nos choix »).
- *JeuxDeMots a évolué depuis 2024.* Les termes ont plus de relations, donc des signatures plus
  grandes et plus « bruitées ». Une signature de 130 symboles ressemble un peu à toutes les
  autres.

## Variantes comparées au socle

Même protocole : mêmes 5 découpages, mêmes métriques, réglages en validation croisée sur
l'entraînement. Les détails sont dans [reports/variantes.md](reports/variantes.md).

| Variante | Hypothèse | F1 | Corrigées / nouvelles erreurs (p) |
|---|---|---|---|
| Socle | GRASP-it tel que dans l'article (seuil 0,5, sans Trim) | 0,619 ± 0,010 | — |
| Seuil + Trim réglés | le seuil 0,5 n'est pas adapté à nos signatures | 0,727 ± 0,019 | +404 / −169 (p < 10⁻²¹) |
| **A7 : régression logistique** (niveau ambitieux) | un poids par symbole et par relation vaut mieux que des règles par cosinus | **0,842 ± 0,014** | +567 / −69 (p < 10⁻⁸⁵) |
| A7 + AB | les relations JeuxDeMots entre A et B aident… | 0,872 ± 0,012 | **exclue : circulaire** |
| **A1 : arbre binaire** (fusion agglomérative) | fusionner le meilleur couple d'abord rend le résultat indépendant de l'ordre, sans seuil | 0,726 ± 0,022 | +400 / −167 (p < 10⁻²¹) |
| **B9 : embeddings** (D = 512) | des vecteurs denses de A et B (random indexing) suffisent à la régression logistique | 0,788 ± 0,022 | +474 / −95 (p < 10⁻⁵⁵) |

La dernière colonne compare chaque variante au socle par un test de McNemar, sur les 2250
prédictions des 5 découpages. « +404 / −169 » signifie que la variante corrige 404 erreurs du
socle et en commet 169 nouvelles.

**Ce qu'on en retient.**
- **GRASP-it réglé devient un classifieur par prototypes.**
  - Avec un seuil de 0,2 et Trim (choisis sur les 5 découpages), presque tout fusionne.
  - Il reste **15 ou 16 règles, une par relation**, chacune étant la somme des signatures de
    ses exemples. Un seuil plus bas (0 ou 0,1) donne le même résultat.
  - Sur nos données, les règles fines de l'article font donc moins bien qu'un « exemple moyen »
    par relation.
- **La régression logistique gagne 22 points avec exactement les mêmes informations.**
  - Elle apprend qu'un symbole compte pour une relation et pas pour une autre. Le cosinus, lui,
    donne la même importance à tous les symboles communs.
  - Elle gagne sur chacune des 15 relations, surtout partie d'un tout (+0,39), représentation
    (+0,38) et quantité (+0,34).
- **Les traits AB sont un piège.**
  - La relation à prédire est elle-même une relation de JeuxDeMots. Si la base contient déjà
    « coque → `r_holo` → bateau », le trait donne la réponse.
  - Le gain mesuré (+3 points) ne dit donc rien de la capacité à généraliser. Ces traits sont
    exclus de la configuration finale.
- **L'arbre binaire (A1) retrouve GRASP-it réglé, sans seuil.**
  - Chaque fusion crée un nœud à deux enfants : 2n − 1 nœuds par relation. On fusionne
    toujours le couple le plus proche, donc l'ordre des exemples ne compte plus.
  - La validation croisée choisit presque toujours de classer par la **racine** seule (4
    découpages sur 5), c'est-à-dire un prototype par relation. D'où le même F1 que « seuil +
    Trim » (0,726 contre 0,727) : les deux reviennent à un classifieur par centroïde.
  - Les arbres sont des **peignes** (profondeur moyenne ≈ 40 pour 50 feuilles) : chaque
    fusion ajoute un exemple au même gros groupe, il n'y a pas de sous-familles nettes.
    Descendre dans l'arbre n'apporte donc presque rien.
- **Les embeddings (B9) gardent l'essentiel avec beaucoup moins de valeurs.**
  - Méthode du cours « Plongements du réseau JeuxDeMots » : chaque symbole reçoit un vecteur
    aléatoire déterministe (MD5), et le vecteur d'un mot est la somme pondérée de ceux de ses
    symboles ([adeb/embeddings.py](adeb/embeddings.py)).
  - D = 512 : F1 0,788, avec un modèle de 15 375 valeurs contre 240 762 pour A7 creux (0,842).
    Le bruit de projection est d'environ 1/√D = 0,044 sur un cosinus.
  - Prix à payer : on perd la lisibilité. Une dimension ne correspond plus à un symbole, la
    prédiction n'est plus explicable.
- **Front de Pareto** (F1 contre temps) : GRASP-it réglé est le plus rapide (0,37 ms par
  exemple), la régression logistique est la plus juste (0,48 ms). Les deux restent très loin de
  la limite d'une seconde.

**Résultats négatifs de l'exploration.** Ces essais ont été faits avant le protocole actuel, en
validation croisée sur tout le corpus avec la régression logistique ; leurs chiffres sont donc
seulement indicatifs. Aucun n'a été gardé :
- **IDF sur les symboles (B4)** : 0,866 à 0,874, contre 0,885 sans. Les symboles rares ne sont
  pas plus informatifs ici.
- **Hyperonymes à deux pas** : +0,7 point sans AB, aucun gain avec AB, pour un calcul bien plus
  long.
- **Croisements A × B (B10)** : 0,896 à 0,900, pas mieux que sans.

## La configuration finale (figée)

[configs/final.json](configs/final.json) : **régression logistique, traits H + TRT + SST + DEF +
POS, C = 100**, apprise sur les 2164 exemples.
- Le choix a été fait en validation croisée (5 plis × 2 répétitions) sur tout le corpus.
- Le meilleur score (F1 0,898) est obtenu pour C = 100, la plus grande valeur testée. Sans POS,
  on obtient 0,893.

Le GRASP-it réglé (16 règles, critère « moyenne », normalisation, seuil 0,2, Trim) est aussi
sauvegardé, pour les explications par règles et la comparaison. Pour les cas ambigus, le
système donne ses **deux relations les plus probables**.

| Modèle | Taille | Chargement | Temps par expression |
|---|---|---|---|
| Régression logistique | 443 400 coefficients, 2,6 Mo | 0,13 s | < 10 ms (mots en cache, dont < 1 ms de calcul du modèle) ; 0,1 à 0,8 s (mots nouveaux, requêtes JeuxDeMots) |
| GRASP-it réglé | 16 règles, 2,6 Mo | 0,4 s | < 10 ms (mots en cache) |

## Nos choix [Choix]

Les points que l'article laisse ouverts, et ce que nous avons fait :

| Point | Choix | Raison |
|---|---|---|
| Prépositions multiples | première coupure dont A et B existent dans JeuxDeMots, sinon la première | « lunettes de soleil \| marque » ; testé sur 10 cas pièges |
| Article capitalisé | « La Havane » reste entier dans B | c'est un nom propre, pas un déterminant |
| Nom propre sans article | compté défini | « tableau de Chagall » désigne une personne précise |
| Hyperonymes | les 40 plus forts, poids log(1 + w) | assez pour couvrir le sens, pas trop pour le bruit |
| Terme dans sa signature | oui (`lex:terme`) | une règle apprise sur « véhicule » reste reliée à ses hyponymes |
| Pluriel | on ajoute la signature du lemme | « films » hérite de « film » (cosinus 0,92) |
| Poids négatifs, raffinements | ignorés ; « lieu>134218 » devient « lieu » | relations fausses ; sens trop fins pour 50 exemples |
| Union de signatures | somme des vecteurs | un symbole partagé par beaucoup d'exemples pèse plus |
| Fusionnable | critère réglé en CV, parmi trois : les deux cosinus > seuil ; leur moyenne > seuil ; cosinus des signatures concaténées > seuil | l'article ne précise pas ; « moyenne » choisi 3 fois sur 5 |
| Normalisation avant fusion | réglée en CV (choisie 5 fois sur 5) | un exemple aux poids forts ne doit pas dominer la règle |
| Ordre de fusion | ordre du corpus, sensibilité mesurée sur 5 ordres | fusion gloutonne |
| DEF | côté B, deux symboles (Det, Def) | la définitude porte sur B |
| Structure de données | règles en dictionnaires, compilées en matrices creuses | lisible pour l'explication, rapide pour le calcul (mêmes scores, vérifié par un test) |

## Analyse des erreurs

Sur un découpage, la régression logistique se trompe 74 fois sur 450. **Dans 48 cas sur 74, la
bonne relation arrive en deuxième position** : l'exactitude passe de 0,836 à 0,942 si l'on
accepte les deux premières réponses. Beaucoup d'erreurs sont donc des hésitations entre
relations voisines.

| Confusion (socle, 5 découpages) | Nombre | Pourquoi |
|---|---|---|
| Possession ↔ auteur | 46 | « chaussures du cordonnier » : faites par lui, ou à lui ? |
| Lieu ↔ origine | 43 | même B (un lieu) ; seule la nature de A les sépare |
| Agent ↔ patient | 36 | « croissance des plantes », « dressage du chien » : tout dépend du rôle de B dans l'action |
| Instrument ↔ thème | 33 | « crosse de hockey » |
| Matière ↔ quantité | 33 | « pelote de laine » |

D'autres erreurs viennent de la **base** : « charrette » rangée parmi les personnes, ou des mots
très polysémiques dont la signature mélange tous les sens.

L'exemple « richesse du royaume », cité dans l'article, est classé **lieu** par GRASP-it, parce
que B est un lieu. La régression logistique le classe **caractérisation** : elle a appris à
donner plus de poids au fait que A est abstrait.

## Les 15 relations

| Relation | Exemple |
|---|---|
| Conséquence (`r_has_causatif`) | dégâts de la tempête |
| Caractérisation (`r_has_property-1`) | sagesse du vieillard |
| Matière (`r_objet>matière`) | cuillère de bois |
| Origine (`r_lieu>origine`) | vin de France |
| Thème (`r_topic`) | film d'horreur |
| Représentation (`r_depict`) | peinture d'un paysage |
| Partie d'un tout (`r_holo`) | coque du bateau |
| Lieu (`r_lieu`) | tour de Pise |
| Agent (`r_processus>agent`) | travail de l'ouvrier |
| Patient (`r_processus>patient`) | travail du bois |
| Instrument (`r_processus>instr-1`) | clé de la porte |
| Possession (`r_own-1`) | fusil du soldat |
| Quantité (`r_quantificateur`) | brin d'herbe |
| Lien social (`r_social_tie`) | mère de Lucie |
| Auteur / créateur (`r_product_of`) | portrait de Van Gogh |

## Référence

H. Guenoune, M. Lafourcade, *Extraction automatique de règles pour la détermination de types
de relations sémantiques dans les constructions génitives en français*, IC@PFIA 2024.
JeuxDeMots : https://www.jeuxdemots.org

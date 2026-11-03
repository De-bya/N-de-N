# N de N — prédiction de la relation sémantique dans « A de B »

Projet HAI922 (TALN 2). Approche inspirée de GRASP-it (Guenoune & Lafourcade, IC@PFIA 2024),
avec les données JeuxDeMots via https://jdm-api.demo.lirmm.fr/v0.

## Installation

```bash
pip install -r requirements.txt
python -X utf8 src/predict.py "tabouret de bois" --explain
```

Python 3.10 ou plus récent. Le dossier `cache/` (cache de l'API JDM, environ 1,2 Go) n'est pas versionné.
Sans lui, la première prédiction d'un terme interroge JDM (moins d'1 s, avec un budget de temps).
`python -X utf8 src/build_features.py` le reconstruit en entier (environ 40 min).

## Étape 1 — Corpus

`data/corpus/` contient un fichier par relation, une ligne par exemple :

```
A de B | r_type
```

Les lignes commençant par `#` sont des commentaires. Les 15 types :

| Type | Relation JDM | Exemple |
|---|---|---|
| Conséquence | `r_has_causatif` | dégâts de la tempête |
| Caractérisation | `r_has_property-1` | sagesse du vieillard |
| Matière | `r_objet>matière` | cuillère de bois |
| Origine | `r_lieu>origine` | vin de France |
| Topic | `r_topic` | film d'horreur |
| Dépiction | `r_depict` | peinture d'un paysage |
| Holonymie | `r_holo` | coque du bateau |
| Lieu | `r_lieu` | tour de Pise |
| Agent | `r_processus>agent` | travail de l'ouvrier |
| Patient | `r_processus>patient` | travail du bois |
| Instrument | `r_processus>instr-1` | clé de la porte |
| Possession | `r_own-1` | fusil du soldat |
| Quantification | `r_quantificateur` | brin d'herbe |
| Lien social | `r_social_tie` | mère de Lucie |
| Auteur/créateur | `r_product_of` | portrait de Van Gogh |

Le corpus compte 2164 exemples uniques, de 133 à 154 par relation. Ils ont été générés avec des IA
génératives, puis relus, dédoublonnés et vérifiés dans JDM.

### Ajouter des exemples depuis des fichiers externes

```bash
python -X utf8 src/import_corpus.py CHEMIN/vers/fichiers.csv --dry-run
```

Le script accepte un CSV (colonnes `syntagme` et `relation`) ou du texte `A de B ; r_type`.
Il normalise les étiquettes (`r_objet>matiere`, `r_processus_agent`, etc.), ignore les doublons
et signale les conflits d'annotation sans les importer. Sans `--dry-run`, il ajoute les exemples aux fichiers.

### Validation et découpage

```bash
python -X utf8 src/corpus.py --check-jdm
```

- vérifie le format, les relations, les doublons et les conflits d'annotation ;
- découpe A / B (`src/parse.py`) en gardant le déterminant de B (trait de définitude) ;
  pour les formes à plusieurs « de », choisit la coupure dont A et B existent dans JDM ;
- vérifie que A et B existent dans JDM (`src/jdm_client.py`, avec cache SQLite dans `cache/`) ;
- écrit un split stratifié (62,5 % / 37,5 % par relation, graine 42) dans `data/split/train.tsv`
  et `data/split/test.tsv`.

## Étape 2 — Signatures JDM et pseudo-embeddings

`src/features.py` construit pour chaque terme une **signature** creuse `{trait: poids}` à partir de JDM :

| Préfixe | Contenu | Source JDM | Article |
|---|---|---|---|
| `lex:` | le terme (et son lemme) | — | terme dans sa signature |
| `isa:` | les 40 hyperonymes les plus forts | `r_isa` (6) | H |
| `sem:` | types sémantiques `_INFO-SEM-*`, `_PROP-*` | `r_infopot` (36) | SST |
| `pos:` | catégorie, genre, nombre | `r_pos` (4) | — |
| `out:` / `in:` | nombre (log) de relations typées sortantes / entrantes : lieu, partie, agent, matière… | 36 types | TRT |

Les poids sont en `log(1 + w)`. Les relations de poids négatif sont ignorées. Pour une forme fléchie
(« chevaux »), on y ajoute la signature du lemme (`r_lemma` : « cheval »).

Le vecteur d'une forme « A de B » réunit :
- `A|…` et `B|…` : les signatures de A et de B ;
- `AB|r_x` et `BA|r_x` : les **relations directes** entre A et B dans JDM, avec leur poids signé
  (par exemple « coque du bateau » donne `AB|r_holo`). Ce trait n'est pas utilisé dans l'article ;
- `DEF|…` : les traits de définitude de B (Det/NoDet, Def/NoDef, le déterminant, nom propre ou commun).

```bash
python -X utf8 src/build_features.py --workers 3
```

Ce script pré-calcule les signatures de tous les termes, puis écrit `data/features/train.jsonl` et
`data/features/test.jsonl`. La première exécution est longue : chaque terme demande plusieurs requêtes JDM,
et un gros nœud comme « France » prend près d'une minute. Les signatures calculées sont ensuite gardées
dans `cache/jdm.sqlite` (table `signatures`) : relire la signature d'un terme connu prend environ 2 ms.

### Couverture (corpus complet, 2164 formes)

| Trait | A | B |
|---|---|---|
| hyperonymes `isa:` | 98,6 % | 99,6 % |
| types sémantiques `sem:` | 97,2 % | 98,2 % |
| relations typées `in:` | 99,9 % | 99,7 % |

Au moins une relation directe A→B existe dans JDM pour 67,8 % des formes, et B→A pour 70,1 %.
Ces relations correspondent souvent à la relation attendue (`r_holo` pour l'holonymie, `r_object>mater`
pour la matière, `r_product_of`, `r_own-1`…). Lors de l'évaluation (étape 3), il faudra mesurer le
système avec et sans ces traits `AB|` / `BA|`, pour rester comparable à l'article, qui ne les utilise pas.

Une forme a environ 150 traits non nuls, et l'ensemble du corpus en compte environ 29 700 distincts.

Temps de calcul des traits : environ 2 ms pour une forme dont les termes sont en cache, et 1 à 2 s
pour une forme dont un terme n'a jamais été vu (requêtes JDM). Le cache brut des réponses de l'API
pèse environ 1,3 Go. Seule la table `signatures` est nécessaire pour l'inférence.

## Étape 3 — Apprentissage et évaluation

```bash
python -X utf8 src/evaluate.py   # environ 7 min (ablations et validation croisée) -> reports/resultats.md
python -X utf8 src/train.py      # modèle final sur tout le corpus -> models/model.joblib (environ 7 s)
```

`src/models.py` contient deux modèles :
- **GraspIt** : réimplémentation de l'algorithme de l'article. Chaque exemple donne une règle `<sL, sR, rt>`.
  Deux règles du même type sont fusionnées quand les deux cosinus dépassent 0,5. Une forme reçoit le type
  dont la meilleure règle obtient le score `½(cos(A, sL) + cos(B, sR))` le plus élevé.
- **LinearModel** : régression logistique multinomiale sur le pseudo-embedding, normalisé L2 par bloc
  (A, B, AB/BA, DEF).

Résultats sur le test (812 formes), F1 macro :

| Configuration | GRASP-it (nous) | Régression logistique | Article (GRASP-it) |
|---|---|---|---|
| H | 0,537 | 0,747 | 0,653 |
| H+SST | 0,549 | 0,775 | 0,691 |
| H+TRT | 0,612 | 0,837 | 0,767 |
| H+TRT+SST | 0,653 | 0,853 | 0,772 |
| H+TRT+SST+DEF | 0,658 | **0,870** | 0,795 |
| + POS | — | **0,883** | — |
| + POS + relations directes A→B (AB) | — | **0,890** (CV : 0,906) | — |

Sans les relations directes A→B, l'approche apprise atteint déjà 0,883, soit nettement mieux que l'article
(0,795). Les relations A→B ajoutent environ 1 point. La validation croisée à 5 plis confirme ces résultats
(écart-type d'environ 0,015). L'apprentissage prend environ 5 s et l'inférence environ 0,4 ms par forme
une fois les traits calculés.

Notre réimplémentation de GRASP-it obtient un score plus bas que celui de l'article. Le corpus est
différent (2164 exemples plus variés contre 1200) et certains détails de l'algorithme ne sont pas
précisés dans l'article (ordre des fusions, agrégation des scores par type).

Confusions principales : agent / patient (« jugement du tribunal », « dressage du chiot »),
lieu / origine (« crocodiles du Nil », « bœuf de Kobe ») et topic / instrument (« permis de chasse »).
Le détail est dans `reports/resultats.md`.

## Étape 4 — Prédiction (inférence < 1 s)

```bash
python -X utf8 src/predict.py "désert d'Algérie" "photo d'une famille" --explain
python -X utf8 src/predict.py -i              # mode interactif
python -X utf8 src/predict.py -f formes.txt   # une forme par ligne
```

Exemple de sortie :

```
photo d'une famille  =>  r_depict (Dépiction, 98%)
    A='photo' B='famille', det=une | autres : r_topic 2%, r_own-1 0% | 4 ms
      +1.33  DEF|NoDef
      +1.28  AB|r_depict
```

- **Plusieurs relations possibles** : une relation secondaire est affichée (« … OU … ») si sa probabilité
  atteint au moins la moitié de celle de la meilleure (`--ratio`). C'est l'équivalent de la classification
  multiple de l'article.
- **Explicabilité** : `--explain` affiche les traits qui ont le plus pesé dans la décision.
- **Formes composées** (« lunettes de soleil de marque ») : le script choisit le premier découpage
  dont A et B existent dans JDM.
- **Termes jamais vus** : toutes les requêtes JDM partent en parallèle avec un budget de temps
  (`--budget`, 0,8 s par défaut). La prédiction utilise ce qui est arrivé à temps et signale les
  requêtes qui n'ont pas abouti. Les réponses arrivées sont mises en cache pour les fois suivantes.
- `predict.py` utilise un modèle léger (`models/model_light.joblib` : vocabulaire et poids numpy),
  sans scikit-learn, dont l'import seul prend environ 5 s.

Temps mesurés :

| Cas | Temps |
|---|---|
| chargement du modèle | environ 140 ms |
| forme dont les termes sont connus (812 formes du test) | 4,5 ms en moyenne, 9 ms au maximum |
| forme avec un terme jamais vu (premier appel) | 100 à 810 ms (borné par le budget) |
| même forme au second appel (réponses JDM en cache) | 5 à 15 ms |

Limites observées sur des formes nouvelles : quand la signature d'un terme rare n'arrive pas dans le budget,
ou pour les formes à plusieurs « de », la confiance baisse et la relation peut être fausse. Par exemple,
« détecteur de fumée de la cuisine » est prédit en conséquence (42 %) au lieu de lieu.

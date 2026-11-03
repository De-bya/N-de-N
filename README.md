# N de N — prédiction de la relation sémantique dans « A de B »

Projet HAI922 (TALN 2). Approche inspirée de GRASP-it (Guenoune & Lafourcade, IC@PFIA 2024),
avec les données JeuxDeMots via https://jdm-api.demo.lirmm.fr/v0.

## Exemple

```
> photo d'une famille
photo d'une famille  =>  r_depict (Dépiction, 98%)
      +1.33  DEF|NoDef        ← « une » : on parle d'une famille précise
      +1.28  AB|r_depict      ← JeuxDeMots sait qu'une photo peut représenter une famille

> photo de famille
photo de famille  =>  r_topic (Topic, 82%)
```

Le programme peut aussi **expliquer sa réponse** en montrant les indices qui l'ont décidé
(les commentaires après « ← » sont ajoutés ici pour la lecture).
Quand il hésite, il propose deux relations, par exemple « lieu OU origine ».

## Les 15 relations

| Relation | Exemple |
|---|---|
| Conséquence | dégâts de la tempête |
| Caractéristique | sagesse du vieillard |
| Matière | cuillère de bois |
| Origine | vin de France |
| Thème (topic) | film d'horreur |
| Représentation | peinture d'un paysage |
| Partie d'un tout | coque du bateau |
| Lieu | tour de Pise |
| Qui fait l'action (agent) | travail de l'ouvrier |
| Qui subit l'action (patient) | travail du bois |
| Instrument | clé de la porte |
| Possession | fusil du soldat |
| Quantité | brin d'herbe |
| Lien social | mère de Lucie |
| Auteur / créateur | portrait de Van Gogh |

## Ses limites

- **Les exemples ont été générés par IA.** Ils sont plus « propres » que de vraies phrases
  tirées de textes, donc le score serait sans doute plus bas sur des textes réels.
- **Certaines expressions ont deux sens possibles.** « Désert d'Algérie » est à la fois un lieu
  et une partie de l'Algérie, mais chaque exemple n'a qu'une seule bonne réponse.
- **Un mot a parfois plusieurs sens** (« coque » : de bateau, ou d'œuf). Le programme ne sait
  pas toujours lequel est utilisé.

## Essayer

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

## Pour aller plus loin

| Dossier / fichier | Contenu |
|---|---|
| `data/corpus/` | les 2164 exemples, un fichier par relation (`A de B \| relation`) |
| `src/predict.py` | le programme qui répond |
| `src/features.py` | la construction des fiches d'identité à partir de JeuxDeMots |
| `src/models.py`, `src/train.py` | l'apprentissage |
| `src/evaluate.py` | le calcul des scores et la comparaison avec l'article |
| `src/corpus.py`, `src/build_features.py` | la vérification des exemples et la préparation des données |

Le dossier `cache/` (environ 1,2 Go de réponses de JeuxDeMots) n'est pas dans le dépôt.
`python -X utf8 src/build_features.py` le reconstruit en 40 minutes environ.

## Référence

H. Guenoune, M. Lafourcade, *Extraction automatique de règles pour la détermination de types
de relations sémantiques dans les constructions génitives en français*, IC@PFIA 2024.
JeuxDeMots : https://www.jeuxdemots.org

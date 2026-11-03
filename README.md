# N de N — Que veut dire « de » ?

Projet du cours HAI922 (TALN 2), Université de Montpellier.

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

Un humain comprend tout de suite la différence. Pour un ordinateur, « tabouret de bois » et
« saucisse de Toulouse » ont exactement la même forme : un nom, « de », un autre nom.

**Le but du projet : apprendre à un programme à deviner quelle relation se cache derrière
« A de B ».** Nous utilisons les 15 types de relations définis dans l'article de recherche
de H. Guenoune et M. Lafourcade (IC@PFIA 2024), dont ce projet reprend le travail.

## L'idée : regarder ce que l'on sait des mots

Pour deviner la relation, le programme ne regarde pas la phrase : il regarde **ce qu'on sait
de A et de B**.

Ces connaissances viennent de **JeuxDeMots**, un grand réseau de mots construit par des
milliers de joueurs. On y trouve des millions de liens comme :

- « bois » **est une** matière ;
- « Toulouse » **est une** ville ;
- « coque » **fait partie d'un** bateau.

Pour chaque mot, le programme rassemble ces informations dans une sorte de **fiche
d'identité** (on parle de « signature ») :

- **ce qu'est le mot** : un tabouret est un meuble, un objet ;
- **sa catégorie générale** : objet concret, lieu, personne, chose abstraite ;
- **les rôles qu'il joue souvent** : « Toulouse » est souvent un lieu, « boulanger » est souvent un auteur ;
- **les liens directs entre A et B** : JeuxDeMots sait parfois déjà que la coque fait partie du bateau ;
- **la petite grammaire autour** : « photo **d'une** famille » n'a pas le même sens que « photo **de** famille ».

## Comment le programme apprend

1. **On crée des exemples.** Avec des IA génératives, nous avons écrit 2164 expressions
   « A de B », puis nous les avons vérifiées une par une. Chacune est rangée avec sa
   relation (entre 133 et 154 exemples par relation).
2. **On construit les fiches d'identité** de tous les mots, avec JeuxDeMots.
3. **Le programme apprend** sur une partie des exemples (1352). Il découvre seul quelles
   informations comptent. Par exemple, quand B est une ville et qu'il n'y a pas d'article,
   c'est souvent une origine.
4. **On le teste** sur les 812 autres exemples, qu'il n'a jamais vus, et on compte ses bonnes
   réponses.

## Les résultats

**Le programme trouve la bonne relation dans 89 % des cas** (722 expressions sur 812 qu'il
n'avait jamais vues).

| | Score F1 (sur 1) |
|---|---|
| **Notre programme** | **0,89** |
| Notre programme, avec seulement les informations utilisées par l'article | 0,88 |
| L'article de référence | 0,80 |

Le score F1 combine deux questions : quand le programme répond une relation, a-t-il raison ?
Et retrouve-t-il tous les exemples de cette relation ? 1 serait parfait.

**Ce qu'il réussit le mieux** : la matière (« cuillère de bois »), les propriétés (« sagesse
du vieillard ») et les représentations (« peinture d'un paysage ») sont reconnues dans au moins
93 % des cas.

**Ce qui reste difficile** : distinguer celui qui fait l'action de celui qui la subit
(« dressage du chiot » : le chiot est dressé, il ne dresse pas). Il confond aussi parfois le
lieu et l'origine : les crocodiles **du** Nil y vivent, alors que le bœuf **de** Kobe en vient.

Le programme est rapide : **environ 5 millièmes de seconde** pour répondre quand il connaît
déjà les mots, et **moins d'une seconde** pour un mot qu'il n'a jamais vu.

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
python -X utf8 src/predict.py -i
```

La deuxième commande prédit une expression et explique la réponse. La troisième ouvre un mode
où l'on tape les expressions une par une.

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
